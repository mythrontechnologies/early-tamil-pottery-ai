"""Automatic EXPLORATORY reading of an inscription with a multimodal vision model.

    provider = configured_provider()                       # or a clear reason why there is none
    place = locate(rgb, provider, image_sha256=...)        # where the writing is
    result = recognise(views, provider, image_sha256=...)  # two independent readings, merged

This is not a validated Tamil-Brahmi recogniser; nothing about its accuracy has been measured. Only pixels are
sent: never a file name, site, record, reviewer identity or published reading. The lock for blind review is
checked before any byte leaves the machine (src.governance.access). Nothing is written to disk.

Checks applied to what the model returns:

* every answer must match the requested JSON schema and local Pydantic validation or there is no result;
* pass 1 reads the whole inscription in context; pass 2 reads each cut-out sign WITHOUT that context;
* passes that disagree become alternatives, and either pass calling a sign unreadable is respected;
* a box with no stroke pixels in it is unreadable, whatever the model said;
* images are sent as derived copies at recorded resolution (src.exploratory.imaging) without altering originals;
* a refused request (safety/policy filter) is reported, never re-sent to another provider or model.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import jsonschema
import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.detection.proposals import ProposalConfig, stroke_map
from src.governance import access

from . import costs, imaging, mapping
from .providers import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    DEFAULT_TIMEOUT_S,
    EFFORT,
    FALLBACK_ENV,
    GEMINI_BASE_URL_ENV,
    GEMINI_KEY_ENV,
    GEMINI_MAX_TOKENS,
    GEMINI_MODEL_ENV,
    GEMINI_TIMEOUT_ENV,
    GOOGLE_KEY_ENV,
    KEY_ENV,
    MAX_TOKENS,
    MODEL_ENV,
    PROVIDER_ENV,
    TIMEOUT_ENV,
    TOKEN_ENV,
    AnthropicProvider,
    ErrorCode,
    GeminiProvider,
    Provider,
    RecognitionError,
    build_provider,
    configured_model_id,
    configured_provider,
    credentials_source,
    diagnose_provider,
    provider_display_name,
    provider_warnings,
    sdk_version,
    selected_provider_name,
    unavailable_reason,
)

MAX_SIDE = 1568
MAX_SIGNS = 80
MIN_INK = 0.02                  # stroke pixels / box area below this: nothing is written there (heuristic)
SHEET_COLUMNS, SHEET_CELL = 5, 220

_PLACEHOLDER_VALUES = frozenset({
    "?", "??", "???", "unknown", "unreadable", "unclear", "illegible", "none", "null", "n/a", "-", "—",
})

SYSTEM = """You examine photographs of inscribed pottery from early historic South India (Tamil-Brahmi, as well as
Ashokan-type Brahmi and non-linguistic potter's / graffiti marks). Follow these visual-evidence rules strictly:
This may be an ancient inscription. Visual description and script interpretation are separate tasks. Modern Latin
or Greek letter analogies are not acceptable as final script identification; resemblance is not proof. Do not invent
phonetic values, word boundaries, words, or meanings. UNKNOWN is valid. A machine hypothesis is not scholarly approval.
1. Examine only the actual visible strokes in the pixels (incised, scratched, or painted marks).
2. Distinguish Tamil-Brahmi from other Brahmi traditions and from unrelated marks (cracks, chips, wheel marks,
   decoration, museum labels). Tamil-Brahmi is NOT modern Tamil script: judge by Brahmi letter geometry (including
   Tamil-specific letters for ḻ, ḷ, ṟ, ṉ and vowel diacritics), never by resemblance to modern Tamil or Latin letters.
3. Read the complete inscription in visual context while keeping each sign grounded in its own strokes.
4. Identify individual candidate signs and return tight pixel bounding boxes.
5. Preserve the original reading order of the inscription.
6. Examine uncertain or damaged strokes carefully and record why a sign is uncertain.
7. Provide alternative readings ONLY when visually defensible from the strokes; do not list arbitrary guesses.
8. Mark unreadable or missing characters explicitly (certainty='unreadable', value='') and NEVER invent missing
   characters or fill gaps by conjecture.
9. Separate visual recognition from linguistic interpretation, and distinguish image evidence from any known or
   remembered scholarly readings: NEVER complete a word from memory of a published inscription.
10. Transliterate signs in ISO 15919 (e.g. ka, kā, ki, ṉ, ḻ, ḷ, ṟ)."""

_CONTEXT_TAIL = (
    "Assign signs of one word the same zero-based word_index (0, 1, 2 ...) in reading order. "
    "For each word you may offer a provisional meaning in Tamil and English with your reason, clearly marked as "
    "a hypothesis; leave both empty when you have no solid basis or when the word contains unreadable signs. "
    "Offer a sentence interpretation only if all words are legible enough to support one, otherwise leave it empty.")

#: Context-pass prompt variants. Same schema, so their outputs are comparable sign by sign. ``{w}``/``{h}`` = size.
PROMPTS: dict[str, str] = {
    "contextual": (
        "Two views of one region, both {w} x {h} pixels: the photograph, then a processed grayscale copy ({view}). "
        "{context_hints}List every sign in reading order with a tight box in pixels of these images, your reading, "
        "visually defensible alternatives, certainty, uncertainty_reason (when uncertain/unreadable), and the visible "
        "strokes that support it. " + _CONTEXT_TAIL),
    "describe_first": (
        "Two views of one region, both {w} x {h} pixels: the photograph, then a processed grayscale copy ({view}). "
        "{context_hints}For each mark, first describe its strokes in visual_evidence (number of strokes, directions, "
        "junctions, hooks, loops, attached vowel markers) and only then decide the reading that this description "
        "supports. List the marks in reading order with tight pixel boxes. If the description fits several letters "
        "give them as alternatives; if it fits none, mark the sign unreadable. " + _CONTEXT_TAIL),
    "sign_by_sign": (
        "Two views of one region, both {w} x {h} pixels: the photograph, then a processed grayscale copy ({view}). "
        "{context_hints}Work through the inscription one sign at a time in reading order. For each sign give a tight "
        "pixel box and judge it from its own strokes, not from what a word would need; neighbouring signs may only "
        "help you find where one sign ends and the next begins. " + _CONTEXT_TAIL),
    "multi_hypothesis": (
        "Two views of one region, both {w} x {h} pixels: the photograph, then a processed grayscale copy ({view}). "
        "{context_hints}List every sign in reading order with a tight pixel box. For every sign whose shape is "
        "visually compatible with more than one letter (including different vowel markers or consonant variants), put "
        "your primary candidate in value and EVERY other visually defensible letter in alternatives; do not drop an "
        "alternative because it makes a less familiar word. " + _CONTEXT_TAIL),
    "uncertainty_first": (
        "Two views of one region, both {w} x {h} pixels: the photograph, then a processed grayscale copy ({view}). "
        "{context_hints}List every mark in reading order with a tight pixel box. Before reading a mark, decide whether "
        "it is complete, damaged, partly lost at a break, or possibly not writing at all (scratch, crack, chip, "
        "decoration); only a complete or clearly identifiable mark gets a value with certainty 'clear'. Damaged "
        "marks are 'uncertain' with alternatives and uncertainty_reason, and marks you cannot identify are "
        "'unreadable' with an empty value. " + _CONTEXT_TAIL),
}
DEFAULT_PROMPT = "contextual"
VERIFY_PROMPT = (
    "Each numbered cell (1 to {n}) is one cut-out mark from a potsherd, shown without its neighbours{sheets}. Judge "
    "each cell strictly from its own visible strokes, without guessing from context or memory. Return one entry per "
    "cell with its index; mark it unreadable (value='') if it is damage, partial, non-linguistic, or not identifiable.")
LOCATE_PROMPT = (
    "The image is {w} x {h} pixels. Find every area with incised or painted writing on a pottery surface (not museum "
    "labels or printed signs). Give one tight box per line of writing, in pixels of this image, longest first, and "
    "say whether the strokes are lighter or darker than the surface. Return no region if there is no such writing.")
SCRIPT_PROMPT = (
    "The image is one region of a potsherd. Say which script or mark system its marks belong to, judged from the "
    "letter shapes only (distinguishing Tamil-Brahmi from other Brahmi traditions and non-linguistic marks), and "
    "describe the shapes that decided it. If the marks are not writing, say 'none'.")


# --------------------------------------------------------------------------- Pydantic structured schemas


class LocateRegionModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    x0: int
    y0: int
    x1: int
    y1: int
    description: str


class LocateResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    inscription_present: bool
    regions: list[LocateRegionModel]
    strokes: Literal["lighter", "darker", "unclear"]


class ReadSignModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    x0: int
    y0: int
    x1: int
    y1: int
    value: str
    brahmi: str = ""
    alternatives: list[str] = Field(default_factory=list)
    certainty: Literal["clear", "uncertain", "unreadable"]
    visual_evidence: str = ""
    uncertainty_reason: str = ""
    word_index: int = Field(ge=0)


class ReadWordModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    word_index: int = Field(ge=0)
    meaning_ta: str = ""
    meaning_en: str = ""
    reason: str = ""


class ReadResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    script: Literal["tamil_brahmi", "brahmi", "graffiti_marks", "other", "none"]
    reading_direction: str
    signs: list[ReadSignModel]
    words: list[ReadWordModel]
    sentence_ta: str = ""
    sentence_en: str = ""
    limitations: str = ""


class VerifySignModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    index: int = Field(ge=1)
    value: str
    brahmi: str = ""
    alternatives: list[str] = Field(default_factory=list)
    certainty: Literal["clear", "uncertain", "unreadable"]
    visual_evidence: str = ""
    uncertainty_reason: str = ""


class VerifyResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    signs: list[VerifySignModel]


class ScriptResponseModel(BaseModel):
    model_config = ConfigDict(extra="allow")
    script: Literal["tamil_brahmi", "brahmi", "graffiti_marks", "other", "none"]
    evidence: str


class RecognisedSignOutput(BaseModel):
    model_config = ConfigDict(extra="allow")
    index: int = Field(ge=1)
    sequence_index: int = Field(ge=1)
    box_in_region: dict[str, float]
    word_index: int = Field(ge=0)
    value: str
    status: Literal["clear", "uncertain", "unreadable"]
    brahmi: str
    candidates: list[str]
    alternatives: list[str]
    uncertainty_reason: str
    provider: str
    model: str
    crop_ref: str
    crop_sha256: str
    crop_png_base64: str


class RecognitionResultOutput(BaseModel):
    model_config = ConfigDict(extra="allow")
    status: str
    provider: str
    model: str
    model_requested: str
    script: Literal["tamil_brahmi", "brahmi", "graffiti_marks", "other", "none"]
    reading_direction: str
    provisional_sequence: str
    signs: list[RecognisedSignOutput]
    unreadable_positions: list[int]
    word_boundaries: list[dict[str, int]]
    provenance: dict[str, Any]


def _obj(properties: dict[str, Any], *, required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


_STR, _INT = {"type": "string"}, {"type": "integer"}
_CERT = {"type": "string", "enum": ["clear", "uncertain", "unreadable"]}
_BOX = {"x0": _INT, "y0": _INT, "x1": _INT, "y1": _INT}
_SIGN = {
    "value": _STR,
    "brahmi": _STR,
    "alternatives": {"type": "array", "items": _STR},
    "certainty": _CERT,
    "visual_evidence": _STR,
    "uncertainty_reason": _STR,
}
_SIGN_REQUIRED = ["value", "brahmi", "alternatives", "certainty", "visual_evidence"]
_SCRIPTS = ["tamil_brahmi", "brahmi", "graffiti_marks", "other", "none"]

LOCATE_SCHEMA = _obj({
    "inscription_present": {"type": "boolean"},
    "regions": {"type": "array", "items": _obj({**_BOX, "description": _STR})},
    "strokes": {"type": "string", "enum": ["lighter", "darker", "unclear"]},
})
READ_SCHEMA = _obj({
    "script": {"type": "string", "enum": _SCRIPTS},
    "reading_direction": _STR,
    "signs": {"type": "array", "items": _obj(
        {**_BOX, **_SIGN, "word_index": _INT},
        required=[*_BOX, *_SIGN_REQUIRED, "word_index"],
    )},
    "words": {"type": "array", "items": _obj({"word_index": _INT, "meaning_ta": _STR, "meaning_en": _STR,
                                              "reason": _STR})},
    "sentence_ta": _STR,
    "sentence_en": _STR,
    "limitations": _STR,
})
VERIFY_SCHEMA = _obj({"signs": {"type": "array", "items": _obj(
    {"index": _INT, **_SIGN},
    required=["index", *_SIGN_REQUIRED],
)}})
SCRIPT_SCHEMA = _obj({"script": {"type": "string", "enum": _SCRIPTS}, "evidence": _STR})

_PYDANTIC_BY_PURPOSE: dict[str, type[BaseModel]] = {
    "locate": LocateResponseModel,
    "script": ScriptResponseModel,
    "read_in_context": ReadResponseModel,
    "read_crops_alone": VerifyResponseModel,
}


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:12]


#: Identifies the exact instructions and output contract; recorded with every result.
PROMPT_VERSION = _digest(SYSTEM, json.dumps(PROMPTS, sort_keys=True), VERIFY_PROMPT, LOCATE_PROMPT, SCRIPT_PROMPT,
                         json.dumps([LOCATE_SCHEMA, READ_SCHEMA, VERIFY_SCHEMA, SCRIPT_SCHEMA], sort_keys=True))


def _relaxed(schema: Any) -> Any:
    """The schema without ``additionalProperties: false``: required fields and types are checked, extra keys are
    tolerated (the API's strict mode already enforces them; test stand-ins may add some)."""
    if isinstance(schema, dict):
        return {k: _relaxed(v) for k, v in schema.items() if not (k == "additionalProperties" and v is False)}
    if isinstance(schema, list):
        return [_relaxed(v) for v in schema]
    return schema


def _call(provider: Provider, system: str, prompt: str, images: list[imaging.ModelImage],
          schema: dict[str, Any], purpose: str) -> dict[str, Any]:
    """One provider call; the answer is validated against JSON Schema and Pydantic, and provenance is attached."""
    out = provider.complete(system, prompt, [i.png for i in images], schema)
    raw_data = out.get("data")
    try:
        jsonschema.validate(raw_data, _relaxed(schema))
    except jsonschema.ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path) or "(top level)"
        raise RecognitionError(
            f"the model's answer did not match the requested structure at {where}",
            code=ErrorCode.MALFORMED_MODEL_RESPONSE,
            provider=provider.name,
        ) from exc
    model_cls = _PYDANTIC_BY_PURPOSE.get(purpose)
    if model_cls is not None:
        try:
            model_cls.model_validate(raw_data)
        except ValidationError as exc:
            raise RecognitionError(
                f"the model's answer failed schema validation: {exc.errors()[0].get('msg', 'invalid fields')}",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                provider=provider.name,
            ) from exc
    model = out.get("model") or provider.model
    usage = out.get("usage") or {}
    req = out.get("request") or {}
    cost_usd = costs.usage_cost(
        model,
        usage,
        provider=provider.name,
        usage_tier=req.get("service_tier"),
    )
    record = {
        "purpose": purpose,
        "provider": provider.name,
        "model_requested": provider.model,
        "model": model,
        "model_served": req.get("model_served") or model,
        "service_tier": req.get("service_tier"),
        "usage": usage,
        "usd_estimate": cost_usd,
        "images_sent": [i.record() for i in images],
        "prompt_sha12": _digest(system, prompt),
        **{k: v for k, v in req.items() if k not in ("images",)},
    }
    return {"data": raw_data, "model": model, "usage": usage, "record": record}


# --------------------------------------------------------------------------- images


def fit(image: Image.Image, side: int = MAX_SIDE) -> Image.Image:
    out = image.convert("RGB")
    out.thumbnail((side, side), Image.Resampling.LANCZOS)
    return out


def _png(image: Image.Image) -> bytes:
    b = io.BytesIO()
    image.save(b, "PNG")
    return b.getvalue()


def _box(raw: dict[str, Any], width: int, height: int) -> dict[str, float] | None:
    """Model pixel corners -> a normalised box inside the image, or None when empty / outside."""
    try:
        rx0, ry0, rx1, ry1 = int(raw["x0"]), int(raw["y0"]), int(raw["x1"]), int(raw["y1"])
    except (KeyError, TypeError, ValueError):
        return None
    x0, x1 = sorted((rx0, rx1))
    y0, y1 = sorted((ry0, ry1))
    if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
        return None
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return {"x": round(x0 / width, 6), "y": round(y0 / height, 6), "width": round((x1 - x0) / width, 6),
            "height": round((y1 - y0) / height, 6)}


def _crop(image: Image.Image, box: dict[str, float], pad: float = 0.08) -> Image.Image:
    w, h = image.size
    px, py = box["width"] * pad, box["height"] * pad
    return image.crop((max(0, round((box["x"] - px) * w)), max(0, round((box["y"] - py) * h)),
                       min(w, round((box["x"] + box["width"] + px) * w)),
                       min(h, round((box["y"] + box["height"] + py) * h))))


def _sheet(crops: list[Image.Image], cell: int = SHEET_CELL, columns: int = SHEET_COLUMNS, start: int = 1) -> Image.Image:
    """Numbered cut-outs on a grid: each sign without its neighbours."""
    rows = (len(crops) + columns - 1) // columns
    sheet = Image.new("RGB", (cell * columns, cell * rows), (40, 40, 40))
    d = ImageDraw.Draw(sheet)
    for i, c in enumerate(crops):
        k = (cell - 24) / max(c.size)
        c = c.resize((max(1, round(c.width * k)), max(1, round(c.height * k))), Image.Resampling.LANCZOS)
        x, y = (i % columns) * cell, (i // columns) * cell
        sheet.paste(c, (x + (cell - c.width) // 2, y + 20))
        d.rectangle((x, y, x + cell - 1, y + cell - 1), outline=(255, 255, 255))
        d.text((x + 6, y + 4), str(start + i), fill=(255, 255, 0))
    return sheet


def signs_per_sheet(model: str, cell: int = SHEET_CELL, columns: int = SHEET_COLUMNS) -> int:
    """How many cells fit on one sheet that the model reads without resizing it (so cells keep their size)."""
    rows = 1
    while imaging.resized_size(cell * columns, cell * (rows + 1), *imaging.TIERS[imaging.vision_tier(model)]) == \
            (cell * columns, cell * (rows + 1)):
        rows += 1
    return rows * columns


def sheets(crops: list[Image.Image], model: str) -> list[Image.Image]:
    """The crops on as many numbered sheets as needed; numbering continues across sheets."""
    per = signs_per_sheet(model)
    return [_sheet(crops[i:i + per], start=i + 1) for i in range(0, len(crops), per)]


def ink_fraction(gray: np.ndarray, box: dict[str, float]) -> float:
    """Share of the box that is stroke-like, for dark or light strokes (whichever finds more)."""
    h, w = gray.shape
    best = 0.0
    for g in (gray, 255 - gray):
        _, ink = stroke_map(np.ascontiguousarray(g), ProposalConfig(blackhat_frac=0.08, thresh_k=1.0))
        part = ink[int(box["y"] * h):max(int(box["y"] * h) + 1, round((box["y"] + box["height"]) * h)),
                   int(box["x"] * w):max(int(box["x"] * w) + 1, round((box["x"] + box["width"]) * w))]
        best = max(best, float(part.mean()) if part.size else 0.0)
    return best


def _iou(a: dict[str, float], b: dict[str, float]) -> float:
    iw = max(0.0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    ih = max(0.0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- recognition


def locate(rgb: Image.Image, provider: Provider, *, image_sha256: str) -> dict[str, Any]:
    """Where the writing is, on the whole photograph."""
    access.require_machine_output(image_sha256)
    img = imaging.for_model(rgb, provider.model)
    out = _call(provider, SYSTEM, LOCATE_PROMPT.format(w=img.width, h=img.height), [img], LOCATE_SCHEMA, "locate")
    regions = [b for r in out["data"]["regions"] if (b := _box(r, img.width, img.height))]
    return {"regions": regions, "light_strokes": out["data"]["strokes"] == "lighter", "model": out["model"],
            "usage": out["usage"], "provider": provider.name, "raw": out["data"], "calls": [out["record"]],
            "prompt_version": PROMPT_VERSION}


def identify_script(region: Image.Image, provider: Provider, *, image_sha256: str) -> dict[str, Any]:
    """A separate script-identification answer for one region (no reading)."""
    access.require_machine_output(image_sha256)
    img = imaging.for_model(region, provider.model, min_long_edge=imaging.MIN_LONG_EDGE)
    out = _call(provider, SYSTEM, SCRIPT_PROMPT, [img], SCRIPT_SCHEMA, "script")
    return {**out["data"], "model": out["model"], "provider": provider.name, "calls": [out["record"]],
            "prompt_version": PROMPT_VERSION}


@dataclass
class Views:
    original: Image.Image          # the region cut from the photograph
    enhanced: np.ndarray           # the same region, processed grayscale (same geometry as ``original``)
    enhanced_name: str = "clahe"
    enhanced_chain: list[dict[str, Any]] = field(default_factory=list)
    region_in_source: dict[str, float] | None = None    # the region's box in the photograph, when not rotated/warped
    opencv_signs: list[dict[str, float]] = field(default_factory=list)  # OpenCV sign proposals, region-normalised
    reading_direction: str | None = None               # optional user-established reading direction hint


def _clean_token(raw: str) -> str:
    cleaned = "".join(c for c in raw if not c.isspace() and c not in "[]/?")
    if not cleaned or cleaned.lower() in _PLACEHOLDER_VALUES or len(cleaned) > 32:
        return ""
    if any(ord(c) < 32 for c in cleaned):
        return ""
    return cleaned


def _values(sign: dict[str, Any]) -> list[str]:
    out = [sign["value"], *sign.get("alternatives", [])] if sign.get("certainty") != "unreadable" else list(
        sign.get("alternatives", []))
    clean = [_clean_token(v) for v in out]
    return list(dict.fromkeys(v for v in clean if v))


def _primary(sign: dict[str, Any] | None) -> str:
    """The sign's own reading after cleaning; empty when unreadable or nothing usable remains (e.g. '?')."""
    if not sign or sign.get("certainty") == "unreadable":
        return ""
    return _clean_token(str(sign.get("value", "")))


def _merge(first: dict[str, Any], second: dict[str, Any] | None, ink: float) -> tuple[str, str, list[str]]:
    """(value for the transcription, status, candidate list). Empty value = unreadable."""
    a, b = _values(first), _values(second) if second else []
    candidates = list(dict.fromkeys([*a, *b]))
    pa, pb = _primary(first), _primary(second)
    if ink < MIN_INK or second is None or not pa or not pb:
        return "", "unreadable", candidates
    if pa == pb:
        return pa, "clear" if first["certainty"] == second["certainty"] == "clear" else "uncertain", candidates
    return f"{pa}/{pb}", "uncertain", candidates


def _uncertainty_reason(
    first: dict[str, Any],
    second: dict[str, Any] | None,
    ink: float,
    status: str,
) -> str:
    if status == "clear":
        return ""
    reasons: list[str] = []
    if ink < MIN_INK:
        reasons.append(f"stroke pixel fraction {ink:.3f} below minimum {MIN_INK}")
    if second is None:
        reasons.append("no answer from isolated crop pass")
    else:
        pa, pb = _primary(first), _primary(second)
        if not pa:
            reasons.append(first.get("uncertainty_reason") or "context pass marked unreadable")
        if not pb:
            reasons.append(second.get("uncertainty_reason") or "isolated crop pass marked unreadable")
        if pa and pb and pa != pb:
            reasons.append(f"context pass ({pa}) and crop-alone pass ({pb}) disagreed")
        elif pa and pb and (first.get("certainty") != "clear" or second.get("certainty") != "clear"):
            for r in (first.get("uncertainty_reason"), second.get("uncertainty_reason")):
                if r:
                    reasons.append(r)
            if not reasons:
                reasons.append("model reported visual uncertainty")
    return "; ".join(dict.fromkeys(r for r in reasons if r)) or "visual uncertainty"


def _verify_answers(data: dict[str, Any], n: int) -> tuple[dict[int, dict[str, Any]], list[str]]:
    """Crop-pass answers by cell index; out-of-range and repeated indexes are dropped and reported."""
    out: dict[int, dict[str, Any]] = {}
    problems = []
    for s in data["signs"]:
        i = s["index"]
        if not 1 <= i <= n:
            problems.append(f"crop pass returned cell {i}, outside 1..{n}; ignored")
        elif i in out:
            problems.append(f"crop pass returned cell {i} twice; the second answer was ignored")
        else:
            out[i] = s
    missing = [i for i in range(1, n + 1) if i not in out]
    if missing:
        problems.append(f"crop pass gave no answer for cell(s) {missing}: those signs are unreadable")
    return out, problems


def _context_hints(views: Views, width: int, height: int) -> str:
    hints: list[str] = []
    if views.reading_direction:
        hints.append(f"Established reading direction: {views.reading_direction.replace('_', ' ')}.")
    if views.opencv_signs:
        boxes_px = [
            f"[{round(b['x'] * width)},{round(b['y'] * height)},{round((b['x'] + b['width']) * width)},{round((b['y'] + b['height']) * height)}]"
            for b in views.opencv_signs[:MAX_SIGNS]
        ]
        hints.append(
            "Heuristic OpenCV stroke-region proposals [x0,y0,x1,y1] in pixels (unverified hints only; "
            "inspect the pixels directly and adjust or ignore wrong boxes): " + ", ".join(boxes_px) + "."
        )
    return (" ".join(hints) + " ") if hints else ""


def recognise(views: Views, provider: Provider, *, image_sha256: str, prompt: str = DEFAULT_PROMPT) -> dict[str, Any]:
    """Signs in reading order with alternatives, uncertainty, boxes (relative to the region and, when known, the
    photograph) and provenance."""
    access.require_machine_output(image_sha256)
    if prompt not in PROMPTS:
        raise ValueError(f"unknown prompt variant {prompt!r}; known: {sorted(PROMPTS)}")
    started = time.monotonic()
    original = imaging.for_model(views.original, provider.model, min_long_edge=imaging.MIN_LONG_EDGE)
    w, h = original.width, original.height
    original_img = Image.open(io.BytesIO(original.png)).convert("RGB")
    enhanced_img = Image.fromarray(views.enhanced).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    enhanced = imaging.for_model(enhanced_img, provider.model)
    text = PROMPTS[prompt].format(
        w=w,
        h=h,
        view=views.enhanced_name.replace("_", " "),
        context_hints=_context_hints(views, w, h),
    )
    first = _call(provider, SYSTEM, text, [original, enhanced], READ_SCHEMA, "read_in_context")
    data = first["data"]
    found = [(s, b) for s in data["signs"][:MAX_SIGNS] if (b := _box(s, w, h))]
    dropped = len(data["signs"][:MAX_SIGNS]) - len(found)
    problems = [f"{dropped} sign box(es) from the context pass were empty or outside the image; dropped"] if dropped \
        else []
    if len(data["signs"]) > MAX_SIGNS:
        problems.append(f"only the first {MAX_SIGNS} of {len(data['signs'])} signs were kept")
    second: dict[int, dict[str, Any]] = {}
    calls = [first["record"]]
    crops = [_crop(original_img, b) for _, b in found]
    if found:
        pages = [imaging.for_model(s, provider.model) for s in sheets(crops, provider.model)]
        note = f" (on {len(pages)} sheets, numbered continuously)" if len(pages) > 1 else ""
        check = _call(provider, SYSTEM, VERIFY_PROMPT.format(n=len(crops), sheets=note), pages, VERIFY_SCHEMA,
                      "read_crops_alone")
        calls.append(check["record"])
        second, issues = _verify_answers(check["data"], len(crops))
        problems += issues
    gray = np.asarray(original_img.convert("L"))
    signs = []
    for i, ((s, box), crop) in enumerate(zip(found, crops, strict=True), 1):
        ink = ink_fraction(gray, box)
        value, status, candidates = _merge(s, second.get(i), ink)
        reason = _uncertainty_reason(s, second.get(i), ink, status)
        png = _png(crop)
        crop_sha = hashlib.sha256(png).hexdigest()
        best = max((_iou(box, o) for o in views.opencv_signs), default=None)
        primary_part = value.split("/")[0] if value else ""
        alternatives = [c for c in candidates if c != primary_part]
        signs.append({
            "index": i,
            "sequence_index": i,
            "box_in_region": box,
            "word_index": s["word_index"],
            "value": value,
            "status": status,
            "uncertainty_reason": reason,
            "brahmi": s["brahmi"] if status != "unreadable" else "",
            "candidates": candidates,
            "alternatives": alternatives,
            "provider": provider.name,
            "model": first["model"],
            "reading_in_context": s["value"],
            "certainty_in_context": s["certainty"],
            "reading_of_crop_alone": second.get(i, {}).get("value", ""),
            "certainty_of_crop_alone": second.get(i, {}).get("certainty", "no answer"),
            "visual_evidence": s["visual_evidence"],
            "visual_evidence_crop_alone": second.get(i, {}).get("visual_evidence", ""),
            "stroke_fraction": round(ink, 4),
            "box_in_source": imaging.region_to_source(box, views.region_in_source) if views.region_in_source
            else None,
            "opencv_box_agreement_iou": round(best, 3) if best is not None else None,
            "crop_ref": f"crop_{i:03d}:{crop_sha[:12]}",
            "crop_sha256": crop_sha,
            "crop_png_base64": base64.standard_b64encode(png).decode("ascii"),
        })

    provisional_sequence = mapping.assemble_signs([
        {"value": s["value"], "word_end": end}
        for s, end in zip(signs, word_ends(signs), strict=True)
    ]) if signs else ""
    unreadable_positions = [s["index"] for s in signs if s["status"] == "unreadable"]
    word_boundaries = [
        {"after_sign_index": s["index"], "word_index": s["word_index"]}
        for s, end in zip(signs, word_ends(signs), strict=True)
        if end
    ]
    provenance = {
        "provider": provider.name,
        "model_requested": provider.model,
        "model_served": first["model"],
        "prompt_variant": prompt,
        "prompt_version": PROMPT_VERSION,
        "reading_direction_hint": views.reading_direction,
    }
    cost_summary = costs.total(calls)
    result = {
        "status": "MACHINE-GENERATED / PROVISIONAL / UNVERIFIED",
        "provider": provider.name,
        "model": first["model"],
        "model_requested": provider.model,
        "prompt_variant": prompt,
        "prompt_version": PROMPT_VERSION,
        "provenance": provenance,
        "script": data["script"],
        "reading_direction": data["reading_direction"],
        "provisional_sequence": provisional_sequence,
        "signs": signs,
        "unreadable_positions": unreadable_positions,
        "word_boundaries": word_boundaries,
        "words": data["words"],
        "sentence_ta": data["sentence_ta"],
        "sentence_en": data["sentence_en"],
        "limitations": data["limitations"],
        "problems": problems,
        "uncertainty": uncertainty_summary(signs),
        "views": {
            "original": original.record(),
            "enhanced": {**enhanced.record(), "name": views.enhanced_name, "chain": views.enhanced_chain},
        },
        "views_sha256": {
            "original": hashlib.sha256(original.png).hexdigest(),
            "enhanced": hashlib.sha256(enhanced.png).hexdigest(),
        },
        "usage": [c["usage"] for c in calls],
        "calls": calls,
        "cost": cost_summary,
        "elapsed_s": round(time.monotonic() - started, 2),
        "model_answers": [first["data"], *([check["data"]] if found else [])],
    }
    RecognitionResultOutput.model_validate(result)
    return result


def uncertainty_summary(signs: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts by kind of uncertainty. Statuses come from agreement between passes and the stroke check; the
    model's own 'certainty' words are self-reports, not calibrated probabilities."""
    def n(pred: Any) -> int:
        return sum(1 for s in signs if pred(s))

    return {"signs": len(signs),
            "agreed_clear": n(lambda s: s["status"] == "clear"),
            "agreed_uncertain": n(lambda s: s["status"] == "uncertain" and "/" not in s["value"]),
            "passes_disagree": n(lambda s: "/" in s["value"]),
            "unreadable": n(lambda s: s["status"] == "unreadable"),
            "unreadable_no_strokes": n(lambda s: s["status"] == "unreadable" and s["stroke_fraction"] < MIN_INK),
            "with_alternatives": n(lambda s: len(s["candidates"]) > 1),
            "calibration": "none: no verified labels exist to calibrate against; statuses are rules, not "
                           "probabilities"}


def compare_prompts(views: Views, provider: Provider, *, image_sha256: str,
                    variants: list[str] | None = None) -> dict[str, Any]:
    """Run several context-pass prompt variants on the same region and compare them WITHOUT ground truth."""
    variants = variants or list(PROMPTS)
    runs = {v: recognise(copy.copy(views), provider, image_sha256=image_sha256, prompt=v) for v in variants}
    table = {}
    for v, r in runs.items():
        signs = r["signs"]
        both = [s for s in signs if s["reading_of_crop_alone"] and s["reading_in_context"]]
        table[v] = {"signs": len(signs), "unreadable": r["uncertainty"]["unreadable"],
                    "crop_alone_agrees": round(sum(_primary({"value": s["reading_in_context"],
                                                             "certainty": "clear"}) ==
                                                   _primary({"value": s["reading_of_crop_alone"],
                                                             "certainty": "clear"}) for s in both)
                                               / len(both), 3) if both else None,
                    "reading": [s["value"] for s in signs], "usd_estimate": r["cost"]["usd_estimate"]}
    readings = {v: t["reading"] for v, t in table.items()}
    pairwise = {f"{a}|{b}": _sequence_agreement(readings[a], readings[b])
                for i, a in enumerate(variants) for b in variants[i + 1:]}
    return {"variants": table, "pairwise_sequence_agreement": pairwise, "runs": runs,
            "note": "Comparison without ground truth: agreement is consistency, not correctness. All views come "
                    "from the same photograph, so agreement between them is not independent confirmation."}


def _sequence_agreement(a: list[str], b: list[str]) -> float | None:
    """1 - normalised edit distance between two sign sequences (each sign one token)."""
    from src.evaluation.ocr import edit_distance

    if not a and not b:
        return None
    return round(1.0 - edit_distance(a, b) / max(len(a), len(b)), 3)


def word_ends(signs: list[dict[str, Any]]) -> list[bool]:
    return [i + 1 < len(signs) and signs[i + 1]["word_index"] != s["word_index"] for i, s in enumerate(signs)]


__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MODEL",
    "DEFAULT_PROMPT",
    "DEFAULT_PROVIDER",
    "DEFAULT_TIMEOUT_S",
    "EFFORT",
    "FALLBACK_ENV",
    "GEMINI_BASE_URL_ENV",
    "GEMINI_KEY_ENV",
    "GEMINI_MAX_TOKENS",
    "GEMINI_MODEL_ENV",
    "GEMINI_TIMEOUT_ENV",
    "GOOGLE_KEY_ENV",
    "KEY_ENV",
    "LOCATE_PROMPT",
    "LOCATE_SCHEMA",
    "MAX_TOKENS",
    "MIN_INK",
    "MODEL_ENV",
    "PROMPTS",
    "PROMPT_VERSION",
    "PROVIDER_ENV",
    "READ_SCHEMA",
    "SCRIPT_PROMPT",
    "SCRIPT_SCHEMA",
    "TIMEOUT_ENV",
    "TOKEN_ENV",
    "VERIFY_PROMPT",
    "VERIFY_SCHEMA",
    "AnthropicProvider",
    "ErrorCode",
    "GeminiProvider",
    "LocateResponseModel",
    "Provider",
    "ReadResponseModel",
    "RecognisedSignOutput",
    "RecognitionError",
    "RecognitionResultOutput",
    "ScriptResponseModel",
    "VerifyResponseModel",
    "Views",
    "build_provider",
    "compare_prompts",
    "configured_model_id",
    "configured_provider",
    "credentials_source",
    "diagnose_provider",
    "fit",
    "identify_script",
    "ink_fraction",
    "locate",
    "provider_display_name",
    "provider_warnings",
    "recognise",
    "sdk_version",
    "selected_provider_name",
    "sheets",
    "signs_per_sheet",
    "unavailable_reason",
    "uncertainty_summary",
    "word_ends",
]
