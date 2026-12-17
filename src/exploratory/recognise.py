"""Automatic EXPLORATORY reading of an inscription with a multimodal vision model.

    provider = configured_provider()                       # or a clear reason why there is none
    place = locate(rgb, provider, image_sha256=...)        # where the writing is
    result = recognise(views, provider, image_sha256=...)  # two independent readings, merged

This is not a validated Tamil-Brahmi recogniser; nothing about its accuracy has been measured. Only pixels are
sent: never a file name, site, record or published reading. The lock for blind review is checked before any byte
leaves the machine (src.governance.access). Nothing is written to disk.

Checks applied to what the model returns:

* pass 1 reads the whole inscription in context; pass 2 reads each cut-out sign WITHOUT that context;
* passes that disagree become alternatives, and either pass calling a sign unreadable is respected;
* a box with no stroke pixels in it is unreadable, whatever the model said.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from PIL import Image, ImageDraw

from src.detection.proposals import ProposalConfig, stroke_map
from src.governance import access

KEY_ENV = "ANTHROPIC_API_KEY"
MODEL_ENV = "ETPAI_VISION_MODEL"
DEFAULT_MODEL = "claude-opus-5-5"
MAX_SIDE = 1568                 # sent as is: the model's pixel coordinates then match the image
MAX_SIGNS = 80
MIN_INK = 0.02                  # stroke pixels / box area below this: nothing is written there (heuristic)

SYSTEM = """You examine photographs of inscribed pottery from early historic South India (Tamil-Brahmi, also
Ashokan-type Brahmi and non-linguistic graffiti marks). Tamil-Brahmi is NOT modern Tamil script: identify signs by
Brahmi letter shapes (including the Tamil-specific letters for ḻ, ḷ, ṟ, ṉ and vowel markers), never by resemblance
to modern Tamil or Latin letters. Report only what is visible in the pixels. If you cannot identify a sign, say it is
unreadable and leave its value empty: an honest gap is correct, a guess presented as a reading is an error. Do not
complete a word from memory of a published inscription. Transliterate in ISO 15919 (e.g. ka, kā, ṉ, ḻ)."""


class RecognitionError(RuntimeError):
    """No result (with the reason). Never replaced by a made-up one."""


def _obj(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


_STR, _INT = {"type": "string"}, {"type": "integer"}
_CERT = {"type": "string", "enum": ["clear", "uncertain", "unreadable"]}
_BOX = {"x0": _INT, "y0": _INT, "x1": _INT, "y1": _INT}
_SIGN = {"value": _STR, "brahmi": _STR, "alternatives": {"type": "array", "items": _STR}, "certainty": _CERT,
         "visual_evidence": _STR}

LOCATE_SCHEMA = _obj({
    "inscription_present": {"type": "boolean"},
    "regions": {"type": "array", "items": _obj({**_BOX, "description": _STR})},
    "strokes": {"type": "string", "enum": ["lighter", "darker", "unclear"]}})
READ_SCHEMA = _obj({
    "script": {"type": "string", "enum": ["tamil_brahmi", "brahmi", "graffiti_marks", "other", "none"]},
    "reading_direction": _STR,
    "signs": {"type": "array", "items": _obj({**_BOX, **_SIGN, "word_index": _INT})},
    "words": {"type": "array", "items": _obj({"word_index": _INT, "meaning_ta": _STR, "meaning_en": _STR,
                                              "reason": _STR})},
    "sentence_ta": _STR, "sentence_en": _STR, "limitations": _STR})
VERIFY_SCHEMA = _obj({"signs": {"type": "array", "items": _obj({"index": _INT, **_SIGN})}})


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        """``{"data": <object matching schema>, "model": <served model>, "usage": {...}}``."""
        ...


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        import anthropic

        content: list[dict[str, Any]] = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.standard_b64encode(b).decode("ascii")}} for b in images]
        content.append({"type": "text", "text": prompt})
        messages: Any = [{"role": "user", "content": content}]
        try:
            with anthropic.Anthropic().beta.messages.stream(
                    model=self.model, max_tokens=32000, system=system,
                    messages=messages,
                    output_config={"effort": "high", "format": {"type": "json_schema", "schema": schema}},
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default") as stream:
                msg = stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise RecognitionError(f"the API rejected the key in {KEY_ENV} (HTTP 401). Set a valid key in the shell that starts the "
                                   "application, then restart it") from exc
        except anthropic.APIStatusError as exc:
            raise RecognitionError(f"the API refused the request (HTTP {exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise RecognitionError("the API could not be reached; check the network") from exc
        if msg.stop_reason != "end_turn":
            raise RecognitionError(f"the model did not finish its answer (stop reason: {msg.stop_reason})")
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RecognitionError("the model's answer was not the requested structure") from exc
        return {"data": data, "model": msg.model,
                "usage": {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}}


def unavailable_reason() -> str:
    """Why automatic recognition cannot run; empty when it can."""
    if not os.environ.get(KEY_ENV):
        return f"the environment variable {KEY_ENV} is not set in the shell that started the application"
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return "the 'anthropic' package is not installed (pip install anthropic)"
    return ""


def configured_provider() -> Provider | None:
    return None if unavailable_reason() else AnthropicProvider()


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
    """Model pixel corners -> a normalised box inside the image, or None when it is empty."""
    x0, x1 = sorted((raw["x0"], raw["x1"]))
    y0, y1 = sorted((raw["y0"], raw["y1"]))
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


def _sheet(crops: list[Image.Image], cell: int = 220, columns: int = 5) -> Image.Image:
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
        d.text((x + 6, y + 4), str(i + 1), fill=(255, 255, 0))
    return sheet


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


# --------------------------------------------------------------------------- recognition


def locate(rgb: Image.Image, provider: Provider, *, image_sha256: str) -> dict[str, Any]:
    """Where the writing is, on the whole photograph."""
    access.require_machine_output(image_sha256)
    img = fit(rgb)
    out = provider.complete(SYSTEM, (
        f"The image is {img.width} x {img.height} pixels. Find every area with incised or painted writing on a "
        "pottery surface (not museum labels or printed signs). Give one tight box per line of writing, in pixels of "
        "this image, longest first, and say whether the strokes are lighter or darker than the surface. Return no "
        "region if there is no such writing."), [_png(img)], LOCATE_SCHEMA)
    regions = [b for r in out["data"]["regions"] if (b := _box(r, img.width, img.height))]
    return {"regions": regions, "light_strokes": out["data"]["strokes"] == "lighter", "model": out["model"],
            "usage": out["usage"], "provider": provider.name, "raw": out["data"]}


@dataclass
class Views:
    original: Image.Image          # the region cut from the photograph
    enhanced: np.ndarray           # the same region, contrast-enhanced grayscale


def _values(sign: dict[str, Any]) -> list[str]:
    out = [sign["value"], *sign["alternatives"]] if sign["certainty"] != "unreadable" else list(sign["alternatives"])
    clean = ["".join(c for c in v if not c.isspace() and c not in "[]/?") for v in out]
    return list(dict.fromkeys(v for v in clean if v))


def _merge(first: dict[str, Any], second: dict[str, Any] | None, ink: float) -> tuple[str, str, list[str]]:
    """(value for the transcription, status, candidate list). Empty value = unreadable."""
    a, b = _values(first), _values(second) if second else []
    candidates = list(dict.fromkeys([*a, *b]))
    if (ink < MIN_INK or second is None or "unreadable" in (first["certainty"], second["certainty"])
            or not first["value"] or not second["value"]):
        return "", "unreadable", candidates
    if a[0] == b[0]:
        return a[0], "clear" if first["certainty"] == second["certainty"] == "clear" else "uncertain", candidates
    return f"{a[0]}/{b[0]}", "uncertain", candidates


def recognise(views: Views, provider: Provider, *, image_sha256: str) -> dict[str, Any]:
    """Signs in reading order with alternatives, uncertainty, boxes (relative to the region) and provenance."""
    access.require_machine_output(image_sha256)
    original = fit(views.original)
    w, h = original.size
    enhanced = Image.fromarray(views.enhanced).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
    first = provider.complete(SYSTEM, (
        f"Two views of one region, both {w} x {h} pixels: the photograph, then a contrast-enhanced grayscale copy. "
        "List every sign in reading order with a tight box in pixels of these images, your reading, other possible "
        "readings, certainty and the visible strokes that support it. Give signs of one word the same word_index "
        "(number words 0, 1, 2 ... in reading order). For each word you may offer a meaning in Tamil and English "
        "with your reason; leave both empty when you have no real basis or the word has unreadable signs. Offer a "
        "sentence interpretation only if the words support one, otherwise leave it empty."),
        [_png(original), _png(enhanced)], READ_SCHEMA)
    data = first["data"]
    found = [(s, b) for s in data["signs"][:MAX_SIGNS] if (b := _box(s, w, h))]
    second: dict[int, dict[str, Any]] = {}
    calls = [first]
    crops = [_crop(original, b) for _, b in found]
    if found:
        check = provider.complete(SYSTEM, (
            f"Each numbered cell (1 to {len(crops)}) is one cut-out mark from a potsherd, shown without its "
            "neighbours. Judge each cell only from its own strokes. Return one entry per cell with its index; mark "
            "it unreadable if it is damage, partial, or not identifiable."), [_png(_sheet(crops))], VERIFY_SCHEMA)
        calls.append(check)
        second = {s["index"]: s for s in check["data"]["signs"]}
    gray = np.asarray(original.convert("L"))
    signs = []
    for i, ((s, box), crop) in enumerate(zip(found, crops, strict=True), 1):
        ink = ink_fraction(gray, box)
        value, status, candidates = _merge(s, second.get(i), ink)
        png = _png(crop)
        signs.append({
            "index": i, "box_in_region": box, "word_index": s["word_index"], "value": value, "status": status,
            "brahmi": s["brahmi"] if status != "unreadable" else "", "candidates": candidates,
            "reading_in_context": s["value"], "reading_of_crop_alone": second.get(i, {}).get("value", ""),
            "visual_evidence": s["visual_evidence"], "stroke_fraction": round(ink, 4),
            "crop_sha256": hashlib.sha256(png).hexdigest(),
            "crop_png_base64": base64.standard_b64encode(png).decode("ascii")})
    return {
        "status": "MACHINE-GENERATED / PROVISIONAL / UNVERIFIED", "provider": provider.name,
        "model": first["model"], "script": data["script"], "reading_direction": data["reading_direction"],
        "signs": signs, "words": data["words"], "sentence_ta": data["sentence_ta"],
        "sentence_en": data["sentence_en"], "limitations": data["limitations"],
        "views_sha256": {"original": hashlib.sha256(_png(original)).hexdigest(),
                         "enhanced": hashlib.sha256(_png(enhanced)).hexdigest()},
        "usage": [c["usage"] for c in calls], "model_answers": [c["data"] for c in calls]}


def word_ends(signs: list[dict[str, Any]]) -> list[bool]:
    return [i + 1 < len(signs) and signs[i + 1]["word_index"] != s["word_index"] for i, s in enumerate(signs)]


__all__ = ["DEFAULT_MODEL", "KEY_ENV", "MIN_INK", "AnthropicProvider", "Provider", "RecognitionError", "Views",
           "configured_provider", "fit", "ink_fraction", "locate", "recognise", "unavailable_reason", "word_ends"]
