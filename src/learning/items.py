"""Learning items: one reviewable region of one registered photograph.

An item is a rectangle (normalised to the EXIF-oriented original image) for a task:

* ``glyph``  - one sign: the recognition task (which sign is this?).
* ``region`` - an inscription region: the detection task (is there an inscription here?).

The item id is derived from the image's SHA-256, the task and the rounded rectangle, so the same
region always gets the same id whoever proposes it. Items come from:

* human annotations (``character`` regions -> glyph items; inscription / graffiti /
  possible_inscription regions -> region items) - research domain;
* predictions recorded in the predictions ledger (classical proposals, recogniser output);
* the synthetic generator's ground truth - synthetic domain only. The generator's token is held as
  ``oracle_label``, which exists ONLY in the synthetic domain and stands in for an expert in
  simulations (:data:`src.learning.SIMULATION_NOTE`).

Crops are made on demand and never written over the source image.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.dataset.schema import RESEARCH_DATA_ROOT, ROOT

from . import LearningError, check_domain, check_task

log = logging.getLogger(__name__)

CROP_PX = 64                 # recogniser / encoder input (grayscale, square)
CROP_MARGIN = 0.12           # context added around a glyph rectangle on every side
REGION_LABELS = ("inscription", "graffiti", "possible_inscription")
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
#: Region rectangles are rounded to this many decimals for the id (about 0.1 px on a 4k image).
ID_DECIMALS = 4


#: The one coordinate convention for every region in the learning system.
REGION_CONVENTION = ("normalised x, y, width, height: fractions (0-1) of the EXIF-oriented original image; "
                     "origin at the top-left corner; x, y = the rectangle's top-left corner")
REGION_KEYS = ("x", "y", "width", "height")
_EDGE_TOL = 1e-6


def region_problems(region: Any) -> list[str]:
    """Why ``region`` is not a valid rectangle in :data:`REGION_CONVENTION` (empty = valid).

    Exactly the four keys, each a finite real number (not a bool, not text); width and height
    positive; x, y >= 0; the rectangle inside the image (x + width <= 1, y + height <= 1)."""
    if not isinstance(region, dict):
        return [f"a region is a mapping of {REGION_KEYS}, not {type(region).__name__}"]
    out: list[str] = []
    keys = set(region)
    if keys != set(REGION_KEYS):
        missing, extra = sorted(set(REGION_KEYS) - keys), sorted(keys - set(REGION_KEYS))
        out.append("a region has exactly x, y, width, height"
                   + (f"; missing {missing}" if missing else "") + (f"; unexpected {extra}" if extra else ""))
        return out
    vals: dict[str, float] = {}
    for k in REGION_KEYS:
        v = region[k]
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
            out.append(f"{k} must be a number, got {v!r}")
            continue
        f = float(v)
        if not np.isfinite(f):
            out.append(f"{k} must be finite, got {v!r}")
            continue
        vals[k] = f
    if out:
        return out
    if vals["width"] <= 0 or vals["height"] <= 0:
        out.append("width and height must be positive")
    if vals["x"] < 0 or vals["y"] < 0:
        out.append("x and y must be >= 0 (the top-left corner inside the image)")
    if vals["x"] > 1 or vals["y"] > 1:
        out.append("x and y must be <= 1 (coordinates are fractions of the image)")
    if vals["x"] + vals["width"] > 1 + _EDGE_TOL or vals["y"] + vals["height"] > 1 + _EDGE_TOL:
        out.append("the rectangle extends past the image edge (x + width and y + height must be <= 1)")
    return out


def parse_region_text(text: str) -> tuple[dict[str, float] | None, list[str]]:
    """``"x,y,width,height"`` (the Review page field) -> (region, problems). Never a partial region."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 4 or any(p == "" for p in parts):
        return None, [f"enter exactly four comma-separated numbers x,y,width,height (got {len([p for p in parts if p])})"]
    vals: list[float] = []
    for name, p in zip(REGION_KEYS, parts):
        try:
            vals.append(float(p))
        except ValueError:
            return None, [f"{name} is not a number: {p!r}"]
    region = dict(zip(REGION_KEYS, vals))
    problems = region_problems(region)
    return (None, problems) if problems else (region, [])


def item_id_for(domain: str, task: str, image_sha256: str, region: dict[str, float]) -> str:
    rect = [round(float(region[k]), ID_DECIMALS) for k in ("x", "y", "width", "height")]
    key = json.dumps([domain, task, image_sha256, rect], separators=(",", ":"))
    return "itm_" + hashlib.sha256(key.encode("ascii")).hexdigest()[:20]


@dataclass(frozen=True)
class Item:
    item_id: str
    domain: str
    task: str
    artifact_id: str
    image_id: str
    image_sha256: str
    image_path: str                       # absolute path of the stored original
    region: dict[str, float]              # normalised x, y, width, height
    source: str                           # human_annotation | classical_proposal | model_prediction | synthetic_generator
    source_ref: str = ""                  # annotation id, prediction id, synthetic region index ...
    site: str = "unknown"
    quad: tuple[tuple[float, float], ...] | None = None   # synthetic: rotated glyph quad (normalised)
    annotation_label: str | None = None   # an EXPERT-REVIEWED expert annotation's sign reading (research)
    oracle_label: str | None = None       # synthetic ground truth (synthetic only)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        check_domain(self.domain)
        check_task(self.task)
        if self.oracle_label is not None and self.domain != "synthetic":
            raise LearningError("an oracle label exists only in the synthetic domain")
        problems = region_problems(self.region)
        if problems:
            raise LearningError(f"{self.item_id}: invalid region {self.region}: {'; '.join(problems)}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["image_path"] = _rel(Path(self.image_path))
        return d

    def spec(self) -> dict[str, Any]:
        """What a prediction record stores so the item can be rebuilt from the ledger alone."""
        return {"artifact_id": self.artifact_id, "image_id": self.image_id, "image_sha256": self.image_sha256,
                "image_path": _rel(Path(self.image_path)), "region": dict(self.region), "site": self.site}


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _abs(path: str) -> str:
    p = Path(path)
    return str(p if p.is_absolute() else ROOT / p)


def make_item(domain: str, task: str, *, artifact_id: str, image_id: str, image_sha256: str, image_path: str,
              region: dict[str, float], source: str, source_ref: str = "", site: str = "unknown",
              **kw: Any) -> Item:
    region = {k: float(region[k]) for k in ("x", "y", "width", "height")}
    return Item(item_id_for(domain, task, image_sha256, region), domain, task, artifact_id, image_id, image_sha256,
                _abs(image_path), region, source, source_ref, site, **kw)


# --------------------------------------------------------------------------- #
# Research items
# --------------------------------------------------------------------------- #


def research_records() -> dict[str, dict[str, Any]]:
    from src.dataset.convert import read_jsonl
    from src.dataset.schema import RESEARCH_RECORDS_PATH

    if not RESEARCH_RECORDS_PATH.exists():
        return {}
    return {r["image_id"]: r for r in read_jsonl(RESEARCH_RECORDS_PATH)}


def items_from_annotations(annotations: Iterable[dict[str, Any]], records: dict[str, dict[str, Any]]) -> list[Item]:
    """Glyph and region items from CURRENT human annotations (AI annotations are skipped).

    A glyph item carries ``annotation_label`` only when the annotation is an expert annotation in
    ``expert_reviewed`` state and the sign was read (``sign_reading`` present and not ``?``)."""
    out: dict[str, Item] = {}
    for a in sorted(annotations, key=lambda a: a["annotation_id"]):
        if a.get("provenance_type") == "ai_prediction":
            continue
        expert_ok = a.get("provenance_type") == "expert_annotation" and a.get("review_state") == "expert_reviewed"
        for reg in a.get("inscription", {}).get("regions", []):
            rec = records.get(reg["image_id"])
            if rec is None:
                log.warning("annotation %s marks a region on unregistered image %s; skipped",
                            a["annotation_id"], reg["image_id"])
                continue
            label = reg.get("label")
            if label == "character":
                task = "glyph"
            elif label in REGION_LABELS:
                task = "region"
            else:
                continue
            reading = reg.get("sign_reading")
            ann_label = reading if (task == "glyph" and expert_ok and reading and reading.strip() != "?") else None
            it = make_item("research", task, artifact_id=rec["artifact_id"], image_id=rec["image_id"],
                           image_sha256=rec["image_sha256"], image_path=str(RESEARCH_DATA_ROOT / rec["image_path"]),
                           region=reg, source="human_annotation", source_ref=a["annotation_id"],
                           site=str(rec.get("site", "unknown")), annotation_label=ann_label)
            prev = out.get(it.item_id)
            if prev is None or (prev.annotation_label is None and ann_label is not None):
                out[it.item_id] = it
    return list(out.values())


def items_from_predictions(predictions: Iterable[dict[str, Any]], domain: str) -> list[Item]:
    """Items first seen as a prediction (a proposal or a recogniser output)."""
    out: dict[str, Item] = {}
    for p in predictions:
        if p.get("domain") != domain or p["item_id"] in out:
            continue
        s = p["item"]
        it = make_item(domain, p["task"], artifact_id=s["artifact_id"], image_id=s["image_id"],
                       image_sha256=s["image_sha256"], image_path=s["image_path"], region=s["region"],
                       source="classical_proposal" if p["model"].get("kind") == "classical_proposals" else "model_prediction",
                       source_ref=p["prediction_id"], site=s.get("site", "unknown"))
        if it.item_id != p["item_id"]:
            raise LearningError(f"prediction {p['prediction_id']}: item id does not match its item spec")
        out[it.item_id] = it
    return list(out.values())


# --------------------------------------------------------------------------- #
# Synthetic items
# --------------------------------------------------------------------------- #


def synthetic_glyph_items(records: Iterable[Any], *, min_visible: float = 0.5) -> list[Item]:
    """Glyph items from synthetic records (``DatasetRecord``s); ``oracle_label`` = generator token."""
    out = []
    for r in records:
        if r.script_type != "synthetic_tamil_brahmi_like":
            continue
        for reg in r.record.get("synthetic_regions", []):
            if reg.get("kind") != "glyph" or reg.get("visible_fraction", 0) < min_visible:
                continue
            q = np.asarray(reg["quad"], np.float64)
            x0, y0 = np.clip(q.min(axis=0), 0, 1)
            x1, y1 = np.clip(q.max(axis=0), 0, 1)
            region = {"x": float(x0), "y": float(y0), "width": float(max(x1 - x0, 1e-4)),
                      "height": float(max(y1 - y0, 1e-4))}
            out.append(make_item("synthetic", "glyph", artifact_id=r.artifact_id, image_id=r.image_id,
                                 image_sha256=r.image_sha256, image_path=str(r.image_path), region=region,
                                 source="synthetic_generator", source_ref=f"{r.image_id}#{reg['glyph_index']}",
                                 site=str(r.record.get("site", "synthetic")),
                                 quad=tuple((float(a), float(b)) for a, b in reg["quad"]),
                                 oracle_label=str(reg["token"])))
    return out


# --------------------------------------------------------------------------- #
# Crops
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=6)
def load_gray(path: str) -> np.ndarray:
    """The stored original as 8-bit grayscale with EXIF orientation applied (regions are measured on it)."""
    with Image.open(path) as im:
        im.load()
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def _letterbox_square(gray: np.ndarray, px: int) -> np.ndarray:
    h, w = gray.shape
    k = px / max(h, w)
    nh, nw = max(1, round(h * k)), max(1, round(w * k))
    small = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    out = np.full((px, px), int(np.median(gray)), np.uint8)
    oy, ox = (px - nh) // 2, (px - nw) // 2
    out[oy:oy + nh, ox:ox + nw] = small
    return out


def crop_rect(gray: np.ndarray, region: dict[str, float], px: int = CROP_PX, margin: float = CROP_MARGIN) -> np.ndarray:
    """Axis-aligned crop with context margin, CLAHE on the crop, letterboxed to ``px`` x ``px``."""
    H, W = gray.shape
    x, y, w, h = region["x"] * W, region["y"] * H, region["width"] * W, region["height"] * H
    side = max(w, h) * (1 + 2 * margin)
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(max(0, np.floor(cx - side / 2))), int(max(0, np.floor(cy - side / 2)))
    x1, y1 = int(min(W, np.ceil(cx + side / 2))), int(min(H, np.ceil(cy + side / 2)))
    crop = gray[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]
    return _letterbox_square(_CLAHE.apply(np.ascontiguousarray(crop)), px)


@lru_cache(maxsize=6)
def load_enhanced(path: str) -> np.ndarray:
    """Whole-image CLAHE (as the synthetic OCR applies it before cutting glyph quads)."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(load_gray(path))


def crop_quad(enhanced: np.ndarray, quad: tuple[tuple[float, float], ...], px: int = CROP_PX,
              margin: float = CROP_MARGIN) -> np.ndarray:
    """Rotation-corrected square crop of a glyph quad (TL, TR, BR, BL) of an enhanced image."""
    from src.synthetic.ocr_benchmark import square_crop

    H, W = enhanced.shape
    q = np.asarray(quad, np.float32) * np.asarray([W, H], np.float32)
    u, v = q[1] - q[0], q[3] - q[0]
    side = float(max(np.linalg.norm(u), np.linalg.norm(v)) * (1 + 2 * margin))
    c = q.mean(axis=0)
    return square_crop(enhanced, (float(c[0]), float(c[1])), u, v, side, out=px)


def crop_item(item: Item, px: int = CROP_PX) -> np.ndarray:
    if item.quad is not None:
        return crop_quad(load_enhanced(item.image_path), item.quad, px)
    return crop_rect(load_gray(item.image_path), item.region, px)


def crops(items: list[Item], px: int = CROP_PX) -> np.ndarray:
    """Crops for many items, loading each photograph once (items grouped by image)."""
    out = np.zeros((len(items), px, px), np.uint8)
    order = sorted(range(len(items)), key=lambda i: items[i].image_path)
    for i in order:
        out[i] = crop_item(items[i], px)
    return out


__all__ = [
    "CROP_MARGIN",
    "CROP_PX",
    "REGION_CONVENTION",
    "REGION_KEYS",
    "REGION_LABELS",
    "Item",
    "crop_item",
    "crop_quad",
    "crop_rect",
    "crops",
    "item_id_for",
    "items_from_annotations",
    "items_from_predictions",
    "load_enhanced",
    "load_gray",
    "make_item",
    "parse_region_text",
    "region_problems",
    "research_records",
    "synthetic_glyph_items",
]
