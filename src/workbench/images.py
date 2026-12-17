"""Ingestion, measured image quality and derived (processed) views. The original bytes are never modified or
stored: an upload stays in memory and is never added to the research corpus."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from src.detection.proposals import METHOD, METHOD_VERSION, ProposalConfig, estimate_skew, propose_gray, stroke_map
from src.governance import access
from src.preprocessing.quality import DISCLAIMER, assess
from src.preprocessing.variants import DEFAULT_VARIANTS, apply_chain, chain_config, chain_digest

MAX_BYTES = 50 * 1024 * 1024
MAX_PIXELS = 80_000_000
MIN_SIDE = 32
WORK_SIDE = 1600
FORMATS = ("JPEG", "PNG", "TIFF", "WEBP", "BMP", "MPO")
VARIANT_NAMES = ("grayscale", *[n for n in DEFAULT_VARIANTS if n != "gray"], "sharpen")


class ImageRefused(ValueError):
    """The file cannot be used (with the reason)."""


@dataclass
class Ingested:
    sha256: str
    format: str
    width_px: int
    height_px: int
    size_bytes: int
    exif_orientation: int
    rgb: Image.Image                      # EXIF-oriented working copy

    def facts(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("sha256", "format", "width_px", "height_px", "size_bytes",
                                              "exif_orientation")}

    def gray(self, max_side: int = WORK_SIDE) -> np.ndarray:
        g = self.rgb.convert("L")
        g.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(g)


def ingest(blob: bytes) -> Ingested:
    if len(blob) > MAX_BYTES:
        raise ImageRefused(f"the file is larger than {MAX_BYTES // (1024 * 1024)} MB")
    try:
        with Image.open(io.BytesIO(blob)) as im:
            fmt, (w, h) = str(im.format), im.size
            if fmt not in FORMATS:
                raise ImageRefused(f"unsupported format {fmt}")
            if w * h > MAX_PIXELS:
                raise ImageRefused(f"{w} x {h} pixels exceeds the limit of {MAX_PIXELS:,}")
            orientation = int(im.getexif().get(274, 1) or 1)
            im.load()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except ImageRefused:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageRefused(f"the image cannot be decoded: {exc}") from exc
    if min(rgb.size) < MIN_SIDE:
        raise ImageRefused(f"the image is smaller than {MIN_SIDE} pixels on a side")
    return Ingested(hashlib.sha256(blob).hexdigest(), fmt, rgb.width, rgb.height, len(blob), orientation, rgb)


def _largest_fraction(mask: np.ndarray) -> float:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / mask.size if n > 1 else 0.0


def quality(img: Ingested, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """MEASURED properties of the photograph. None of them says anything about the object or an inscription."""
    q = assess(img.rgb, file_size_bytes=img.size_bytes, detected_format=img.format, thresholds=thresholds).to_dict()
    gray = img.gray(1024)
    _, mask = stroke_map(gray, ProposalConfig())
    q["observations"] = {
        "largest_near_white_area_fraction": round(_largest_fraction(gray >= 250), 4),
        "largest_near_black_area_fraction": round(_largest_fraction(gray <= 5), 4),
        "dominant_stroke_angle_degrees": round(estimate_skew(mask), 1),
        "exif_orientation_tag": img.exif_orientation,
        "note": "Near-white areas may be glare and near-black areas may be shadow, occlusion or background; the "
                "pixels alone cannot tell which. The orientation of any writing is not determined.",
    }
    q["_disclaimer"] = DISCLAIMER
    return q


def variant(gray: np.ndarray, name: str) -> tuple[np.ndarray, dict[str, Any]]:
    """One derived view and its identity. No variant is 'the correct' representation."""
    if name not in VARIANT_NAMES:
        raise ValueError(f"unknown variant {name!r}; known: {VARIANT_NAMES}")
    if name == "sharpen":
        out = cv2.addWeighted(gray, 1.6, cv2.GaussianBlur(gray, (0, 0), 1.5), -0.6, 0)
        return out, {"variant": name, "chain": [{"op": "unsharp", "params": {"amount": 0.6, "sigma": 1.5}}]}
    steps = DEFAULT_VARIANTS["gray" if name == "grayscale" else name]
    return apply_chain(gray, steps), {"variant": name, "chain": chain_config(steps),
                                      "digest": chain_digest(steps, max(gray.shape))}


def rotate(gray: np.ndarray, degrees: float) -> np.ndarray:
    """A rotated copy (counter-clockwise), canvas grown so nothing is cut off."""
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = round(h * s + w * c), round(h * c + w * s)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(gray, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def crop_box(gray: np.ndarray, box: dict[str, float], upscale_to: int = 0) -> np.ndarray:
    h, w = gray.shape[:2]
    x0, y0 = min(w - 1, round(box["x"] * w)), min(h - 1, round(box["y"] * h))
    out = gray[y0:max(y0 + 1, round((box["y"] + box["height"]) * h)),
               x0:max(x0 + 1, round((box["x"] + box["width"]) * w))]
    if upscale_to and max(out.shape[:2]) < upscale_to:
        k = upscale_to / max(out.shape[:2])
        out = cv2.resize(out, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    return out


def propose_regions(img: Ingested, *, light_strokes: bool = False) -> list[dict[str, Any]]:
    """Machine-proposed regions: places with stroke-like marks. NOT detected inscriptions."""
    access.require_machine_output(img.sha256)
    cfg = ProposalConfig()
    gray = img.gray(cfg.max_side)
    if light_strokes:                     # the method looks for dark strokes: invert a copy
        gray = 255 - gray
    return [{"box": p.region(), "source_sha256": img.sha256,
             "method": {"name": METHOD, "version": METHOD_VERSION, "parameters": {**cfg.to_dict(), "light_strokes": light_strokes},
                        "score": p.score, "score_kind": "ranking value, not a probability"}}
            for p in propose_gray(gray, cfg)]


_COLOURS = {"machine_proposed": (200, 120, 0), "human_marked": (0, 110, 220), "expert_confirmed": (0, 140, 70),
            "rejected": (120, 120, 120)}


def overlay(rgb: Image.Image, boxes: list[tuple[dict[str, float], str, str]], max_side: int = 1200) -> Image.Image:
    """A COPY with labelled boxes ``(box, status, label)``; the label carries the status, not colour alone."""
    out = rgb.copy()
    out.thumbnail((max_side, max_side))
    d = ImageDraw.Draw(out)
    w, h = out.size
    for box, status, label in boxes:
        c = _COLOURS.get(status, (220, 0, 0))
        xy = (box["x"] * w, box["y"] * h, max(box["x"] * w + 1, (box["x"] + box["width"]) * w - 1),
              max(box["y"] * h + 1, (box["y"] + box["height"]) * h - 1))
        d.rectangle(xy, outline=c, width=max(2, w // 400))
        tw, ty = d.textlength(label) + 6, max(0, xy[1] - 14)
        d.rectangle((xy[0], ty, xy[0] + tw, ty + 14), fill=c)
        d.text((xy[0] + 3, ty + 1), label, fill=(255, 255, 255))
    return out


__all__ = ["FORMATS", "MAX_BYTES", "VARIANT_NAMES", "ImageRefused", "Ingested", "crop_box", "ingest", "overlay",
           "propose_regions", "quality", "rotate", "variant"]
