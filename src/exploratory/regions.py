"""Inscription-region CANDIDATES with measured evidence, for a person (and the vision model) to choose from.

Builds on the classical proposals (src.detection.proposals, unchanged) and adds what the first real photographs
showed was missing:

* **stroke polarity** is estimated (src.exploratory.imaging) instead of assumed dark; when it is uncertain both
  polarities are searched;
* every candidate carries **evidence** measured on its own stroke mask: number of stroke-like marks, spread of
  their orientations (writing mixes vertical, horizontal, diagonal and curved strokes; cracks, slip edges and
  brush streaks run mostly one way), consistency of stroke width, the share of stroke pixels lying along long
  continuous edges (sherd boundaries, cracks, shadows), the share in compact blobs (mounting pins, specks,
  highlights) and the share outside the object (background, display case);
* the box is **tightened** to its stroke-like marks;
* candidates are ranked by a heuristic ``quality`` value in [0, 1]. It is a ranking aid, NOT a probability and NOT
  a detection: nothing here confirms that a region contains writing.

Regions from the vision model (``recognise.locate``) can be merged in with their own origin.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.detection.proposals import METHOD, METHOD_VERSION, ProposalConfig, propose_gray
from src.governance import access

from . import imaging

Box = dict[str, float]
METHOD_NAME = "exploratory_region_candidates"
VERSION = "1.0.0"
WORK_SIDE = 1024
STATEMENT = ("Region candidates ranked by a heuristic writing-likeness value (not a probability). A candidate is a "
             "place to look, not a detected inscription.")


def _iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    ih = max(0.0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0


def object_mask(rgb: np.ndarray) -> np.ndarray:
    """1 where the photographed object (not the plain background) is, from colour distance to the border colour.

    Assumes the background touches the image border and is fairly uniform (museum and lab photographs); returns
    all ones when that assumption visibly fails (the border itself is varied)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(2, round(0.03 * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3), lab[:, :b].reshape(-1, 3),
                             lab[:, -b:].reshape(-1, 3)])
    ref = np.median(border, axis=0)
    d_border = np.linalg.norm(border - ref, axis=1)
    if np.percentile(d_border, 75) > 25:          # the border is not one background colour
        return np.ones((h, w), np.uint8)
    dist = np.linalg.norm(lab - ref, axis=2)
    thr = max(12.0, float(np.percentile(d_border, 95)) * 1.5)
    fg = (dist > thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n <= 1:
        return np.ones((h, w), np.uint8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 0.02 * h * w
    obj = keep[lab_cc].astype(np.uint8)
    contours, _ = cv2.findContours(obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(obj)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    return filled if filled.any() else np.ones((h, w), np.uint8)


def long_edges(gray: np.ndarray, min_frac: float = 0.25) -> np.ndarray:
    """1 near long continuous edges (sherd outline, cracks, shadow edges): Canny contours longer than
    ``min_frac`` of the image's long side, dilated a little."""
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 2.0), 30, 90)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(gray, np.uint8)
    limit = min_frac * max(gray.shape)
    long = [c for c in contours if cv2.arcLength(c, False) / 2 >= limit]
    cv2.drawContours(out, long, -1, 1, thickness=max(3, round(0.006 * max(gray.shape))))
    return out


def evidence(mask: np.ndarray, *, near_edges: np.ndarray, inside: np.ndarray) -> dict[str, Any]:
    """Writing-likeness measurements of the stroke mask of one region (all arrays the region's size)."""
    shapes = imaging.component_shapes(mask, min_px=6)
    strokes = [c for c in shapes if c["elongation"] >= 3.0]
    blobs = [c for c in shapes if c["elongation"] < 2.0 and c["fill"] > 0.45]
    total = float(mask.sum()) or 1.0
    angles = [((c["angle"] % 180) + 180) % 180 for c in strokes]
    hist: np.ndarray = (np.histogram(angles, bins=8, range=(0, 180), weights=[c["area"] for c in strokes])[0]
                        if angles else np.zeros(8))
    p = np.asarray(hist, float) / max(1e-9, float(np.sum(hist)))
    entropy = float(-(p[p > 0] * np.log(p[p > 0])).sum() / math.log(8)) if p.any() else 0.0
    widths = [c["thickness"] for c in strokes]
    width_cv = float(np.std(widths) / np.mean(widths)) if len(widths) >= 2 else 1.0
    m = mask > 0
    return {"stroke_like_marks": len(strokes), "orientation_entropy": round(entropy, 4),
            "stroke_width_cv": round(width_cv, 4),
            "edge_aligned_fraction": round(float((m & (near_edges > 0)).sum()) / total, 4),
            "blob_fraction": round(sum(c["area"] for c in blobs) / total, 4),
            "outside_object_fraction": round(float((m & (inside == 0)).sum()) / total, 4)}


def quality(ev: dict[str, Any]) -> float:
    """Heuristic ranking value from the evidence. The factors are chosen a priori (unvalidated)."""
    marks = 1.0 - math.exp(-ev["stroke_like_marks"] / 4.0)
    width = 1.0 / (1.0 + ev["stroke_width_cv"])
    q = (marks * (0.35 + 0.65 * ev["orientation_entropy"]) * (0.5 + 0.5 * width)
         * (1.0 - ev["edge_aligned_fraction"]) * (1.0 - ev["blob_fraction"]) * (1.0 - ev["outside_object_fraction"]))
    return round(max(0.0, min(1.0, q)), 4)


def _tighten(mask: np.ndarray, near_edges: np.ndarray, pad_frac: float = 0.06) -> tuple[int, int, int, int] | None:
    """Box (x0, y0, x1, y1) of the stroke-like marks of a region mask, padded; None if there are none. Marks
    lying mostly along long edges (cracks, outline, shadow) and tiny fragments do not extend the box."""
    strokes = []
    for c in imaging.component_shapes(mask, min_px=6):
        x, y, w, h = int(c["x"]), int(c["y"]), int(c["w"]), int(c["h"])
        on_edge = float((mask[y:y + h, x:x + w] & near_edges[y:y + h, x:x + w]).sum()) / max(1.0, c["area"])
        if c["elongation"] >= 3.0 and on_edge < 0.5:
            strokes.append(c)
    if not strokes:
        return None
    areas = np.array([c["area"] for c in strokes], float)
    big = [c for c in strokes if c["area"] >= 0.05 * float(np.median(areas))]
    x0 = min(c["x"] for c in big)
    y0 = min(c["y"] for c in big)
    x1 = max(c["x"] + c["w"] for c in big)
    y1 = max(c["y"] + c["h"] for c in big)
    h, w = mask.shape
    px, py = pad_frac * w, pad_frac * h
    return (int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(w, x1 + px)), int(min(h, y1 + py)))


def candidates(rgb: Image.Image, *, image_sha256: str, polarity: str | None = None,
               extra: list[dict[str, Any]] | None = None, max_candidates: int = 8) -> dict[str, Any]:
    """Ranked region candidates for one photograph, each with box (normalised), origin, evidence and quality.

    ``extra``: other proposals ``{"box": ..., "origin": ...}`` (e.g. the vision model's) to score the same way."""
    access.require_machine_output(image_sha256)
    small = rgb.convert("RGB").copy()
    small.thumbnail((WORK_SIDE, WORK_SIDE), Image.Resampling.LANCZOS)
    arr = np.asarray(small)
    gray = np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY))
    pol = imaging.stroke_polarity(gray)
    choice = polarity or pol["choice"]
    searched = ["light", "dark"] if choice == "uncertain" else [choice]
    inside, edges = object_mask(arr), long_edges(gray)
    h, w = gray.shape
    cfg = ProposalConfig()
    raw: list[dict[str, Any]] = []
    for p in searched:
        g = 255 - gray if p == "light" else gray
        for prop in propose_gray(g, cfg):
            raw.append({"box": prop.region(), "origin": "machine_proposed", "polarity": p,
                        "proposal_score": prop.score})
    for e in extra or []:
        raw.append({"box": e["box"], "origin": e.get("origin", "model_proposed"), "polarity": searched[0],
                    "proposal_score": None})
    out: list[dict[str, Any]] = []
    for r in raw:
        b = r["box"]
        x0, y0 = round(b["x"] * w), round(b["y"] * h)
        x1, y1 = max(x0 + 2, round((b["x"] + b["width"]) * w)), max(y0 + 2, round((b["y"] + b["height"]) * h))
        part = gray[y0:y1, x0:x1]
        resp_g = 255 - part if r["polarity"] == "light" else part
        resp = cv2.morphologyEx(cv2.createCLAHE(2.0, (8, 8)).apply(cv2.bilateralFilter(resp_g, 7, 40, 7)),
                                cv2.MORPH_BLACKHAT, cv2.getStructuringElement(
                                    cv2.MORPH_ELLIPSE, (max(3, round(0.03 * max(part.shape)) | 1),) * 2))
        mask = imaging._threshold(resp, 2.0)
        tight = _tighten(mask, edges[y0:y1, x0:x1])
        if tight is not None:
            tx0, ty0, tx1, ty1 = tight
            mask = mask[ty0:ty1, tx0:tx1]
            x0, y0, x1, y1 = x0 + tx0, y0 + ty0, x0 + tx1, y0 + ty1
        ev = evidence(mask, near_edges=edges[y0:y1, x0:x1], inside=inside[y0:y1, x0:x1])
        box = {"x": round(x0 / w, 6), "y": round(y0 / h, 6), "width": round((x1 - x0) / w, 6),
               "height": round((y1 - y0) / h, 6)}
        out.append({**r, "box": box, "box_before_tightening": b, "evidence": ev, "quality": quality(ev),
                    "quality_kind": "heuristic ranking value, not a probability"})
    out.sort(key=lambda c: -c["quality"])
    kept: list[dict[str, Any]] = []
    for c in out:
        if all(_iou(c["box"], k["box"]) < 0.4 for k in kept):
            kept.append(c)
    return {"candidates": kept[:max_candidates], "polarity": pol, "polarity_used": searched,
            "object_fraction": round(float(inside.mean()), 4),
            "method": {"name": METHOD_NAME, "version": VERSION, "base": {"name": METHOD, "version": METHOD_VERSION,
                                                                       "parameters": cfg.to_dict()},
                       "work_side": WORK_SIDE, "statement": STATEMENT}}


__all__ = ["METHOD_NAME", "STATEMENT", "VERSION", "candidates", "evidence", "long_edges", "object_mask", "quality"]
