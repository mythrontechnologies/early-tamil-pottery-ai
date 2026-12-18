"""Character-candidate proposals inside a region, box editing, and reading-order proposals.

No segmenter is validated for Tamil-Brahmi: these are connected-component PROPOSALS that a person splits, merges,
resizes, orders or discards. Nothing is turned into a verified annotation automatically."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from src.detection.proposals import ProposalConfig, stroke_map
from src.governance import access

Box = dict[str, float]
SIGN_METHODS = ("components", "contours")
DIRECTIONS = ("left_to_right", "right_to_left", "top_to_bottom")
#: Inside a region crop a stroke is large relative to the image, unlike on a whole photograph. Unvalidated.
STROKES_IN_REGION = ProposalConfig(blackhat_frac=0.08, thresh_k=1.0)


def propose_signs(gray: np.ndarray, region: Box, *, image_sha256: str | None = None, gap_fraction: float = 0.04,
                  min_area_fraction: float = 0.004, max_boxes: int = 60, method: str = "components",
                  polarity: str = "dark") -> list[Box]:
    """Candidate character boxes (image-normalised) inside ``region``. ``gap_fraction`` (of the region's short
    side) joins nearby strokes; it is an adjustable heuristic, not a validated threshold. ``polarity`` says whether
    the strokes are ``dark`` (the default, as before) or ``light`` relative to the surface."""
    access.require_machine_output(image_sha256)
    h, w = gray.shape[:2]
    x0, y0 = round(region["x"] * w), round(region["y"] * h)
    x1, y1 = round((region["x"] + region["width"]) * w), round((region["y"] + region["height"]) * h)
    part = np.ascontiguousarray(gray[y0:y1, x0:x1])
    if part.ndim != 2 or min(part.shape) < 8:
        return []
    if method not in SIGN_METHODS:
        raise ValueError(f"method must be one of {SIGN_METHODS}")
    if polarity not in ("dark", "light"):
        raise ValueError("polarity must be 'dark' or 'light'")
    if polarity == "light":
        part = np.ascontiguousarray(255 - part)
    if method == "contours":        # outer outlines of an adaptive threshold instead of black-hat strokes
        block = max(3, min(part.shape) // 4) | 1
        ink = cv2.adaptiveThreshold(cv2.bilateralFilter(part, 7, 40, 7), 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, block, 7)
        ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    else:
        _, ink = stroke_map(part, STROKES_IN_REGION)
    k = max(1, round(gap_fraction * min(part.shape)))
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) if k > 1 else ink
    if method == "contours":
        rects = [cv2.boundingRect(c) for c in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        found = [(bx, by, bw, bh, bw * bh) for bx, by, bw, bh in rects if bw * bh <= 0.9 * part.size]
    else:
        n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
        found = [(int(s[0]), int(s[1]), int(s[2]), int(s[3]), int(s[4])) for s in stats[1:n]]
    boxes = []
    for bx, by, bw, bh, area in found:
        if area >= min_area_fraction * part.size and bw * bh <= 0.8 * part.size:    # a frame is not a sign
            boxes.append({"x": round((x0 + bx) / w, 6), "y": round((y0 + by) / h, 6),
                          "width": round(bw / w, 6), "height": round(bh / h, 6)})
    boxes.sort(key=lambda b: -(b["width"] * b["height"]))
    return order_boxes(boxes[:max_boxes])


def merge(boxes: list[Box]) -> Box:
    if not boxes:
        raise ValueError("nothing to merge")
    x0, y0 = min(b["x"] for b in boxes), min(b["y"] for b in boxes)
    x1 = max(b["x"] + b["width"] for b in boxes)
    y1 = max(b["y"] + b["height"] for b in boxes)
    return {"x": round(x0, 6), "y": round(y0, 6), "width": round(x1 - x0, 6), "height": round(y1 - y0, 6)}


def split(box: Box, at: float, axis: str = "x") -> tuple[Box, Box]:
    """Cut a box in two at fraction ``at`` of its width (axis x) or height (axis y)."""
    if not 0 < at < 1 or axis not in ("x", "y"):
        raise ValueError("split at a fraction strictly between 0 and 1, along axis x or y")
    size = "width" if axis == "x" else "height"
    a = {**box, size: round(box[size] * at, 6)}
    b = {**box, axis: round(box[axis] + box[size] * at, 6), size: round(box[size] * (1 - at), 6)}
    return a, b


def order_boxes(boxes: list[Any], direction: str = "left_to_right",
                key: Callable[[Any], Box] | None = None) -> list[Any]:
    """A PROPOSED reading order: group into lines (or columns) by overlap, then sort along the direction.
    Inscriptions need not follow any of these; a person can reorder."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    get: Callable[[Any], Box] = key or (lambda b: b)
    main, cross, size = ("x", "y", "height") if direction != "top_to_bottom" else ("y", "x", "width")
    lines: list[list[Any]] = []
    for item in sorted(boxes, key=lambda b: get(b)[cross] + get(b)[size] / 2):
        centre = get(item)[cross] + get(item)[size] / 2
        if lines:
            ref = [get(i) for i in lines[-1]]
            if min(r[cross] for r in ref) <= centre <= max(r[cross] + r[size] for r in ref):
                lines[-1].append(item)
                continue
        lines.append([item])
    for line in lines:
        line.sort(key=lambda b: get(b)[main], reverse=direction == "right_to_left")
    return [b for line in lines for b in line]


#: Scales (fraction of the region's short side) at which nearby strokes are joined. Several are tried because no
#: single value suits touching, broken and widely spaced signs alike. Unvalidated.
REFINE_SCALES = (0.0, 0.015, 0.03, 0.06)


def stroke_filter(ink: np.ndarray, min_elongation: float = 2.5, keep_area_fraction: float = 0.01) -> np.ndarray:
    """Keep stroke-like marks (length / thickness >= ``min_elongation``) and any large mark; drop compact specks of
    surface texture, so joining nearby strokes does not bridge signs through texture. Heuristic."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n <= 1:
        return ink
    dist = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    big = keep_area_fraction * ink.size
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        thick = max(1.0, 2.0 * float(dist[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].max()))
        keep[i] = area >= big or (area / thick) / thick >= min_elongation
    return keep[lab].astype(np.uint8)


def _components(ink: np.ndarray, k: int, min_px: int) -> list[tuple[int, int, int, int]]:
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)) if k > 1 else ink
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    return [(int(s[0]), int(s[1]), int(s[2]), int(s[3])) for s in stats[1:n] if int(s[4]) >= min_px]


def _merge_stacked(rects: list[dict[str, Any]], med_h: float) -> list[dict[str, Any]]:
    """Join marks one above the other (vowel signs, dots, broken strokes): horizontal overlap >= 60 % of the
    narrower mark and a vertical gap below half a typical sign height."""
    out = [dict(r) for r in rects]
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                ov = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                gap = max(a["y"], b["y"]) - min(a["y"] + a["h"], b["y"] + b["h"])
                if ov >= 0.6 * min(a["w"], b["w"]) and gap <= 0.5 * med_h:
                    x0, y0 = min(a["x"], b["x"]), min(a["y"], b["y"])
                    out[i] = {"x": x0, "y": y0, "w": max(a["x"] + a["w"], b["x"] + b["w"]) - x0,
                              "h": max(a["y"] + a["h"], b["y"] + b["h"]) - y0,
                              "ops": sorted({*a["ops"], *b["ops"], "merged_stacked"}),
                              "parts": a["parts"] + b["parts"]}
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return out


def _split_wide(r: dict[str, Any], ink: np.ndarray, med_w: float) -> list[dict[str, Any]]:
    """Cut a box wider than 1.6 typical signs at the emptiest ink columns nearest to multiples of a sign width."""
    n = round(r["w"] / med_w)
    if r["w"] <= 1.6 * med_w or n < 2:
        return [r]
    cols = ink[r["y"]:r["y"] + r["h"], r["x"]:r["x"] + r["w"]].sum(axis=0).astype(float)
    cuts = []
    for i in range(1, n):
        target, win = round(i * r["w"] / n), max(2, round(0.25 * med_w))
        lo, hi = max(1, target - win), min(r["w"] - 1, target + win)
        if hi > lo:
            cuts.append(lo + int(np.argmin(cols[lo:hi])))
    edges = [0, *sorted(set(cuts)), r["w"]]
    return [{**r, "x": r["x"] + a, "w": b - a, "ops": sorted({*r["ops"], "split_projection"})}
            for a, b in itertools.pairwise(edges) if b - a >= 2]


def _segmentation_penalty(boxes: list[dict[str, Any]], aspect: float) -> float:
    """Lower is more sign-like: boxes much wider than tall (several signs joined), many small fragments, and
    uneven heights are penalised. ``aspect`` = region width / height (box sizes are region-normalised)."""
    main = [b for b in boxes if not b["small_mark"]]
    if len(main) < 2:
        return float("inf")
    ratios = [b["box"]["width"] * aspect / max(1e-6, b["box"]["height"]) for b in main]
    heights = [b["box"]["height"] for b in main]
    wide = float(np.mean([max(0.0, r - 1.3) for r in ratios]))
    fragments = 1.0 - len(main) / len(boxes)
    return wide + fragments + 0.5 * float(np.std(heights) / np.mean(heights))


def refine_signs(gray: np.ndarray, *, polarity: str, image_sha256: str | None = None,
                 scales: tuple[float, ...] = REFINE_SCALES, direction: str = "left_to_right",
                 min_area_fraction: float = 0.0015) -> dict[str, Any]:
    """Sign-box PROPOSALS for a whole region crop, tried at several joining scales, with stacked marks merged and
    over-wide boxes split. Returns every scale's result and the one with the lowest :func:`_segmentation_penalty`
    (a heuristic preference, not a correctness judgement). Boxes are normalised to ``gray``; each records the scale
    and operations that produced it. No fixed number of signs is assumed."""
    access.require_machine_output(image_sha256)
    if polarity not in ("dark", "light"):
        raise ValueError("polarity must be 'dark' or 'light'")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}")
    part = np.ascontiguousarray(255 - gray if polarity == "light" else gray)
    h, w = part.shape[:2]
    if min(h, w) < 8:
        return {"chosen_scale": None, "boxes": [], "by_scale": {}}
    _, ink = stroke_map(part, STROKES_IN_REGION)
    ink = stroke_filter(ink)
    min_px = max(4, round(min_area_fraction * h * w))
    by_scale: dict[str, list[dict[str, Any]]] = {}
    spread: dict[str, float] = {}
    for scale in scales:
        k = max(1, round(scale * min(h, w)))
        rects: list[dict[str, Any]] = [{"x": x, "y": y, "w": bw, "h": bh, "ops": [], "parts": 1}
                 for x, y, bw, bh in _components(ink, k, min_px) if bw * bh <= 0.8 * h * w]
        if not rects:
            by_scale[str(scale)] = []
            continue
        tall = [r for r in rects if r["h"] >= 0.3 * max(rr["h"] for rr in rects)] or rects
        med_h = float(np.median([r["h"] for r in tall]))
        rects = _merge_stacked(rects, med_h)
        tall = [r for r in rects if r["h"] >= 0.5 * med_h] or rects
        # Expected sign width: the typical width, but never more than the typical height (Brahmi signs are about
        # as wide as tall or narrower), so a box that swallowed several signs cannot set the norm.
        sign_w = min(float(np.median([r["w"] for r in tall])), med_h)
        rects = [s for r in rects for s in _split_wide(r, ink, sign_w)]
        boxes = [{"box": {"x": round(r["x"] / w, 6), "y": round(r["y"] / h, 6), "width": round(r["w"] / w, 6),
                          "height": round(r["h"] / h, 6)},
                  "scale": scale, "operations": r["ops"], "components": r["parts"],
                  "small_mark": r["h"] < 0.4 * med_h} for r in rects]
        boxes = order_boxes(boxes, direction, key=lambda b: b["box"])
        by_scale[str(scale)] = boxes
        spread[str(scale)] = _segmentation_penalty(boxes, w / h)
    finite = {k: v for k, v in spread.items() if v != float("inf")}
    chosen = min(finite, key=lambda k: finite[k]) if finite else next((k for k, v in by_scale.items() if v), None)
    return {"chosen_scale": float(chosen) if chosen is not None else None,
            "boxes": by_scale.get(chosen, []) if chosen is not None else [],
            "by_scale": by_scale, "penalty_by_scale": {k: round(v, 4) for k, v in finite.items()},
            "polarity": polarity, "direction": direction,
            "note": "Proposals only: touching signs may stay joined and broken signs split; a person corrects them."}


__all__ = ["DIRECTIONS", "REFINE_SCALES", "merge", "order_boxes", "propose_signs", "refine_signs", "split", "stroke_filter"]
