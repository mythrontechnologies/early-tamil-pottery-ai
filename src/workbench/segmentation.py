"""Character-candidate proposals inside a region, box editing, and reading-order proposals.

No segmenter is validated for Tamil-Brahmi: these are connected-component PROPOSALS that a person splits, merges,
resizes, orders or discards. Nothing is turned into a verified annotation automatically."""

from __future__ import annotations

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
                  min_area_fraction: float = 0.004, max_boxes: int = 60, method: str = "components") -> list[Box]:
    """Candidate character boxes (image-normalised) inside ``region``. ``gap_fraction`` (of the region's short
    side) joins nearby strokes; it is an adjustable heuristic, not a validated threshold."""
    access.require_machine_output(image_sha256)
    h, w = gray.shape[:2]
    x0, y0 = round(region["x"] * w), round(region["y"] * h)
    x1, y1 = round((region["x"] + region["width"]) * w), round((region["y"] + region["height"]) * h)
    part = np.ascontiguousarray(gray[y0:y1, x0:x1])
    if part.ndim != 2 or min(part.shape) < 8:
        return []
    if method not in SIGN_METHODS:
        raise ValueError(f"method must be one of {SIGN_METHODS}")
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


__all__ = ["DIRECTIONS", "merge", "order_boxes", "propose_signs", "split"]
