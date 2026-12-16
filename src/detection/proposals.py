"""Classical inscription-region PROPOSALS and geometry correction (OpenCV, no training).

    python -m src.learning propose --domain research       # proposals -> predictions ledger -> review queue

A proposal is an ``ai_prediction``: a place where thin, dark, stroke-like marks cluster. It is a
suggestion for a person to accept or reject on the Review page, never a detected inscription and
never evidence. Cracks, slip edges, shadows and decoration produce proposals too.

Method (on an EXIF-oriented grayscale copy, long side ``max_side``):

1. bilateral filter (edge-preserving) and CLAHE;
2. black-hat transform: dark structures thinner than the kernel (incisions) stand out;
3. threshold at max(Otsu, mean + k*std) of the black-hat response; drop specks;
4. close + dilate to merge nearby strokes; connected components become candidate boxes;
5. keep boxes of plausible size / aspect / stroke density; score by stroke contrast, number of
   strokes and density; non-maximum suppression.

The score is a heuristic ranking value in [0, 1], NOT a probability. :func:`evaluate_on_synthetic`
measures recall / precision against the synthetic generator's regions only.

Geometry: :func:`rectify_quad` warps a four-point region (e.g. an inscription band on a curved
sherd photographed obliquely) to a fronto-parallel rectangle; :func:`estimate_skew` / :func:`deskew`
estimate and remove the dominant stroke-band rotation. Both return copies.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import Region

log = logging.getLogger(__name__)

METHOD = "classical_proposals"
METHOD_VERSION = "1.0.0"
STATEMENT = ("Classical heuristic proposal (OpenCV black-hat stroke clustering): a suggestion for human review, "
             "not a detected inscription and not evidence. The score is a ranking value, not a probability.")


@dataclass(frozen=True)
class ProposalConfig:
    max_side: int = 1024
    blackhat_frac: float = 0.015      # black-hat kernel / long side (stroke width it responds to)
    thresh_k: float = 2.5             # mean + k * std of the black-hat response
    min_component_px: int = 8         # specks smaller than this are dropped
    merge_frac: float = 0.07          # closing kernel / long side; 0.07 chosen on the synthetic VAL split
    min_area_frac: float = 0.002
    max_area_frac: float = 0.35
    min_density: float = 0.03
    max_density: float = 0.65
    max_aspect: float = 14.0
    min_strokes: int = 2
    nms_iou: float = 0.3
    max_proposals: int = 12

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Proposal:
    x: float
    y: float
    width: float
    height: float
    score: float
    strokes: int
    density: float
    contrast: float

    def region(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx1, by1, bx2, by2 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _odd(n: float) -> int:
    k = max(3, round(n))
    return k if k % 2 else k + 1


def stroke_map(gray: np.ndarray, cfg: ProposalConfig) -> tuple[np.ndarray, np.ndarray]:
    """(black-hat response, 0/1 stroke mask) of a working-size grayscale image."""
    g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.bilateralFilter(gray, 7, 40, 7))
    k = _odd(cfg.blackhat_frac * max(g.shape))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    otsu, _ = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(otsu), float(bh.mean() + cfg.thresh_k * bh.std()), 8.0)
    mask = (bh > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= cfg.min_component_px
    return bh, keep[lab].astype(np.uint8)


def propose_gray(gray: np.ndarray, cfg: ProposalConfig | None = None) -> list[Proposal]:
    """Proposals on a grayscale array (any size; it is resized to ``max_side``)."""
    cfg = cfg or ProposalConfig()
    H0, W0 = gray.shape
    k = min(1.0, cfg.max_side / max(H0, W0))
    g = cv2.resize(gray, (round(W0 * k), round(H0 * k)), interpolation=cv2.INTER_AREA) if k < 1 else gray
    H, W = g.shape
    bh, ink = stroke_map(g, cfg)
    if not ink.any():
        return []
    m = _odd(cfg.merge_frac * max(H, W))
    merged = cv2.dilate(cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((m, m), np.uint8)), np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
    out: list[Proposal] = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i, :4])
        area = w * h / (W * H)
        aspect = max(w, h) / max(1, min(w, h))
        if not (cfg.min_area_frac <= area <= cfg.max_area_frac) or aspect > cfg.max_aspect:
            continue
        box_ink = ink[y:y + h, x:x + w]
        density = float(box_ink.mean())
        if not (cfg.min_density <= density <= cfg.max_density):
            continue
        strokes = int(cv2.connectedComponents(box_ink, connectivity=8)[0] - 1)
        if strokes < cfg.min_strokes:
            continue
        box_bh = bh[y:y + h, x:x + w].astype(np.float32)
        contrast = float(box_bh[box_ink > 0].mean() - box_bh[box_ink == 0].mean()) if (box_ink == 0).any() else 0.0
        mid = 1.0 - min(1.0, abs(density - 0.18) / 0.18)
        score = 0.5 * min(1.0, contrast / 40.0) + 0.3 * min(1.0, strokes / 6.0) + 0.2 * mid
        out.append(Proposal(round(x / W, 6), round(y / H, 6), round(w / W, 6), round(h / H, 6),
                            round(float(np.clip(score, 0, 1)), 4), strokes, round(density, 4), round(contrast, 3)))
    out.sort(key=lambda p: -p.score)
    kept: list[Proposal] = []
    for p in out:
        box = (p.x, p.y, p.width, p.height)
        if all(_iou(box, (q.x, q.y, q.width, q.height)) < cfg.nms_iou for q in kept):
            kept.append(p)
        if len(kept) >= cfg.max_proposals:
            break
    return kept


def load_oriented_gray(path: Path | str) -> np.ndarray:
    with Image.open(path) as im:
        im.load()
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def propose(path: Path | str, cfg: ProposalConfig | None = None) -> list[Proposal]:
    """Proposals for a stored photograph (EXIF orientation applied; the file is only read)."""
    return propose_gray(load_oriented_gray(path), cfg)


class ClassicalRegionProposer:
    """Implements ``src.detection.RegionDetector``: proposals as ``ai_prediction`` regions."""

    name = f"{METHOD}-{METHOD_VERSION}"

    def __init__(self, cfg: ProposalConfig | None = None) -> None:
        self.cfg = cfg or ProposalConfig()

    def detect(self, image: Image.Image) -> list[Region]:
        gray = np.asarray(ImageOps.exif_transpose(image).convert("L"))
        return [Region(p.x, p.y, p.width, p.height, "ai_prediction", label="possible_inscription",
                       note=f"classical heuristic score {p.score:.2f} (not a probability); unvalidated")
                for p in propose_gray(gray, self.cfg)]


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #


def rectify_quad(image: np.ndarray, quad_px: np.ndarray | list[list[float]], out_size: tuple[int, int] | None = None) -> np.ndarray:
    """Perspective-correct a four-point region (TL, TR, BR, BL in pixels) to a rectangle (copy)."""
    q = np.asarray(quad_px, np.float32).reshape(4, 2)
    if out_size is None:
        w = round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
        h = round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
        out_size = (max(w, 1), max(h, 1))
    w, h = out_size
    dst = np.asarray([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(q, dst), (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def estimate_skew(mask: np.ndarray) -> float:
    """Dominant orientation (degrees, in (-45, 45]) of the stroke pixels of a 0/1 mask; 0 if too few."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return 0.0
    pts = np.column_stack([xs, ys]).astype(np.float64)
    pts -= pts.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(pts.T))
    vx, vy = vecs[:, -1]
    ang = float(np.degrees(np.arctan2(vy, vx)))
    while ang > 45:
        ang -= 90
    while ang <= -45:
        ang += 90
    return ang


def deskew(gray: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Rotate a copy so the dominant stroke band is horizontal. Returns (image, angle removed)."""
    if mask is None:
        _, mask = stroke_map(gray, ProposalConfig())
    ang = estimate_skew(mask)
    H, W = gray.shape[:2]
    m = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    return cv2.warpAffine(gray, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), ang


# --------------------------------------------------------------------------- #
# Evaluation (synthetic ground truth only)
# --------------------------------------------------------------------------- #


def _quad_box(quad: list[list[float]]) -> tuple[float, float, float, float]:
    q = np.clip(np.asarray(quad, np.float64), 0, 1)
    x0, y0 = q.min(axis=0)
    x1, y1 = q.max(axis=0)
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def evaluate_on_synthetic(records: list[Any], cfg: ProposalConfig | None = None, *,
                          iou_thresholds: tuple[float, ...] = (0.3, 0.5)) -> dict[str, Any]:
    """Precision / recall / F1 of proposals vs the generator's inscription regions (rows + marks)."""
    from src.synthetic import MARKER
    from src.synthetic.vision import inscription_regions, match_boxes

    cfg = cfg or ProposalConfig()
    tallies = {t: {"tp": 0, "fp": 0, "fn": 0} for t in iou_thresholds}
    ious: list[float] = []
    n_img = 0
    for r in records:
        gt: list[tuple[float, ...]] = [_quad_box(g["quad"]) for g in inscription_regions(r.record)]
        props = propose(r.image_path, cfg)
        pred: list[tuple[float, ...]] = [(p.x, p.y, p.width, p.height) for p in props]
        n_img += 1
        for t in iou_thresholds:
            m = match_boxes(pred, gt, t)
            tallies[t]["tp"] += len(m)
            tallies[t]["fp"] += len(pred) - len(m)
            tallies[t]["fn"] += len(gt) - len(m)
        ious += [iou for _, _, iou in match_boxes(pred, gt, 0.0)]
    out: dict[str, Any] = {"marker": MARKER, "method": METHOD, "method_version": METHOD_VERSION,
                           "config": cfg.to_dict(), "images": n_img,
                           "mean_matched_iou": round(float(np.mean(ious)), 4) if ious else None, "at_iou": {}}
    for t, c in tallies.items():
        p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
        rc = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
        out["at_iou"][str(t)] = {**c, "precision": round(p, 4), "recall": round(rc, 4),
                                 "f1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0}
    return out


__all__ = [
    "METHOD",
    "METHOD_VERSION",
    "STATEMENT",
    "ClassicalRegionProposer",
    "Proposal",
    "ProposalConfig",
    "deskew",
    "estimate_skew",
    "evaluate_on_synthetic",
    "load_oriented_gray",
    "propose",
    "propose_gray",
    "rectify_quad",
    "stroke_map",
]
