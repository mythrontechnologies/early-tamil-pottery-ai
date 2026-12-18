"""Image preparation for automatic recognition: what the vision model is sent, at what size, from which processed
view, and how its pixel coordinates map back to the photograph.

* **Model input size.** Claude resizes an image that exceeds its limits *before* reading it and returns pixel
  coordinates of the resized copy. :func:`for_model` sends exactly the size the model would read (Anthropic's
  published resize rule, high-resolution tier for Claude 4.7 and later, standard tier otherwise), so the
  coordinates need only one recorded scale factor. The request also marks every image
  ``"oversized_image": "error"``, so a model that would resize it refuses instead of silently shifting boxes.
* **Stroke polarity.** Incised strokes may be darker than the surface (shadowed incisions) or lighter (filled,
  abraded or chalked incisions; painted marks on dark slip). :func:`stroke_polarity` measures both and says
  ``uncertain`` when neither clearly dominates. It is a heuristic and has not been validated against labels.
* **Processed views.** :func:`assess_variants` builds size-preserving processed views (coordinates unchanged) and
  scores them WITHOUT labels against a consensus stroke mask. The scores rank views for a person and for the
  model; they are image-processing measurements, never evidence about an inscription, and they are biased
  towards views that agree with the majority of the others. Several views are kept when the ranking is close.

Nothing is written to disk; the photograph is never modified.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.preprocessing.variants import apply_chain, chain_config

#: (max long edge, max visual tokens) - Anthropic vision docs, "Coordinates and bounding boxes".
TIERS: dict[str, tuple[int, int]] = {"high": (2576, 4784), "standard": (1568, 1568)}
PATCH = 28
#: Region crops smaller than this (long edge) are enlarged before sending. Enlarging adds no information; it only
#: avoids a model reading a thin stroke from a handful of pixels. Not measured to help.
MIN_LONG_EDGE = 1024
POLARITY_MARGIN = 1.5            # ratio between the two polarity scores needed to call one; heuristic
#: Claude API per-image limit is 10 MB base64-encoded; stay below it with a margin.
MAX_BASE64_BYTES = 9_500_000


# ----------------------------------------------------------------------------------------------- model input


def vision_tier(model: str) -> str:
    """``high`` for Gemini models and Claude 4.7+ model ids, ``standard`` otherwise (and for unknown ids)."""
    if model.startswith("gemini-"):
        return "high"
    m = re.match(r"claude-(?:opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2}))?(?:\b|-|$)", model)
    if not m:
        return "standard"
    version = (int(m[1]), int(m[2]) if m[2] else 0)
    return "high" if version >= (4, 7) else "standard"


def visual_tokens(width: int, height: int) -> int:
    return math.ceil(width / PATCH) * math.ceil(height / PATCH)


def resized_size(width: int, height: int, max_edge: int, max_tokens: int) -> tuple[int, int]:
    """The size Claude resizes an image to (before padding); Anthropic's published rule, ported unchanged."""
    def fits(w: int, h: int) -> bool:
        return (math.ceil(w / PATCH) * PATCH <= max_edge and math.ceil(h / PATCH) * PATCH <= max_edge
                and math.ceil(w / PATCH) * math.ceil(h / PATCH) <= max_tokens)

    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


@dataclass
class ModelImage:
    """An image exactly as sent, and how to map the model's pixel coordinates back to the source image."""

    png: bytes
    width: int
    height: int
    source_width: int
    source_height: int
    tier: str
    enlarged: bool
    media_type: str = "image/png"

    @property
    def scale(self) -> float:
        return self.width / self.source_width

    @property
    def tokens(self) -> int:
        return visual_tokens(self.width, self.height)

    def record(self) -> dict[str, Any]:
        return {"sent_px": [self.width, self.height], "source_px": [self.source_width, self.source_height],
                "scale_sent_over_source": round(self.scale, 6), "vision_tier": self.tier, "visual_tokens": self.tokens,
                "enlarged": self.enlarged, "bytes": len(self.png), "media_type": self.media_type,
                "lossy": self.media_type != "image/png"}


def for_model(image: Image.Image, model: str, *, min_long_edge: int = 0) -> ModelImage:
    """Resize (never pad) to the largest size the model reads unresized; optionally enlarge small crops first."""
    rgb = image.convert("RGB")
    sw, sh = rgb.size
    tier = vision_tier(model)
    w, h, enlarged = sw, sh, False
    if min_long_edge and max(sw, sh) < min_long_edge:
        k = min_long_edge / max(sw, sh)
        w, h, enlarged = round(sw * k), round(sh * k), True
    w, h = resized_size(w, h, *TIERS[tier])
    out = rgb if (w, h) == (sw, sh) else rgb.resize((w, h), Image.Resampling.LANCZOS if w < sw
                                                       else Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    out.save(buf, "PNG", optimize=True)
    data, media = buf.getvalue(), "image/png"
    if len(data) * 4 / 3 > MAX_BASE64_BYTES:          # too large as PNG: one high-quality JPEG pass, recorded
        buf = io.BytesIO()
        out.save(buf, "JPEG", quality=95, subsampling=0)
        data, media = buf.getvalue(), "image/jpeg"
    return ModelImage(data, w, h, sw, sh, tier, enlarged, media)


# ------------------------------------------------------------------------------------------- measurements


def _odd(n: float) -> int:
    k = max(3, round(n))
    return k if k % 2 else k + 1


def _work(gray: np.ndarray, side: int = 1024) -> np.ndarray:
    k = min(1.0, side / max(gray.shape))
    if k < 1.0:
        gray = cv2.resize(gray, (round(gray.shape[1] * k), round(gray.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(gray)


def _response(g: np.ndarray, polarity: str, frac: float) -> np.ndarray:
    base = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.bilateralFilter(g, 7, 40, 7))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(frac * max(g.shape)),) * 2)
    op = cv2.MORPH_TOPHAT if polarity == "light" else cv2.MORPH_BLACKHAT
    return cv2.morphologyEx(base, op, kernel)


def _threshold(resp: np.ndarray, k: float = 2.5) -> np.ndarray:
    otsu, _ = cv2.threshold(resp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (resp > max(float(otsu), float(resp.mean() + k * resp.std()), 8.0)).astype(np.uint8)


def component_shapes(mask: np.ndarray, min_px: int = 8) -> list[dict[str, float]]:
    """Per connected component: area, box, elongation (length / mean thickness), fill and orientation."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_px:
            continue
        sub = lab[y:y + h, x:x + w] == i
        thickness = max(1.0, 2.0 * float(dist[y:y + h, x:x + w][sub].max()))
        length = area / thickness
        ys, xs = np.nonzero(sub)
        mu = cv2.moments(np.column_stack([xs, ys]).astype(np.float32).reshape(-1, 1, 2)) if area > 2 else None
        angle = 0.0
        if mu and (mu["mu20"] or mu["mu02"]):
            angle = 0.5 * math.degrees(math.atan2(2 * mu["mu11"], mu["mu20"] - mu["mu02"]))
        out.append({"x": x, "y": y, "w": w, "h": h, "area": area, "thickness": thickness,
                    "elongation": length / thickness, "fill": area / max(1, w * h), "angle": angle})
    return out


def stroke_polarity(gray: np.ndarray) -> dict[str, Any]:
    """Which way the strokes go: ``light``, ``dark`` or ``uncertain``, with both scores.

    Score = sum over stroke-like components (elongation >= 3) of area x mean morphological response. Compact
    blobs (pins, specks, highlights) and texture fragments contribute little. Heuristic; not validated."""
    g = _work(gray)
    scores = {}
    for polarity in ("light", "dark"):
        resp = _response(g, polarity, 0.015)
        mask = _threshold(resp)
        total = 0.0
        for c in component_shapes(mask):
            if c["elongation"] >= 3.0:
                sub = resp[int(c["y"]):int(c["y"] + c["h"]), int(c["x"]):int(c["x"] + c["w"])]
                total += c["area"] * float(sub[sub > 0].mean() if (sub > 0).any() else 0.0)
        scores[polarity] = round(total / g.size, 4)
    light, dark = scores["light"], scores["dark"]
    if light >= POLARITY_MARGIN * dark and light > 0:
        choice = "light"
    elif dark >= POLARITY_MARGIN * light and dark > 0:
        choice = "dark"
    else:
        choice = "uncertain"
    return {"choice": choice, "scores": scores, "margin_required": POLARITY_MARGIN,
            "method": "stroke-like component energy, top-hat vs black-hat (heuristic, unvalidated)"}


def characteristics(gray: np.ndarray) -> dict[str, Any]:
    """Measured properties of the image region that drive the choice of processing. Not archaeological."""
    g = _work(gray).astype(np.float32)
    p1, p99 = np.percentile(g, (1, 99))
    bg = cv2.GaussianBlur(g, (0, 0), max(2.0, max(g.shape) / 8))
    lap = cv2.Laplacian(g, cv2.CV_32F)
    # Immerkaer (1996) fast noise variance estimation: |I * N| summed, N the 3x3 difference-of-Laplacians mask
    n_mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    conv = np.abs(cv2.filter2D(g, cv2.CV_32F, n_mask))[1:-1, 1:-1]
    noise = math.sqrt(math.pi / 2) * float(conv.sum()) / (6.0 * conv.size) if conv.size else 0.0
    return {"mean": round(float(g.mean()), 2), "contrast_rms": round(float(g.std() / 255.0), 4),
            "dynamic_range": round(float(p99 - p1), 1),
            "illumination_nonuniformity": round(float(bg.std() / max(1.0, bg.mean())), 4),
            "noise_sigma": round(noise, 3),
            "sharpness_laplacian_var": round(float(lap.var()), 2), "working_px": [g.shape[1], g.shape[0]]}


# ------------------------------------------------------------------------------------------- processed views


def recognition_variants(polarity: str, stats: dict[str, Any]) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    """Candidate processing chains for one region (all size-preserving). Parameters that depend on the region are
    set from its measurements and recorded in the chain."""
    light = polarity != "dark"
    hat = "tophat" if light else "blackhat"
    gamma = round(min(2.2, max(0.45, math.log(0.5) / math.log(max(0.05, min(0.95, stats["mean"] / 255.0))))), 3)
    return {
        "grayscale": [],
        "clahe": [("bilateral", {}), ("clahe", {})],
        "ahe": [("clahe", {"clip": 40.0, "tile": 8})],                  # near-unlimited clip ~ plain AHE
        "gamma": [("gamma", {"gamma": gamma})],
        "local_contrast": [("bilateral", {}), ("local_contrast", {})],
        "illumination": [("illumination", {}), ("clahe", {"clip": 1.5})],
        "gaussian": [("gaussian", {})],
        "bilateral": [("bilateral", {})],
        "sharpen": [("bilateral", {}), ("unsharp", {"amount": 0.8, "sigma": 1.5})],
        "strokes_morph": [("illumination", {}), ("bilateral", {}), ("clahe", {}), (hat, {"frac": 0.03})],
        "otsu": [("illumination", {}), ("bilateral", {}), ("clahe", {}), (hat, {"frac": 0.03}), ("otsu", {}),
                 ("open", {})],
        "adaptive": [("illumination", {}), ("bilateral", {}), ("adaptive", {"invert": not light}), ("open", {})],
        "adaptive_closed": [("illumination", {}), ("bilateral", {}), ("adaptive", {"invert": not light}),
                            ("open", {}), ("close", {"size": 5})],
    }


_BINARY = ("otsu", "adaptive", "adaptive_closed")


def _stroke_mask(view: np.ndarray, name: str, polarity: str) -> np.ndarray:
    """Pixels this view presents as stroke (binary views: their foreground; others: thresholded hat response)."""
    if name in _BINARY:
        return (view > 127).astype(np.uint8)
    if name == "strokes_morph":
        return _threshold(view, 1.5)
    return _threshold(_response(view, "light" if polarity != "dark" else "dark", 0.03), 1.5)


@dataclass
class ViewAssessment:
    name: str
    chain: list[dict[str, Any]]
    image: np.ndarray | None = field(repr=False)   # full-size view; rendered only for the views kept
    separation: float            # Fisher ratio: consensus strokes vs their local background, in this view
    retention: float             # share of the consensus stroke skeleton this view still marks as stroke
    spurious: float              # share of this view's stroke pixels far from any consensus stroke
    clipped: float               # share of pixels at 0 or 255 (over-enhancement)
    score: float
    model_view: bool = True      # False for binary views: inspected and scored, never the default model input

    def record(self) -> dict[str, Any]:
        return {"name": self.name, "chain": self.chain, "separation": self.separation, "retention": self.retention,
                "spurious": self.spurious, "clipped": self.clipped, "score": self.score,
                "model_view": self.model_view}


def _skeleton(mask: np.ndarray) -> np.ndarray:
    """Morphological skeleton (OpenCV only)."""
    img: np.ndarray = mask.astype(np.uint8) * 255
    skel: np.ndarray = np.zeros(mask.shape, np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(img):
        eroded = cv2.erode(img, kernel)
        skel = cv2.bitwise_or(skel, cv2.subtract(img, cv2.dilate(eroded, kernel)))
        img = eroded
    return np.asarray(skel > 0)


def render(gray: np.ndarray, name: str, polarity: str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """One named recognition view of ``gray`` at full size, with its recorded chain."""
    chains = recognition_variants(polarity, characteristics(gray))
    return apply_chain(gray, chains[name]), chain_config(chains[name])


def assess_variants(gray: np.ndarray, polarity: str | None = None, *, side: int = 1024) -> dict[str, Any]:
    """Build every recognition variant of a region and rank them without labels.

    Consensus mask = pixels at least half of the views mark as stroke. Each view is scored by how well it
    separates those pixels from their surroundings, how much of their skeleton it keeps (fine strokes), how much
    it invents elsewhere, and how much it clips. The views are full-size copies of ``gray``; the scoring runs on a
    copy reduced to ``side`` pixels."""
    pol = polarity or stroke_polarity(gray)["choice"]
    stats = characteristics(gray)
    chains = recognition_variants(pol, stats)
    small = _work(gray, side)
    views = {n: apply_chain(small, c) for n, c in chains.items()}
    masks = {n: _stroke_mask(v, n, pol) for n, v in views.items()}
    votes = np.sum(list(masks.values()), axis=0)
    consensus: np.ndarray = (votes >= max(2, len(masks) // 2)).astype(np.uint8)
    consensus = cv2.morphologyEx(consensus, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    skel = _skeleton(consensus)
    ring = cv2.dilate(consensus, np.ones((9, 9), np.uint8)) - cv2.dilate(consensus, np.ones((3, 3), np.uint8))
    near = cv2.dilate(consensus, np.ones((7, 7), np.uint8)) > 0
    out = []
    for name, view in views.items():
        v = view.astype(np.float32)
        s, b = v[consensus > 0], v[ring > 0]
        sep = float((s.mean() - b.mean()) ** 2 / (s.var() + b.var() + 1e-6)) if s.size > 10 and b.size > 10 else 0.0
        m = masks[name] > 0
        ret = float(m[skel].mean()) if skel.any() else 0.0
        spur = float((m & ~near).sum()) / max(1.0, float(m.sum()))
        clip = float(((view == 0) | (view == 255)).mean())
        binary = name in _BINARY            # clips by design, and its separation is inflated by thresholding
        clip_penalty = 0.0 if binary else min(1.0, max(0.0, clip - 0.02) * 4)
        score = sep / (1.0 + sep) * ret * (1.0 - spur) * (1.0 - clip_penalty)
        out.append(ViewAssessment(name, chain_config(chains[name]), None, round(sep, 4), round(ret, 4),
                                  round(spur, 4), round(clip, 4), round(score, 4), model_view=not binary))
    # Grey-level views first: a binary view discards the faint strokes a reader needs, so it is never the default.
    out.sort(key=lambda a: (not a.model_view, -a.score))
    eligible = [a for a in out if a.model_view]
    best = eligible[0].score if eligible else 0.0
    keep = [a for a in eligible if best and a.score >= 0.9 * best][:3] or out[:1]
    for a in keep:
        a.image = apply_chain(gray, chains[a.name])
    return {"polarity": pol, "characteristics": stats, "consensus_stroke_fraction": round(float(consensus.mean()), 4),
            "ranked": out, "keep": keep,
            "uncertain_choice": len(keep) > 1,
            "note": "Label-free ranking of processing views against their own consensus; not a measure of "
                    "recognition accuracy and not evidence about the inscription."}


# --------------------------------------------------------------------------------------------- geometry


def rotation_with_matrix(gray: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotated copy (counter-clockwise, canvas grown) and its 2x3 forward matrix (source -> rotated pixels)."""
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = round(h * s + w * c), round(h * c + w * s)
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(gray, m, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), m


def map_points_back(points: list[tuple[float, float]], forward: np.ndarray) -> list[tuple[float, float]]:
    """Pixel points of a rotated / warped copy -> pixel points of its source (inverse of the 2x3 matrix)."""
    inv = cv2.invertAffineTransform(forward)
    return [(float(inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]), float(inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]))
            for x, y in points]


def region_to_source(box: dict[str, float], region: dict[str, float]) -> dict[str, float]:
    """A box normalised to a region crop -> the same box normalised to the whole photograph."""
    return {"x": round(region["x"] + box["x"] * region["width"], 6),
            "y": round(region["y"] + box["y"] * region["height"], 6),
            "width": round(box["width"] * region["width"], 6), "height": round(box["height"] * region["height"], 6)}


__all__ = ["MIN_LONG_EDGE", "TIERS", "ModelImage", "ViewAssessment", "assess_variants", "characteristics",
           "component_shapes", "for_model", "map_points_back", "recognition_variants", "region_to_source", "render",
           "resized_size", "rotation_with_matrix", "stroke_polarity", "vision_tier", "visual_tokens"]
