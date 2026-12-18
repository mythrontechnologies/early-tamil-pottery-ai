"""Reproducible OpenCV preprocessing variants of a photograph, saved with their configurations.

    python -m src.learning variants <image>       # writes data/interim/variants/<sha12>/...

Each **variant** is a named chain of operations applied to the EXIF-oriented grayscale image,
downscaled to ``max_side``. The original file is only read; outputs go under
``data/interim/variants/<first 12 of the image SHA-256>/`` and every file name carries a digest of
its chain's configuration, so variants made with different settings live side by side and are
never overwritten. A ``manifest_<digest>.json`` records the source hash, the scale and every
chain. Writing anywhere under ``data/raw`` is refused (rule P8).

Operations (all on uint8 grayscale, all size-preserving): ``gaussian`` (baseline smoother), ``bilateral``
(edge-preserving), ``clahe``, ``blackhat`` (dark thin strokes: incisions), ``tophat`` (light
strokes), ``otsu``, ``adaptive`` (mean / gaussian), ``open`` / ``close`` (morphology), ``canny``,
``gamma``, ``illumination`` (background correction), ``unsharp``, ``local_contrast`` and ``invert``.

:func:`compare_smoothing` measures the gaussian-vs-bilateral trade-off on one image (noise removed
vs edge contrast kept). These are image-processing measurements, not archaeological ones: a
variant can make a crack look like a stroke.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .pipeline import ROOT, _assert_not_raw

log = logging.getLogger(__name__)

VARIANTS_ROOT = ROOT / "data" / "interim" / "variants"
VARIANTS_FORMAT = "variants-1.0.0"
DEFAULT_MAX_SIDE = 1600

Step = tuple[str, dict[str, Any]]


def _odd(n: float) -> int:
    k = max(1, round(n))
    return k if k % 2 else k + 1


def _gaussian(g: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    return cv2.GaussianBlur(g, (0, 0), sigma)


def _bilateral(g: np.ndarray, d: int = 7, sigma_color: float = 40, sigma_space: float = 7) -> np.ndarray:
    return cv2.bilateralFilter(g, d, sigma_color, sigma_space)


def _clahe(g: np.ndarray, clip: float = 2.0, tile: int = 8) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(g)


def _kernel(g: np.ndarray, frac: float) -> np.ndarray:
    k = _odd(max(3, frac * max(g.shape)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _blackhat(g: np.ndarray, frac: float = 0.012) -> np.ndarray:
    return cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, _kernel(g, frac))


def _tophat(g: np.ndarray, frac: float = 0.012) -> np.ndarray:
    return cv2.morphologyEx(g, cv2.MORPH_TOPHAT, _kernel(g, frac))


def _otsu(g: np.ndarray) -> np.ndarray:
    _, out = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def _adaptive(g: np.ndarray, block_frac: float = 0.02, c: float = 7, method: str = "gaussian",
              invert: bool = True) -> np.ndarray:
    m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    t = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(g, 255, m, t, _odd(max(3, block_frac * max(g.shape))), c)


def _open(g: np.ndarray, size: int = 3, iterations: int = 1) -> np.ndarray:
    return cv2.morphologyEx(g, cv2.MORPH_OPEN, np.ones((size, size), np.uint8), iterations=iterations)


def _close(g: np.ndarray, size: int = 3, iterations: int = 1) -> np.ndarray:
    return cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8), iterations=iterations)


def _canny(g: np.ndarray, low: float = 50, high: float = 140, aperture: int = 3) -> np.ndarray:
    return cv2.Canny(g, low, high, apertureSize=aperture)


def _gamma(g: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Power-law tone curve; gamma < 1 brightens shadows, > 1 darkens highlights."""
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.LUT(g, lut)


def _illumination(g: np.ndarray, sigma_frac: float = 0.08) -> np.ndarray:
    """Background (uneven lighting) correction: divide by a heavily blurred copy, then stretch to 0-255."""
    sigma = max(2.0, sigma_frac * max(g.shape))
    bg = cv2.GaussianBlur(g.astype(np.float32), (0, 0), sigma) + 1.0
    flat = g.astype(np.float32) / bg
    lo, hi = np.percentile(flat, (0.5, 99.5))
    return np.clip((flat - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)


def _unsharp(g: np.ndarray, amount: float = 0.6, sigma: float = 1.5) -> np.ndarray:
    """Unsharp mask (input + amount * (input - blurred)). Apply after ``bilateral`` for edge-preserving sharpening."""
    return cv2.addWeighted(g, 1.0 + amount, cv2.GaussianBlur(g, (0, 0), sigma), -amount, 0)


def _local_contrast(g: np.ndarray, sigma_frac: float = 0.03, amount: float = 1.0) -> np.ndarray:
    """Large-radius unsharp mask: boosts mid-scale (stroke-sized) contrast without changing global tone."""
    return _unsharp(g, amount=amount, sigma=max(1.0, sigma_frac * max(g.shape)))


def _invert(g: np.ndarray) -> np.ndarray:
    return cv2.bitwise_not(g)


OPERATIONS: dict[str, Callable[..., np.ndarray]] = {
    "gaussian": _gaussian, "bilateral": _bilateral, "clahe": _clahe, "blackhat": _blackhat, "tophat": _tophat,
    "otsu": _otsu, "adaptive": _adaptive, "open": _open, "close": _close, "canny": _canny,
    "gamma": _gamma, "illumination": _illumination, "unsharp": _unsharp, "local_contrast": _local_contrast,
    "invert": _invert,
}

DEFAULT_VARIANTS: dict[str, list[Step]] = {
    "gray": [],
    "gaussian": [("gaussian", {})],
    "bilateral": [("bilateral", {})],
    "clahe": [("bilateral", {}), ("clahe", {})],
    "strokes_blackhat": [("bilateral", {}), ("clahe", {}), ("blackhat", {})],
    "strokes_otsu": [("bilateral", {}), ("clahe", {}), ("blackhat", {}), ("otsu", {}), ("open", {})],
    "adaptive": [("bilateral", {}), ("clahe", {}), ("adaptive", {}), ("open", {})],
    "adaptive_closed": [("bilateral", {}), ("clahe", {}), ("adaptive", {}), ("open", {}), ("close", {"size": 5})],
    "canny": [("bilateral", {}), ("clahe", {}), ("canny", {})],
}


class VariantError(ValueError):
    """An unknown operation or bad parameters."""


def chain_config(steps: Sequence[Step]) -> list[dict[str, Any]]:
    out = []
    for name, params in steps:
        if name not in OPERATIONS:
            raise VariantError(f"unknown operation {name!r}; known: {sorted(OPERATIONS)}")
        out.append({"op": name, "params": dict(sorted(params.items()))})
    return out


def chain_digest(steps: Sequence[Step], max_side: int) -> str:
    doc = {"format": VARIANTS_FORMAT, "max_side": max_side, "chain": chain_config(steps), "cv2": cv2.__version__}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:12]


def apply_chain(gray: np.ndarray, steps: Sequence[Step]) -> np.ndarray:
    out = gray
    for name, params in steps:
        if name not in OPERATIONS:
            raise VariantError(f"unknown operation {name!r}")
        try:
            out = OPERATIONS[name](out, **params)
        except TypeError as exc:
            raise VariantError(f"{name}: bad parameters {params}: {exc}") from exc
    return out


def load_working_gray(path: Path | str, max_side: int = DEFAULT_MAX_SIDE) -> tuple[np.ndarray, float, str]:
    """EXIF-oriented grayscale copy downscaled to ``max_side`` -> (array, scale, sha256 of the file)."""
    path = Path(path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as im:
        im.load()
        g = np.asarray(ImageOps.exif_transpose(im).convert("L"))
    k = min(1.0, max_side / max(g.shape))
    if k < 1.0:
        g = cv2.resize(g, (round(g.shape[1] * k), round(g.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(g), k, sha


@dataclass
class VariantSet:
    source: str
    source_sha256: str
    scale: float
    max_side: int
    shape: tuple[int, int]
    images: dict[str, np.ndarray] = field(default_factory=dict)
    configs: dict[str, dict[str, Any]] = field(default_factory=dict)

    def manifest(self) -> dict[str, Any]:
        return {"format": VARIANTS_FORMAT, "source": self.source, "source_sha256": self.source_sha256,
                "scale_from_original": round(self.scale, 6), "max_side": self.max_side,
                "working_shape": list(self.shape), "opencv": cv2.__version__, "variants": self.configs}


def make_variants(path: Path | str, variants: dict[str, list[Step]] | None = None,
                  max_side: int = DEFAULT_MAX_SIDE) -> VariantSet:
    variants = variants or DEFAULT_VARIANTS
    gray, k, sha = load_working_gray(path, max_side)
    vs = VariantSet(Path(path).as_posix(), sha, k, max_side, (int(gray.shape[0]), int(gray.shape[1])))
    for name, steps in variants.items():
        vs.images[name] = apply_chain(gray, steps)
        vs.configs[name] = {"chain": chain_config(steps), "digest": chain_digest(steps, max_side)}
    return vs


def save_variants(vs: VariantSet, out_root: Path | str = VARIANTS_ROOT) -> Path:
    """Write every variant PNG and the manifest. Existing files with the same digest are identical
    by construction and are left untouched; nothing under data/raw is ever written."""
    out = Path(out_root) / vs.source_sha256[:12]
    _assert_not_raw(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, img in vs.images.items():
        p = out / f"{name}_{vs.configs[name]['digest']}.png"
        _assert_not_raw(p)
        if not p.exists():
            cv2.imwrite(str(p), img)
    doc = vs.manifest()
    mp = out / f"manifest_{hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:12]}.json"
    if not mp.exists():
        mp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log.info("variants of %s written to %s", vs.source, out)
    return out


def compare_smoothing(gray: np.ndarray, *, sigma: float = 1.2, d: int = 7, sigma_color: float = 40,
                      sigma_space: float = 7) -> dict[str, Any]:
    """Gaussian (baseline) vs bilateral on one image: residual noise and edge contrast retained.

    ``noise_removed`` = std of (input - smoothed) in flat areas; ``edge_retention`` = mean gradient
    magnitude on the input's Canny edges after smoothing / before (1.0 = edges fully kept)."""
    edges = cv2.Canny(gray, 50, 140) > 0
    flat = ~cv2.dilate(edges.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)

    def grad(a: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(a.astype(np.float32), cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(a.astype(np.float32), cv2.CV_32F, 0, 1)
        return np.hypot(gx, gy)

    g0 = grad(gray)
    base = float(g0[edges].mean()) if edges.any() else 0.0
    out: dict[str, Any] = {"edge_pixels": int(edges.sum())}
    for name, sm in (("gaussian", _gaussian(gray, sigma)), ("bilateral", _bilateral(gray, d, sigma_color, sigma_space))):
        resid = gray.astype(np.float32) - sm.astype(np.float32)
        out[name] = {"noise_removed": round(float(resid[flat].std()) if flat.any() else 0.0, 4),
                     "edge_retention": round(float(grad(sm)[edges].mean()) / base, 4) if base else None}
    return out


__all__ = [
    "DEFAULT_MAX_SIDE",
    "DEFAULT_VARIANTS",
    "OPERATIONS",
    "VARIANTS_ROOT",
    "VariantError",
    "VariantSet",
    "apply_chain",
    "chain_config",
    "chain_digest",
    "compare_smoothing",
    "load_working_gray",
    "make_variants",
    "save_variants",
]
