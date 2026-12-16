"""Conservative augmentations for inscription crops (shared by SSL and supervised training).

Strokes carry the information, so augmentations must not invent or destroy them:

* NO horizontal / vertical flips - mirroring changes a sign's form (many Brahmi signs differ
  from their mirror image);
* NO cut-out / random erasing - it can delete a diacritic stroke and change the sign;
* NO solarisation, posterisation, elastic warps or large rotations.

Kept: a random resized crop that retains most of the patch, rotation within a few degrees,
small scale / shift, brightness / contrast / gamma jitter (lighting and slip variation), mild
blur (focus) and mild sensor noise. All parameters are recorded in every run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class AugmentConfig:
    crop_scale: tuple[float, float] = (0.55, 1.0)    # fraction of the patch area kept
    crop_ratio: tuple[float, float] = (0.8, 1.25)
    max_rotation_deg: float = 8.0
    brightness: float = 0.25                          # +/- fraction of the mean
    contrast: float = 0.25                            # +/- fraction of the deviation
    gamma: tuple[float, float] = (0.8, 1.25)
    blur_p: float = 0.3
    blur_sigma: tuple[float, float] = (0.3, 1.0)
    noise_p: float = 0.3
    noise_sigma: float = 6.0
    flips: bool = False                               # deliberately off; see the module docstring
    erasing: bool = False                             # deliberately off

    def __post_init__(self) -> None:
        if self.flips or self.erasing:
            raise ValueError("flips and random erasing change or delete strokes and are not allowed here")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def augment(patch: np.ndarray, out_px: int, rng: np.random.Generator, cfg: AugmentConfig | None = None) -> np.ndarray:
    """One augmented ``out_px`` x ``out_px`` uint8 view of a grayscale patch."""
    cfg = cfg or AugmentConfig()
    H, W = patch.shape
    area = H * W * rng.uniform(*cfg.crop_scale)
    ratio = np.exp(rng.uniform(np.log(cfg.crop_ratio[0]), np.log(cfg.crop_ratio[1])))
    w = round(min(W, np.sqrt(area * ratio)))
    h = round(min(H, np.sqrt(area / ratio)))
    x = int(rng.integers(0, W - w + 1))
    y = int(rng.integers(0, H - h + 1))
    crop = patch[y:y + h, x:x + w]
    view = cv2.resize(crop, (out_px, out_px), interpolation=cv2.INTER_AREA if max(h, w) > out_px else cv2.INTER_LINEAR)
    if cfg.max_rotation_deg > 0:
        m = cv2.getRotationMatrix2D((out_px / 2, out_px / 2), rng.uniform(-cfg.max_rotation_deg, cfg.max_rotation_deg), 1.0)
        view = cv2.warpAffine(view, m, (out_px, out_px), borderMode=cv2.BORDER_REPLICATE)
    v: np.ndarray = view.astype(np.float32)
    mean = float(v.mean())
    v = (v - mean) * (1 + rng.uniform(-cfg.contrast, cfg.contrast)) + mean * (1 + rng.uniform(-cfg.brightness, cfg.brightness))
    v = 255.0 * (np.clip(v, 0, 255) / 255.0) ** rng.uniform(*cfg.gamma)
    if rng.random() < cfg.blur_p:
        v = cv2.GaussianBlur(v, (0, 0), rng.uniform(*cfg.blur_sigma))
    if rng.random() < cfg.noise_p:
        v = v + rng.normal(0, cfg.noise_sigma, v.shape)
    return np.clip(v, 0, 255).astype(np.uint8)


def to_tensor_batch(views: np.ndarray) -> Any:
    """(N, S, S) uint8 -> (N, 1, S, S) float tensor, per-image standardised (lighting-invariant)."""
    import torch

    x = views.astype(np.float32)
    mu = x.mean(axis=(1, 2), keepdims=True)
    sd = x.std(axis=(1, 2), keepdims=True) + 1e-3
    return torch.from_numpy((x - mu) / sd).unsqueeze(1)


__all__ = ["AugmentConfig", "augment", "to_tensor_batch"]
