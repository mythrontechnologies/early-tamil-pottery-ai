"""Compact visual encoders for 1-channel inscription crops, and safe saving / loading.

* ``small_cnn`` (default, ~1.2 M parameters): four conv stages, global average pooling, a
  256-d feature. Trains from scratch in minutes on a 6 GB GPU or on CPU.
* ``resnet18`` (11 M): torchvision ResNet18 with the first convolution collapsed to one channel.
  ``init="imagenet"`` uses the locally cached ImageNet weights (general photographs, not
  archaeological data); if they are not cached the encoder starts random and the run records it -
  nothing is downloaded silently.

Weights are saved as plain tensors with metadata and a SHA-256 fingerprint
(:func:`src.training.checkpoint.model_fingerprint`); loading uses ``weights_only=True`` and
re-checks the fingerprint.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.training.checkpoint import model_fingerprint

from . import LearningError

log = logging.getLogger(__name__)

ARCHS = ("small_cnn", "resnet18")
INITS = ("random", "imagenet")


class SmallCNN(nn.Module):
    feature_dim = 256

    def __init__(self) -> None:
        super().__init__()

        def stage(i: int, o: int, pool: bool = True) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                       nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            return layers + ([nn.MaxPool2d(2)] if pool else [])

        self.body = nn.Sequential(*stage(1, 32), *stage(32, 64), *stage(64, 128), *stage(128, 256, pool=False),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class ResNet18Gray(nn.Module):
    feature_dim = 512

    def __init__(self, init: str = "random") -> None:
        super().__init__()
        from torchvision import models

        weights = None
        self.init_used = "random"
        if init == "imagenet":
            cache = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
            if cache.is_file():
                weights = models.ResNet18_Weights.IMAGENET1K_V1
                self.init_used = "imagenet"
            else:
                log.warning("ImageNet ResNet18 weights are not cached (%s); starting from random weights", cache)
        net = models.resnet18(weights=weights)
        w = net.conv1.weight.data.sum(dim=1, keepdim=True)
        net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        net.conv1.weight.data.copy_(w)
        net.fc = nn.Identity()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_encoder(arch: str = "small_cnn", init: str = "random") -> nn.Module:
    if arch not in ARCHS:
        raise LearningError(f"unknown encoder {arch!r}; use one of {ARCHS}")
    if init not in INITS:
        raise LearningError(f"unknown init {init!r}; use one of {INITS}")
    if arch == "small_cnn":
        if init == "imagenet":
            raise LearningError("small_cnn has no ImageNet weights; use init=random or arch=resnet18")
        enc: nn.Module = SmallCNN()
        enc.init_used = "random"     # type: ignore[assignment]
        return enc
    return ResNet18Gray(init)


def feature_dim(encoder: nn.Module) -> int:
    dim = getattr(encoder, "feature_dim", None)
    if not isinstance(dim, int):
        raise LearningError(f"{type(encoder).__name__} does not declare an integer feature_dim")
    return dim


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save_weights(module: nn.Module, path: Path | str, meta: dict[str, Any]) -> dict[str, Any]:
    """Save ``module``'s weights + JSON-safe ``meta``; returns meta with the fingerprint."""
    path = Path(path)
    state = {k: v.detach().cpu() for k, v in module.state_dict().items()}
    meta = {**meta, "fingerprint": model_fingerprint(state)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": state, "meta": meta}, tmp)
    tmp.replace(path)
    return meta


def load_weights(path: Path | str, expected_fingerprint: str | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    try:
        blob = torch.load(Path(path), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise LearningError(f"{path} could not be loaded safely (weights_only): {exc}") from exc
    if not isinstance(blob, dict) or "state_dict" not in blob or "meta" not in blob:
        raise LearningError(f"{path} is not a learning weights file")
    state, meta = blob["state_dict"], blob["meta"]
    fp = model_fingerprint(state)
    if fp != meta.get("fingerprint"):
        raise LearningError(f"{path}: weights do not match their recorded fingerprint (modified?)")
    if expected_fingerprint and fp != expected_fingerprint:
        raise LearningError(f"{path}: fingerprint {fp[:12]} is not the registered {expected_fingerprint[:12]}")
    return state, meta


def load_encoder(path: Path | str, expected_fingerprint: str | None = None) -> tuple[nn.Module, dict[str, Any]]:
    """An SSL encoder file (``kind: ssl_encoder``) -> (encoder, meta)."""
    state, meta = load_weights(path, expected_fingerprint)
    if meta.get("kind") != "ssl_encoder":
        raise LearningError(f"{path} is a {meta.get('kind')!r} file, not an ssl_encoder")
    enc = build_encoder(meta["arch"], "random")
    enc.load_state_dict(state)
    return enc, meta


__all__ = ["ARCHS", "INITS", "ResNet18Gray", "SmallCNN", "build_encoder", "count_params", "feature_dim",
           "load_encoder", "load_weights", "save_weights"]
