"""Supervised sign (glyph) recognition with top-k candidates, calibration and abstention.

    python -m src.learning train --domain synthetic --task glyph       # trains on a dataset version

A recogniser is a compact encoder (:mod:`src.learning.encoder`; optionally initialised from a
self-supervised encoder) plus a linear head over the CLASSES OF ONE DATASET VERSION. The label
set is whatever experts verified - no Tamil-Brahmi inventory is assumed or invented.

For every crop it reports:

* the top-k labels with scores. ``score_kind`` is ``calibrated_probability`` only when a temperature
  was fitted on >= ``min_val_for_calibration`` VALIDATION items; otherwise ``uncalibrated_softmax``
  (a raw softmax is not a probability of being right);
* entropy, top-1 / top-2 margin and MC-dropout disagreement (BALD mutual information) as
  uncertainty signals for active learning;
* ``abstained`` - true when the top score is below the abstention threshold chosen on the
  validation split for a target selective risk; the output label is then
  ``abstained_low_confidence``.

**This is low-confidence abstention, NOT open-set (unknown-class) recognition.** The model only
knows the classes of its dataset version. A sign of a class it never saw can still receive a high
score and be answered with a known class; the threshold was chosen on in-distribution validation
items and says nothing about novel classes. No open-set rejection is implemented or evaluated
(``open_set_rejection: false`` in every prediction).

**Research domain:** with no verified glyph labels there is nothing to train; the CLI reports
``awaiting_data`` and writes nothing.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import LearningError
from .augment import AugmentConfig, augment, to_tensor_batch
from .encoder import build_encoder, count_params, feature_dim, load_weights, save_weights
from .metrics import choose_abstention_threshold, recognition_report

log = logging.getLogger(__name__)

#: Output label when the model abstains (top score below its validated threshold).
ABSTAINED = "abstained_low_confidence"
#: How abstention works - stated in every prediction so it is never mistaken for open-set rejection.
REJECTION_METHOD = "low_confidence_abstention"


@dataclass(frozen=True)
class RecognizerConfig:
    arch: str = "small_cnn"
    init: str = "random"              # random | imagenet (resnet18); an SSL encoder is passed separately
    input_px: int = 64
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    encoder_lr_mult: float = 1.0      # < 1 fine-tunes a pretrained encoder more gently
    weight_decay: float = 1e-4
    dropout: float = 0.3
    balanced_sampling: bool = True
    patience: int = 8
    seed: int = 20261215
    device: str = "auto"
    amp: bool = True
    min_val_for_calibration: int = 30
    target_selective_risk: float = 0.05
    mc_samples: int = 8
    steps_per_epoch: int | None = None   # default: one pass over the training items
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["augment"] = self.augment.to_dict()
        return d


class Recognizer(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(feature_dim(encoder), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.dropout(self.encoder(x)))


@dataclass
class RecognizerBundle:
    model: Recognizer
    classes: list[str]
    temperature: float = 1.0
    calibrated: bool = False
    threshold: float = 0.5
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def score_kind(self) -> str:
        return "calibrated_probability" if self.calibrated else "uncalibrated_softmax"

    def to_cpu(self) -> RecognizerBundle:
        self.model = self.model.cpu()
        return self


def _device(requested: str) -> torch.device:
    from .ssl import resolve_device

    return resolve_device(requested)


def expand_head(model: Recognizer, old_classes: list[str], new_classes: list[str]) -> Recognizer:
    """A head over ``new_classes`` keeping the trained rows of classes that already existed."""
    old = model.head
    head = nn.Linear(old.in_features, len(new_classes))
    with torch.no_grad():
        for j, c in enumerate(new_classes):
            if c in old_classes:
                i = old_classes.index(c)
                head.weight[j] = old.weight[i]
                head.bias[j] = old.bias[i]
    model.head = head
    return model


@torch.no_grad()
def logits_of(model: Recognizer, crops: np.ndarray, dev: torch.device, batch: int = 512, *, mc: bool = False) -> np.ndarray:
    model.eval()
    if mc:
        model.dropout.train()
    out = []
    for i in range(0, len(crops), batch):
        x = to_tensor_batch(crops[i:i + batch]).to(dev)
        out.append(model(x).float().cpu().numpy())
    model.eval()
    return np.concatenate(out) if out else np.zeros((0, model.head.out_features), np.float32)


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = np.asarray(z, np.float64) / t
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray, max_iter: int = 200) -> float:
    """T > 0 minimising validation NLL of softmax(logits / T)."""
    z = torch.tensor(np.asarray(logits, np.float64))
    t = torch.tensor(np.asarray(y), dtype=torch.long)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(z / torch.exp(log_t), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(np.clip(torch.exp(log_t).item(), 0.05, 20.0))


def train_recognizer(train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
                     classes: list[str], cfg: RecognizerConfig, *,
                     encoder_state: dict[str, torch.Tensor] | None = None,
                     parent: RecognizerBundle | None = None) -> tuple[RecognizerBundle, dict[str, Any]]:
    """Train (or fine-tune ``parent``) on crops ``(N, S, S)`` uint8 with integer labels into ``classes``.

    Model selection uses the VALIDATION items only (macro-F1, then top-1); the temperature and the
    abstention threshold are fitted on the same validation predictions. No test data is seen."""
    if len(train_x) == 0:
        raise LearningError("no training items")
    if len(classes) < 2:
        raise LearningError("a recogniser needs at least two classes")
    if parent is None and len(set(train_y.tolist())) < 2:
        raise LearningError("training from scratch needs items of at least two classes")
    dev = _device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if parent is not None:
        model = parent.model
        if parent.classes != classes:
            model = expand_head(model, parent.classes, classes)
        init_desc = f"fine-tune of {parent.meta.get('version_id', 'parent')}"
    else:
        enc = build_encoder(cfg.arch, cfg.init)
        init_desc = getattr(enc, "init_used", "random")
        if encoder_state is not None:
            enc.load_state_dict(encoder_state)
            init_desc = "ssl_encoder"
        model = Recognizer(enc, len(classes), cfg.dropout)
    model = model.to(dev)
    groups: list[dict[str, Any]] = [{"params": model.encoder.parameters(), "lr": cfg.lr * cfg.encoder_lr_mult},
              {"params": model.head.parameters(), "lr": cfg.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    steps = cfg.steps_per_epoch or max(1, int(np.ceil(len(train_x) / cfg.batch_size)))
    total = steps * cfg.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.15)
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if cfg.balanced_sampling:
        counts = np.bincount(train_y, minlength=len(classes)).astype(np.float64)
        w = 1.0 / np.maximum(counts[train_y], 1)
        p = w / w.sum()
    else:
        p = None
    best: tuple[float, float] = (-1.0, -1.0)
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    bad = 0
    t0 = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    for epoch in range(cfg.epochs):
        model.train()
        losses = []
        for _ in range(steps):
            idx = rng.choice(len(train_x), size=min(cfg.batch_size, len(train_x)), p=p)
            views = np.stack([augment(train_x[i], cfg.input_px, rng, cfg.augment) for i in idx])
            x = to_tensor_batch(views).to(dev)
            y = torch.from_numpy(train_y[idx]).long().to(dev)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise LearningError(f"training loss became {loss.item()} at epoch {epoch + 1}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.item()))
        row: dict[str, Any] = {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 5)}
        if len(val_x):
            rep = recognition_report(val_y.tolist(), softmax(logits_of(model, val_x, dev)), classes)
            row |= {"val_top1": rep["top1"], "val_macro_f1": rep["macro_f1"]}
            key = (rep["macro_f1"] or 0.0, rep["top1"] or 0.0)
        else:
            key = (-float(np.mean(losses)), 0.0)
        history.append(row)
        if key > best:
            best, bad = key, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                log.info("early stop at epoch %d", epoch + 1)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model = model.eval()
    info: dict[str, Any] = {"history": history, "init": init_desc, "train_seconds": round(time.time() - t0, 1),
                            "device": dev.type, "amp": use_amp, "parameters": count_params(model),
                            "train_items": len(train_x), "val_items": len(val_x)}
    if dev.type == "cuda":
        info["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
    bundle = RecognizerBundle(model, list(classes))
    if len(val_x):
        vl = logits_of(model, val_x, dev)
        if len(val_x) >= cfg.min_val_for_calibration:
            bundle.temperature, bundle.calibrated = fit_temperature(vl, val_y), True
        vp = softmax(vl, bundle.temperature)
        thr = choose_abstention_threshold(vp, val_y.tolist(), target_risk=cfg.target_selective_risk)
        bundle.threshold = float(thr["threshold"])
        info["abstention"] = thr
        info["val"] = recognition_report(val_y.tolist(), vp, classes)
    info["calibration"] = {"calibrated": bundle.calibrated, "temperature": round(bundle.temperature, 4),
                           "basis": (f"temperature fitted on {len(val_x)} validation items" if bundle.calibrated else
                                     f"not calibrated: {len(val_x)} validation items < {cfg.min_val_for_calibration}")}
    bundle.meta = {"arch": cfg.arch, "input_px": cfg.input_px, "config": cfg.to_dict(), "init": init_desc}
    return bundle.to_cpu(), info


def predict(bundle: RecognizerBundle, crops: np.ndarray, *, k: int = 3, mc_samples: int = 8,
            device: str = "auto") -> list[dict[str, Any]]:
    """Per crop: top-k (label, score), entropy, margin, BALD disagreement, abstained, output label."""
    if len(crops) == 0:
        return []
    dev = _device(device)
    model = bundle.model.to(dev)
    probs = softmax(logits_of(model, crops, dev), bundle.temperature)
    mc = np.stack([softmax(logits_of(model, crops, dev, mc=True), bundle.temperature) for _ in range(max(0, mc_samples))]) \
        if mc_samples > 0 else None
    bundle.model = model.cpu()
    out = []
    for i, p in enumerate(probs):
        order = np.argsort(-p, kind="stable")
        ent = float(-(p * np.log(np.clip(p, 1e-12, 1))).sum())
        margin = float(p[order[0]] - (p[order[1]] if len(order) > 1 else 0.0))
        bald = variation = None
        if mc is not None:
            m = mc[:, i, :]
            mean = m.mean(axis=0)
            h_mean = float(-(mean * np.log(np.clip(mean, 1e-12, 1))).sum())
            mean_h = float(np.mean([-(q * np.log(np.clip(q, 1e-12, 1))).sum() for q in m]))
            bald = max(0.0, h_mean - mean_h)
            vote = np.bincount(m.argmax(axis=1), minlength=len(p))
            variation = 1.0 - float(vote.max()) / len(m)
        top1 = float(p[order[0]])
        abstained = top1 < bundle.threshold
        out.append({
            "top_k": [{"label": bundle.classes[j], "score": round(float(p[j]), 6)} for j in order[:k]],
            "probs": p,
            "entropy": round(ent, 6), "margin": round(margin, 6),
            "bald": None if bald is None else round(bald, 6),
            "variation_ratio": None if variation is None else round(variation, 4),
            "abstained": bool(abstained),
            "label": ABSTAINED if abstained else bundle.classes[int(order[0])],
            "score_kind": bundle.score_kind,
            "rejection_method": REJECTION_METHOD,
            "open_set_rejection": False,
        })
    return out


def save_recognizer(bundle: RecognizerBundle, path: Path | str, extra: dict[str, Any]) -> dict[str, Any]:
    meta = {"kind": "recognizer", **bundle.meta, "classes": bundle.classes, "temperature": bundle.temperature,
            "calibrated": bundle.calibrated, "threshold": bundle.threshold, "num_classes": len(bundle.classes), **extra}
    return save_weights(bundle.model, path, meta)


def load_recognizer(path: Path | str, expected_fingerprint: str | None = None) -> RecognizerBundle:
    state, meta = load_weights(path, expected_fingerprint)
    if meta.get("kind") != "recognizer":
        raise LearningError(f"{path} is a {meta.get('kind')!r} file, not a recognizer")
    cfg = meta.get("config", {})
    model = Recognizer(build_encoder(meta["arch"], "random"), int(meta["num_classes"]), float(cfg.get("dropout", 0.3)))
    model.load_state_dict(state)
    return RecognizerBundle(model.eval(), list(meta["classes"]), float(meta["temperature"]), bool(meta["calibrated"]),
                            float(meta["threshold"]), meta)


def bundle_copy(bundle: RecognizerBundle) -> RecognizerBundle:
    """A deep copy (incremental training starts from a copy, never the registered parent object)."""
    import copy

    return RecognizerBundle(copy.deepcopy(bundle.model).cpu(), list(bundle.classes), bundle.temperature,
                            bundle.calibrated, bundle.threshold, dict(bundle.meta))


__all__ = ["ABSTAINED", "REJECTION_METHOD", "Recognizer", "RecognizerBundle", "RecognizerConfig", "bundle_copy", "expand_head", "fit_temperature",
           "load_recognizer", "logits_of", "predict", "save_recognizer", "softmax", "train_recognizer"]
