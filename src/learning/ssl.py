"""Self-supervised visual representation learning (SimCLR) on UNLABELLED crops.

    python -m src.learning ssl --domain research     # photo patches from eligible photographs
    python -m src.learning ssl --domain synthetic    # synthetic glyph crops, labels never read

What it learns: an encoder that maps two conservatively augmented views of the same patch close
together and different patches apart - engraved strokes, surface texture, curvature, erosion,
lighting. What it does NOT learn: any sign, reading or meaning. Its output is a representation used
to initialise the recogniser and to measure novelty / diversity for active learning, never a label.

**Eligible images (research)** - recorded in a manifest with SHA-256 and licence for every run:
research records whose licence makes them research-usable and whose file still matches its
SHA-256; artifacts in ANY frozen gold test set AND their near-duplicates (the shared graph of
:mod:`src.learning.exposure`) are excluded; the supporting images (out-of-region
pottery, rock inscriptions) are included only with ``include_supporting=True`` and are flagged.

**Patches**: each eligible photograph is held once at ``work_side`` px; a patch is a random square
(``patch_frac`` of the short side). Half of the patches (``stroke_bias``) are centred on stroke-like
pixels from the classical black-hat map so incised areas are represented, not only plain slip.

Training: NT-Xent loss, AdamW + cosine schedule, mixed precision on CUDA, ``last.pt`` checkpoint
every epoch, peak GPU memory recorded per epoch, CPU fallback. **Resume:** every run has its own
directory (``ssl_<UTC stamp>``). An interrupted run is continued by naming that directory
(``python -m src.learning ssl --resume models/learning/ssl/ssl_...``): training restarts from the
last completed epoch if the configuration is identical; a finished run (``encoder.pt`` present) or a
different configuration is refused. Without ``--resume`` a new directory is always started.

**Provenance:** the encoder's metadata records its ``data_domain`` (``real_archaeological`` or
``synthetic``) and its ``exposure`` (every image and artifact id its patches came from), so a model
it initialises inherits what it has seen.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import LearningError, LearningPaths, domain_marker, sha256_json, utc_now, utc_stamp
from .augment import AugmentConfig, augment, to_tensor_batch
from .encoder import build_encoder, count_params, feature_dim, save_weights

log = logging.getLogger(__name__)

SSL_FORMAT = "ssl-run-1.0.0"


@dataclass(frozen=True)
class SSLConfig:
    arch: str = "small_cnn"
    init: str = "random"
    input_px: int = 64
    epochs: int = 20
    steps_per_epoch: int = 40
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    temperature: float = 0.2
    projection_dim: int = 128
    seed: int = 20261215
    device: str = "auto"
    amp: bool = True
    # photo-patch pool (research)
    work_side: int = 1024
    patch_frac: tuple[float, float] = (0.06, 0.22)
    stroke_bias: float = 0.5
    include_supporting: bool = False
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["augment"] = self.augment.to_dict()
        return d


# --------------------------------------------------------------------------- #
# Eligible images and pools
# --------------------------------------------------------------------------- #


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eligibility_manifest(paths: LearningPaths, *, include_supporting: bool = False) -> list[dict[str, Any]]:
    """Every research / supporting photograph with ``included`` and the reason (research domain)."""
    from src.dataset.convert import read_jsonl
    from src.dataset.schema import RESEARCH_DATA_ROOT, RESEARCH_RECORDS_PATH, ROOT

    from .exposure import ExposureResolver, effective_graph

    graph = effective_graph(paths)          # computed links + every link already recorded
    gold = set().union(*(ExposureResolver(paths, t, graph).gold_closure() for t in ("glyph", "region")))
    rows: list[dict[str, Any]] = []
    records = read_jsonl(RESEARCH_RECORDS_PATH) if RESEARCH_RECORDS_PATH.exists() else []
    for r in records:
        p = RESEARCH_DATA_ROOT / r["image_path"]
        row = {"image_id": r["image_id"], "artifact_id": r["artifact_id"], "sha256": r["image_sha256"],
               "path": p.relative_to(ROOT).as_posix(), "license": r.get("license"), "scope": "research"}
        if r.get("research_usable") != "yes":
            row |= {"included": False, "reason": "licence does not allow research use"}
        elif not p.is_file():
            row |= {"included": False, "reason": "file missing"}
        elif _sha256(p) != r["image_sha256"]:
            row |= {"included": False, "reason": "file does not match its recorded SHA-256"}
        elif r["artifact_id"] in gold:
            row |= {"included": False, "reason": "artifact is gold, or a near-duplicate of a gold artifact "
                                                 f"(graph {graph.fingerprint[:12]})"}
        else:
            row |= {"included": True, "reason": "eligible"}
        rows.append(row)
    known = {r["image_id"] for r in records}
    prov = ROOT / "data" / "metadata" / "acquisition" / "provenance.jsonl"
    for e in (read_jsonl(prov) if prov.exists() else []):
        if e["image_id"] in known:
            continue
        p = ROOT / e["local_path"]
        row = {"image_id": e["image_id"], "artifact_id": e.get("artifact_group_id", e["image_id"]), "sha256": e["image_sha256"],
               "path": e["local_path"], "license": e.get("license"), "scope": "supporting"}
        if not include_supporting:
            row |= {"included": False, "reason": "supporting image (not Tamil Nadu pottery research data); off by default"}
        elif e.get("research_usable") != "yes":
            row |= {"included": False, "reason": "licence does not allow research use"}
        elif not p.is_file() or _sha256(p) != e["image_sha256"]:
            row |= {"included": False, "reason": "file missing or does not match its SHA-256"}
        else:
            row |= {"included": True, "reason": "eligible supporting image (flagged)"}
        rows.append(row)
    return rows


class PhotoPatchPool:
    """Random square patches from photographs held in memory at ``work_side`` px."""

    def __init__(self, files: list[Path], cfg: SSLConfig) -> None:
        from src.detection.proposals import ProposalConfig, stroke_map
        from src.preprocessing.variants import load_working_gray

        if not files:
            raise LearningError("no eligible photographs for self-supervised learning")
        self.cfg = cfg
        self.images: list[np.ndarray] = []
        self.stroke_px: list[np.ndarray] = []
        for f in files:
            g, _, _ = load_working_gray(f, cfg.work_side)
            self.images.append(g)
            _, mask = stroke_map(g, ProposalConfig(max_side=cfg.work_side))
            ys, xs = np.nonzero(mask)
            self.stroke_px.append(np.column_stack([xs, ys]) if len(xs) else np.zeros((0, 2), np.int64))
        self.weights = np.asarray([g.size for g in self.images], np.float64)
        self.weights /= self.weights.sum()

    def __len__(self) -> int:
        return len(self.images)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        i = int(rng.choice(len(self.images), p=self.weights))
        g = self.images[i]
        H, W = g.shape
        side = int(max(16, min(H, W) * rng.uniform(*self.cfg.patch_frac)))
        sp = self.stroke_px[i]
        if len(sp) and rng.random() < self.cfg.stroke_bias:
            cx, cy = sp[int(rng.integers(len(sp)))]
        else:
            cx, cy = rng.integers(0, W), rng.integers(0, H)
        x0 = int(np.clip(cx - side // 2, 0, max(0, W - side)))
        y0 = int(np.clip(cy - side // 2, 0, max(0, H - side)))
        return g[y0:y0 + side, x0:x0 + side]


class CropPool:
    """Fixed crops (e.g. glyph crops). Any labels the caller has are not given to this pool."""

    def __init__(self, crops: np.ndarray) -> None:
        if len(crops) == 0:
            raise LearningError("no crops for self-supervised learning")
        self.crops = crops

    def __len__(self) -> int:
        return len(self.crops)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return self.crops[int(rng.integers(len(self.crops)))]


# --------------------------------------------------------------------------- #
# Model and loss
# --------------------------------------------------------------------------- #


class SimCLR(nn.Module):
    def __init__(self, encoder: nn.Module, projection_dim: int = 128) -> None:
        super().__init__()
        self.encoder = encoder
        d = feature_dim(encoder)
        self.projector = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, projection_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(x))


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalised-temperature cross entropy over 2N views (each view's positive is its pair)."""
    z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / temperature
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def resolve_device(requested: str) -> torch.device:
    from src.training.runtime import select_device

    return torch.device(select_device(requested).device)


def _batch(pool: Any, n: int, px: int, rng: np.random.Generator, aug: AugmentConfig) -> tuple[torch.Tensor, torch.Tensor]:
    a = np.empty((n, px, px), np.uint8)
    b = np.empty((n, px, px), np.uint8)
    for k in range(n):
        patch = pool.sample(rng)
        a[k] = augment(patch, px, rng, aug)
        b[k] = augment(patch, px, rng, aug)
    return to_tensor_batch(a), to_tensor_batch(b)


@dataclass
class SSLResult:
    encoder_path: Path
    run_path: Path
    meta: dict[str, Any]
    history: list[dict[str, Any]]


def train_ssl(pool: Any, cfg: SSLConfig, out_dir: Path | str, *, run_info: dict[str, Any] | None = None,
              resume: bool = True) -> SSLResult:
    """Train an encoder on ``pool`` (``sample(rng) -> uint8 patch``). Writes ``last.pt`` every
    epoch, ``encoder.pt`` and ``run.json`` at the end. With ``resume`` an existing ``last.pt`` of the
    same configuration in ``out_dir`` is continued; ``run_info`` may carry ``data_domain`` and
    ``exposure`` (recorded in the encoder's metadata)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = dict(run_info or {})
    dev = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    encoder = build_encoder(cfg.arch, cfg.init)
    model = SimCLR(encoder, cfg.projection_dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * cfg.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history: list[dict[str, Any]] = []
    start = 0
    resumed_from = None
    last = out_dir / "last.pt"
    if resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=True)
        if ck.get("config") == cfg.to_dict():
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            rng.bit_generator.state = ck["rng"]
            history, start = ck["history"], ck["epoch"]
            resumed_from = start
            log.info("resuming SSL from epoch %d", start)
        else:
            log.warning("%s was written with another configuration; starting afresh", last)
    t0 = time.time()
    for epoch in range(start, cfg.epochs):
        model.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        losses = []
        te = time.time()
        for _ in range(cfg.steps_per_epoch):
            x1, x2 = _batch(pool, cfg.batch_size, cfg.input_px, rng, cfg.augment)
            x1, x2 = x1.to(dev, non_blocking=True), x2.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                loss = nt_xent(model(x1), model(x2), cfg.temperature)
            if not torch.isfinite(loss):
                raise LearningError(f"SSL loss became {loss.item()} at epoch {epoch + 1}; lower the learning rate")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(float(loss.item()))
        row = {"epoch": epoch + 1, "loss": round(float(np.mean(losses)), 5), "seconds": round(time.time() - te, 2),
               "lr": round(float(sched.get_last_lr()[0]), 8)}
        if dev.type == "cuda":
            row["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
        history.append(row)
        log.info("SSL epoch %d/%d loss %.4f (%.1fs)", epoch + 1, cfg.epochs, row["loss"], row["seconds"])
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "rng": rng.bit_generator.state, "history": history,
                    "epoch": epoch + 1, "config": cfg.to_dict()}, last)
    from src.training.runtime import environment, git_commit

    meta = {"kind": "ssl_encoder", "data_domain": info.get("data_domain", "unknown"), "exposure": info.get("exposure"),
            "resumed_from_epoch": resumed_from, "arch": cfg.arch, "init_requested": cfg.init,
            "init_used": getattr(encoder, "init_used", "random"), "feature_dim": feature_dim(encoder),
            "parameters": count_params(encoder), "input_px": cfg.input_px, "config": cfg.to_dict(),
            "device": dev.type, "amp": use_amp, "train_seconds": round(time.time() - t0, 1), "created_utc": utc_now()}
    meta = save_weights(model.encoder, out_dir / "encoder.pt", meta)
    run = {"format": SSL_FORMAT, **info, "encoder": meta, "history": history,
           "environment": environment(), "git": git_commit(),
           "statement": "Self-supervised visual representation only: it encodes no sign, reading or meaning."}
    (out_dir / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return SSLResult(out_dir / "encoder.pt", out_dir / "run.json", meta, history)


# --------------------------------------------------------------------------- #
# Embeddings
# --------------------------------------------------------------------------- #


@torch.no_grad()
def embed(encoder: nn.Module, crops: np.ndarray, *, device: str = "auto", batch: int = 256) -> np.ndarray:
    """L2-normalised features of ``(N, S, S)`` uint8 crops (no augmentation)."""
    dev = resolve_device(device)
    encoder = encoder.to(dev).eval()
    out = []
    for i in range(0, len(crops), batch):
        x = to_tensor_batch(crops[i:i + batch]).to(dev)
        out.append(F.normalize(encoder(x).float(), dim=1).cpu().numpy())
    d = feature_dim(encoder)
    return np.concatenate(out) if out else np.zeros((0, d), np.float32)


def save_embeddings(paths: LearningPaths, name: str, ids: list[str], emb: np.ndarray, meta: dict[str, Any]) -> Path:
    paths.embeddings.mkdir(parents=True, exist_ok=True)
    p = paths.embeddings / f"{name}.npz"
    doc = {**meta, **domain_marker(paths.domain), "n": len(ids), "ids_sha256": sha256_json(ids), "created_utc": utc_now()}
    np.savez_compressed(p, ids=np.asarray(ids), embeddings=emb.astype(np.float16), meta=np.asarray(json.dumps(doc)))
    return p


def load_embeddings(path: Path | str) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as z:
        ids = [str(x) for x in z["ids"]]
        meta = json.loads(str(z["meta"]))
        if sha256_json(ids) != meta.get("ids_sha256"):
            raise LearningError(f"{path}: ids do not match the recorded digest")
        return ids, z["embeddings"].astype(np.float32), meta


def ssl_run_dir(paths: LearningPaths, tag: str = "") -> Path:
    return paths.ssl / f"ssl_{utc_stamp()}{('_' + tag) if tag else ''}"


def resume_run_dir(paths: LearningPaths, run_dir: Path | str, cfg: SSLConfig) -> Path:
    """Validate an interrupted run directory for ``--resume`` (inside this domain's ssl/ folder,
    has ``last.pt`` of the same configuration, not finished)."""
    d = Path(run_dir)
    if not d.is_absolute():
        from src.dataset.schema import ROOT

        d = ROOT / d
    try:
        d.resolve().relative_to(paths.ssl.resolve())
    except ValueError:
        raise LearningError(f"{run_dir} is not an SSL run of the {paths.domain} domain ({paths.ssl})") from None
    last = d / "last.pt"
    if (d / "encoder.pt").exists():
        raise LearningError(f"{d.name} already finished (encoder.pt exists); nothing to resume")
    if not last.exists():
        raise LearningError(f"{d.name} has no last.pt checkpoint to resume from")
    ck = torch.load(last, map_location="cpu", weights_only=True)
    if ck.get("config") != cfg.to_dict():
        raise LearningError(f"{d.name} was started with another configuration; resume with the same options")
    return d


def manifest_exposure(manifest: list[dict[str, Any]]) -> dict[str, Any]:
    """The exposure (image and artifact ids) of the INCLUDED rows of an eligibility manifest."""
    inc = [m for m in manifest if m.get("included")]
    return {"image_ids": sorted({m["image_id"] for m in inc}), "artifact_ids": sorted({m["artifact_id"] for m in inc}),
            "dataset_version": None, "dataset_fingerprint": None, "partitions_seen": ["unlabelled_photographs"],
            "scopes": sorted({m.get("scope", "research") for m in inc})}


def research_photo_pool(paths: LearningPaths, cfg: SSLConfig) -> tuple[PhotoPatchPool, list[dict[str, Any]]]:
    from src.dataset.schema import ROOT

    manifest = eligibility_manifest(paths, include_supporting=cfg.include_supporting)
    files = [ROOT / m["path"] for m in manifest if m["included"]]
    return PhotoPatchPool(files, cfg), manifest


def stroke_density(patch: np.ndarray) -> float:
    """Fraction of stroke-like pixels (black-hat) in a patch: a cheap descriptor for reports."""
    k = max(3, (min(patch.shape) // 12) | 1)
    bh = cv2.morphologyEx(patch, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return float((bh > max(12.0, bh.mean() + 2 * bh.std())).mean())


__all__ = [
    "SSL_FORMAT",
    "CropPool",
    "PhotoPatchPool",
    "SSLConfig",
    "SSLResult",
    "SimCLR",
    "eligibility_manifest",
    "embed",
    "load_embeddings",
    "manifest_exposure",
    "nt_xent",
    "research_photo_pool",
    "resume_run_dir",
    "save_embeddings",
    "ssl_run_dir",
    "train_ssl",
]
