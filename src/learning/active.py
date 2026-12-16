"""Active learning: choose which unreviewed items a person should look at next, and say why.

    python -m src.learning queue --domain research --task region

Candidates are the items of one task that are **unreviewed**, in the domain, and NOT in a gold test
artifact or any artifact linked to one by a near-duplicate photograph (:func:`gold_closure`).

**Gold isolation.** Gold items are removed from EVERY input before anything is computed: the
candidate pool, the verified items that set the rarity counts, the embeddings used for novelty and
for the diversity pass, and the predictions. Whatever a strategy may use, it never sees a gold
label, a gold embedding or a gold count; the random baseline receives exactly the same (filtered)
inputs as the active strategy. Each candidate gets four signals, each rank-normalised to [0, 1]
within the pool:

* ``uncertainty`` - recogniser: 1 - (top-1 minus top-2 margin), blended with normalised entropy;
  classical region proposal: closeness of the heuristic score to 0.5;
* ``disagreement`` - MC-dropout mutual information (BALD) between stochastic forward passes;
* ``novelty`` - distance in the self-supervised embedding to the nearest VERIFIED item (or, before
  any item is verified, atypicality within the pool) - a sign of a new hand, surface or site;
* ``rarity`` - the predicted class has few verified examples (underrepresented classes first).

The weighted score ranks the pool; a k-center-greedy pass over the embedding then picks a
**diverse** batch from the top candidates, so the queue is not ten copies of one ambiguous sign.
Every selected item carries human-readable reasons with the measured values. A signal that is
unavailable (no model yet, no embedding yet) is reported as unavailable and gets weight 0; it is
never invented. ``strategy="random"`` is the baseline the active strategy is compared against.
"""

from __future__ import annotations

import logging
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import LearningPaths, check_task, domain_marker, sha256_json, utc_now, utc_stamp

log = logging.getLogger(__name__)

QUEUE_FORMAT = "learning-queue-1.0.0"
SIGNALS = ("uncertainty", "disagreement", "novelty", "rarity")


@dataclass(frozen=True)
class ALConfig:
    batch_size: int = 20
    weights: dict[str, float] = field(default_factory=lambda: {"uncertainty": 0.4, "disagreement": 0.2,
                                                               "novelty": 0.25, "rarity": 0.15})
    diversity: bool = True
    candidate_factor: int = 5          # diversity picks from the top batch_size * factor
    include_disputed: bool = False     # disputed items can be re-queued for a further expert
    seed: int = 20261215

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rank01(v: np.ndarray) -> np.ndarray:
    """Rank-normalise to [0, 1] (ties share a rank); a constant vector maps to 0.5."""
    v = np.asarray(v, np.float64)
    if v.size == 0:
        return v
    if np.allclose(v, v[0]):
        return np.full(v.shape, 0.5)
    order = v.argsort(kind="stable")
    ranks = np.empty(v.size)
    ranks[order] = np.arange(v.size)
    # average ties
    _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return (sums / counts)[inv] / max(v.size - 1, 1)


def _pct(x: float) -> str:
    n = round(100 * x)
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} percentile"


@dataclass
class Candidate:
    item_id: str
    artifact_id: str
    prediction: dict[str, Any] | None
    raw: dict[str, float | None] = field(default_factory=dict)
    signal: dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)


def gold_closure(catalog: Any, task: str, extra: set[str] | None = None) -> set[str]:
    """Every artifact that is gold for ``task`` - the cumulative frozen gold set, the synthetic split's
    test artifacts, ``extra`` - and every artifact joined to one by the catalogue's near-duplicate links."""
    from .datasets import gold_artifacts
    from .exposure import DuplicateGraph, latest_graph

    seeds = set(extra or set()) | gold_artifacts(catalog.paths, task) | set(getattr(catalog, "gold_hint", set()))
    graph = DuplicateGraph.of([*latest_graph(catalog.paths).links, *(getattr(catalog, "links", []) or [])])
    return graph.closure(seeds)


def candidates(catalog: Any, task: str, *, gold: set[str], include_disputed: bool = False) -> tuple[list[str], dict[str, int]]:
    """Eligible item ids and what was excluded (and why)."""
    check_task(task)
    ok, excluded = [], {"gold_test": 0, "reviewed": 0, "other_domain": 0}
    for iid, it in sorted(catalog.of_task(task).items()):
        if it.domain != catalog.paths.domain:
            excluded["other_domain"] += 1
            continue
        if it.artifact_id in gold:
            excluded["gold_test"] += 1
            continue
        st = catalog.status[iid].state
        if st == "unreviewed" or (include_disputed and st == "disputed"):
            ok.append(iid)
        else:
            excluded["reviewed"] += 1
    return ok, excluded


def score(cands: list[Candidate], *, task: str, embeddings: dict[str, np.ndarray] | None,
          verified_embeddings: np.ndarray | None, class_counts: dict[str, int], cfg: ALConfig) -> dict[str, bool]:
    """Fill raw values, normalised signals, weighted scores and reasons. Returns signal availability."""
    n = len(cands)
    if n == 0:
        return dict.fromkeys(SIGNALS, False)
    avail = dict.fromkeys(SIGNALS, False)
    unc = np.full(n, np.nan)
    dis = np.full(n, np.nan)
    rar = np.full(n, np.nan)
    for i, c in enumerate(cands):
        p = c.prediction
        if not p:
            continue
        u = p.get("uncertainty", {})
        if p.get("score_kind") == "heuristic_score":
            s = float(p["top_k"][0]["score"]) if p.get("top_k") else 0.5
            unc[i] = 1.0 - abs(2 * s - 1)
            c.raw["heuristic_score"] = s
        elif u.get("margin") is not None:
            k = max(2, len(p.get("top_k", [])))
            ent = float(u.get("entropy") or 0.0) / np.log(k)
            unc[i] = 0.7 * (1 - float(u["margin"])) + 0.3 * min(1.0, ent)
            c.raw["margin"] = float(u["margin"])
            c.raw["entropy"] = float(u.get("entropy") or 0.0)
        if u.get("bald") is not None:
            dis[i] = float(u["bald"])
            c.raw["bald"] = float(u["bald"])
        if task == "glyph" and p.get("top_k"):
            lab = p["top_k"][0]["label"]
            cnt = class_counts.get(lab, 0)
            rar[i] = 1.0 / (1.0 + cnt)
            c.raw["predicted_class_verified_count"] = cnt
    nov = np.full(n, np.nan)
    novelty_basis = ""
    if embeddings:
        have = [i for i, c in enumerate(cands) if c.item_id in embeddings]
        if have:
            E = np.stack([embeddings[cands[i].item_id] for i in have]).astype(np.float32)
            if verified_embeddings is not None and len(verified_embeddings):
                d = 1.0 - (E @ verified_embeddings.T).max(axis=1)
                novelty_basis = "distance to the nearest verified item"
            else:
                k = min(5, len(have) - 1) if len(have) > 1 else 0
                if k:
                    sims = E @ E.T
                    np.fill_diagonal(sims, -np.inf)
                    d = 1.0 - np.sort(sims, axis=1)[:, -k:].mean(axis=1)
                else:
                    d = np.zeros(len(have))
                novelty_basis = "atypicality within the unreviewed pool (nothing verified yet)"
            for j, i in enumerate(have):
                nov[i] = float(d[j])
                cands[i].raw["novelty_distance"] = round(float(d[j]), 4)

    sig = {"uncertainty": unc, "disagreement": dis, "novelty": nov, "rarity": rar}
    norm: dict[str, np.ndarray] = {}
    for name, v in sig.items():
        mask = ~np.isnan(v)
        avail[name] = bool(mask.any())
        out = np.zeros(n)
        if mask.any():
            out[mask] = _rank01(v[mask])
        norm[name] = out
    wsum = sum(cfg.weights.get(s, 0.0) for s in SIGNALS if avail[s]) or 1.0
    for i, c in enumerate(cands):
        c.signal = {s: round(float(norm[s][i]), 4) for s in SIGNALS if avail[s]}
        c.score = round(sum(cfg.weights.get(s, 0.0) * norm[s][i] for s in SIGNALS if avail[s]) / wsum, 6)
        r = []
        if "margin" in c.raw and norm["uncertainty"][i] >= 0.75:
            r.append(f"ambiguous between its top two readings: margin {c.raw['margin']:.2f} ({_pct(1 - norm['uncertainty'][i])} of margins)")
        if "heuristic_score" in c.raw and norm["uncertainty"][i] >= 0.75:
            r.append(f"borderline proposal: heuristic score {c.raw['heuristic_score']:.2f} is near the middle of its range")
        if "bald" in c.raw and norm["disagreement"][i] >= 0.75:
            r.append(f"stochastic passes of the model disagree (mutual information {c.raw['bald']:.3f}, {_pct(norm['disagreement'][i])})")
        if "novelty_distance" in c.raw and norm["novelty"][i] >= 0.75:
            r.append(f"visually novel - {novelty_basis}: {c.raw['novelty_distance']:.3f} ({_pct(norm['novelty'][i])}); possible new hand, surface or site")
        if "predicted_class_verified_count" in c.raw and norm["rarity"][i] >= 0.75:
            r.append(f"predicted sign {(c.prediction or {}).get('top_k', [{}])[0].get('label')!r} has only {c.raw['predicted_class_verified_count']} verified example(s)")
        if not r:
            top = max(c.signal, key=lambda s: c.signal[s]) if c.signal else None
            r.append(f"highest combined priority; strongest signal: {top} ({c.signal[top]:.2f})" if top
                     else "no model or embedding yet: selected to start the labelled set")
        c.reasons = r
    return avail


def _diverse(cands: list[Candidate], embeddings: dict[str, np.ndarray] | None, k: int, factor: int) -> list[Candidate]:
    top = sorted(cands, key=lambda c: (-c.score, c.item_id))[: max(k * factor, k)]
    if not embeddings or not all(c.item_id in embeddings for c in top) or len(top) <= k:
        return top[:k]
    E = np.stack([embeddings[c.item_id] for c in top]).astype(np.float32)
    chosen = [0]
    mind = 1.0 - E @ E[0]
    while len(chosen) < k:
        gain = np.array([top[i].score for i in range(len(top))]) * np.clip(mind, 0, None)
        gain[chosen] = -1
        j = int(gain.argmax())
        if gain[j] <= 0:
            break
        top[j].reasons.append(f"diverse: distance {mind[j]:.3f} from the items already in this batch")
        chosen.append(j)
        mind = np.minimum(mind, 1.0 - E @ E[j])
    if len(chosen) < k:
        rest = [i for i in range(len(top)) if i not in chosen]
        chosen += rest[: k - len(chosen)]
    return [top[i] for i in chosen]


def build_queue(catalog: Any, task: str, *, predictions: dict[str, dict[str, Any]], model: dict[str, Any] | None,
                embeddings: dict[str, np.ndarray] | None = None, gold: set[str] | None = None,
                strategy: str = "active", cfg: ALConfig | None = None) -> dict[str, Any]:
    """A review queue document. ``predictions`` maps item_id -> the prediction record shown with it
    (already in the predictions ledger, or to be appended by the caller)."""
    from .labels import REGION_NEGATIVE

    cfg = cfg or ALConfig()
    if strategy not in ("active", "random"):
        raise ValueError("strategy is 'active' or 'random'")
    gold = gold_closure(catalog, task, set(gold or set()))

    def allowed(iid: str) -> bool:
        it = catalog.items.get(iid)
        return it is not None and it.artifact_id not in gold

    # gold isolation: nothing below may read a gold item's label, embedding, count or prediction
    predictions = {i: p for i, p in predictions.items() if allowed(i)}
    if embeddings:
        embeddings = {i: e for i, e in embeddings.items() if allowed(i)}
    ids, excluded = candidates(catalog, task, gold=gold, include_disputed=cfg.include_disputed)
    cands = [Candidate(i, catalog.items[i].artifact_id, predictions.get(i)) for i in ids]
    verified = [s for s in catalog.status.values() if s.verified and catalog.items[s.item_id].task == task
                and allowed(s.item_id)]
    counts: dict[str, int] = {}
    for s in verified:
        if s.label and s.label != REGION_NEGATIVE:
            counts[s.label] = counts.get(s.label, 0) + 1
    ver_emb = None
    if embeddings:
        vs = [embeddings[s.item_id] for s in verified if s.item_id in embeddings]
        ver_emb = np.stack(vs).astype(np.float32) if vs else None
    if strategy == "active":
        avail = score(cands, task=task, embeddings=embeddings, verified_embeddings=ver_emb, class_counts=counts, cfg=cfg)
        picked = _diverse(cands, embeddings, cfg.batch_size, cfg.candidate_factor) if cfg.diversity else \
            sorted(cands, key=lambda c: (-c.score, c.item_id))[: cfg.batch_size]
    else:
        avail = dict.fromkeys(SIGNALS, False)
        rnd = random.Random(cfg.seed)
        picked = rnd.sample(cands, min(cfg.batch_size, len(cands)))
        for c in picked:
            c.reasons = ["random baseline selection (comparison strategy)"]
    entries = [{"rank": r + 1, "item_id": c.item_id, "artifact_id": c.artifact_id, "score": c.score,
                "signals": c.signal, "measured": c.raw, "reasons": c.reasons,
                "prediction_id": (c.prediction or {}).get("prediction_id")} for r, c in enumerate(picked)]
    return {
        "format": QUEUE_FORMAT, "task": task, "strategy": strategy, **domain_marker(catalog.paths.domain),
        "created_utc": utc_now(), "model": model, "config": cfg.to_dict(),
        "signals_available": avail, "pool_size": len(ids), "excluded": excluded,
        "gold_artifacts_excluded": len(gold), "gold_isolation": "gold items removed from pool, rarity counts, "
        "embeddings (novelty, diversity) and predictions before scoring", "pool_fingerprint": sha256_json(sorted(ids)),
        "verified_counts": counts, "entries": entries,
        "statement": "A queue orders items for human review. Its scores are priorities, not readings or evidence.",
    }


def save_queue(paths: LearningPaths, queue: dict[str, Any]) -> Path:
    import json

    paths.queues.mkdir(parents=True, exist_ok=True)
    p = paths.queues / f"queue_{queue['task']}_{utc_stamp()}_{queue['strategy']}.json"
    k = 1
    while p.exists():
        k += 1
        p = paths.queues / f"queue_{queue['task']}_{utc_stamp()}_{queue['strategy']}_{k}.json"
    p.write_text(json.dumps(queue, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    from .manifests import record_queue

    record_queue(paths, p, schema=QUEUE_FORMAT)       # path, SHA-256, size, sources -> queue_manifests.jsonl
    return p


def latest_queue(paths: LearningPaths, task: str) -> dict[str, Any] | None:
    import json

    if not paths.queues.exists():
        return None
    qs = sorted(paths.queues.glob(f"queue_{task}_*.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(qs[-1].read_text(encoding="utf-8")) if qs else None


__all__ = ["QUEUE_FORMAT", "SIGNALS", "ALConfig", "Candidate", "build_queue", "candidates", "gold_closure", "latest_queue",
           "save_queue", "score"]
