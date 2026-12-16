"""SYNTHETIC experiments that exercise the whole hybrid-learning machinery end to end.

    python -m src.learning experiments        # writes models/synthetic/learning/experiments/<stamp>/

    SYNTHETIC — NOT ARCHAEOLOGICAL EVIDENCE.  The "expert" is a simulated oracle that reads the
    generator's ground truth. These numbers measure the software (does SSL help at low label
    counts, does active selection beat random, does replay prevent forgetting); they say nothing
    about Tamil-Brahmi recognition on real sherds.

Experiments (every arm in its own learning root, gold test = the synthetic split's TEST partition,
frozen before anything is trained; model selection on VALIDATION only):

A. **SSL vs no SSL** - a SimCLR encoder trained on the unlabelled train+val glyph crops (labels never
   read); recognisers with a random encoder vs the SSL encoder at k labelled crops per class
   (several seeds); gold-test top-1 / top-3 / macro-F1 / ECE.
B. **Active vs random selection** - the real loop: oracle reviews -> dataset version -> train ->
   register -> predict the pool -> queue (active or random) -> oracle reviews ... Gold-test accuracy
   against the number of verified labels.
C. **Incremental learning** - version 1 on ten sign classes (promoted); version 2 adds six new
   classes and is trained three ways: ``naive`` (new items only), ``replay`` (new + replay buffer),
   ``from_scratch`` (all data). The gate decides on VALIDATION; old-class / new-class accuracy is then
   reported on the gold test. Ends with a rollback drill.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from . import SIMULATION_NOTE, SYNTHETIC_LEARNING_DIR, LearningPaths, utc_now, utc_stamp
from .active import ALConfig, build_queue
from .catalog import Catalog, load_catalog, synthetic_source
from .datasets import build_snapshot, freeze_gold_test, save_snapshot
from .incremental import CropCache, GateConfig, train_version, verify_evaluation
from .items import crops
from .ledger import ORACLE_ROLE, PredictionLedger, ReviewLedger, make_prediction, make_review
from .metrics import recognition_report
from .recognition import RecognizerConfig, predict, train_recognizer
from .registry import Registry
from .ssl import CropPool, SSLConfig, embed, train_ssl

log = logging.getLogger(__name__)

ORACLE_ID = "synthetic_oracle"

#: What each experiment's numbers are and are not (stored in every report, shown with the results).
DISCLOSURE_A = ("Labels per class counts TRAINING labels only. Every arm also uses the full labelled synthetic "
                "VALIDATION split (see val_items) for checkpoint selection (best epoch), temperature fitting and the "
                "abstention threshold, so the low-label rows are not 'k labels in total'. Gold-test numbers are "
                "measured once on the held-out test split, but model selection depended on labelled validation "
                "data; this is not an independent few-label result. Three seeds; std over seeds is reported.")
DISCLOSURE_B = ("EXPLORATORY: one run per strategy (a single seed), no variance estimate. Differences between the "
                "curves may be within run-to-run noise; do not generalise without repeated-seed runs. Both strategies "
                "receive identical inputs with every gold item removed (pool, rarity counts, embeddings, "
                "predictions); only the selection rule differs. Validation items count toward the label budget.")
DISCLOSURE_C = ("EXPLORATORY: one seed per strategy, no variance estimate. 'Replay matches from-scratch' or similar "
                "statements are not supported without repeated-seed runs. The gate decided on validation only; the "
                "gold-test columns are reported, never used to decide.")
EXPERIMENTS_DIR = SYNTHETIC_LEARNING_DIR / "experiments"


def _marker() -> dict[str, Any]:
    from src.synthetic import MARKER

    return {"marker": MARKER, "note": SIMULATION_NOTE, "dataset_type": "synthetic"}


def arm_paths(exp_dir: Path, arm: str) -> LearningPaths:
    paths = LearningPaths.for_domain("synthetic", exp_dir / arm)
    return paths


def setup_arm(exp_dir: Path, arm: str) -> tuple[LearningPaths, Catalog]:
    paths = arm_paths(exp_dir, arm)
    src = synthetic_source()
    cat = load_catalog(paths)
    if not paths.gold_test.exists():
        freeze_gold_test(paths, "glyph", cat.gold_hint, frozen_by=f"synthetic_split_manifest:{src.manifest_digest[:12]}",
                         reason="the synthetic split manifest's test partition", source="synthetic_split_manifest")
        # A gold test set is expert-labelled hold-out data: the oracle labels it once, up front. These
        # labels land only in the gold_test partition; they are never trained on or selected.
        oracle_reviews(paths, cat, sorted(i for i, it in cat.items.items() if it.artifact_id in cat.gold_hint))
        cat = load_catalog(paths)
    return paths, cat


def oracle_reviews(paths: LearningPaths, cat: Catalog, item_ids: list[str],
                   predictions: dict[str, dict[str, Any]] | None = None) -> int:
    """The simulated expert: accept a correct top-1, correct a wrong one, label an unpredicted item."""
    predictions = predictions or {}
    recs = []
    for iid in item_ids:
        it = cat.items[iid]
        p = predictions.get(iid)
        if p and p["top_k"][0]["label"] == it.oracle_label:
            recs.append(make_review(it, "accepted", reviewer_id=ORACLE_ID, role=ORACLE_ROLE, prediction=p,
                                    notes="simulated oracle (generator ground truth)"))
        else:
            recs.append(make_review(it, "corrected", reviewer_id=ORACLE_ID, role=ORACLE_ROLE, prediction=p,
                                    label=it.oracle_label, notes="simulated oracle (generator ground truth)"))
    by_id = {p["prediction_id"]: p for p in predictions.values()}
    return ReviewLedger(paths).append_many(recs, items=cat.items, predictions=by_id)


def snapshot(paths: LearningPaths, cat: Catalog, note: str) -> dict[str, Any]:
    cat2 = load_catalog(paths)
    snap = build_snapshot(paths, "glyph", cat2.items, cat2.status, override=cat2.override, note=note)
    save_snapshot(paths, snap)
    return snap


def _pool_ids(cat: Catalog) -> list[str]:
    gold = cat.gold_hint
    return sorted(i for i, it in cat.items.items() if it.artifact_id not in gold)


def _per_class_items(cat: Catalog, ids: list[str], k: int, rng: np.random.Generator, classes: list[str] | None = None) -> list[str]:
    by: dict[str, list[str]] = {}
    for i in ids:
        lab = cat.items[i].oracle_label or ""
        if classes is None or lab in classes:
            by.setdefault(lab, []).append(i)
    out = []
    for lab in sorted(by):
        lst = sorted(by[lab])
        out += [lst[j] for j in rng.permutation(len(lst))[:k]]
    return out


# --------------------------------------------------------------------------- #
# A. SSL vs no SSL
# --------------------------------------------------------------------------- #


def experiment_ssl(exp_dir: Path, *, budgets: tuple[int, ...] = (1, 3, 10), seeds: tuple[int, ...] = (1, 2, 3),
                   ssl_cfg: SSLConfig | None = None, rcfg: RecognizerConfig | None = None) -> dict[str, Any]:
    src = synthetic_source()
    gold = {a for a, p in src.partitions.items() if p == "test"}
    pool = [i for i in src.items if i.artifact_id not in gold]
    tr = [i for i in pool if src.partitions[i.artifact_id] == "train"]
    va = [i for i in pool if src.partitions[i.artifact_id] == "val"]
    te = [i for i in src.items if i.artifact_id in gold]
    classes = sorted({i.oracle_label for i in src.items if i.oracle_label})
    t0 = time.time()
    px = (rcfg or RecognizerConfig()).input_px
    X = {"pool": crops(pool, px), "train": crops(tr, px), "val": crops(va, px), "test": crops(te, px)}
    ys = {k: np.asarray([classes.index(str(i.oracle_label)) for i in v], np.int64)
          for k, v in (("train", tr), ("val", va), ("test", te))}
    ssl_cfg = ssl_cfg or SSLConfig(epochs=25, steps_per_epoch=40, batch_size=256)
    res = train_ssl(CropPool(X["pool"]), ssl_cfg, exp_dir / "ssl_encoder",
                    run_info={**_marker(), "pool": "synthetic train+val glyph crops (labels not read)",
                              "items": len(pool), "data_domain": "synthetic",
                              "exposure": {"image_ids": sorted({i.image_id for i in pool}),
                                           "artifact_ids": sorted({i.artifact_id for i in pool}),
                                           "dataset_version": None, "dataset_fingerprint": None,
                                           "partitions_seen": ["train", "val"]}})
    from .encoder import load_encoder

    enc, _ = load_encoder(res.encoder_path)
    rcfg = rcfg or RecognizerConfig(epochs=30, steps_per_epoch=20)
    rows = []
    for k in budgets:
        for seed in seeds:
            rng = np.random.default_rng(seed)
            chosen: list[int] = []
            for c in range(len(classes)):
                cand = np.nonzero(ys["train"] == c)[0]
                chosen += [int(v) for v in rng.permutation(cand)[:k]]
            idx = np.asarray(sorted(chosen))
            for arm, state in (("random_init", None), ("ssl_init", enc.state_dict())):
                b, info = train_recognizer(X["train"][idx], ys["train"][idx], X["val"], ys["val"], classes,
                                           replace(rcfg, seed=seed), encoder_state=state)
                p = np.stack([np.asarray(r["probs"]) for r in predict(b, X["test"], mc_samples=0)])
                rep = recognition_report(ys["test"].tolist(), p, classes)
                rows.append({"labels_per_class": k, "labelled_items": len(idx), "seed": seed, "arm": arm,
                             "gold_top1": rep["top1"], "gold_top3": rep["top3"], "gold_macro_f1": rep["macro_f1"],
                             "gold_ece": rep["ece"], "train_seconds": info["train_seconds"]})
                log.info("A k=%d seed=%d %s: top1 %.3f", k, seed, arm, rep["top1"])
    summary = []
    for k in budgets:
        for arm in ("random_init", "ssl_init"):
            v = [r["gold_top1"] for r in rows if r["labels_per_class"] == k and r["arm"] == arm]
            f = [r["gold_macro_f1"] for r in rows if r["labels_per_class"] == k and r["arm"] == arm]
            summary.append({"labels_per_class": k, "arm": arm, "gold_top1_mean": round(float(np.mean(v)), 4),
                            "gold_top1_std": round(float(np.std(v)), 4), "gold_macro_f1_mean": round(float(np.mean(f)), 4),
                            "seeds": len(v)})
    return {"experiment": "A_ssl_vs_baseline", **_marker(), "ssl": {"history": res.history, "encoder": res.meta},
            "gold_items": len(te), "val_items": len(va), "rows": rows, "summary": summary,
            "disclosure": DISCLOSURE_A, "seeds": list(seeds), "seconds": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- #
# B. Active vs random
# --------------------------------------------------------------------------- #


def experiment_active(exp_dir: Path, *, rounds: int = 6, batch: int = 32, seed_per_class: int = 1,
                      ssl_encoder: Path | None = None, rcfg: RecognizerConfig | None = None) -> dict[str, Any]:
    t0 = time.time()
    rcfg = rcfg or RecognizerConfig(epochs=30, steps_per_epoch=20)
    out: dict[str, Any] = {"experiment": "B_active_vs_random", **_marker(), "curves": {}}
    for strategy in ("active", "random"):
        paths, cat = setup_arm(exp_dir, f"B_{strategy}")
        pool = _pool_ids(cat)
        cache = CropCache(cat.items, rcfg.input_px)
        emb = None
        if ssl_encoder:
            from .encoder import load_encoder

            enc, _ = load_encoder(ssl_encoder)
            E = embed(enc, cache.batch([{"item_id": i} for i in pool]))
            emb = {i: E[j] for j, i in enumerate(pool)}
        rng = np.random.default_rng(7)
        oracle_reviews(paths, cat, _per_class_items(cat, pool, seed_per_class, rng))
        curve = []
        for r in range(rounds + 1):
            snap = snapshot(paths, cat, f"{strategy} round {r}")
            res = train_version(paths, cat.items, "glyph", snapshot=snap, strategy="from_scratch", rcfg=rcfg,
                                gcfg=GateConfig(min_val_items=0), ssl_encoder=ssl_encoder, cache=cache)
            if res["status"] != "registered":
                raise RuntimeError(res)
            m = Registry(paths).get(res["version_id"])["metrics"]
            n_lab = sum(1 for e in snap["items"] if e["partition"] != "gold_test")   # the annotation budget
            curve.append({"round": r, "verified_labels": n_lab, "train_items": sum(snap["counts"]["train"].values()),
                          "gold_top1": m["gold_test"].get("top1"), "gold_macro_f1": m["gold_test"].get("macro_f1"),
                          "val_items": m["val"].get("n")})
            log.info("B %s round %d: %d labels, gold top1 %s", strategy, r, n_lab, m["gold_test"].get("top1"))
            if r == rounds:
                break
            cat = load_catalog(paths)
            unrev = [i for i in pool if cat.status[i].state == "unreviewed"]
            # both arms get the same model outputs (MC-dropout included); only the selection rule differs
            preds_raw = predict(res["bundle"], cache.batch([{"item_id": i} for i in unrev]), mc_samples=8)
            model = {"version_id": res["version_id"], "kind": "recognizer"}
            pred_recs = {i: make_prediction(cat.items[i], model=model, top_k=p["top_k"], score_kind=p["score_kind"],
                                            uncertainty={"entropy": p["entropy"], "margin": p["margin"], "bald": p["bald"]},
                                            abstained=p["abstained"])
                         for i, p in zip(unrev, preds_raw)}
            q = build_queue(cat, "glyph", predictions=pred_recs, model=model, embeddings=emb, strategy=strategy,
                            cfg=ALConfig(batch_size=batch, seed=1000 + r))
            chosen = [e["item_id"] for e in q["entries"]]
            PredictionLedger(paths).append_many([pred_recs[i] for i in chosen])
            oracle_reviews(paths, cat, chosen, {i: pred_recs[i] for i in chosen})
        out["curves"][strategy] = curve
    a, b = out["curves"]["active"], out["curves"]["random"]
    out["comparison"] = [{"round": x["round"], "verified_labels": x["verified_labels"], "active_gold_top1": x["gold_top1"],
                          "random_gold_top1": y["gold_top1"],
                          "delta": round((x["gold_top1"] or 0) - (y["gold_top1"] or 0), 4)} for x, y in zip(a, b)]
    out["annotation_hours"] = ("not measurable here: a simulated oracle takes no time. Real reviews record "
                               "seconds_spent, from which performance-per-annotation-hour is computed.")
    out["disclosure"] = DISCLOSURE_B
    out["exploratory"] = True
    out["seconds"] = round(time.time() - t0, 1)
    return out


def class_accuracy(report: dict[str, Any], classes: list[str]) -> float | None:
    """Accuracy over the items whose TRUE class is in ``classes`` (support-weighted recall)."""
    pc = report.get("per_class") or {}
    rec = [(pc[c]["recall"], pc[c]["support"]) for c in classes if c in pc and pc[c]["recall"] is not None]
    tot = sum(s for _, s in rec)
    return round(sum(r * s for r, s in rec) / tot, 4) if tot else None


# --------------------------------------------------------------------------- #
# C. Incremental: naive vs replay vs from scratch
# --------------------------------------------------------------------------- #


def experiment_incremental(exp_dir: Path, *, per_class: int = 40, rcfg: RecognizerConfig | None = None,
                           gcfg: GateConfig | None = None) -> dict[str, Any]:
    t0 = time.time()
    rcfg = rcfg or RecognizerConfig(epochs=25, steps_per_epoch=25)
    gcfg = gcfg or GateConfig()
    out: dict[str, Any] = {"experiment": "C_incremental", **_marker(), "arms": {}}
    for strategy in ("naive", "replay", "from_scratch"):
        paths, cat = setup_arm(exp_dir, f"C_{strategy}")
        classes = sorted({it.oracle_label for it in cat.items.values() if it.oracle_label})
        old, new = classes[:10], classes[10:]
        pool = _pool_ids(cat)
        cache = CropCache(cat.items, rcfg.input_px)
        rng = np.random.default_rng(11)
        oracle_reviews(paths, cat, _per_class_items(cat, pool, per_class, rng, old))
        v1 = train_version(paths, cat.items, "glyph", snapshot=snapshot(paths, cat, "phase 1: ten classes"),
                           strategy="from_scratch", rcfg=rcfg, gcfg=gcfg, cache=cache)
        reg = Registry(paths)
        if not v1["gate"]["passed"]:
            reg.reject(v1["version_id"], by="validation_gate", reasons=v1["gate"]["reasons"])
            out["arms"][strategy] = {"v1": v1["version_id"], "decision": "phase-1 model rejected by its gate",
                                     "gate": v1["gate"]}
            continue
        verify_evaluation(paths, cat.items, v1["version_id"], by="synthetic_simulation", cache=cache)
        reg.promote(v1["version_id"], approver="synthetic_simulation", note="phase 1 baseline")
        cat = load_catalog(paths)
        oracle_reviews(paths, cat, _per_class_items(cat, [i for i in pool if cat.status[i].state == "unreviewed"],
                                                    per_class, rng, new))
        snap2 = snapshot(paths, cat, "phase 2: six new classes")
        v2 = train_version(paths, cat.items, "glyph", snapshot=snap2, strategy=strategy, rcfg=rcfg, gcfg=gcfg,
                           cache=cache, replay_ratio=1.0, per_artifact_cap=3)
        ev = reg.get(v2["version_id"])
        gold = ev["metrics"]["gold_test"]

        v1_gold = reg.get(v1["version_id"])["metrics"]["gold_test"]
        if v2["gate"]["passed"]:
            verify_evaluation(paths, cat.items, v2["version_id"], by="synthetic_simulation", cache=cache)
            reg.promote(v2["version_id"], approver="synthetic_simulation", note=f"{strategy}: gate passed")
            decision = "promoted"
        else:
            reg.reject(v2["version_id"], by="validation_gate", reasons=v2["gate"]["reasons"])
            decision = "rejected"
        arm = {"v1": v1["version_id"], "v2": v2["version_id"], "decision": decision, "gate": v2["gate"],
               "composition": ev["metrics"]["composition"],
               "v1_gold_old_class_accuracy": class_accuracy(v1_gold, old),
               "v2_gold_old_class_accuracy": class_accuracy(gold, old),
               "v2_gold_new_class_accuracy": class_accuracy(gold, new),
               "v2_gold_top1": gold.get("top1"), "v2_gold_macro_f1": gold.get("macro_f1"),
               "regression": ev.get("regression"), "train_seconds": ev["metrics"]["training"]["train_seconds"]}
        if decision == "promoted":
            reg.rollback("glyph", to_version=v1["version_id"], by="synthetic_simulation",
                         reason="rollback drill: verify the registry can restore the previous model")
            now = reg.current("glyph")
            arm["rollback_drill"] = {"current_after_rollback": now["version_id"] if now else None}
        out["arms"][strategy] = arm
        log.info("C %s: gate %s, old %.3f new %s", strategy, decision, arm["v2_gold_old_class_accuracy"] or 0,
                 arm["v2_gold_new_class_accuracy"])
    classes = sorted({i.oracle_label for i in synthetic_source().items if i.oracle_label})
    out["classes"] = {"old": classes[:10], "new": classes[10:]}
    out["disclosure"] = DISCLOSURE_C
    out["exploratory"] = True
    out["seconds"] = round(time.time() - t0, 1)
    return out


def run_all(out_dir: Path | None = None, *, quick: bool = False) -> Path:
    """Run A, B and C; write ``report.json`` and return the experiment directory."""
    exp = Path(out_dir) if out_dir else EXPERIMENTS_DIR / f"exp_{utc_stamp()}"
    from src.synthetic import assert_synthetic_model_destination

    assert_synthetic_model_destination(exp)
    exp.mkdir(parents=True, exist_ok=True)
    from src.training.runtime import environment, git_commit, select_device

    dev = select_device("auto")
    t0 = time.time()
    if quick:
        a = experiment_ssl(exp, budgets=(2,), seeds=(1,), ssl_cfg=SSLConfig(epochs=2, steps_per_epoch=5, batch_size=64),
                           rcfg=RecognizerConfig(epochs=3, steps_per_epoch=5))
        b = experiment_active(exp, rounds=1, batch=16, ssl_encoder=exp / "ssl_encoder" / "encoder.pt",
                              rcfg=RecognizerConfig(epochs=3, steps_per_epoch=5))
        c = experiment_incremental(exp, per_class=6, rcfg=RecognizerConfig(epochs=3, steps_per_epoch=5),
                                   gcfg=GateConfig(min_val_items=0, max_val_top1_drop=1.0, max_old_class_recall_drop=1.0,
                                                   max_old_class_accuracy_drop=1.0, max_ece_increase=1.0))
    else:
        a = experiment_ssl(exp)
        b = experiment_active(exp, ssl_encoder=exp / "ssl_encoder" / "encoder.pt")
        c = experiment_incremental(exp)
    report = {"format": "learning-experiments-1.0.0", **_marker(), "created_utc": utc_now(), "quick": quick,
              "device": dev.to_dict(), "environment": environment(), "git": git_commit(),
              "seconds": round(time.time() - t0, 1), "A": a, "B": b, "C": c}
    (exp / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return exp


def latest_report(root: Path = EXPERIMENTS_DIR, *, include_quick: bool = False) -> dict[str, Any] | None:
    if not root.exists():
        return None
    for d in sorted(root.glob("exp_*"), reverse=True):
        p = d / "report.json"
        if p.exists():
            rep = json.loads(p.read_text(encoding="utf-8"))
            if include_quick or not rep.get("quick"):
                rep["path"] = d.as_posix()
                return rep
    return None


__all__ = [
    "DISCLOSURE_A",
    "DISCLOSURE_B",
    "DISCLOSURE_C",
    "EXPERIMENTS_DIR",
    "class_accuracy",
    "experiment_active",
    "experiment_incremental",
    "experiment_ssl",
    "latest_report",
    "oracle_reviews",
    "run_all",
    "setup_arm",
]
