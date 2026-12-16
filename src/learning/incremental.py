"""Controlled incremental training: dataset version -> candidate model -> validation + regression
gate -> registered candidate (promotion is a separate, named human decision).

Strategies (``strategy``):

* ``from_scratch`` - all verified TRAIN items of the version (the first model, or a full retrain);
* ``replay``  - fine-tune the parent on the items new since the parent's dataset version PLUS a
  class-balanced, artifact-aware replay buffer of previously verified items (prevents
  catastrophic forgetting);
* ``naive``   - fine-tune the parent on the new items only (the comparison that shows forgetting).

The gate (:class:`GateConfig`) uses the VALIDATION partition only:

* enough validation items to judge at all;
* a first model must beat the majority-class baseline;
* against the parent, on the same validation items: top-1 may not drop by more than a tolerance,
  no old class's recall may drop by more than a tolerance, old-class accuracy may not drop, and
  calibration error may not grow by more than a tolerance; per-site accuracy changes are reported.

Gold-test metrics are computed and stored with ``used_for_selection: false``; the gate never reads them.

**Evaluation evidence.** Every train / re-gate appends an evaluation record to ``evaluations.jsonl``
(:mod:`src.learning.evaluation`) binding the candidate's weights, its parent, the dataset snapshot,
the gold set, the near-duplicate graph, the exposure manifest and the configuration to the metrics
the gate read. :func:`verify_evaluation` re-computes those metrics from the weights on the CPU and
records whether they reproduce; promotion requires a reproducing verification. Gate metrics are
always computed on the CPU (:data:`~src.learning.evaluation.EVALUATION_DEVICE`) so that the
re-computation is deterministic.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import AWAITING_DATA, LearningError, LearningPaths, check_task
from .datasets import entries as part_entries
from .datasets import list_snapshots, new_entries, replay_buffer
from .evaluation import EVALUATION_DEVICE
from .gating import GateConfig, gate
from .items import crop_item, crop_rect, load_gray
from .metrics import recognition_report, regression_report, selective
from .recognition import (
    RecognizerBundle,
    RecognizerConfig,
    bundle_copy,
    load_recognizer,
    logits_of,
    save_recognizer,
    softmax,
    train_recognizer,
)
from .registry import DATA_DOMAINS, Registry, exposure_problems

log = logging.getLogger(__name__)

STRATEGIES = ("from_scratch", "replay", "naive")


class CropCache:
    """Crops by item id (and region, for corrected region boxes), made once per process."""

    def __init__(self, items: dict[str, Any], px: int) -> None:
        self.items, self.px = items, px
        self._c: dict[tuple[str, tuple[float, ...]], np.ndarray] = {}

    def get(self, entry: dict[str, Any]) -> np.ndarray:
        it = self.items[entry["item_id"]]
        reg = entry.get("region") or it.region
        key = (entry["item_id"], tuple(round(float(reg[k]), 5) for k in ("x", "y", "width", "height")))
        if key not in self._c:
            same = all(abs(float(reg[k]) - float(it.region[k])) < 1e-6 for k in ("x", "y", "width", "height"))
            self._c[key] = crop_item(it, self.px) if same else crop_rect(load_gray(it.image_path), reg, self.px)
        return self._c[key]

    def batch(self, entries: list[dict[str, Any]]) -> np.ndarray:
        order = sorted(range(len(entries)), key=lambda i: self.items[entries[i]["item_id"]].image_path)
        out = np.zeros((len(entries), self.px, self.px), np.uint8)
        for i in order:
            out[i] = self.get(entries[i])
        return out


def probs_in(bundle: RecognizerBundle, x: np.ndarray, classes: list[str], device: str = "auto") -> np.ndarray:
    """The bundle's probabilities placed into another class list (classes it lacks get 0)."""
    from .recognition import _device

    if len(x) == 0:
        return np.zeros((0, len(classes)))
    dev = _device(device)
    p = softmax(logits_of(bundle.model.to(dev), x, dev), bundle.temperature)
    bundle.model.cpu()
    out = np.zeros((len(x), len(classes)))
    for j, c in enumerate(bundle.classes):
        if c in classes:
            out[:, classes.index(c)] = p[:, j]
    return out


def evaluate_on(bundle: RecognizerBundle, ents: list[dict[str, Any]], cache: CropCache, classes: list[str],
                device: str = EVALUATION_DEVICE) -> dict[str, Any]:
    if not ents:
        return {"n": 0, "status": "no items in this partition"}
    x = cache.batch(ents)
    y = [classes.index(e["label"]) for e in ents]
    p = probs_in(bundle, x, classes, device)
    rep = recognition_report(y, p, classes)
    rep["selective"] = selective(p, y, bundle.threshold)
    return rep


def _per_site(bundle_p: np.ndarray, ents: list[dict[str, Any]], y: list[int]) -> dict[str, float]:
    acc: dict[str, list[bool]] = defaultdict(list)
    pred = bundle_p.argmax(axis=1)
    for e, t, pr in zip(ents, y, pred):
        acc[e.get("site", "unknown")].append(bool(t == pr))
    return {s: round(float(np.mean(v)), 4) for s, v in sorted(acc.items())}


def _verify_provenance_event(paths: LearningPaths, e: dict[str, Any]) -> list[str]:
    """A ``provenance_recorded`` exposure is verifiable only if its source manifest still exists, still has
    the recorded SHA-256, and still yields exactly the recorded exposure."""
    import hashlib
    import json

    from .ssl import manifest_exposure

    src = Path(e.get("source", ""))
    src = src if src.is_absolute() else paths.models.parent / src
    if not src.is_file():
        return [f"provenance source {e.get('source')} is missing: the recorded exposure cannot be verified"]
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != e.get("source_sha256"):
        return [f"provenance source {e.get('source')} no longer matches its recorded SHA-256"]
    doc = json.loads(raw.decode("utf-8"))
    if "eligibility_manifest" not in doc:
        return [f"provenance source {e.get('source')} has no eligibility manifest to verify against"]
    again = manifest_exposure(doc["eligibility_manifest"])
    rec = e.get("exposure") or {}
    if set(again["artifact_ids"]) != set(rec.get("artifact_ids", [])) or set(again["image_ids"]) != set(rec.get("image_ids", [])):
        return [f"provenance of {e['version_id']} does not match what its source manifest says the encoder saw"]
    return []


def _encoder_provenance(paths: LearningPaths, ssl_encoder: Path | str) -> dict[str, Any]:
    """Data domain, exposure, registry identity and VERIFICATION problems of an SSL encoder file.

    A registered encoder's exposure is verified two ways: it must be complete
    (:func:`~src.learning.registry.exposure_problems`), and it must be corroborated either by the
    weights file's own metadata (same domain, same images and artifacts) or by a ``provenance_recorded``
    event whose source manifest still hashes and re-derives to the same exposure."""
    from .encoder import load_weights

    reg = Registry(paths)
    v = reg.find_by_weights(ssl_encoder)
    if v is None:
        _, meta = load_weights(ssl_encoder)
        dd = meta.get("data_domain")
        return {"version_id": None, "registered": False, "data_domain": dd if dd in DATA_DOMAINS else "unknown",
                "exposure": meta.get("exposure"),
                "verification_problems": ["not registered: its domain and exposure are unverified claims in the file"]}
    vid = v["version_id"]
    _, meta = load_weights(ssl_encoder, v["fingerprint"])           # the weights are the registered weights
    domain, exposure = reg.data_domain(vid), reg.exposure(vid)
    problems = [f"exposure: {x}" for x in exposure_problems(exposure)]
    md = meta.get("data_domain")
    if md is not None and md != domain:
        problems.append(f"inconsistent domain: the registry says {domain}, the weights file says {md}")
    mx = meta.get("exposure")
    if mx is not None and exposure is not None and not exposure_problems(mx) and not exposure_problems(exposure):
        if set(mx["artifact_ids"]) != set(exposure["artifact_ids"]) or set(mx["image_ids"]) != set(exposure["image_ids"]):
            problems.append("inconsistent exposure: the registry and the weights file list different images / artifacts")
    elif mx is not None and exposure_problems(mx):
        problems.append("the weights file carries an incomplete exposure manifest")
    prov = [e for e in reg.events() if e["event"] == "provenance_recorded" and e.get("version_id") == vid]
    for e in prov:
        problems += _verify_provenance_event(paths, e)
    if mx is None and not prov:
        problems.append("unverifiable exposure: neither the weights file nor a provenance record corroborates it")
    return {"version_id": vid, "registered": True, "data_domain": domain, "exposure": exposure,
            "verification_problems": problems}


def check_encoder_domain(paths: LearningPaths, prov: dict[str, Any], experiment: dict[str, Any] | None) -> None:
    """Research training takes only an encoder that is REGISTERED, whose domain is
    ``real_archaeological``, and whose exposure manifest is complete, consistent and verifiable.
    Anything else needs an approved experiment; an experiment-mode model is marked, reported
    separately, never promotable and never given a clean gold result. Synthetic training takes only
    synthetic encoders."""
    if paths.domain == "synthetic":
        if prov["data_domain"] != "synthetic":
            raise LearningError(f"synthetic training refuses a {prov['data_domain']} encoder")
        return
    problems: list[str] = []
    if not prov["registered"]:
        problems.append("it is not registered in the research model registry")
    if prov["data_domain"] != "real_archaeological":
        problems.append(f"its data domain is {prov['data_domain']}")
    problems += [p for p in prov.get("verification_problems", []) if not p.startswith("not registered")]
    if problems and experiment is None:
        raise LearningError("research training refuses this SSL encoder:\n  - " + "\n  - ".join(problems)
                            + "\nA non-real or unverified encoder needs an approved experiment (--experiment-approved-by "
                            "... --experiment-reason ...); it is then reported separately, never promoted and never "
                            "given a clean gold result")


def _exposure(snap: dict[str, Any], extra: list[dict[str, Any] | None], sources: list[str]) -> dict[str, Any] | None:
    """What a model trained on ``snap`` has seen: its train + validation items, plus everything its
    parent / initialising encoder saw. None (unknown) if any inherited exposure is unknown."""
    if any(x is None or exposure_problems(x) for x in extra):
        return None
    seen = [e for e in snap["items"] if e["partition"] in ("train", "val")]
    images = {e["image_id"] for e in seen}
    arts = {e["artifact_id"] for e in seen}
    for x in extra:
        assert x is not None
        images |= set(x.get("image_ids", []))
        arts |= set(x.get("artifact_ids", []))
    return {"image_ids": sorted(images), "artifact_ids": sorted(arts), "dataset_version": snap["version"],
            "dataset_fingerprint": snap["fingerprint"], "partitions_seen": ["train", "val"], "inherited_from": sources}


def _compare(bundle: RecognizerBundle, parent: RecognizerBundle | None, val: list[dict[str, Any]], cache: CropCache,
             classes: list[str]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if parent is None:
        return None, None
    parent_val = evaluate_on(parent, val, cache, classes)
    old = [e for e in val if e["label"] in parent.classes]
    po, co = evaluate_on(parent, old, cache, classes), evaluate_on(bundle, old, cache, classes)
    regression = regression_report(po, co, parent.classes)
    regression["old_items"] = len(old)
    if old:
        ox = cache.batch(old)
        oy = [classes.index(e["label"]) for e in old]
        regression["per_site_accuracy"] = {"parent": _per_site(probs_in(parent, ox, classes, EVALUATION_DEVICE), old, oy),
                                           "candidate": _per_site(probs_in(bundle, ox, classes, EVALUATION_DEVICE),
                                                                  old, oy)}
    return parent_val, regression


def _load_version(paths: LearningPaths, v: dict[str, Any]) -> RecognizerBundle:
    w = Path(v["weights"])
    b = load_recognizer(w if w.is_absolute() else paths.models.parent / w, v["fingerprint"])
    b.meta["version_id"] = v["version_id"]
    return b


def train_version(paths: LearningPaths, items: dict[str, Any], task: str, *, snapshot: dict[str, Any] | None = None,
                  strategy: str = "from_scratch", parent_version: str | None = None,
                  rcfg: RecognizerConfig | None = None, gcfg: GateConfig | None = None,
                  ssl_encoder: Path | str | None = None, replay_size: int | None = None, replay_ratio: float = 1.0,
                  per_artifact_cap: int | None = None, cache: CropCache | None = None,
                  extra_meta: dict[str, Any] | None = None, operator: str | None = None,
                  experiment: dict[str, Any] | None = None, graph: Any = None) -> dict[str, Any]:
    """Train, evaluate, gate and REGISTER a candidate (never promotes). Returns a summary; for a
    research version without enough verified data returns ``{"status": "awaiting_data", ...}``.

    ``operator`` (who ran it) may not later accept its predictions (L13) or approve its promotion.
    ``experiment`` (``{"approved_by", "reason"}``) is required for a research run with a non-real
    encoder; such a model is registered as ``mixed`` and can never be promoted."""
    from .reviewers import require_actor

    check_task(task)
    if strategy not in STRATEGIES:
        raise LearningError(f"unknown strategy {strategy!r}; use one of {STRATEGIES}")
    if ssl_encoder and strategy != "from_scratch":
        raise LearningError(f"an SSL encoder initialises a model trained from scratch; strategy {strategy} fine-tunes "
                            "its parent and would silently ignore it")
    rcfg, gcfg = rcfg or RecognizerConfig(), gcfg or GateConfig()
    snaps = list_snapshots(paths, task)
    snap = snapshot or (snaps[-1] if snaps else None)
    if snap is None or len(snap["classes"]) < 2 or not part_entries(snap, "train"):
        return {"status": AWAITING_DATA, "task": task, "domain": paths.domain,
                "reason": ("no dataset version exists" if snap is None else
                           f"dataset v{snap['version']} has {len(part_entries(snap, 'train'))} verified training items "
                           f"in {len(snap['classes'])} class(es); at least two classes are needed"),
                "next_step": "review items on the Review page (python -m src.learning queue), then build a dataset version"}
    if paths.domain == "research" and not (operator or "").strip():
        raise LearningError("a research training run names its operator (--operator)")
    if experiment is not None:
        if not str(experiment.get("reason", "")).strip():
            raise LearningError("an experiment-mode run states its reason")
        require_actor(paths, str(experiment.get("approved_by", "")), "approve_model")
    from .exposure import ExposureResolver, refresh_graph

    # The shared exposure authority, under the CURRENT near-duplicate graph (recorded; older evaluations
    # are invalidated if it changed). Training must not touch gold or a near-duplicate of gold.
    resolver = ExposureResolver(paths, task, refresh_graph(paths, graph, task=task))
    violations = resolver.training_violations(snap)
    if violations:
        raise LearningError(f"dataset v{snap['version']} cannot be trained on under the current near-duplicate "
                            "graph:\n  - " + "\n  - ".join(violations) + "\nBuild a new dataset version "
                            "(a link into gold raises a PartitionConflict that needs a reviewed migration)")
    from .datasets import verify_reviewer_provenance

    # every label must be backed by the reviewer-registry authority it had when it was decided
    prov = verify_reviewer_provenance(paths, snap)
    if prov:
        raise LearningError(f"dataset v{snap['version']} cannot be trained on: its label provenance does not "
                            "verify:\n  - " + "\n  - ".join(prov[:20]))
    reg = Registry(paths)
    classes = list(snap["classes"])
    cache = cache or CropCache(items, rcfg.input_px)
    train_all, val = part_entries(snap, "train"), part_entries(snap, "val")
    # The parent is the model this candidate would replace: the named version or the current promoted one.
    # Every strategy is compared with it; replay / naive also start from its weights.
    parent = None
    parent_snap = None
    pv = reg.get(parent_version) if parent_version else reg.current(task)
    if pv is None and strategy != "from_scratch":
        raise LearningError(f"strategy {strategy} needs a parent model; none is promoted for {task}")
    if pv is not None:
        parent = _load_version(paths, pv)
        parent_snap = next((s for s in snaps if s["version"] == pv["dataset_version"]), None)
    if strategy == "from_scratch":
        train = train_all
        composition = {"all_train": len(train)}
    else:
        new = new_entries(parent_snap, snap, "train")
        if not new:
            raise LearningError(f"dataset v{snap['version']} has no training items new since the parent's dataset version")
        if strategy == "naive":
            train = new
            composition = {"new": len(new), "replay": 0}
        else:
            old_pool = [e for e in train_all if (e["item_id"], e["label"]) not in {(n["item_id"], n["label"]) for n in new}]
            size = replay_size if replay_size is not None else round(len(new) * replay_ratio)
            buf = replay_buffer(old_pool, size, seed=rcfg.seed, per_artifact_cap=per_artifact_cap)
            train = new + buf
            composition = {"new": len(new), "replay": len(buf), "replay_pool": len(old_pool)}
    tx = cache.batch(train)
    ty = np.asarray([classes.index(e["label"]) for e in train], np.int64)
    vx = cache.batch(val)
    vy = np.asarray([classes.index(e["label"]) for e in val], np.int64)
    enc_state = None
    enc_prov: dict[str, Any] | None = None
    if ssl_encoder:
        from .encoder import load_encoder

        enc_prov = _encoder_provenance(paths, ssl_encoder)
        check_encoder_domain(paths, enc_prov, experiment)
        enc, emeta = load_encoder(ssl_encoder)
        if emeta["arch"] != rcfg.arch:
            raise LearningError(f"SSL encoder is {emeta['arch']}, recogniser config is {rcfg.arch}")
        enc_state = enc.state_dict()
    if paths.domain == "synthetic":
        data_domain = "synthetic"
    else:
        doms = {"real_archaeological"} | ({enc_prov["data_domain"]} if enc_prov else set()) \
            | ({reg.data_domain(pv["version_id"])} if pv is not None else set())
        data_domain = "real_archaeological" if doms == {"real_archaeological"} else "mixed"
    bundle, info = train_recognizer(tx, ty, vx, vy, classes, rcfg, encoder_state=enc_state,
                                    parent=bundle_copy(parent) if (parent and strategy != "from_scratch") else None)
    cand_val = evaluate_on(bundle, val, cache, classes)
    parent_val, regression = _compare(bundle, parent, val, cache, classes)
    maj = _majority(list(vy), classes)
    verdict = gate(cand_val, parent_val, regression, maj, gcfg)
    extra = ([reg.exposure(pv["version_id"])] if pv is not None and strategy != "from_scratch" else []) \
        + ([None if enc_prov.get("verification_problems") else enc_prov["exposure"]] if enc_prov else [])
    sources = ([pv["version_id"]] if pv is not None and strategy != "from_scratch" else []) \
        + ([enc_prov["version_id"] or str(ssl_encoder)] if enc_prov else [])
    exposure = _exposure(snap, extra, sources)
    gold_rep = evaluate_gold(bundle, snap, exposure, cache, classes, experiment=experiment is not None,
                             resolver=resolver)
    vid = reg.next_version_id(task, "recognizer")
    wpath = paths.recognizers / f"{vid}.pt"
    meta = save_recognizer(bundle, wpath, {"version_id": vid, "task": task, "dataset_version": snap["version"],
                                           "dataset_fingerprint": snap["fingerprint"], "strategy": strategy,
                                           "parent_version": parent.meta.get("version_id") if parent else None,
                                           "data_domain": data_domain, **(extra_meta or {})})
    from src.training.runtime import environment, git_commit

    ev = reg.register(task=task, kind="recognizer", weights=wpath.relative_to(paths.models.parent),
                      fingerprint=meta["fingerprint"], dataset_version=snap["version"],
                      dataset_fingerprint=snap["fingerprint"],
                      parent_version=parent.meta.get("version_id") if parent else None, strategy=strategy,
                      metrics={"val": cand_val, "parent_val": parent_val, "gold_test": gold_rep, "training": info,
                               "composition": composition},
                      gate=verdict, regression=regression,
                      config={"recognizer": rcfg.to_dict(), "gate": gcfg.to_dict(),
                              "ssl_encoder": str(ssl_encoder) if ssl_encoder else None,
                              "ssl_encoder_provenance": {k: v for k, v in (enc_prov or {}).items() if k != "exposure"}},
                      environment={**environment(), "git": git_commit()}, version_id=vid,
                      data_domain=data_domain, exposure=exposure,
                      operators=[operator.strip()] if operator and operator.strip() else [],
                      experiment={**experiment, "mode": "mixed_domain",
                                  "reporting": "reported separately; not a real-only result"} if experiment else None)
    evidence = _record_evidence(paths, reg.get(vid), pv, snap, cand_val, parent_val, regression, maj, gcfg, verdict,
                                gold_rep, resolver.graph_fingerprint, "train_version", rcfg.input_px)
    log.info("registered %s (%s): val top1 %s, gate %s", vid, strategy, cand_val.get("top1"),
             "PASSED" if verdict["passed"] else "FAILED")
    return {"status": "registered", "event": ev, "version_id": vid, "gate": verdict, "bundle": bundle,
            "evaluation_id": evidence["evaluation_id"]}


def _majority(vy: list[int], classes: list[str]) -> float | None:
    return round(float(max(np.bincount(vy, minlength=len(classes))) / len(vy)), 4) if len(vy) else None


def _record_evidence(paths: LearningPaths, version: dict[str, Any], parent: dict[str, Any] | None, snap: dict[str, Any],
                     cand_val: dict[str, Any], parent_val: dict[str, Any] | None, regression: dict[str, Any] | None,
                     maj: float | None, gcfg: GateConfig, verdict: dict[str, Any], gold_rep: dict[str, Any] | None,
                     graph_fingerprint: str, pipeline: str, input_px: int) -> dict[str, Any]:
    from src.training.runtime import git_commit

    from .evaluation import build_evidence, record_evaluation

    rec = build_evidence(paths, version, parent=parent, snap=snap,
                         metrics={"val": cand_val, "parent_val": parent_val, "regression": regression,
                                  "majority_baseline": maj},
                         gate_config=gcfg.to_dict(),
                         evaluation_config={"partition": "val", "device": EVALUATION_DEVICE, "input_px": int(input_px)},
                         gate_verdict=verdict, gold=gold_rep, graph_fingerprint=graph_fingerprint, pipeline=pipeline,
                         provenance={"git": git_commit()})
    return record_evaluation(paths, rec)


def evaluate_gold(bundle: RecognizerBundle, snap: dict[str, Any], exposure: dict[str, Any] | None, cache: CropCache,
                  classes: list[str], *, acknowledged: dict[str, Any] | set[str] | None = None,
                  experiment: bool = False, resolver: Any = None) -> dict[str, Any]:
    """Gold-test report on the gold items that are CLEAN for this model (never used to decide).

    Cleanliness comes from the shared exposure authority (:class:`src.learning.exposure.ExposureResolver`,
    passed as ``resolver``): a gold artifact is excluded if its near-duplicate group intersects the
    model's exposure (direct or transitive; supervised, self-supervised or mixed), or if it - or a
    near-duplicate of it - was frozen with an ACKNOWLEDGED encoder exposure (for every model, always).
    Excluded items are counted with the reason; acknowledged ones are reported separately as NOT clean.
    With unknown exposure, or for an experiment-mode model, no clean result is claimed at all. The report
    records the graph fingerprint and the list of clean artifacts, so a later graph change can invalidate
    it (:func:`src.learning.evaluation.invalidate_stale_evaluations`).

    Without ``resolver`` (older callers) the graph is empty and only ``acknowledged`` is consulted."""
    from .exposure import EMPTY_GRAPH, DuplicateGraph

    gold = part_entries(snap, "gold_test")
    graph = resolver.graph if resolver is not None else EMPTY_GRAPH
    base = {"used_for_selection": False, "graph_fingerprint": graph.fingerprint}
    if not gold:
        return {"n": 0, "status": "no gold test items in this version", "clean_artifacts": [], **base}
    if experiment:
        rep = evaluate_on(bundle, gold, cache, classes)
        rep.update({**base, "clean_unseen_artifacts": False, "clean_artifacts": [],
                    "exposure": "experiment-mode model: reported separately, never a clean gold result"})
        return rep
    gold_arts = sorted({e["artifact_id"] for e in gold})
    if resolver is not None:
        bad = resolver.contaminated_gold(exposure, gold_arts)
    else:
        from .registry import exposure_problems

        ack = set(acknowledged or ())
        bad = None if exposure is None or exposure_problems(exposure) else {
            **{a: "acknowledged contamination; never clean" for a in gold_arts if a in ack},
            **{a: "seen by this model" for a in gold_arts if a in set(exposure["artifact_ids"])}}
        graph = DuplicateGraph(())
    if bad is None:
        rep = evaluate_on(bundle, gold, cache, classes)
        rep.update({**base, "clean_unseen_artifacts": False, "clean_artifacts": [],
                    "exposure": "unknown: this model's data exposure is missing or incomplete, so this is NOT a clean "
                                "unseen-artifact evaluation"})
        return rep
    clean = [e for e in gold if e["artifact_id"] not in bad]
    acked = [e for e in gold if e["artifact_id"] in bad and bad[e["artifact_id"]].startswith("acknowledged")]
    seen = [e for e in gold if e["artifact_id"] in bad and not bad[e["artifact_id"]].startswith("acknowledged")]
    rep = evaluate_on(bundle, clean, cache, classes) if clean else {"n": 0, "status": "no clean gold item"}
    rep.update({**base, "clean_unseen_artifacts": True,
                "clean_artifacts": sorted({e["artifact_id"] for e in clean}),
                "excluded_exposed_items": len(seen),
                "excluded_exposed_artifacts": sorted({e["artifact_id"] for e in seen}),
                "excluded_acknowledged_exposure_items": len(acked),
                "excluded_reasons": {a: r for a, r in sorted(bad.items())}})
    if acked:
        sub = evaluate_on(bundle, acked, cache, classes)
        sub.update({"clean": False, "note": "gold artifacts frozen with an acknowledged encoder exposure (or "
                                            "near-duplicates of one): NOT a clean unseen-artifact result"})
        rep["acknowledged_exposure_subset"] = sub
    return rep


def regate_version(paths: LearningPaths, items: dict[str, Any], version_id: str, *, gcfg: GateConfig | None = None,
                   cache: CropCache | None = None) -> dict[str, Any]:
    """Evaluate a candidate again, on its dataset version's validation items, against the model that
    is current NOW, and record the new verdict (the only way a stale candidate becomes promotable)."""
    from .datasets import load_snapshot

    gcfg = gcfg or GateConfig()
    reg = Registry(paths)
    v = reg.get(version_id)
    if v["kind"] != "recognizer" or v["status"] != "candidate":
        raise LearningError(f"{version_id} is a {v['status']} {v['kind']}; only a recogniser candidate is re-gated")
    snap = load_snapshot(paths, v["task"], v["dataset_version"])
    classes = list(snap["classes"])
    bundle = _load_version(paths, v)
    cur = reg.current(v["task"])
    parent = _load_version(paths, cur) if cur else None
    cache = cache or CropCache(items, int(bundle.meta.get("input_px", 64)))
    val = part_entries(snap, "val")
    cand_val = evaluate_on(bundle, val, cache, classes)
    parent_val, regression = _compare(bundle, parent, val, cache, classes)
    vy = [classes.index(e["label"]) for e in val]
    maj = _majority(vy, classes)
    verdict = gate(cand_val, parent_val, regression, maj, gcfg)
    from .exposure import ExposureResolver, refresh_graph

    # fresh evidence, tied to the model that is current NOW and to the current graph / gold set
    resolver = ExposureResolver(paths, v["task"], refresh_graph(paths, task=v["task"]))
    gold_rep = evaluate_gold(bundle, snap, v.get("exposure"), cache, classes, experiment=bool(v.get("experiment")),
                             resolver=resolver)
    evidence = _record_evidence(paths, v, cur, snap, cand_val, parent_val, regression, maj, gcfg, verdict, gold_rep,
                                resolver.graph_fingerprint, "regate_version", int(bundle.meta.get("input_px", 64)))
    reg.record_regate(version_id, against=cur["version_id"] if cur else None, gate=verdict, val=cand_val,
                      parent_val=parent_val, regression=regression, evaluation_id=evidence["evaluation_id"])
    return {"version_id": version_id, "against": cur["version_id"] if cur else None, "gate": verdict,
            "evaluation_id": evidence["evaluation_id"]}


def recompute_metrics(paths: LearningPaths, items: dict[str, Any], ev: dict[str, Any],
                      cache: CropCache | None = None) -> dict[str, Any]:
    """Re-compute, from the weights files and the dataset snapshot, the metrics an evaluation record
    says the gate read (CPU, deterministic). Raises LearningError if a reference cannot be loaded."""
    from .datasets import load_snapshot

    reg = Registry(paths)
    v = reg.get(ev["version_id"])
    bundle = _load_version(paths, v)
    if bundle.meta.get("fingerprint", v["fingerprint"]) != ev["candidate_fingerprint"]:
        raise LearningError("the weights on disk are not the evaluated candidate")
    snap = load_snapshot(paths, v["task"], int(ev["dataset_version"]))
    if snap["fingerprint"] != ev["dataset_fingerprint"]:
        raise LearningError("the dataset snapshot on disk is not the evaluated one")
    parent = _load_version(paths, reg.get(ev["parent_version"])) if ev.get("parent_version") else None
    classes = list(snap["classes"])
    cache = cache or CropCache(items, int((ev.get("config") or {}).get("evaluation", {}).get("input_px")
                                          or bundle.meta.get("input_px", 64)))
    val = part_entries(snap, "val")
    cand_val = evaluate_on(bundle, val, cache, classes, EVALUATION_DEVICE)
    parent_val, regression = _compare(bundle, parent, val, cache, classes)
    return {"val": cand_val, "parent_val": parent_val, "regression": regression,
            "majority_baseline": _majority([classes.index(e["label"]) for e in val], classes)}


def verify_evaluation(paths: LearningPaths, items: dict[str, Any], version_id: str, *, by: str,
                      cache: CropCache | None = None) -> dict[str, Any]:
    """Re-compute the latest evaluation of ``version_id`` from its weights and record ``verified`` or
    ``verification_failed`` (the promotion check requires a reproducing verification)."""
    from .evaluation import latest_evaluation, record_verification

    if not by.strip():
        raise LearningError("a verification names who ran it")
    ev = latest_evaluation(paths, version_id)
    if ev is None:
        raise LearningError(f"{version_id} has no evaluation evidence to verify")
    recomputed = recompute_metrics(paths, items, ev, cache)
    return record_verification(paths, ev, recomputed, by=by.strip(), method="recomputed_from_weights")


def audit_promotions(paths: LearningPaths, items: dict[str, Any], task: str | None = None) -> list[dict[str, Any]]:
    """Read-only: for every promotion, re-compute the evidence it cited from the weights and report
    whether it still reproduces (detects a forged or altered evaluation after the fact)."""
    from .evaluation import events as eval_events
    from .evaluation import metrics_match

    by_id = {e["evaluation_id"]: e for e in eval_events(paths) if e["event"] == "evaluated"}
    out = []
    for e in Registry(paths).events():
        if e["event"] != "promoted" or (task and e.get("task") != task) or e.get("kind") != "recognizer":
            continue
        eid = (e.get("evidence") or {}).get("evaluation_id")
        row: dict[str, Any] = {"version_id": e["version_id"], "evaluation_id": eid, "promoted_utc": e.get("created_utc")}
        ev = by_id.get(eid or "")
        if ev is None:
            row |= {"ok": False, "problem": "the promotion cites no recorded evaluation (pre-10.2 or forged)"}
        elif ev.get("evidence_fingerprint") != (e.get("evidence") or {}).get("evidence_fingerprint"):
            row |= {"ok": False, "problem": "the cited evaluation's fingerprint differs from the one promoted"}
        else:
            try:
                ok = metrics_match(ev["metrics"], recompute_metrics(paths, items, ev))
                row |= {"ok": ok, "problem": None if ok else "re-computed metrics differ from the recorded ones"}
            except LearningError as exc:
                row |= {"ok": False, "problem": str(exc)}
        out.append(row)
    return out


__all__ = ["STRATEGIES", "CropCache", "GateConfig", "audit_promotions", "check_encoder_domain", "evaluate_gold",
           "evaluate_on", "gate", "probs_in", "recompute_metrics", "regate_version", "train_version", "verify_evaluation"]
