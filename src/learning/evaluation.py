"""Evaluation evidence: what a candidate model was measured on, bound by fingerprints (torch-free).

The evaluation pipeline (:func:`src.learning.incremental.train_version` and
:func:`~src.learning.incremental.regate_version`) appends one ``evaluated`` record per evaluation to
the hash-chained ledger ``evaluations.jsonl``. A record binds together:

    candidate_fingerprint   the candidate's weights (SHA-256 of the state dict)
    parent_version / parent_fingerprint   the model it was compared with (the then-current model)
    dataset_version / dataset_fingerprint the snapshot whose validation / gold items were used
    gold_fingerprint        the cumulative gold set at evaluation time
    graph_fingerprint       the near-duplicate graph used to decide which gold items were clean
    exposure_fingerprint    the candidate's data-exposure manifest
    config / config_fingerprint   gate configuration + evaluation settings
    evaluator_version       this module's EVALUATOR_VERSION
    metrics / metrics_digest      validation metrics of candidate and parent, regression, baseline
    gold                    the gold-test report (clean subset, excluded items, graph fingerprint)
    gate                    the verdict the pipeline computed
    provenance              pipeline, git commit, environment
    evidence_fingerprint    SHA-256 over all of the above

**What "verifiable" means here.** Promotion (:meth:`src.learning.registry.Registry.promote`) does NOT
accept a caller's verdict: it re-derives every reference (weights, parent, snapshot, gold set,
graph, exposure, configuration, evaluator), RECOMPUTES the gate from the recorded metrics, and
requires a verification that re-computed those metrics from the weights and the snapshot
(:func:`src.learning.incremental.verify_evaluation`). These are ordinary SHA-256 fingerprints, not
signatures: someone able to run arbitrary code against the ledgers can still forge a consistent set
of records. Forgery is detectable afterwards by re-running the verification (``audit-promotions``),
not prevented.

An evaluation made under an older near-duplicate graph is **invalidated** by a new ``invalidated``
event (:func:`invalidate_stale_evaluations`); the original record is never edited.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from src.integrity import append_line, read_consistent

from . import LearningError, LearningPaths, check_task, domain_marker, sha256_json, utc_now

EVALUATOR_VERSION = "learning-evaluator-1.0.0"
EVALUATION_DEVICE = "cpu"            # deterministic re-computation
METRIC_TOLERANCE = 1e-3              # metrics are rounded to 4 decimals; recomputation must agree to 1e-3
_FP_EXCLUDE = ("evidence_fingerprint",)


def evaluations_path(paths: LearningPaths) -> Path:
    return paths.ledgers / "evaluations.jsonl"


def events(paths: LearningPaths) -> list[dict[str, Any]]:
    p = evaluations_path(paths)
    if not p.exists():
        return []
    return [json.loads(x) for x in read_consistent(p)]


def evidence_fingerprint(rec: dict[str, Any]) -> str:
    return sha256_json({k: v for k, v in rec.items() if k not in _FP_EXCLUDE})


def metrics_digest(metrics: dict[str, Any]) -> str:
    return sha256_json(metrics)


def record_evaluation(paths: LearningPaths, rec: dict[str, Any]) -> dict[str, Any]:
    """Append an ``evaluated`` record (adds ids, digests and the evidence fingerprint)."""
    check_task(rec["task"])
    out = {"event": "evaluated", "evaluation_id": f"eval_{uuid.uuid4().hex[:16]}", "evaluator_version": EVALUATOR_VERSION,
           "created_utc": utc_now(), **domain_marker(paths.domain), **rec}
    out["config_fingerprint"] = sha256_json(out["config"])
    out["metrics_digest"] = metrics_digest(out["metrics"])
    out["evidence_fingerprint"] = evidence_fingerprint(out)
    append_line(evaluations_path(paths), json.dumps(out, ensure_ascii=False, sort_keys=True))
    return out


def evaluations_of(paths: LearningPaths, version_id: str) -> list[dict[str, Any]]:
    return [e for e in events(paths) if e["event"] == "evaluated" and e["version_id"] == version_id]


def invalidated_ids(paths: LearningPaths) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for e in events(paths):
        if e["event"] == "invalidated":
            out.setdefault(e["evaluation_id"], []).append(e)
    return out


def latest_evaluation(paths: LearningPaths, version_id: str) -> dict[str, Any] | None:
    rows = evaluations_of(paths, version_id)
    return rows[-1] if rows else None


def is_stale(paths: LearningPaths, ev: dict[str, Any], graph_fingerprint: str) -> str | None:
    """Why an evaluation can no longer be reported as clean (None = current)."""
    if ev["evaluation_id"] in invalidated_ids(paths):
        return "invalidated: the near-duplicate graph changed after this evaluation"
    if ev.get("graph_fingerprint") != graph_fingerprint:
        return "made under another near-duplicate graph"
    return None


def invalidate_stale_evaluations(paths: LearningPaths, task: str, graph: Any) -> list[dict[str, Any]]:
    """For every evaluation of ``task`` made under a graph other than ``graph``: re-evaluate which of
    the gold artifacts it counted as clean are no longer clean under ``graph`` (given that model's
    recorded exposure), and append an ``invalidated`` event. Idempotent per (evaluation, graph)."""
    from .exposure import ExposureResolver
    from .registry import Registry

    done = {(e["evaluation_id"], e["new_graph_fingerprint"]) for e in events(paths) if e["event"] == "invalidated"}
    out = []
    resolver = None
    for ev in [e for e in events(paths) if e["event"] == "evaluated" and e["task"] == task]:
        if ev.get("graph_fingerprint") == graph.fingerprint or (ev["evaluation_id"], graph.fingerprint) in done:
            continue
        resolver = resolver or ExposureResolver(paths, task, graph)
        try:
            exposure = Registry(paths).exposure(ev["version_id"])
        except LearningError:           # an unregistered version: unknown exposure, which is never clean
            exposure = None
        clean = list((ev.get("gold") or {}).get("clean_artifacts", []))
        bad = resolver.contaminated_gold(exposure, clean)
        affected = sorted(clean) if bad is None else sorted(bad)
        rec = {"event": "invalidated", "evaluation_id": ev["evaluation_id"], "version_id": ev["version_id"],
               "task": task, "old_graph_fingerprint": ev.get("graph_fingerprint"),
               "new_graph_fingerprint": graph.fingerprint, "affected_artifacts": affected,
               "reasons": (dict.fromkeys(clean, "exposure unknown") if bad is None else bad),
               "reason": "the near-duplicate graph changed; a fresh evaluation is required before a clean score is "
                         "reported", "created_utc": utc_now(), **domain_marker(paths.domain)}
        append_line(evaluations_path(paths), json.dumps(rec, ensure_ascii=False, sort_keys=True))
        out.append(rec)
    return out


# --------------------------------------------------------------------------- building and checking evidence


def weights_file(paths: LearningPaths, weights: str) -> Path:
    w = Path(weights)
    return w if w.is_absolute() else paths.models.parent / w


def file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gold_fingerprint(paths: LearningPaths, task: str) -> str | None:
    from .datasets import current_gold

    g = current_gold(paths, task)
    return g["fingerprint"] if g else None


def build_evidence(paths: LearningPaths, version: dict[str, Any], *, parent: dict[str, Any] | None,
                   snap: dict[str, Any], metrics: dict[str, Any], gate_config: dict[str, Any],
                   evaluation_config: dict[str, Any], gate_verdict: dict[str, Any], gold: dict[str, Any] | None,
                   graph_fingerprint: str, pipeline: str, provenance: dict[str, Any] | None = None) -> dict[str, Any]:
    """The evaluation record for a registered ``version`` (pass to :func:`record_evaluation`).
    ``metrics`` = ``{"val", "parent_val", "regression", "majority_baseline"}`` - exactly what the gate reads."""
    return {"version_id": version["version_id"], "task": version["task"],
            "candidate_fingerprint": version["fingerprint"],
            "candidate_weights_sha256": file_sha256(weights_file(paths, version["weights"])),
            "parent_version": parent["version_id"] if parent else None,
            "parent_fingerprint": parent["fingerprint"] if parent else None,
            "dataset_version": snap["version"], "dataset_fingerprint": snap["fingerprint"],
            "gold_fingerprint": gold_fingerprint(paths, version["task"]), "graph_fingerprint": graph_fingerprint,
            "exposure_fingerprint": sha256_json(version.get("exposure")),
            "config": {"gate": dict(gate_config), "evaluation": dict(evaluation_config)},
            "metrics": metrics, "gate": gate_verdict, "gold": gold or {},
            "provenance": {"pipeline": pipeline, **(provenance or {})}}


def record_verification(paths: LearningPaths, ev: dict[str, Any], recomputed: dict[str, Any], *, by: str,
                        method: str, device: str = EVALUATION_DEVICE) -> dict[str, Any]:
    """Append the result of re-computing an evaluation's metrics (``verified`` or ``verification_failed``)."""
    ok = metrics_match(ev["metrics"], recomputed)
    rec = {"event": "verified" if ok else "verification_failed", "evaluation_id": ev["evaluation_id"],
           "version_id": ev["version_id"], "task": ev["task"], "evidence_fingerprint": ev["evidence_fingerprint"],
           "recorded_metrics_digest": ev["metrics_digest"], "recomputed_metrics_digest": metrics_digest(recomputed),
           "recomputed_metrics": recomputed, "match": ok, "tolerance": METRIC_TOLERANCE, "method": method,
           "device": device, "by": by, "evaluator_version": EVALUATOR_VERSION, "created_utc": utc_now(),
           **domain_marker(paths.domain)}
    append_line(evaluations_path(paths), json.dumps(rec, ensure_ascii=False, sort_keys=True))
    return rec


def latest_verification(paths: LearningPaths, ev: dict[str, Any]) -> dict[str, Any] | None:
    rows = [e for e in events(paths) if e["event"] in ("verified", "verification_failed")
            and e["evaluation_id"] == ev["evaluation_id"]]
    return rows[-1] if rows else None


def evidence_problems(paths: LearningPaths, version: dict[str, Any], current: dict[str, Any] | None) -> list[str]:
    """Why the evaluation evidence of ``version`` does not support promoting it NOW (empty = it does).

    Nothing the caller supplies is trusted: every reference in the latest evaluation record is
    re-derived from the ledgers / files and compared, and the gate is RECOMPUTED from the recorded
    metrics under the recorded configuration (which must be at least as strict as the policy)."""
    from .datasets import load_snapshot, verify_snapshot
    from .exposure import latest_graph
    from .gating import GateConfig, gate, policy_problems
    from .registry import exposure_problems

    ev = latest_evaluation(paths, version["version_id"])
    if ev is None:
        return ["no evaluation evidence recorded (evaluations.jsonl); a registered gate verdict is not evidence - "
                "evaluate it with the pipeline (train / regate)"]
    p: list[str] = []
    if evidence_fingerprint(ev) != ev.get("evidence_fingerprint"):
        p.append("the evaluation record does not match its evidence fingerprint (altered)")
    if sha256_json(ev.get("config")) != ev.get("config_fingerprint"):
        p.append("the evaluation configuration does not match its fingerprint (altered)")
    if metrics_digest(ev.get("metrics") or {}) != ev.get("metrics_digest"):
        p.append("the evaluation metrics do not match their digest (altered)")
    if ev.get("evaluator_version") != EVALUATOR_VERSION:
        p.append(f"evaluated by {ev.get('evaluator_version')!r}, not the current evaluator {EVALUATOR_VERSION}")
    if ev.get("candidate_fingerprint") != version.get("fingerprint"):
        p.append("the evaluation names a different candidate (weights fingerprint differs from the registry)")
    sha = file_sha256(weights_file(paths, version["weights"]))
    if sha is None:
        p.append(f"the candidate's weights file {version['weights']} is missing")
    elif sha != ev.get("candidate_weights_sha256"):
        p.append("the candidate's weights file is not the one that was evaluated (SHA-256 differs)")
    cur_id, cur_fp = (current["version_id"], current["fingerprint"]) if current else (None, None)
    if ev.get("parent_version") != cur_id or ev.get("parent_fingerprint") != cur_fp:
        p.append(f"stale evaluation: the evidence compares with {ev.get('parent_version') or 'no model'}, but the "
                 f"current model is {cur_id or 'none'}; re-gate it (python -m src.learning regate --version ...)")
    if ev.get("dataset_version") != version.get("dataset_version") or \
            ev.get("dataset_fingerprint") != version.get("dataset_fingerprint"):
        p.append("the evaluation names a different dataset snapshot than the candidate was trained on")
    try:
        snap = load_snapshot(paths, version["task"], int(ev.get("dataset_version") or 0))
        sp = verify_snapshot(snap)
        if sp:
            p.append(f"dataset snapshot v{snap['version']} does not verify: {sp}")
        elif snap["fingerprint"] != ev.get("dataset_fingerprint"):
            p.append("the dataset snapshot on disk is not the one that was evaluated (fingerprint differs)")
    except (LearningError, OSError, ValueError, KeyError) as exc:
        p.append(f"the evaluated dataset snapshot cannot be loaded: {exc}")
    if gold_fingerprint(paths, version["task"]) != ev.get("gold_fingerprint"):
        p.append("the gold set changed since this evaluation (gold fingerprint differs); evaluate it again")
    stale = is_stale(paths, ev, latest_graph(paths).fingerprint)
    if stale:
        p.append(f"near-duplicate graph: {stale}; evaluate it again")
    exp = version.get("exposure")
    if exposure_problems(exp):
        p.append(f"the candidate's exposure manifest is unusable: {exposure_problems(exp)}")
    elif sha256_json(exp) != ev.get("exposure_fingerprint"):
        p.append("the candidate's exposure manifest changed since this evaluation (fingerprint differs)")
    gcfg = (ev.get("config") or {}).get("gate") or {}
    if paths.domain == "research":
        p += [f"gate configuration looser than the policy: {x}" for x in policy_problems(gcfg)]
    try:
        m = ev.get("metrics") or {}
        recomputed = gate(m.get("val") or {}, m.get("parent_val"), m.get("regression"), m.get("majority_baseline"),
                          GateConfig(**gcfg))
    except TypeError as exc:
        p.append(f"the gate cannot be recomputed from the evidence: {exc}")
    else:
        if (ev.get("gate") or {}).get("passed") != recomputed["passed"] or \
                (ev.get("gate") or {}).get("reasons") != recomputed["reasons"]:
            p.append("the recorded gate verdict does not follow from the recorded metrics (recomputed: "
                     f"{'passed' if recomputed['passed'] else recomputed['reasons']})")
        if not recomputed["passed"]:
            p.append(f"the recomputed gate fails: {recomputed['reasons']}")
    ver = latest_verification(paths, ev)
    if ver is None:
        p.append("the evaluation was not independently re-computed from the weights "
                 f"(python -m src.learning verify-evaluation --version {version['version_id']})")
    elif ver.get("evidence_fingerprint") != ev.get("evidence_fingerprint"):
        p.append("the verification refers to different evidence")
    elif not ver.get("match") or ver["event"] != "verified":
        p.append("re-computing the metrics from the weights did NOT reproduce the recorded metrics")
    return p


def clean_gold_status(paths: LearningPaths, version_id: str, gold: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Whether a version's gold result may be shown as CLEAN now: (clean, why). A result is clean only
    if it was clean when computed AND the version's latest evaluation was made under the current
    near-duplicate graph and has not been invalidated since. Never raises (a display helper)."""
    from .exposure import latest_graph

    if gold is not None and not gold.get("clean_unseen_artifacts"):
        return False, str(gold.get("exposure") or "exposure not recorded")
    try:
        ev = latest_evaluation(paths, version_id)
        if ev is None:
            return False, "no evaluation evidence is recorded for this version, so cleanliness is not established"
        stale = is_stale(paths, ev, latest_graph(paths).fingerprint)
    except Exception as exc:  # noqa: BLE001 - a display helper reports, never hides, an unreadable ledger
        return False, f"cleanliness cannot be established ({exc})"
    if stale:
        return False, f"stale - {stale}; a fresh evaluation is required (python -m src.learning regate --version {version_id})"
    if gold is not None and gold.get("graph_fingerprint") not in (None, ev.get("graph_fingerprint")):
        return False, "this gold report was made under another near-duplicate graph than the latest evaluation"
    return True, "clean unseen-artifact evaluation under the current near-duplicate graph"


def _close(a: Any, b: Any, tol: float = METRIC_TOLERANCE) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    return bool(a == b)


def metrics_match(recorded: dict[str, Any], recomputed: dict[str, Any]) -> bool:
    return _close(recorded, recomputed)


__all__ = ["EVALUATION_DEVICE", "EVALUATOR_VERSION", "METRIC_TOLERANCE", "build_evidence", "clean_gold_status",
           "evaluations_of",
           "evaluations_path", "events", "evidence_fingerprint", "evidence_problems", "file_sha256", "gold_fingerprint",
           "invalidate_stale_evaluations", "invalidated_ids", "is_stale", "latest_evaluation", "latest_verification",
           "metrics_digest", "metrics_match", "record_evaluation", "record_verification", "weights_file"]
