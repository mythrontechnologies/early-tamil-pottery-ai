"""Model registry: every trained version, its lineage, its evaluation, and the decisions about it.

The registry is an append-only, hash-chained ledger of events (``ledgers/model_registry.jsonl``):

    registered           a candidate exists: weights path + fingerprint, the dataset version it was
                         trained on, its parent model, the strategy, validation metrics, the regression
                         comparison and the gate verdict, its DATA DOMAIN and DATA EXPOSURE (which
                         images / artifacts / dataset version it has seen), and who operated it
    provenance_recorded  data domain + exposure added for a version registered without them (derived
                         from the run's own manifest, whose SHA-256 is recorded); never removes exposure
    regated              the candidate was evaluated again against the model that is current NOW
    promoted             a named approver made it the current model for its task
    rejected             the gate failed or a person declined it (the weights are kept for audit)
    rolled_back          the current model goes back to an earlier promoted version, with a reason

Promotion is refused unless the candidate's gate passed AGAINST THE MODEL THAT IS CURRENT at the
time of promotion (another promotion or a rollback since the evaluation makes it stale: re-gate
first), its evaluation evidence is complete, and (research) it is not a mixed-domain experiment.

**The gate verdict stored with ``registered`` / ``regated`` is NOT trusted.** Promotion requires the
evaluation evidence in ``evaluations.jsonl`` (:mod:`src.learning.evaluation`): every reference it
names (candidate weights file + fingerprint, current parent, dataset snapshot, gold set,
near-duplicate graph, exposure manifest, configuration, evaluator version) is re-derived and
compared, the gate is RECOMPUTED from the recorded metrics, and a verification that re-computed those
metrics from the weights must exist (:func:`src.learning.incremental.verify_evaluation`). All of this
runs under the registry lock, in the same step as the append. The fingerprints are SHA-256 hashes,
not signatures: code that can write the ledgers can still forge a consistent set of records; that is
detectable by re-running the verification (``audit-promotions``), not prevented.

The current model of a task is derived by replaying these events; nothing is ever edited.
Weights are loaded with ``weights_only=True`` and their fingerprint is re-checked
(:mod:`src.learning.recognition`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.integrity import IntegrityError, append_line, locked, read_consistent

from . import LearningError, LearningPaths, check_task, domain_marker, utc_now

log = logging.getLogger(__name__)

KINDS = ("recognizer", "ssl_encoder", "region_scorer")
EVENTS = ("registered", "provenance_recorded", "regated", "promoted", "rejected", "rolled_back")
#: Where a model's training pixels came from.
DATA_DOMAINS = ("real_archaeological", "synthetic", "mixed", "unknown")


def exposure_problems(exposure: Any) -> list[str]:
    """Why an exposure manifest cannot be relied on (empty = complete). A complete manifest lists the
    image ids and artifact ids seen (lists of non-empty strings), is not marked incomplete, and does
    not name images without naming any artifact."""
    if exposure is None:
        return ["no exposure manifest recorded"]
    if not isinstance(exposure, dict):
        return [f"exposure manifest is a {type(exposure).__name__}, not a mapping"]
    out: list[str] = []
    for k in ("image_ids", "artifact_ids"):
        v = exposure.get(k)
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
            out.append(f"exposure.{k} must be a list of ids")
    if exposure.get("incomplete") or exposure.get("unknown"):
        out.append("exposure manifest is marked incomplete")
    if not out and exposure["image_ids"] and not exposure["artifact_ids"]:
        out.append("exposure lists images but no artifacts")
    return out


class Registry:
    """Model registry. Every event is appended under the ledger's cross-process lock, and every
    DECISION (register, re-gate, promote, reject, roll back, provenance) re-reads the ledger and checks
    its preconditions while holding that lock, so two processes can never both act on the same state
    (e.g. two candidates gated against the same parent cannot both be promoted)."""

    def __init__(self, paths: LearningPaths) -> None:
        self.paths = paths

    @property
    def path(self) -> Path:
        return self.paths.registry

    def events(self) -> list[dict[str, Any]]:
        # read under the ledger lock (never a half-written append), after recovery, only if it verifies
        try:
            return [json.loads(x) for x in read_consistent(self.path)]
        except IntegrityError as exc:
            raise LearningError(str(exc)) from exc

    def _append(self, event: dict[str, Any]) -> dict[str, Any]:
        event = {**event, "created_utc": utc_now(), "domain": self.paths.domain}
        append_line(self.path, json.dumps(event, ensure_ascii=False, sort_keys=True))
        log.info("registry %s: %s", event["event"], event.get("version_id"))
        return event

    # ---- queries -------------------------------------------------------------------------
    def versions(self, task: str | None = None, kind: str | None = None) -> list[dict[str, Any]]:
        """Registered versions with later events folded in (decisions, re-gates, provenance), oldest first."""
        out: dict[str, dict[str, Any]] = {}
        for e in self.events():
            vid = str(e.get("version_id") or "")
            if e["event"] == "registered":
                out[vid] = {**e, "status": "candidate", "decisions": [],
                            "gate_against": e.get("gate_against", e.get("parent_version"))}
            elif vid not in out:
                continue
            elif e["event"] in ("promoted", "rejected"):
                out[vid]["status"] = e["event"]
                out[vid]["decisions"].append(e)
            elif e["event"] == "regated":
                v = out[vid]
                v["gate"], v["gate_against"], v["regression"] = e["gate"], e["against"], e.get("regression")
                v["metrics"] = {**(v.get("metrics") or {}), "parent_val": e.get("parent_val"),
                                "val": e.get("val") or (v.get("metrics") or {}).get("val")}
                v.setdefault("regates", []).append(e)
            elif e["event"] == "provenance_recorded":
                v = out[vid]
                v["data_domain"] = e["data_domain"]
                old = v.get("exposure") or {}
                new = e["exposure"]
                v["exposure"] = {**new, "image_ids": sorted(set(old.get("image_ids", [])) | set(new.get("image_ids", []))),
                                 "artifact_ids": sorted(set(old.get("artifact_ids", [])) | set(new.get("artifact_ids", [])))}
        rows = list(out.values())
        if task:
            rows = [r for r in rows if r["task"] == task]
        if kind:
            rows = [r for r in rows if r["kind"] == kind]
        return rows

    def get(self, version_id: str) -> dict[str, Any]:
        for v in self.versions():
            if v["version_id"] == version_id:
                return v
        raise LearningError(f"unknown model version {version_id!r}")

    def find_by_weights(self, weights: Path | str) -> dict[str, Any] | None:
        """The registered version whose weights file is ``weights`` (resolved), if any."""
        target = Path(weights).resolve()
        for v in self.versions():
            w = Path(v["weights"])
            if (w if w.is_absolute() else self.paths.models.parent / w).resolve() == target:
                return v
        return None

    def current(self, task: str, kind: str = "recognizer") -> dict[str, Any] | None:
        """The promoted model in use, after rollbacks."""
        cur: str | None = None
        known = {v["version_id"]: v for v in self.versions(task, kind)}
        for e in self.events():
            if e.get("task") != task or e.get("kind", kind) != kind:
                continue
            if e["event"] == "promoted" and e["version_id"] in known:
                cur = e["version_id"]
            elif e["event"] == "rolled_back" and e.get("to_version") in known:
                cur = e["to_version"]
        return known.get(cur) if cur else None

    def history(self, task: str, kind: str = "recognizer") -> list[dict[str, Any]]:
        return [e for e in self.events() if e.get("task") == task and e.get("kind", kind) == kind]

    def next_version_id(self, task: str, kind: str) -> str:
        n = len(self.versions(task, kind)) + 1
        return f"{kind}-{task}-v{n:03d}"

    def operators(self, version_id: str) -> list[str]:
        """Everyone who trained, ran or approved a version (may not accept its predictions, rule L13)."""
        v = self.get(version_id)
        out = set(v.get("operators") or [])
        out |= {d.get("approver") for d in v["decisions"] if d.get("approver")}
        return sorted(x for x in out if x)

    def exposure(self, version_id: str) -> dict[str, Any] | None:
        """What a version has seen, or None when it was never recorded (unknown = assume everything)."""
        return self.get(version_id).get("exposure")

    def data_domain(self, version_id: str) -> str:
        d = self.get(version_id).get("data_domain")
        return d if d in DATA_DOMAINS else "unknown"

    def exposure_by_artifact(self) -> tuple[dict[str, list[tuple[str, str]]], list[str]]:
        """(artifact -> [(version_id, kind)] that saw it, versions whose exposure is unknown)."""
        out: dict[str, list[tuple[str, str]]] = {}
        unknown: list[str] = []
        for v in self.versions():
            ex = v.get("exposure")
            if ex is None or exposure_problems(ex):   # missing, malformed or incomplete: treated as unknown
                unknown.append(v["version_id"])
                continue
            for a in ex["artifact_ids"]:
                out.setdefault(a, []).append((v["version_id"], v["kind"]))
        return out, unknown

    def exposed_artifacts(self) -> tuple[set[str], list[str]]:
        """(artifacts any registered model / encoder has seen, versions whose exposure is unknown)."""
        by_art, unknown = self.exposure_by_artifact()
        return set(by_art), unknown

    # ---- events --------------------------------------------------------------------------
    def _register_unlocked(self, *, task: str, kind: str, weights: Path | str, fingerprint: str, dataset_version: int | None,
                 dataset_fingerprint: str | None, parent_version: str | None, strategy: str,
                 metrics: dict[str, Any], gate: dict[str, Any] | None = None,
                 regression: dict[str, Any] | None = None, config: dict[str, Any] | None = None,
                 environment: dict[str, Any] | None = None, version_id: str | None = None,
                 data_domain: str = "unknown", exposure: dict[str, Any] | None = None,
                 operators: list[str] | None = None, experiment: dict[str, Any] | None = None) -> dict[str, Any]:
        check_task(task)
        if kind not in KINDS:
            raise LearningError(f"unknown model kind {kind!r}; use one of {KINDS}")
        if data_domain not in DATA_DOMAINS:
            raise LearningError(f"unknown data domain {data_domain!r}; use one of {DATA_DOMAINS}")
        vid = version_id or self.next_version_id(task, kind)
        if any(v["version_id"] == vid for v in self.versions()):
            raise LearningError(f"model version {vid} is already registered")
        return self._append({"event": "registered", "version_id": vid, "task": task, "kind": kind,
                             "weights": Path(weights).as_posix(), "fingerprint": fingerprint,
                             "dataset_version": dataset_version, "dataset_fingerprint": dataset_fingerprint,
                             "parent_version": parent_version, "gate_against": parent_version, "strategy": strategy,
                             "metrics": metrics, "gate": gate, "regression": regression, "config": config or {},
                             "environment": environment or {}, "data_domain": data_domain, "exposure": exposure,
                             "operators": sorted(set(operators or [])), "experiment": experiment,
                             **domain_marker(self.paths.domain)})

    def _record_provenance_unlocked(self, version_id: str, *, data_domain: str, exposure: dict[str, Any], source: str,
                          source_sha256: str, by: str, reason: str) -> dict[str, Any]:
        """Add data domain + exposure to a version registered without them (derived from ``source``,
        e.g. its run.json, whose SHA-256 is recorded). Exposure is only ever added to, never removed."""
        from src.governance import policy

        if policy.is_protected(self.path):                # a recorded human decision: authenticated approver
            from .reviewers import require_actor

            require_actor(self.paths, by, "approve_model")
        v = self.get(version_id)
        if data_domain not in DATA_DOMAINS:
            raise LearningError(f"unknown data domain {data_domain!r}")
        if v.get("exposure") is not None and v.get("data_domain") not in (None, "unknown"):
            raise LearningError(f"{version_id} already records its domain and exposure")
        if not by.strip() or not reason.strip() or not source.strip():
            raise LearningError("provenance names its source, who recorded it and why")
        for k in ("image_ids", "artifact_ids"):
            if not isinstance(exposure.get(k), list):
                raise LearningError(f"exposure lists {k}")
        return self._append({"event": "provenance_recorded", "version_id": version_id, "task": v["task"],
                             "kind": v["kind"], "data_domain": data_domain, "exposure": exposure, "source": source,
                             "source_sha256": source_sha256, "by": by.strip(), "reason": reason.strip()})

    def _record_regate_unlocked(self, version_id: str, *, against: str | None, gate: dict[str, Any], val: dict[str, Any],
                      parent_val: dict[str, Any] | None, regression: dict[str, Any] | None,
                      evaluation_id: str | None = None) -> dict[str, Any]:
        v = self.get(version_id)
        if v["status"] != "candidate":
            raise LearningError(f"{version_id} is {v['status']}; only a candidate is re-gated")
        return self._append({"event": "regated", "version_id": version_id, "task": v["task"], "kind": v["kind"],
                             "against": against, "gate": gate, "val": val, "parent_val": parent_val,
                             "regression": regression, "evaluation_id": evaluation_id})

    def stale_candidates(self, task: str, kind: str, new_current: str | None) -> list[str]:
        """Candidates whose evaluation compared them with a model other than ``new_current``."""
        return sorted(v["version_id"] for v in self.versions(task, kind)
                      if v["status"] == "candidate" and v.get("gate_against") != new_current)

    def promotion_problems(self, version_id: str) -> list[str]:
        """Why ``version_id`` cannot be promoted now (empty = it can)."""
        v = self.get(version_id)
        p: list[str] = []
        if v["status"] != "candidate":
            return [f"{version_id} is {v['status']}; only a candidate can be promoted"]
        if v["kind"] != "recognizer":
            return p
        gate = v.get("gate") or {}
        cur = self.current(v["task"], v["kind"])
        cur_id = cur["version_id"] if cur else None
        if not gate:
            p.append("no gate verdict recorded (evaluation evidence missing)")
        elif not gate.get("passed"):
            p.append(f"failed its validation / regression gate: {gate.get('reasons')}")
        if v.get("gate_against") != cur_id:
            p.append(f"stale evaluation: gated against {v.get('gate_against') or 'no model'}, but the current model is "
                     f"{cur_id or 'none'} (a promotion or rollback happened since); re-gate it "
                     "(python -m src.learning regate --version ...)")
        val = (v.get("metrics") or {}).get("val") or {}
        if not val.get("n"):
            p.append("no validation evaluation recorded")
        if cur_id and not (v.get("metrics") or {}).get("parent_val"):
            p.append("no comparison with the current model recorded")
        if self.paths.domain == "research" and (v.get("experiment") or v.get("data_domain") != "real_archaeological"):
            p.append(f"a {v.get('data_domain')} / experiment-mode model is reported separately and cannot become the "
                     "research model")
        from .evaluation import evidence_problems

        # the verdict above came from the caller; the evidence check re-derives and recomputes everything
        p += [f"evidence: {x}" for x in evidence_problems(self.paths, v, cur) if x not in p]
        return p

    def _promote_unlocked(self, version_id: str, *, approver: str, note: str = "") -> dict[str, Any]:
        from .reviewers import require_actor

        if not approver.strip():
            raise LearningError("a promotion names its approver")
        require_actor(self.paths, approver, "approve_model")
        v = self.get(version_id)
        problems = self.promotion_problems(version_id)
        if problems:
            raise LearningError(f"{version_id} cannot be promoted:\n  - " + "\n  - ".join(problems))
        if approver.strip() in (v.get("operators") or []):
            raise LearningError(f"{approver} operated {version_id}; another person approves its promotion")
        evidence: dict[str, Any] = {}
        if v["kind"] == "recognizer":
            from .evaluation import latest_evaluation, latest_verification

            ev = latest_evaluation(self.paths, version_id)
            ver = latest_verification(self.paths, ev) if ev else None
            evidence = {"evaluation_id": ev["evaluation_id"] if ev else None,
                        "evidence_fingerprint": ev["evidence_fingerprint"] if ev else None,
                        "verification_digest": ver["recomputed_metrics_digest"] if ver else None,
                        "graph_fingerprint": ev.get("graph_fingerprint") if ev else None,
                        "gold_fingerprint": ev.get("gold_fingerprint") if ev else None}
        return self._append({"event": "promoted", "version_id": version_id, "task": v["task"], "kind": v["kind"],
                             "approver": approver.strip(), "note": note, "against": v.get("gate_against"),
                             "evidence": evidence,
                             "stale_candidates": [c for c in self.stale_candidates(v["task"], v["kind"], version_id)
                                                  if c != version_id]})

    def _reject_unlocked(self, version_id: str, *, by: str, reasons: list[str]) -> dict[str, Any]:
        v = self.get(version_id)
        if v["status"] != "candidate":
            raise LearningError(f"{version_id} is {v['status']}; only a candidate can be rejected")
        return self._append({"event": "rejected", "version_id": version_id, "task": v["task"], "kind": v["kind"],
                             "by": by, "reasons": list(reasons)})

    def _rollback_unlocked(self, task: str, *, to_version: str, by: str, reason: str, kind: str = "recognizer") -> dict[str, Any]:
        from .reviewers import require_actor

        target = self.get(to_version)
        if target["status"] != "promoted" or target["task"] != task or target["kind"] != kind:
            raise LearningError(f"{to_version} was never a promoted {kind} for {task}; rollback goes to a promoted version")
        cur = self.current(task, kind)
        if cur and cur["version_id"] == to_version:
            raise LearningError(f"{to_version} is already the current model")
        if not by.strip() or not reason.strip():
            raise LearningError("a rollback names who did it and why")
        require_actor(self.paths, by, "approve_model")
        # every candidate evaluated against another model is now stale (re-gate before promotion)
        return self._append({"event": "rolled_back", "task": task, "kind": kind,
                             "from_version": cur["version_id"] if cur else None, "to_version": to_version,
                             "version_id": to_version, "by": by, "reason": reason,
                             "stale_candidates": self.stale_candidates(task, kind, to_version)})

    # ---- locked decisions: precondition checks and the append are one atomic step -------------------
    def _atomic(self, fn: Any, *args: Any, **kw: Any) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with locked(self.path):
            return fn(*args, **kw)

    def register(self, **kw: Any) -> dict[str, Any]:
        return self._atomic(self._register_unlocked, **kw)

    def record_provenance(self, version_id: str, **kw: Any) -> dict[str, Any]:
        return self._atomic(self._record_provenance_unlocked, version_id, **kw)

    def record_regate(self, version_id: str, **kw: Any) -> dict[str, Any]:
        return self._atomic(self._record_regate_unlocked, version_id, **kw)

    def promote(self, version_id: str, *, approver: str, note: str = "") -> dict[str, Any]:
        """Promote under the registry lock: the stale-parent / gate / evidence checks and the append
        cannot interleave with another promotion or rollback (in any process)."""
        return self._atomic(self._promote_unlocked, version_id, approver=approver, note=note)

    def reject(self, version_id: str, *, by: str, reasons: list[str]) -> dict[str, Any]:
        return self._atomic(self._reject_unlocked, version_id, by=by, reasons=reasons)

    def rollback(self, task: str, *, to_version: str, by: str, reason: str, kind: str = "recognizer") -> dict[str, Any]:
        return self._atomic(self._rollback_unlocked, task, to_version=to_version, by=by, reason=reason, kind=kind)


__all__ = ["DATA_DOMAINS", "EVENTS", "KINDS", "Registry", "exposure_problems"]
