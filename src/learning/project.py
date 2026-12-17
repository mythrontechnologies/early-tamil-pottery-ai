"""Project initialisation state: when the reviewer registry may be started, and how a conflict is seen.

The reviewer registry is started ONCE by :meth:`src.learning.reviewers.ReviewerRegistry.bootstrap`.
This module decides whether that is still allowed and records the decision in its own append-only,
hash-chained ledger ``project.jsonl``:

    project_initialized            the registry was started: a random ``project_instance_id``, the first
                                   administrator, the mode (``ordinary`` | ``recovery``) and the inventory
                                   of research activity that existed at that moment
    bootstrap_recovery_requested   step 1 of the recovery procedure (see below)

**Research activity** (:func:`research_activity`) is everything that shows the project is already in
use: registered models / encoders, predictions, reviews, dataset snapshots, gold freezes, partition
migrations, evaluations, recorded near-duplicate graphs, review queues, training-run files under the
model directory, any trace of a reviewer registry (its record file, ledger, journal or lock) and any
earlier project record. An ORDINARY bootstrap is refused when any of it exists - so deleting the
reviewer registry of a working project never reopens it.

**Recovery procedure** (a project that has activity but no registry, e.g. the registry was lost, or
- as in this repository - research material was produced before the registry existed):

1. ``request_recovery`` records the full activity inventory and its fingerprint, who asks and why.
2. ``bootstrap(..., recovery=...)`` must cite that request id and the SAME inventory fingerprint
   (recomputed at bootstrap: anything created since invalidates the request), name a second person
   who reviewed the request (``reviewed_by``, not the new administrator) and a written reference.

The request and the bootstrap are both recorded; nothing is deleted or rewritten.

**Two clones.** Every initialisation draws a random ``project_instance_id`` that is written both here
and into the registry's bootstrap event. Two clones that each bootstrap hold different ids; merging
them is detected (:func:`project_problems`): concatenated ledgers break the hash chain, a registry
taken from the other clone names the wrong instance, and two initialisation events are a conflict.
While a conflict exists every research decision that needs the registry is refused.

**What this cannot do.** There is no central identity service: two clones that never merge are never
compared, a person who deletes EVERY learning ledger (or the whole directory) leaves nothing to
detect locally (version control history is then the only record), and ``reviewed_by`` /
``requested_by`` are typed names, not authenticated identities. See docs/IMPLEMENTATION_STATUS.md.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from src.integrity import append_line, journal_path, ledger_path, read_consistent

from . import LearningError, LearningPaths, sha256_json, utc_now

PROJECT_SCHEMA_VERSION = "1.0.0"
RECOVERY_STATEMENT = ("Research activity already exists in this project without a usable reviewer registry. The "
                      "named reviewer has inspected the activity inventory below and agrees that a new registry is "
                      "started for it; this is recorded, not authenticated.")
#: Record ledgers whose lines are research activity.
ACTIVITY_LEDGERS = ("model_registry.jsonl", "predictions.jsonl", "reviews.jsonl", "gold_test.jsonl",
                    "partition_migrations.jsonl", "evaluations.jsonl", "duplicate_graphs.jsonl", "queue_manifests.jsonl")
#: Directories (under the ledger directory) whose files are research activity.
ACTIVITY_DIRS = ("datasets", "queues")


class ProjectError(LearningError):
    """A project-initialisation step was refused."""


def project_path(paths: LearningPaths) -> Path:
    return paths.ledgers / "project.jsonl"


def project_events(paths: LearningPaths) -> list[dict[str, Any]]:
    p = project_path(paths)
    if not p.exists() and not ledger_path(p).exists():
        return []
    return [json.loads(x) for x in read_consistent(p)]


def _lines(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(1 for x in p.read_bytes().split(b"\n") if x.strip())


def _files(d: Path) -> list[Path]:
    return sorted(f for f in d.rglob("*") if f.is_file()) if d.is_dir() else []


def research_activity(paths: LearningPaths, *, include_project: bool = True) -> list[dict[str, Any]]:
    """Everything recorded that shows the project is in use (see the module docstring), as
    ``[{"source", "kind", "count"}]`` sorted by source. Empty = a genuinely new project."""
    out: list[dict[str, Any]] = []
    for name in ACTIVITY_LEDGERS:
        p = paths.ledgers / name
        n = _lines(p)
        if n or ledger_path(p).exists():
            out.append({"source": name, "kind": "ledger", "count": n})
    for d in ACTIVITY_DIRS:
        fs = [f for f in _files(paths.ledgers / d) if not f.name.endswith(".lock")]
        if fs:
            out.append({"source": f"{d}/", "kind": "directory", "count": len(fs)})
    for name in ("lexicon.jsonl", "inscription_reviews.jsonl"):          # src/epigraphy (lexicon, review)
        ep = paths.ledgers.parent / "epigraphy" / name
        if _lines(ep) or ledger_path(ep).exists():
            out.append({"source": f"epigraphy/{name}", "kind": "ledger", "count": _lines(ep)})
    fs = _files(paths.models)
    if fs:
        out.append({"source": "models/", "kind": "training_run_files", "count": len(fs)})
    rv = paths.ledgers / "reviewers.jsonl"
    traces = [x.name for x in (rv, ledger_path(rv), journal_path(rv)) if x.exists()]
    if traces:
        out.append({"source": "reviewers.jsonl", "kind": "reviewer_registry_trace", "count": _lines(rv),
                    "files": traces})
    pp = project_path(paths)
    if include_project and (pp.exists() or ledger_path(pp).exists()):
        out.append({"source": "project.jsonl", "kind": "project_record", "count": _lines(pp)})
    return sorted(out, key=lambda r: r["source"])


def inventory_fingerprint(activity: list[dict[str, Any]]) -> str:
    return sha256_json(activity)


def initialization(paths: LearningPaths) -> dict[str, Any] | None:
    """The project's (first) initialisation event, if any."""
    return next((e for e in project_events(paths) if e["event"] == "project_initialized"), None)


def project_state(paths: LearningPaths) -> dict[str, Any]:
    """A summary for status pages: initialised or not, by whom, in which mode, and any conflict."""
    init = initialization(paths)
    return {"initialized": init is not None, "project_instance_id": (init or {}).get("project_instance_id"),
            "administrator": (init or {}).get("administrator"), "mode": (init or {}).get("mode"),
            "problems": project_problems(paths)}


def project_problems(paths: LearningPaths, registry_events: list[dict[str, Any]] | None = None) -> list[str]:
    """Conflicts between the project record and the reviewer registry (empty = consistent)."""
    from .reviewers import ReviewerRegistry

    p: list[str] = []
    try:
        evs = project_events(paths)
    except Exception as exc:  # noqa: BLE001 - an unreadable project record is itself the finding
        return [f"project.jsonl cannot be read: {exc}"]
    inits = [e for e in evs if e["event"] == "project_initialized"]
    if len(inits) > 1:
        p.append(f"{len(inits)} project initialisations are recorded ({[e['project_instance_id'] for e in inits]}): "
                 "two independently started registries were merged; reconcile them (docs/IMPLEMENTATION_STATUS.md)")
    reg = ReviewerRegistry(paths).events() if registry_events is None else registry_events
    boots = [e for e in reg if e.get("source") in ("bootstrap", "bootstrap_recovery")]
    if len(boots) > 1:
        p.append(f"the reviewer registry holds {len(boots)} bootstrap events; only one is ever allowed")
    if inits and not reg:
        p.append("the project was initialised but the reviewer registry is missing or empty: restore reviewers.jsonl "
                 "(and its .ledger) from version control")
    if inits and boots:
        ids = {e.get("project_instance_id") for e in boots}
        if ids != {inits[0]["project_instance_id"]}:
            p.append(f"the reviewer registry belongs to project instance {sorted(map(str, ids))}, but this project was "
                     f"initialised as {inits[0]['project_instance_id']}: the registry comes from another clone")
    if boots and not inits and any(e.get("project_instance_id") for e in boots):
        p.append("the reviewer registry names a project instance but project.jsonl is missing: restore it from "
                 "version control")
    return p


def request_recovery(paths: LearningPaths, *, requested_by: str, reason: str) -> dict[str, Any]:
    """Step 1 of the recovery procedure: record the activity inventory that the bootstrap must cite."""
    if paths.domain != "research":
        raise ProjectError("the recovery procedure is for the research reviewer registry")
    from src.governance.auth import require_authenticated

    if not requested_by.strip() or not reason.strip():
        raise ProjectError("a recovery request names who asks and why")
    require_authenticated(project_path(paths), requested_by, paths, kinds=("bootstrap",))
    from .reviewers import ReviewerRegistry

    if ReviewerRegistry(paths).events():
        raise ProjectError("the reviewer registry exists; recovery is only for a project without one")
    activity = research_activity(paths, include_project=False)
    from src.governance import policy

    if not activity and not policy.is_protected(project_path(paths)):
        raise ProjectError("no research activity exists; use the ordinary bootstrap")
    rec = {"event": "bootstrap_recovery_requested", "request_id": f"recovery_{uuid.uuid4().hex[:12]}",
           "requested_by": requested_by.strip(), "reason": reason.strip(), "activity": activity,
           "inventory_fingerprint": inventory_fingerprint(activity), "statement": RECOVERY_STATEMENT}
    return _append(paths, rec)


def approve_recovery(paths: LearningPaths, *, request_id: str, inventory_fingerprint_: str, approved_by: str,
                     reference: str) -> dict[str, Any]:
    """The SECOND person's separate action: approve a recovery request before anyone can use it."""
    from src.governance.auth import require_authenticated

    authn = require_authenticated(project_path(paths), approved_by, paths, kinds=("bootstrap",))
    req = next((e for e in project_events(paths)
                if e["event"] == "bootstrap_recovery_requested" and e["request_id"] == request_id), None)
    if req is None:
        raise ProjectError(f"no recovery request {request_id!r} is recorded in project.jsonl")
    if approved_by.strip() == req["requested_by"]:
        raise ProjectError("the request is approved by someone other than the person who made it")
    if inventory_fingerprint_ != req["inventory_fingerprint"] or not reference.strip():
        raise ProjectError("an approval cites the request's inventory fingerprint and a written reference")
    return _append(paths, {"event": "bootstrap_recovery_approved", "request_id": request_id,
                           "inventory_fingerprint": inventory_fingerprint_, "approved_by": approved_by.strip(),
                           "reference": reference.strip(), "authentication": authn})


def interrupted_initialization(paths: LearningPaths, recovery: dict[str, Any]) -> dict[str, Any] | None:
    """An initialisation already recorded for this request (the registry line was never written)."""
    return next((e for e in project_events(paths) if e["event"] == "project_initialized"
                 and e.get("recovery_request_id") == recovery.get("request_id")), None)


def check_recovery(paths: LearningPaths, recovery: dict[str, Any], admin_id: str, *,
                   require_approval: bool = False) -> dict[str, Any]:
    """Step 2 checks (called by the bootstrap under the registry lock). Returns the request."""
    rid = str(recovery.get("request_id", "")).strip()
    fp = str(recovery.get("inventory_fingerprint", "")).strip()
    reviewed_by = str(recovery.get("reviewed_by", "")).strip()
    reference = str(recovery.get("reference", "")).strip()
    if not rid or not fp or not reviewed_by or not reference:
        raise ProjectError("a recovery bootstrap cites the request id, its inventory fingerprint, the person who "
                           "reviewed it (reviewed_by) and a written reference")
    if reviewed_by == admin_id:
        raise ProjectError("the recovery request is reviewed by someone other than the new administrator")
    evs = project_events(paths)
    req = next((e for e in evs if e["event"] == "bootstrap_recovery_requested" and e["request_id"] == rid), None)
    if req is None:
        raise ProjectError(f"no recovery request {rid!r} is recorded in project.jsonl")
    if require_approval and not any(e["event"] == "bootstrap_recovery_approved" and e["request_id"] == rid
                                    and e["approved_by"] == reviewed_by and e["approved_by"] != admin_id for e in evs):
        raise ProjectError("the second person has not approved this request: they record their own approval "
                           "(bootstrap-recovery-approve) before the bootstrap")
    used = [e for e in evs if e["event"] == "project_initialized" and e.get("recovery_request_id") == rid]
    if used:
        from .reviewers import ReviewerRegistry

        # safe completion of an interrupted initialisation: same request, same administrator, still no registry
        if ReviewerRegistry(paths).events() or used[0]["administrator"] != admin_id:
            raise ProjectError(f"recovery request {rid} was already used")
    if fp != req["inventory_fingerprint"]:
        raise ProjectError("the cited inventory fingerprint is not the request's")
    now = research_activity(paths, include_project=False)
    if inventory_fingerprint(now) != fp:
        raise ProjectError("research activity changed since the recovery request was recorded; review it again "
                           f"(request: {req['activity']}; now: {now})")
    return req


def record_initialization(paths: LearningPaths, *, administrator: str, mode: str, activity: list[dict[str, Any]],
                          recovery: dict[str, Any] | None = None) -> dict[str, Any]:
    """Append ``project_initialized`` (called by the bootstrap under the registry lock)."""
    rec: dict[str, Any] = {"event": "project_initialized", "project_instance_id": uuid.uuid4().hex,
                           "administrator": administrator, "mode": mode, "activity": activity,
                           "inventory_fingerprint": inventory_fingerprint(activity)}
    if recovery is not None:
        rec |= {"recovery_request_id": recovery["request_id"], "reviewed_by": recovery["reviewed_by"].strip(),
                "reference": recovery["reference"].strip()}
    return _append(paths, rec)


def _append(paths: LearningPaths, rec: dict[str, Any]) -> dict[str, Any]:
    out = {"project_schema_version": PROJECT_SCHEMA_VERSION, "domain": paths.domain, "created_utc": utc_now(), **rec}
    p = project_path(paths)
    p.parent.mkdir(parents=True, exist_ok=True)
    append_line(p, json.dumps(out, ensure_ascii=False, sort_keys=True))
    return out


__all__ = ["ACTIVITY_DIRS", "ACTIVITY_LEDGERS", "PROJECT_SCHEMA_VERSION", "RECOVERY_STATEMENT", "ProjectError",
           "approve_recovery", "check_recovery", "initialization", "interrupted_initialization", "inventory_fingerprint", "project_events", "project_path",
           "project_problems", "project_state", "record_initialization", "request_recovery", "research_activity"]
