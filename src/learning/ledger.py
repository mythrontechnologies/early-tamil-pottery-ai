"""Append-only, hash-chained ledgers of model predictions and human review decisions.

    predictions.jsonl   every model / heuristic output shown for review (``ai_prediction``)
    reviews.jsonl       every human decision about an item

Both are chained with :mod:`src.integrity`: an edited, deleted or hand-appended line is detected
and blocks every later append and every dataset snapshot.

Review decisions (the item's state is ``unreviewed`` until the first review):

    accepted     the prediction shown is correct as given (glyph: its top-1 label; region: the box)
    corrected    the reviewer gives the right label (glyph) or a corrected box (region)
    rejected     there is no sign / no inscription here (a false detection)
    disputed     the evidence supports more than one reading; at least two readings are recorded
    unreadable   a sign / inscription is present but cannot be read

Rules (checked on every append, together with the existing ledger):

    L1  decision is one of the five above
    L2  the reviewer is a person: role project_annotator | expert (research) or synthetic_oracle
        (synthetic only). A model, an "ai" id or a role ai_model can never review.
    L3  an expert names a qualification (research)
    L4  accepted needs a prediction of the same item; the label is that prediction's top-1
    L5  corrected gives a label (glyph) or a region (region task) different from the prediction
    L6  disputed records >= 2 distinct readings and no single label
    L7  unreadable / rejected carry no label
    L8  readings: non-empty text, confidence from the annotation vocabulary, a source
    L9  a label is never "?" (use unreadable) and never a sentinel
    L10 the item and the ledger belong to the same domain; the item exists
    L11 supersedes names a CURRENT earlier review of the same item, and either the reviewer's own
        (a versioned self-correction) or - research - a LOWER-authority reviewer's decision when the
        reviewer holds supersede_lower. A lower or equal authority never silently replaces another
        reviewer's decision.
    L12 ids are unique; the record is well-formed
    L13 a reviewer may not accept a prediction of a model they trained, ran or approved
    L14 one current decision per reviewer and item: a second decision must supersede the first
        (so a reviewer's own correction never shows up as an artificial dispute)
    L15 research: the reviewer is registered and active in the reviewer registry, the record's
        role is the registered role, and the role holds the decision's permission
        (:mod:`src.learning.reviewers`)

Every record stays in the ledger forever; ``heads`` is the current effective state and
``history`` the full record of an item.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.governance import access
from src.integrity import IntegrityError, append_line, append_lines, read_consistent, recover_interrupted, verify

from . import LearningError, LearningPaths, check_domain, check_task, utc_now
from .items import REGION_CONVENTION, region_problems
from .reviewers import DECISION_PERMISSION, VERIFYING_ROLES, Reviewer, ReviewerRegistry, authority, looks_like_software

log = logging.getLogger(__name__)

REVIEW_SCHEMA_VERSION = "1.0.0"
PREDICTION_SCHEMA_VERSION = "1.0.0"
DECISIONS = ("accepted", "corrected", "rejected", "disputed", "unreadable")
STATES = ("unreviewed", *DECISIONS)
HUMAN_ROLES = ("project_annotator", "expert", "senior_expert")
ORACLE_ROLE = "synthetic_oracle"
CONFIDENCES = ("high", "moderate", "low", "very_low", "unknown")
SCORE_KINDS = ("calibrated_probability", "uncalibrated_softmax", "heuristic_score")
EVIDENCE_TYPES = ("visual", "palaeography", "comparative_inscription", "publication", "context", "other")
_SENTINELS = {"unknown", "not_available", "not_applicable", ""}


class ReviewRejected(LearningError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("review rejected:\n  - " + "\n  - ".join(problems))


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _read(path: Path) -> list[dict[str, Any]]:
    """Records read under the ledger lock (never a half-written append), after recovery, only if the
    file verifies."""
    if not path.exists():
        return []
    try:
        return [json.loads(x) for x in read_consistent(path)]
    except IntegrityError as exc:
        raise LearningError(str(exc)) from exc


def _check_integrity(path: Path) -> None:
    recover_interrupted(path)
    rep = verify(path)
    if not rep.ok:
        raise LearningError(f"{path.name} fails its integrity check: " + "; ".join(rep.problems))


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #


def make_prediction(item: Any, *, model: dict[str, Any], top_k: list[dict[str, Any]], score_kind: str,
                    uncertainty: dict[str, Any] | None = None, abstained: bool = False,
                    region: dict[str, float] | None = None) -> dict[str, Any]:
    """A prediction record. ``model`` names at least ``version_id`` and ``kind``; ``top_k`` is
    ``[{"label", "score"}]`` best first (region task: ``[{"label": "inscription", "score"}]``)."""
    if score_kind not in SCORE_KINDS:
        raise LearningError(f"unknown score kind {score_kind!r}; use one of {SCORE_KINDS}")
    if not model.get("version_id") or not model.get("kind"):
        raise LearningError("a prediction names its model version_id and kind")
    return {
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "prediction_id": new_id("prd"),
        "domain": item.domain,
        "task": item.task,
        "item_id": item.item_id,
        "item": item.spec(),
        "model": dict(model),
        "top_k": [{"label": str(t["label"]), "score": round(float(t["score"]), 6)} for t in top_k],
        "score_kind": score_kind,
        "uncertainty": {k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in (uncertainty or {}).items()},
        "abstained": bool(abstained),
        "region": region or dict(item.region),
        "provenance_type": "ai_prediction",
        "is_evidence": False,
        "created_utc": utc_now(),
    }


@dataclass
class PredictionLedger:
    paths: LearningPaths

    @property
    def path(self) -> Path:
        return self.paths.predictions

    def all(self) -> list[dict[str, Any]]:
        return [] if access.withheld(self.path) else _read(self.path)

    def by_id(self) -> dict[str, dict[str, Any]]:
        return {p["prediction_id"]: p for p in self.all()}

    def latest_for_items(self, model_version: str | None = None) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for p in self.all():
            if model_version is None or p["model"].get("version_id") == model_version:
                out[p["item_id"]] = p
        return out

    def append_many(self, predictions: Iterable[dict[str, Any]]) -> int:
        """Check every record first (all or nothing), then append them in one chained write."""
        _check_integrity(self.path)
        lines = []
        for p in predictions:
            if p.get("domain") != self.paths.domain:
                raise LearningError(f"prediction {p.get('prediction_id')} is {p.get('domain')!r}, ledger is "
                                    f"{self.paths.domain!r} (rule L10)")
            if p.get("provenance_type") != "ai_prediction" or p.get("is_evidence") is not False:
                raise LearningError("a prediction is always provenance ai_prediction and never evidence")
            if not p.get("prediction_id") or not p.get("item_id") or p.get("top_k") is None:
                raise LearningError("a prediction names its prediction_id, item_id and top_k")
            lines.append(json.dumps(p, ensure_ascii=False, sort_keys=True))
        append_lines(self.path, lines)
        return len(lines)


# --------------------------------------------------------------------------- #
# Reviews
# --------------------------------------------------------------------------- #


def make_review(item: Any, decision: str, *, reviewer_id: str, role: str, qualification: str | None = None,
                prediction: dict[str, Any] | None = None, label: str | None = None,
                region: dict[str, float] | None = None, readings: list[dict[str, Any]] | None = None,
                evidence: list[dict[str, Any]] | None = None, notes: str = "", seconds_spent: float | None = None,
                supersedes: str | None = None, verifies_training_labels: bool | None = None) -> dict[str, Any]:
    """A review record. For ``accepted`` the label is taken from the prediction (rule L4). Research
    callers take ``role``, ``qualification`` and ``verifies_training_labels`` from the reviewer
    registry (:func:`review_from_registry`); they are re-checked against it on append (L15)."""
    if decision == "accepted" and prediction is not None and label is None and item.task == "glyph":
        label = prediction["top_k"][0]["label"] if prediction.get("top_k") else None
    reviewer: dict[str, Any] = {"reviewer_id": reviewer_id, "role": role}
    if qualification:
        reviewer["qualification"] = qualification
    if verifies_training_labels is not None:
        reviewer["verifies_training_labels"] = bool(verifies_training_labels)
    rec: dict[str, Any] = {
        "review_schema_version": REVIEW_SCHEMA_VERSION,
        "review_id": new_id("rev"),
        "domain": item.domain,
        "task": item.task,
        "item_id": item.item_id,
        "artifact_id": item.artifact_id,
        "image_sha256": item.image_sha256,
        "prediction_id": prediction["prediction_id"] if prediction else None,
        "decision": decision,
        "label": label,
        "region": region,
        "readings": list(readings or []),
        "evidence": list(evidence or []),
        "notes": notes,
        "reviewer": reviewer,
        "supersedes": supersedes,
        "created_utc": utc_now(),
    }
    if seconds_spent is not None:
        rec["seconds_spent"] = round(float(seconds_spent), 1)
    return rec


def review_from_registry(paths: LearningPaths, item: Any, decision: str, *, reviewer_id: str,
                         **kw: Any) -> dict[str, Any]:
    """A research review whose author fields come from the reviewer registry, not from input."""
    reg = ReviewerRegistry(paths).get(reviewer_id)
    if reg is None:
        raise LearningError(f"{reviewer_id!r} is not in the reviewer registry (python -m src.learning reviewer-add)")
    return make_review(item, decision, reviewer_id=reg.reviewer_id, role=reg.role, qualification=reg.qualification or None,
                       verifies_training_labels="verify_training_label" in reg.permissions, **kw)


def _reviewer_problems(rec: dict[str, Any], domain: str, reviewers: dict[str, Reviewer] | None) -> list[str]:
    p: list[str] = []
    rv = rec.get("reviewer") or {}
    rid, role = str(rv.get("reviewer_id", "")).strip(), rv.get("role")
    if not rid:
        p.append("L2 the reviewer must be named")
    if looks_like_software(rid):
        p.append(f"L2 reviewer {rid!r} looks like software; a model can never review a prediction")
    if domain == "research":
        if role not in HUMAN_ROLES:
            p.append(f"L2 research reviews are made by a person (role {HUMAN_ROLES}), not {role!r}")
        if role in VERIFYING_ROLES and not str(rv.get("qualification", "")).strip():
            p.append("L3 an expert review names the reviewer's qualification")
        if reviewers is None:
            p.append("L15 research reviews are checked against the reviewer registry; none was supplied")
            return p
        reg = reviewers.get(rid)
        if reg is None:
            p.append(f"L15 reviewer {rid!r} is not in the reviewer registry (python -m src.learning reviewer-add)")
        elif not reg.active:
            p.append(f"L15 reviewer {rid!r} is inactive")
        else:
            if role != reg.role:
                p.append(f"L15 the record says role {role!r} but the registry says {reg.role!r}")
            perm = DECISION_PERMISSION.get(str(rec.get("decision")))
            if perm and perm not in reg.permissions:
                p.append(f"L15 reviewer {rid!r} ({reg.role}) lacks the permission {perm!r}")
            if bool(rv.get("verifies_training_labels")) != ("verify_training_label" in reg.permissions):
                p.append("L15 verifies_training_labels must match the registry's verify_training_label permission")
    elif role != ORACLE_ROLE:
        p.append(f"L2 synthetic reviews are simulated by role {ORACLE_ROLE!r}, not {role!r}")
    return p


def _supersession_problems(rec: dict[str, Any], existing: list[dict[str, Any]], domain: str,
                           reviewers: dict[str, Reviewer] | None) -> list[str]:
    """L11 (what may be superseded) and L14 (one current decision per reviewer and item)."""
    p: list[str] = []
    rid = str((rec.get("reviewer") or {}).get("reviewer_id", "")).strip()
    same_item = [r for r in existing if r["item_id"] == rec["item_id"]]
    superseded = {r["supersedes"] for r in existing if r.get("supersedes")}
    own_current = [r for r in same_item if r["reviewer"]["reviewer_id"] == rid and r["review_id"] not in superseded]
    sup = rec.get("supersedes")
    if not sup:
        if own_current:
            p.append(f"L14 {rid} already has a current decision on this item ({own_current[-1]['review_id']}); "
                     "record a correction that supersedes it instead of a second, contradictory decision")
        return p
    prev = next((r for r in existing if r["review_id"] == sup), None)
    if prev is None or prev["item_id"] != rec["item_id"]:
        p.append(f"L11 supersedes {sup} is not an earlier review of this item")
        return p
    if sup in superseded:
        p.append(f"L11 {sup} was already superseded; supersede the current decision instead")
        return p
    prev_rid, prev_role = prev["reviewer"]["reviewer_id"], prev["reviewer"].get("role")
    reg = (reviewers or {}).get(rid) if domain == "research" else None
    if prev_rid == rid:
        if domain == "research" and reg is not None and "supersede_own" not in reg.permissions:
            p.append(f"L11 reviewer {rid!r} may not correct their own decisions")
        others = [r for r in own_current if r["review_id"] != sup]
        if others:
            p.append(f"L14 {rid} has another current decision on this item ({others[-1]['review_id']})")
        return p
    if domain != "research":
        p.append("L11 a synthetic review may only supersede its own earlier review")
        return p
    new_role = (rec.get("reviewer") or {}).get("role")
    if reg is not None and "supersede_lower" not in reg.permissions:
        p.append(f"L11 reviewer {rid!r} ({reg.role}) may not supersede another reviewer's decision")
    if authority(new_role) <= authority(prev_role):
        p.append(f"L11 {rid} ({new_role}) cannot supersede {prev_rid} ({prev_role}): only a higher-authority "
                 "reviewer may replace another reviewer's decision; record your own decision instead (the item "
                 "then shows as disputed)")
    if own_current:
        p.append(f"L14 {rid} already has a current decision on this item ({own_current[-1]['review_id']})")
    return p


def _same_region(a: dict[str, float] | None, b: dict[str, float] | None) -> bool:
    if not a or not b or region_problems(a) or region_problems(b):
        return False
    return all(abs(float(a[k]) - float(b[k])) < 1e-4 for k in ("x", "y", "width", "height"))


def check_review(rec: dict[str, Any], *, domain: str, items: dict[str, Any], predictions: dict[str, dict[str, Any]],
                 existing: list[dict[str, Any]], reviewers: dict[str, Reviewer] | None = None) -> list[str]:
    """Rules L1-L15 for one new review against the existing ledger and (research) the reviewer
    registry. Returns problems (empty = valid)."""
    p: list[str] = []
    for k in ("review_id", "item_id", "decision", "reviewer", "created_utc", "task"):
        if not rec.get(k):
            p.append(f"L12 missing {k}")
    if p:
        return p
    if rec.get("review_schema_version") != REVIEW_SCHEMA_VERSION:
        p.append(f"L12 review_schema_version must be {REVIEW_SCHEMA_VERSION}")
    if any(r["review_id"] == rec["review_id"] for r in existing):
        p.append(f"L12 duplicate review_id {rec['review_id']}")
    decision, task = rec["decision"], rec["task"]
    if decision not in DECISIONS:
        p.append(f"L1 unknown decision {decision!r}; use one of {DECISIONS}")
    if rec.get("domain") != domain:
        p.append(f"L10 review is {rec.get('domain')!r} but the ledger is {domain!r}")
    item = items.get(rec["item_id"])
    if item is None:
        p.append(f"L10 unknown item {rec['item_id']}")
    elif item.task != task:
        p.append(f"L10 item {item.item_id} is a {item.task} item, the review says {task}")
    p += _reviewer_problems(rec, domain, reviewers)

    pred = None
    if rec.get("prediction_id"):
        pred = predictions.get(rec["prediction_id"])
        if pred is None:
            p.append(f"L4 unknown prediction {rec['prediction_id']}")
        elif pred["item_id"] != rec["item_id"]:
            p.append("L4 the prediction belongs to another item")
    label = rec.get("label")
    if label is not None:
        if not isinstance(label, str) or label.strip() in _SENTINELS:
            p.append("L9 a label is real text, not empty or a sentinel")
        elif label.strip() == "?":
            p.append("L9 '?' is not a label: record the sign as unreadable")
    top1 = pred["top_k"][0]["label"] if pred and pred.get("top_k") else None

    if decision == "accepted":
        if pred is None:
            p.append("L4 accepting needs the prediction that was shown")
        elif task == "glyph" and label != top1:
            p.append(f"L4 accepted label {label!r} differs from the prediction's top-1 {top1!r}: use corrected")
    elif decision == "corrected":
        if task == "glyph":
            if not label:
                p.append("L5 a correction gives the right label")
            elif pred is not None and label == top1:
                p.append("L5 the correction equals the prediction: use accepted")
        else:
            if not rec.get("region"):
                p.append("L5 a region correction gives the corrected region")
            elif pred is not None and _same_region(rec["region"], pred.get("region")):
                p.append("L5 the corrected region equals the predicted one: use accepted")
    elif decision == "disputed":
        distinct = {str(r.get("reading", "")).strip() for r in rec.get("readings", [])} - {""}
        if len(distinct) < 2:
            p.append("L6 a disputed item records at least two distinct readings")
        if label is not None:
            p.append("L6 a disputed item has no single label")
    elif decision in ("unreadable", "rejected") and label is not None:
        p.append(f"L7 {decision} carries no label")

    for r in rec.get("readings", []):
        if not str(r.get("reading", "")).strip():
            p.append("L8 a reading has text")
        if r.get("confidence") not in CONFIDENCES:
            p.append(f"L8 reading confidence must be one of {CONFIDENCES}")
        if not str(r.get("source", "")).strip():
            p.append("L8 a reading names its source (a reference id or 'this_reviewer')")
    for ev in rec.get("evidence", []):
        if ev.get("type") not in EVIDENCE_TYPES or not str(ev.get("note", "")).strip():
            p.append(f"L8 evidence needs a type from {EVIDENCE_TYPES} and a note")

    if rec.get("region") is not None:
        p += [f"L5 corrected region: {x} ({REGION_CONVENTION})" for x in region_problems(rec["region"])]
    if decision == "accepted" and pred is not None:
        rid = str((rec.get("reviewer") or {}).get("reviewer_id", "")).strip()
        if rid and rid in (pred.get("model") or {}).get("operators", []):
            p.append(f"L13 {rid} trained, ran or approved the model that made this prediction and may not accept "
                     "it; another reviewer must")
    p += _supersession_problems(rec, existing, domain, reviewers)
    return p


@dataclass
class ReviewLedger:
    paths: LearningPaths
    _cache: list[dict[str, Any]] | None = field(default=None, repr=False)

    @property
    def path(self) -> Path:
        return self.paths.reviews

    def all(self) -> list[dict[str, Any]]:
        return [] if access.withheld(self.path) else _read(self.path)

    def append(self, rec: dict[str, Any], *, items: dict[str, Any],
               predictions: dict[str, dict[str, Any]] | None = None, actor: Any = None) -> dict[str, Any]:
        """Validate (L1-L12) against the whole ledger, then append. Raises ReviewRejected.
        Research: the record is stamped with the reviewer's DECISION-TIME authorisation (registry chain
        head, event count, role, permissions), taken from the same registry read it was checked against."""
        _check_integrity(self.path)
        if predictions is None:
            predictions = PredictionLedger(self.paths).by_id()
        authn = self._authenticate([rec], actor)
        reviewers = self._stamp([rec])
        self._mark_authenticated([rec], authn)
        problems = check_review(rec, domain=self.paths.domain, items=items, predictions=predictions,
                                existing=self.all(), reviewers=reviewers)
        if problems:
            raise ReviewRejected(problems)
        append_line(self.path, json.dumps(rec, ensure_ascii=False, sort_keys=True))
        log.info("review %s: %s %s by %s", rec["review_id"], rec["decision"], rec["item_id"],
                 rec["reviewer"]["reviewer_id"])
        return rec

    def append_many(self, recs: list[dict[str, Any]], *, items: dict[str, Any],
                    predictions: dict[str, dict[str, Any]] | None = None, actor: Any = None) -> int:
        """Validate every record (each against the ledger plus the batch before it); all or nothing."""
        _check_integrity(self.path)
        if predictions is None:
            predictions = PredictionLedger(self.paths).by_id()
        existing = self.all()
        authn = self._authenticate(recs, actor)
        reviewers = self._stamp(recs)
        self._mark_authenticated(recs, authn)
        problems: list[str] = []
        for rec in recs:
            p = check_review(rec, domain=self.paths.domain, items=items, predictions=predictions, existing=existing,
                             reviewers=reviewers)
            problems += [f"{rec.get('item_id')}: {x}" for x in p]
            existing.append(rec)
        if problems:
            raise ReviewRejected(problems)
        append_lines(self.path, [json.dumps(r, ensure_ascii=False, sort_keys=True) for r in recs])
        log.info("%d reviews appended to %s", len(recs), self.path.name)
        return len(recs)

    def _authenticate(self, recs: list[dict[str, Any]], actor: Any) -> dict[str, Any] | None:
        """Protected store: the records' reviewer must be the authenticated ``actor``."""
        from src.governance.auth import require_authenticated

        authn = require_authenticated(self.path, actor, self.paths)
        if authn is not None and any(str((r.get("reviewer") or {}).get("reviewer_id", "")) != str(actor) for r in recs):
            raise ReviewRejected(["a review is recorded only under the signed-in reviewer's own id"])
        return authn

    @staticmethod
    def _mark_authenticated(recs: list[dict[str, Any]], authn: dict[str, Any] | None) -> None:
        for r in recs:
            r.pop("authentication", None)                 # never taken from the caller
            if authn is not None:
                r["authentication"] = authn
                if "authorization" in r:
                    r["authorization"]["identity"] = "authenticated_session"

    def _reviewers(self) -> dict[str, Reviewer] | None:
        return ReviewerRegistry(self.paths).state() if self.paths.domain == "research" else None

    def _stamp(self, recs: list[dict[str, Any]]) -> dict[str, Reviewer] | None:
        """Research: overwrite each record's ``authorization`` with the registry's decision-time record
        for its reviewer (never trusted from the caller). Returns the registry state to check against."""
        if self.paths.domain != "research":
            return None
        reg = ReviewerRegistry(self.paths)
        state: dict[str, Reviewer] | None = None
        ctx: dict[str, dict[str, Any] | None] = {}
        for rid in sorted({str((r.get("reviewer") or {}).get("reviewer_id", "")).strip() for r in recs}):
            state, ctx[rid] = reg.authorization_context(rid) if rid else (state, None)
        for r in recs:
            rid = str((r.get("reviewer") or {}).get("reviewer_id", "")).strip()
            r.pop("authorization", None)
            if ctx.get(rid) is not None:
                r["authorization"] = ctx[rid]
        return state if state is not None else reg.state()

    def history(self, item_id: str) -> list[dict[str, Any]]:
        """Every decision ever recorded on an item (superseded ones included), oldest first."""
        return [r for r in self.all() if r["item_id"] == item_id]

    def heads(self) -> dict[str, list[dict[str, Any]]]:
        """item_id -> current reviews (those no later review supersedes), oldest first."""
        revs = self.all()
        superseded = {r["supersedes"] for r in revs if r.get("supersedes")}
        out: dict[str, list[dict[str, Any]]] = {}
        for r in revs:
            if r["review_id"] not in superseded:
                out.setdefault(r["item_id"], []).append(r)
        return out


def validate_ledgers(paths: LearningPaths) -> list[str]:
    """Integrity of every learning ledger of a domain (empty list = intact or empty)."""
    check_domain(paths.domain)
    from src.integrity import incidents_path

    out = []
    names = ("reviewers.jsonl", "project.jsonl", "evaluations.jsonl", "duplicate_graphs.jsonl",
             "partition_migrations.jsonl", "queue_manifests.jsonl")
    for p in (paths.predictions, paths.reviews, paths.registry, paths.gold_test,
              *(paths.ledgers / n for n in names), incidents_path(paths.predictions)):
        rep = verify(p)
        out += [f"{p.name}: {x}" for x in rep.problems]
    return out


__all__ = [
    "CONFIDENCES",
    "DECISIONS",
    "EVIDENCE_TYPES",
    "HUMAN_ROLES",
    "ORACLE_ROLE",
    "SCORE_KINDS",
    "STATES",
    "PredictionLedger",
    "ReviewLedger",
    "ReviewRejected",
    "check_review",
    "check_task",
    "make_prediction",
    "make_review",
    "new_id",
    "review_from_registry",
    "validate_ledgers",
]
