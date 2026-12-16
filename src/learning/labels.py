"""The verified-label view: each item's review state and whether it may be trained on.

Nothing here writes. The state of an item is derived from the CURRENT reviews of every reviewer
(heads of their supersession chains) and, for research glyphs, an expert-reviewed expert
annotation:

    unreviewed        no human decision yet (a prediction alone never changes this)
    expert_annotated  an expert annotation (review_state expert_reviewed) read the sign
    accepted / corrected / rejected / unreadable   every current review agrees
    disputed          a reviewer disputed it, or current reviews disagree with each other

Training eligibility (``verified``) needs ALL of:

* state accepted, corrected or expert_annotated (region task: also rejected = a verified negative);
* one agreed label (no conflict between current reviews);
* at least one decision by a registered ``expert`` / ``senior_expert`` (research) or the ``synthetic_oracle`` (synthetic);
  a project annotator's acceptance alone waits for an expert.

Disputed and unreadable items are kept, counted and shown; they are never forced into a label.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from .ledger import ORACLE_ROLE
from .reviewers import VERIFYING_ROLES

REGION_POSITIVE = "inscription"
REGION_NEGATIVE = "no_inscription"
ITEM_STATES = ("unreviewed", "expert_annotated", "accepted", "corrected", "rejected", "disputed", "unreadable")


@dataclass
class ItemStatus:
    item_id: str
    state: str
    verified: bool = False
    label: str | None = None
    region: dict[str, float] | None = None
    label_source: list[str] = field(default_factory=list)      # review ids / annotation ids
    reviewers: list[str] = field(default_factory=list)
    readings: list[dict[str, Any]] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _authoritative(review: dict[str, Any], domain: str) -> bool:
    """Research: an expert / senior_expert whose registry entry held ``verify_training_label`` when
    the review was appended (checked then against the reviewer registry - rule L15), AND the review
    carries that decision-time authorisation record (``authorization``, stamped by the review ledger
    from the registry). A review without reviewer-registry provenance never makes training data.
    Synthetic: the simulated oracle."""
    reviewer = review.get("reviewer") or {}
    role = reviewer.get("role")
    if domain != "research":
        return role == ORACLE_ROLE
    auth = review.get("authorization") or {}
    return (role in VERIFYING_ROLES and reviewer.get("verifies_training_labels") is True
            and auth.get("role") == role and "verify_training_label" in (auth.get("permissions") or [])
            and auth.get("active") is True and bool(auth.get("registry_fingerprint")))


def item_status(item: Any, heads: list[dict[str, Any]], predictions: dict[str, dict[str, Any]] | None = None) -> ItemStatus:
    domain, task = item.domain, item.task
    if not heads:
        if item.annotation_label:
            return ItemStatus(item.item_id, "expert_annotated", True, item.annotation_label, dict(item.region),
                              [f"annotation:{item.source_ref}"], reason="expert-reviewed expert annotation")
        return ItemStatus(item.item_id, "unreviewed", reason="no human decision yet")

    readings = [r for h in heads for r in h.get("readings", [])]
    reviewers = sorted({h["reviewer"]["reviewer_id"] for h in heads})
    sources = [h["review_id"] for h in heads]
    base: dict[str, Any] = {"reviewers": reviewers, "readings": readings, "label_source": sources}
    decisions = {h["decision"] for h in heads}

    if "disputed" in decisions:
        return ItemStatus(item.item_id, "disputed", reason="a reviewer recorded competing readings", **base)

    def outcome(h: dict[str, Any]) -> tuple[str, str | None, tuple[float, ...] | None]:
        """What a review asserts, in comparable form: (kind, label, region)."""
        d = h["decision"]
        if d in ("rejected", "unreadable"):
            return d, None, None
        if task == "glyph":
            return "labelled", h["label"], None
        reg = h.get("region")
        if d == "accepted" and not reg:
            pred = (predictions or {}).get(h.get("prediction_id") or "")
            reg = (pred or {}).get("region") or item.region
        if not reg:
            reg = item.region
        return "labelled", REGION_POSITIVE, tuple(round(float(reg[k]), 3) for k in ("x", "y", "width", "height"))

    outs = {outcome(h) for h in heads}
    if len(outs) > 1:
        return ItemStatus(item.item_id, "disputed", reason=f"current reviews disagree ({len(outs)} different outcomes)",
                          **base)
    kind, label, rect = outs.pop()
    state = sorted(decisions)[0] if len(decisions) == 1 else ("corrected" if "corrected" in decisions else "accepted")
    authority = any(_authoritative(h, domain) for h in heads)
    region = dict(zip(("x", "y", "width", "height"), rect)) if rect else dict(item.region)

    if kind == "unreadable":
        return ItemStatus(item.item_id, "unreadable", reason="present but unreadable; never given a label", **base)
    if kind == "rejected":
        if task == "region" and authority:
            return ItemStatus(item.item_id, "rejected", True, REGION_NEGATIVE, region,
                              reason="verified negative (no inscription here)", **base)
        return ItemStatus(item.item_id, "rejected",
                          reason="not a sign" if task == "glyph" else "awaiting expert confirmation", **base)
    if not authority:
        return ItemStatus(item.item_id, state, False, label, region,
                          reason="awaiting expert confirmation (project review only)", **base)
    return ItemStatus(item.item_id, state, True, label, region, reason="verified by an expert decision"
                      if domain == "research" else "verified by the simulated oracle", **base)


def statuses(items: dict[str, Any], heads: dict[str, list[dict[str, Any]]],
             predictions: dict[str, dict[str, Any]] | None = None) -> dict[str, ItemStatus]:
    return {iid: item_status(it, heads.get(iid, []), predictions) for iid, it in items.items()}


def state_counts(st: dict[str, ItemStatus]) -> dict[str, int]:
    c = Counter(s.state for s in st.values())
    return {k: c.get(k, 0) for k in ITEM_STATES}


__all__ = ["ITEM_STATES", "REGION_NEGATIVE", "REGION_POSITIVE", "ItemStatus", "item_status", "state_counts", "statuses"]
