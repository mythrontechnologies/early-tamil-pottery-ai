"""Collaborative inscription review: proposals, comments, agreement, authorised resolution (T5).

An append-only, hash-chained ledger (``<epigraphy dir>/inscription_reviews.jsonl``). Every event names a
registered, active reviewer (src.learning.reviewers) and carries their DECISION-TIME authorisation
(role, permissions, registry chain head; identity selected, not authenticated; qualification
self-declared). Nothing is ever edited or overwritten: an inscription's history is its events.

    reading_proposed     a complete reading, exactly as written (permission ``correct``); may revise the
                         proposer's own earlier proposal (``revises``) and may say it started from an AI
                         draft (``from_ai_draft``) - that never makes it verified
    grapheme_corrected   a proposed sign for one grapheme position (``correct``)
    commented            a comment with supporting references on a proposal or on the inscription (``accept``)
    position             agree | disagree with a proposal (``dispute``); a reviewer's latest position counts
    resolved             an authorised decision (``supersede_lower`` - an expert or senior expert): which
                         proposal is the accepted reading, or that the inscription remains unresolved; nobody
                         resolves in favour of their own proposal; a later resolution needs authority at least
                         equal to the earlier resolver's

Model predictions never become accepted readings by themselves: only a resolution by an authorised
person does, and only for a reading a person proposed. The resolved reading is an expert decision
recorded here; it does not rewrite any research record.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.integrity import IntegrityError, append_line, locked, read_consistent
from src.learning import LearningError, utc_now

from .lexicon import EpigraphyPaths
from .model import new_id, text_sha256
from .transcription import TB_SYSTEMS, parse

REVIEW_SCHEMA_VERSION = "1.0.0"
PERMISSION = {"reading_proposed": "correct", "grapheme_corrected": "correct", "commented": "accept",
              "position": "dispute", "resolved": "supersede_lower"}


class InscriptionReviewError(LearningError):
    """An inscription-review change was refused."""


def _refs(references: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    out = []
    for r in references or []:
        src, loc = str(r.get("source", "")).strip(), str(r.get("locator", "")).strip()
        if not src:
            raise InscriptionReviewError("a supporting reference names its source")
        out.append({"source": src, "locator": loc})
    return out


class InscriptionReviews:
    def __init__(self, paths: EpigraphyPaths) -> None:
        self.paths = paths

    @property
    def path(self) -> Path:
        return self.paths.ledgers / "inscription_reviews.jsonl"

    def events(self, inscription_id: str | None = None) -> list[dict[str, Any]]:
        from src.governance import access

        if access.withheld(self.path) or not self.path.exists():
            return []
        try:
            rows = [json.loads(x) for x in read_consistent(self.path)]
        except IntegrityError as exc:
            raise InscriptionReviewError(str(exc)) from exc
        return [r for r in rows if inscription_id is None or r["inscription_id"] == inscription_id]

    # ---- the current view ---------------------------------------------------------------------
    def state(self, inscription_id: str) -> dict[str, Any]:
        """Proposals (with comments and current positions), grapheme corrections, resolutions, the
        accepted reading (latest resolution) - and the full history."""
        evs = self.events(inscription_id)
        props: dict[str, dict[str, Any]] = {}
        out: dict[str, Any] = {"inscription_id": inscription_id, "proposals": props, "graphemes": [],
                               "comments": [], "resolutions": [], "history": evs}
        for e in evs:
            k = e["event"]
            if k == "reading_proposed":
                props[e["proposal_id"]] = {**e, "comments": [], "positions": {}, "revised_by": None}
                if e.get("revises") in props:
                    props[e["revises"]]["revised_by"] = e["proposal_id"]
            elif k == "grapheme_corrected":
                out["graphemes"].append(e)
            elif k == "commented":
                (props[e["target"]]["comments"] if e.get("target") in props else out["comments"]).append(e)
            elif k == "position" and e["proposal_id"] in props:
                props[e["proposal_id"]]["positions"][e["by"]] = e["stance"]     # latest position counts
            elif k == "resolved":
                out["resolutions"].append(e)
        last = out["resolutions"][-1] if out["resolutions"] else None
        out["status"] = "unreviewed" if not props else ("resolved" if last and last.get("accepted_proposal")
                                                        else ("unresolved_by_decision" if last else "open"))
        out["accepted_reading"] = (props[last["accepted_proposal"]]["reading"]
                                   if last and last.get("accepted_proposal") else None)
        for p in props.values():
            st = list(p["positions"].values())
            p["agree"], p["disagree"] = st.count("agree"), st.count("disagree")
        out["disagreement"] = any(p["agree"] and p["disagree"] for p in props.values()) or \
            len({p["reading"] for p in props.values() if not p["revised_by"]}) > 1
        return out

    # ---- changes (checked and appended under the ledger lock) --------------------------------------
    def _append(self, event: str, inscription_id: str, by: str, body: dict[str, Any]) -> dict[str, Any]:
        from src.learning.reviewers import ReviewerRegistry

        if self.paths.learning.domain != "research":
            raise InscriptionReviewError("inscription review is research material")
        if not inscription_id.startswith("ins_"):
            raise InscriptionReviewError(f"{inscription_id!r} is not an inscription id")
        reg = ReviewerRegistry(self.paths.learning)
        reg.require(by, PERMISSION[event])
        _, auth = reg.authorization_context(by)
        rec = {"review_schema_version": REVIEW_SCHEMA_VERSION, "event": event, "event_id": new_id("irev"),
               "inscription_id": inscription_id, "by": by.strip(), "authorization": auth, "created_utc": utc_now(),
               **body}
        append_line(self.path, json.dumps(rec, ensure_ascii=False, sort_keys=True))
        return rec

    def _lock(self) -> Any:
        self.paths.ledgers.mkdir(parents=True, exist_ok=True)
        return locked(self.path)

    def propose_reading(self, inscription_id: str, reading: str, *, by: str, comment: str = "",
                        references: list[dict[str, Any]] | None = None, tb_system: str = "unknown",
                        revises: str | None = None, from_ai_draft: str | None = None) -> dict[str, Any]:
        """Propose a complete reading - stored EXACTLY as written, with its parse problems if any."""
        if not reading.strip():
            raise InscriptionReviewError("a proposed reading is not empty")
        if tb_system not in TB_SYSTEMS:
            raise InscriptionReviewError(f"tb_system must be one of {TB_SYSTEMS}")
        parsed = parse(reading, tb_system=tb_system)
        with self._lock():
            st = self.state(inscription_id)
            if revises is not None:
                old = st["proposals"].get(revises)
                if old is None:
                    raise InscriptionReviewError(f"{revises!r} is not a proposal for {inscription_id}")
                if old["by"] != by.strip():
                    raise InscriptionReviewError("only the proposer revises a proposal; others propose their own")
            return self._append("reading_proposed", inscription_id, by, {
                "proposal_id": new_id("prop"), "reading": reading, "reading_sha256": text_sha256(reading),
                "tb_system": tb_system, "parse_problems": parsed.problems,
                "uncertain_portions": parsed.uncertain_portions(), "comment": comment.strip(),
                "references": _refs(references), "revises": revises,
                "from_ai_draft": from_ai_draft, "provenance": "contributor_proposal"})

    def correct_grapheme(self, inscription_id: str, *, position: int, sign: str, by: str, comment: str = "",
                         grapheme_id: str | None = None, references: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if position < 0 or not sign.strip():
            raise InscriptionReviewError("a grapheme correction names a position and a sign")
        with self._lock():
            return self._append("grapheme_corrected", inscription_id, by, {
                "position": int(position), "sign": sign, "grapheme_id": grapheme_id, "comment": comment.strip(),
                "references": _refs(references)})

    def comment(self, inscription_id: str, text: str, *, by: str, target: str | None = None,
                references: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if not text.strip():
            raise InscriptionReviewError("a comment has text")
        with self._lock():
            if target is not None and target not in self.state(inscription_id)["proposals"]:
                raise InscriptionReviewError(f"{target!r} is not a proposal for {inscription_id}")
            return self._append("commented", inscription_id, by, {"target": target, "text": text.strip(),
                                                                   "references": _refs(references)})

    def take_position(self, inscription_id: str, proposal_id: str, stance: str, *, by: str,
                      reason: str = "") -> dict[str, Any]:
        if stance not in ("agree", "disagree"):
            raise InscriptionReviewError("stance is 'agree' or 'disagree'")
        with self._lock():
            p = self.state(inscription_id)["proposals"].get(proposal_id)
            if p is None:
                raise InscriptionReviewError(f"{proposal_id!r} is not a proposal for {inscription_id}")
            if p["by"] == by.strip():
                raise InscriptionReviewError("a proposer's agreement with their own proposal is implied, not recorded")
            return self._append("position", inscription_id, by, {"proposal_id": proposal_id, "stance": stance,
                                                                  "reason": reason.strip()})

    def resolve(self, inscription_id: str, *, by: str, reason: str, accepted_proposal: str | None,
                references: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """An authorised resolution: accept one proposal, or record that it remains unresolved (None)."""
        from src.learning.reviewers import ReviewerRegistry, authority

        if not reason.strip():
            raise InscriptionReviewError("a resolution states its reason")
        with self._lock():
            ReviewerRegistry(self.paths.learning).require(by, PERMISSION["resolved"])    # authority first
            st = self.state(inscription_id)
            if not st["proposals"]:
                raise InscriptionReviewError("nothing to resolve: no reading has been proposed")
            if accepted_proposal is not None:
                p = st["proposals"].get(accepted_proposal)
                if p is None:
                    raise InscriptionReviewError(f"{accepted_proposal!r} is not a proposal for {inscription_id}")
                if p["revised_by"]:
                    raise InscriptionReviewError(f"{accepted_proposal} was revised by {p['revised_by']}; resolve the "
                                                 "current version")
                if p["by"] == by.strip():
                    raise InscriptionReviewError("nobody resolves in favour of their own proposal")
            reg = ReviewerRegistry(self.paths.learning)
            me = reg.get(by)
            if st["resolutions"] and me is not None:
                prev_role = (st["resolutions"][-1].get("authorization") or {}).get("role")
                if authority(me.role) < authority(prev_role):
                    raise InscriptionReviewError(f"the earlier resolution was made by a {prev_role}; only equal or "
                                                 "higher authority replaces it")
            return self._append("resolved", inscription_id, by, {
                "accepted_proposal": accepted_proposal,
                "accepted_reading": st["proposals"][accepted_proposal]["reading"] if accepted_proposal else None,
                "considered": sorted(st["proposals"]), "reason": reason.strip(), "references": _refs(references),
                "supersedes": st["resolutions"][-1]["event_id"] if st["resolutions"] else None})


__all__ = ["PERMISSION", "REVIEW_SCHEMA_VERSION", "InscriptionReviewError", "InscriptionReviews"]
