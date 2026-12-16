"""The project's own historical lexicon: proposed by contributors, approved by authorised reviewers (T1).

An append-only, hash-chained ledger (``<epigraphy dir>/lexicon.jsonl``; research:
``data/metadata/epigraphy/``). Events:

    proposed    a registered contributor (``propose_lexical_entry``) proposes an entry, or a revision
                of an earlier one (``revises``); the entry is validated (src.epigraphy.model) and its
                source use checked against the licence policy (src.epigraphy.sources)
    reviewed    an authorised reviewer (``approve_lexical_entry`` - withheld by default, granted to a
                Tamil historical linguist / epigraphist) approves or rejects a proposal; nobody reviews
                their own proposal
    withdrawn   an authorised reviewer withdraws an approved entry, with a reason

Every event carries the actor's DECISION-TIME authorisation from the reviewer registry (role,
permissions, registry chain head; identity selected, not authenticated; qualification
self-declared). Nothing is edited: an entry's history is its events. Only ``approved`` entries that
no later approved revision replaced are evidence for the linguistic engine (:meth:`approved`).
Bulk imports obey the source policy (:func:`src.epigraphy.sources.bulk_import_problems`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.integrity import IntegrityError, append_line, locked, read_consistent
from src.learning import LearningError, LearningPaths, utc_now

from .model import lexical_problems, new_id
from .sources import bulk_import_problems

LEXICON_SCHEMA_VERSION = "1.0.0"


class LexiconError(LearningError):
    """A lexicon change was refused."""


@dataclass(frozen=True)
class EpigraphyPaths:
    """Where the epigraphic ledgers live: beside the research learning ledgers' directory."""

    learning: LearningPaths

    @classmethod
    def research(cls, root: Path | str | None = None) -> EpigraphyPaths:
        return cls(LearningPaths.for_domain("research", root))

    @property
    def ledgers(self) -> Path:
        return self.learning.ledgers.parent / "epigraphy"

    @property
    def lexicon(self) -> Path:
        return self.ledgers / "lexicon.jsonl"


def _authorise(paths: EpigraphyPaths, actor: str, permission: str) -> dict[str, Any]:
    from src.learning.reviewers import ReviewerRegistry

    if paths.learning.domain != "research":
        raise LexiconError("the historical lexicon is research material")
    reg = ReviewerRegistry(paths.learning)
    reg.require(actor, permission)                      # registered, active, permitted, no project conflict
    _, auth = reg.authorization_context(actor)
    assert auth is not None
    return auth


class Lexicon:
    def __init__(self, paths: EpigraphyPaths) -> None:
        self.paths = paths

    def events(self) -> list[dict[str, Any]]:
        p = self.paths.lexicon
        if not p.exists():
            return []
        try:
            return [json.loads(x) for x in read_consistent(p)]
        except IntegrityError as exc:
            raise LexiconError(str(exc)) from exc

    def state(self) -> dict[str, dict[str, Any]]:
        """lexical_id -> {entry, status, proposed_by, history, revises, revised_by}."""
        out: dict[str, dict[str, Any]] = {}
        for e in self.events():
            lid = e["lexical_id"]
            if e["event"] == "proposed":
                out[lid] = {"entry": e["entry"], "status": "proposed", "proposed_by": e["by"], "history": [e],
                            "revises": e.get("revises"), "revised_by": []}
                if e.get("revises") in out:
                    out[e["revises"]]["revised_by"].append(lid)
            elif lid in out:
                out[lid]["history"].append(e)
                out[lid]["status"] = {"reviewed": e.get("decision"), "withdrawn": "withdrawn"}.get(e["event"],
                                                                                                  out[lid]["status"])
        return out

    def approved(self) -> list[dict[str, Any]]:
        """Approved entries not replaced by a later APPROVED revision (the engine's evidence)."""
        st = self.state()
        return [dict(v["entry"]) for lid, v in sorted(st.items()) if v["status"] == "approved"
                and not any(st[r]["status"] == "approved" for r in v["revised_by"])]

    # ---- changes ----------------------------------------------------------------------------
    def _append(self, rec: dict[str, Any]) -> dict[str, Any]:
        out = {"lexicon_schema_version": LEXICON_SCHEMA_VERSION, "created_utc": utc_now(), **rec}
        append_line(self.paths.lexicon, json.dumps(out, ensure_ascii=False, sort_keys=True))
        return out

    def _lock(self) -> Any:
        self.paths.ledgers.mkdir(parents=True, exist_ok=True)
        return locked(self.paths.lexicon)

    def propose(self, entry: dict[str, Any], *, by: str, reason: str, revises: str | None = None) -> dict[str, Any]:
        """Record a proposal (validated; never evidence until approved). Returns the event."""
        if not by.strip() or not reason.strip():
            raise LexiconError("a proposal names who proposes it and why")
        entry = {**entry, "lexical_id": entry.get("lexical_id") or new_id("lex"), "contributor": by.strip()}
        probs = lexical_problems(entry)
        if probs:
            raise LexiconError("lexical entry refused:\n  - " + "\n  - ".join(probs))
        with self._lock():
            auth = _authorise(self.paths, by, "propose_lexical_entry")
            st = self.state()
            if entry["lexical_id"] in st:
                raise LexiconError(f"{entry['lexical_id']} exists; a change is a revision (revises=...)")
            if revises is not None and revises not in st:
                raise LexiconError(f"{revises!r} is not a recorded entry")
            return self._append({"event": "proposed", "lexical_id": entry["lexical_id"], "entry": entry,
                                 "by": by.strip(), "reason": reason.strip(), "revises": revises,
                                 "authorization": auth})

    def review(self, lexical_id: str, *, decision: str, by: str, reason: str) -> dict[str, Any]:
        """Approve or reject a proposal (authorised reviewer, not its proposer)."""
        if decision not in ("approved", "rejected"):
            raise LexiconError("decision is 'approved' or 'rejected'")
        if not by.strip() or not reason.strip():
            raise LexiconError("a review names who made it and why")
        with self._lock():
            auth = _authorise(self.paths, by, "approve_lexical_entry")
            st = self.state()
            cur = st.get(lexical_id)
            if cur is None:
                raise LexiconError(f"{lexical_id!r} is not a recorded entry")
            if cur["status"] != "proposed":
                raise LexiconError(f"{lexical_id} is {cur['status']}; only a proposal is reviewed")
            if cur["proposed_by"] == by.strip():
                raise LexiconError("nobody reviews their own proposal")
            return self._append({"event": "reviewed", "lexical_id": lexical_id, "decision": decision,
                                 "by": by.strip(), "reason": reason.strip(), "authorization": auth})

    def withdraw(self, lexical_id: str, *, by: str, reason: str) -> dict[str, Any]:
        if not by.strip() or not reason.strip():
            raise LexiconError("a withdrawal names who made it and why")
        with self._lock():
            auth = _authorise(self.paths, by, "approve_lexical_entry")
            cur = self.state().get(lexical_id)
            if cur is None or cur["status"] != "approved":
                raise LexiconError(f"{lexical_id!r} is not an approved entry")
            return self._append({"event": "withdrawn", "lexical_id": lexical_id, "by": by.strip(),
                                 "reason": reason.strip(), "authorization": auth})

    def import_entries(self, entries: list[dict[str, Any]], *, by: str, reason: str) -> list[dict[str, Any]]:
        """Propose several entries at once - only from a source whose policy allows bulk ingestion."""
        for sid in sorted({str(e.get("source_id")) for e in entries}):
            probs = bulk_import_problems(sid, sum(1 for e in entries if str(e.get("source_id")) == sid))
            if probs:
                raise LexiconError("; ".join(probs))
        return [self.propose(e, by=by, reason=reason) for e in entries]


__all__ = ["LEXICON_SCHEMA_VERSION", "EpigraphyPaths", "Lexicon", "LexiconError"]
