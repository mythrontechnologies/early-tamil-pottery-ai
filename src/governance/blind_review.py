"""The two-reviewer blind workflow (Milestone 12.2, stages 1-5), enforced.

Ledger: ``<epigraphy>/blind_review.jsonl`` (append-only, hash-chained, :mod:`src.integrity`). Events: round_opened,
assigned (exactly two distinct qualified reviewers per image), submitted (locked at once), amended (append-only; the
original is kept), context_opened (adjudicator), adjudicated.

**Data-access separation.** The stage-1 surface is :meth:`packet`, :meth:`photograph`, :meth:`submit`,
:meth:`import_worksheet`, :meth:`amend` and :meth:`my_submissions`. It reads only an ALLOWLIST of source fields
(identifiers, path, source URL, licence, site as stated) from ``records.jsonl`` / ``provenance.jsonl`` and the
caller's own events. It never loads AI drafts, predictions, proposals, annotations, review flags, curation notes,
visual-observation text or other reviewers' submissions, and it never exposes another reviewer's work. Only
:meth:`adjudication_case` - after both originals are locked, for an authenticated adjudicator who did not review the
item - returns both submissions and the controlled context.

The 12.1 worksheet column ``photographic_quality_notes`` is DELIBERATELY NOT part of the stage-1 packet: it holds
machine-generated observations, which the protocol forbids in the first stage.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.integrity import IntegrityError, append_line, locked, read_consistent
from src.learning import LearningError, sha256_json, utc_now

from . import policy

#: stage-1 worksheet vocabulary (Milestone 12.1 worksheet_schema.json / annotation.schema.json)
INSCRIPTION = ("YES", "NO", "UNCERTAIN", "UNKNOWN")
SCRIPT = ("tamil_brahmi", "graffiti", "tamil_brahmi_and_graffiti", "none", "uncertain", "other_script", "unknown")
OBJECT_STATUS = ("original", "reproduction", "uncertain", "unknown")
CONFIDENCE = ("high", "moderate", "low", "very_low", "unknown")
#: answer fields and their defaults: an unanswered field stays unknown
ANSWER_DEFAULTS: dict[str, str] = {
    "independent_review": "", "object_status": "unknown", "inscription_present": "UNKNOWN",
    "inscription_present_confidence": "unknown", "script_identification": "unknown", "visible_inscription_region": "",
    "reading_proposal": "", "uncertain_characters": "", "evidence_and_references": "", "reviewer_comments": "",
}
PACKET_FIELDS = ("image_id", "artifact_id", "image_path", "source_url", "licence", "site_as_stated_by_source")
WORKSHEET_VERSION = "milestone_12_1_expert_review 1.0.0 (stage-1 allowlist)"
INSTRUCTIONS_PATH = Path(__file__).with_name("stage1_instructions.md")


class BlindReviewError(LearningError):
    """A blind-review action was refused."""


def validate_answers(answers: dict[str, Any]) -> dict[str, str]:
    """Worksheet rules W2-W4 (Milestone 12.1 validator), returning the complete answer record."""
    unknown = sorted(set(answers) - set(ANSWER_DEFAULTS))
    if unknown:
        raise BlindReviewError(f"unknown field(s) {unknown}")
    a = {k: str(answers.get(k, d) if answers.get(k) not in (None, "") else d).strip() for k, d in ANSWER_DEFAULTS.items()}
    allowed = {"independent_review": ("yes", "no"), "object_status": OBJECT_STATUS, "inscription_present": INSCRIPTION,
               "inscription_present_confidence": CONFIDENCE, "script_identification": SCRIPT}
    for k, vals in allowed.items():
        if a[k] not in vals:
            raise BlindReviewError(f"W2: {k} = {a[k]!r} is not one of {vals}")
    if a["inscription_present"] in ("UNKNOWN", "NO"):
        if a["script_identification"] not in ("unknown", "none"):
            raise BlindReviewError(f"W4: a script is given although inscription_present = {a['inscription_present']}")
        for k in ("visible_inscription_region", "reading_proposal"):
            if a[k]:
                raise BlindReviewError(f"W4: {k} is given although inscription_present = {a['inscription_present']}")
    return a


class BlindReview:
    def __init__(self, epigraphy_paths: Any = None, *, records_path: Path | str | None = None,
                 provenance_path: Path | str | None = None, data_root: Path | str | None = None) -> None:
        if epigraphy_paths is None:
            from src.epigraphy.lexicon import EpigraphyPaths

            epigraphy_paths = EpigraphyPaths.research()
        self.paths = epigraphy_paths
        meta = policy.REAL_RESEARCH_METADATA
        self.records_path = Path(records_path or meta / "records.jsonl")
        self.provenance_path = Path(provenance_path or meta / "acquisition" / "provenance.jsonl")
        self.data_root = Path(data_root or policy.ROOT / "data" / "raw")

    @property
    def path(self) -> Path:
        return Path(self.paths.ledgers) / "blind_review.jsonl"

    # ------------------------------------------------------------------------------------------ internals
    def _events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            return [json.loads(x) for x in read_consistent(self.path)]
        except IntegrityError as exc:
            raise BlindReviewError(f"the blind-review ledger does not verify: {exc}") from exc

    def _lock(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return locked(self.path)

    def _authorise(self, by: Any, permission: str) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
        from src.learning.reviewers import ReviewerRegistry

        from .auth import require_authenticated

        if getattr(self.paths.learning, "domain", None) != "research":
            raise BlindReviewError("blind review is research material")
        authn = require_authenticated(self.path, by, self.paths.learning)
        reg = ReviewerRegistry(self.paths.learning)
        r = reg.require(by, permission)
        _, auth = reg.authorization_context(by)
        assert auth is not None
        return r, auth, authn

    def _append(self, event: str, by: Any, permission: str, body: dict[str, Any]) -> dict[str, Any]:
        r, auth, authn = self._authorise(by, permission)
        rec = {"blind_review_version": "1.0.0", "event": event, "event_id": f"blind_{len(self._events()) + 1:06d}",
               "by": r.reviewer_id, "authorization": auth, "authentication": authn, "created_utc": utc_now(), **body}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        append_line(self.path, json.dumps(rec, ensure_ascii=False, sort_keys=True))
        return rec

    def _state(self) -> dict[str, Any]:
        st: dict[str, Any] = {"rounds": {}, "items": {}}
        for e in self._events():
            ev = e["event"]
            if ev == "round_opened":
                st["rounds"][e["round_id"]] = e
                continue
            key = (e["round_id"], e["image_id"])
            it = st["items"].setdefault(key, {"assigned": [], "submissions": {}, "adjudication": None, "context": []})
            if ev == "assigned":
                it["assigned"] = list(e["reviewers"])
            elif ev == "submitted":
                it["submissions"][e["by"]] = {"original": e, "amendments": []}
            elif ev == "amended":
                it["submissions"][e["by"]]["amendments"].append(e)
            elif ev == "context_opened":
                it["context"].append(e)
            elif ev == "adjudicated":
                it["adjudication"] = e
        return st

    def _source_rows(self) -> dict[str, dict[str, str]]:
        """Stage-1 allowlist only: nothing else from the metadata is ever returned."""
        prov: dict[str, dict[str, Any]] = {}
        if self.provenance_path.exists():
            for line in self.provenance_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p = json.loads(line)
                    prov[p["image_sha256"]] = {"source_url": p.get("source_url", ""), "site": p.get("find_site", "")}
        out: dict[str, dict[str, str]] = {}
        for line in self.records_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            p = prov.get(r["image_sha256"], {})
            out[r["image_id"]] = {"image_id": r["image_id"], "artifact_id": r["artifact_id"],
                                  "image_path": "data/raw/" + r["image_path"], "source_url": p.get("source_url", ""),
                                  "licence": r.get("license", ""),
                                  "site_as_stated_by_source": p.get("site") or r.get("site", ""),
                                  "_sha256": r["image_sha256"], "_rel": r["image_path"]}
        return out

    # ------------------------------------------------------------------------------------------ coordinator
    def open_round(self, by: Any, round_id: str, image_ids: list[str], *, note: str = "") -> dict[str, Any]:
        if not re.match(r"^[A-Za-z0-9._-]{1,64}$", round_id):
            raise BlindReviewError("a round id is 1-64 letters, digits, '.', '_' or '-'")
        rows = self._source_rows()
        bad = sorted(set(image_ids) - set(rows))
        if bad or not image_ids or len(set(image_ids)) != len(image_ids):
            raise BlindReviewError(f"a round lists distinct research image ids (unknown: {bad})")
        with self._lock():
            if round_id in self._state()["rounds"]:
                raise BlindReviewError(f"round {round_id!r} already exists")
            return self._append("round_opened", by, "coordinate_review",
                                {"round_id": round_id, "image_ids": list(image_ids), "note": note,
                                 "worksheet": WORKSHEET_VERSION})

    def assign(self, by: Any, round_id: str, image_id: str, reviewers: list[str]) -> dict[str, Any]:
        from src.learning.reviewers import ReviewerRegistry

        from .sign_inventory import discipline_of

        names = [str(r).strip() for r in reviewers]
        if len(names) != 2 or len(set(names)) != 2:
            raise BlindReviewError("an image is assigned to exactly two DIFFERENT reviewers")
        if str(by).strip() in names:
            raise BlindReviewError("the coordinator does not review the items they assign")
        with self._lock():
            st = self._state()
            rnd = st["rounds"].get(round_id)
            if rnd is None or image_id not in rnd["image_ids"]:
                raise BlindReviewError("unknown round or image")
            if (round_id, image_id) in st["items"] and st["items"][(round_id, image_id)]["assigned"]:
                raise BlindReviewError("this image is already assigned in this round")
            reg = ReviewerRegistry(self.paths.learning).state()
            for n in names:
                r = reg.get(n)
                if r is None or not r.active or "independent_review" not in r.permissions or discipline_of(r) is None:
                    raise BlindReviewError(f"{n!r} is not an active reviewer with independent_review and a discipline "
                                           "recorded against an onboarding reference")
            return self._append("assigned", by, "coordinate_review",
                                {"round_id": round_id, "image_id": image_id, "reviewers": names})

    def progress(self, by: Any, round_id: str) -> dict[str, dict[str, Any]]:
        """Coordinator view: who has submitted - never what."""
        self._authorise(by, "coordinate_review")
        st = self._state()
        return {img: {"assigned": it["assigned"], "submitted": sorted(it["submissions"]),
                      "adjudicated": it["adjudication"] is not None}
                for (rid, img), it in st["items"].items() if rid == round_id}

    # ------------------------------------------------------------------------------------------ stage 1
    def _mine(self, principal: Any) -> tuple[str, dict[str, Any]]:
        r, _, _ = self._authorise(principal, "independent_review")
        return r.reviewer_id, self._state()

    def open_assignments(self, reviewer_id: str) -> list[tuple[str, str]]:
        """(round, image) pairs assigned to ``reviewer_id`` and not yet submitted (used to restrict other pages)."""
        rid = str(reviewer_id).strip()
        return sorted(k for k, it in self._state()["items"].items()
                      if rid in it["assigned"] and rid not in it["submissions"] and it["adjudication"] is None)

    def blind_window(self, reviewer_id: str) -> list[tuple[str, str]]:
        """Assigned items whose independent pair is not yet locked. While any exists the reviewer sees no
        restricted material: otherwise a first submitter could look and then amend before the pair closes."""
        rid = str(reviewer_id).strip()
        return sorted(k for k, it in self._state()["items"].items()
                      if rid in it["assigned"] and len(it["submissions"]) < len(it["assigned"])
                      and it["adjudication"] is None)

    def locked_images(self) -> frozenset[str]:
        """SHA-256 of every photograph of every ARTIFACT with an item in a round whose independent pair is not locked
        (unassigned or partly submitted) and not adjudicated. Hashes only: no reviewer, answer or round."""
        st = self._state()
        open_images = set()
        for round_id, rnd in st["rounds"].items():
            for image_id in rnd["image_ids"]:
                it = st["items"].get((round_id, image_id))
                if it is None or (it["adjudication"] is None
                                  and (not it["assigned"] or len(it["submissions"]) < len(it["assigned"]))):
                    open_images.add(image_id)
        if not open_images:
            return frozenset()
        rows = self._source_rows()
        missing = open_images - set(rows)
        if missing:
            raise BlindReviewError(f"open blind-review images are not in the records: {sorted(missing)}")
        artifacts = {rows[i]["artifact_id"] for i in open_images}
        return frozenset(r["_sha256"] for r in rows.values() if r["artifact_id"] in artifacts)

    def packet(self, principal: Any) -> list[dict[str, Any]]:
        """The caller's assigned items: allowlisted identifiers and their OWN answers only."""
        me, st = self._mine(principal)
        rows = self._source_rows()
        out = []
        for (round_id, image_id), it in sorted(st["items"].items()):
            if me not in it["assigned"]:
                continue
            row = {k: rows[image_id][k] for k in PACKET_FIELDS}
            sub = it["submissions"].get(me)
            effective = (sub["amendments"][-1] if sub and sub["amendments"] else (sub or {}).get("original"))
            out.append({"round_id": round_id, **row, "submitted": sub is not None,
                        "my_answers": dict(effective["answers"]) if effective else None})
        return out

    def photograph(self, principal: Any, image_id: str) -> bytes:
        """The original photograph, only for an assigned reviewer (read-only; SHA-256 checked)."""
        me, st = self._mine(principal)
        if not any(img == image_id and me in it["assigned"] for (_, img), it in st["items"].items()):
            raise BlindReviewError("this photograph is not assigned to you")
        row = self._source_rows()[image_id]
        data = (self.data_root / row["_rel"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != row["_sha256"]:
            raise BlindReviewError("the photograph does not match its recorded SHA-256")
        return data

    def submit(self, principal: Any, round_id: str, image_id: str, answers: dict[str, Any]) -> dict[str, Any]:
        """Record and LOCK the caller's independent assessment. It can only be amended, never overwritten."""
        a = validate_answers(answers)
        with self._lock():
            me, st = self._mine(principal)
            it = st["items"].get((round_id, image_id))
            if it is None or me not in it["assigned"]:
                raise BlindReviewError("this image is not assigned to you in this round")
            if me in it["submissions"]:
                raise BlindReviewError("your assessment is locked; record an amendment instead")
            row = self._source_rows()[image_id]
            return self._append("submitted", principal, "independent_review",
                                {"round_id": round_id, "image_id": image_id, "answers": a, "answers_sha256": sha256_json(a),
                                 "photograph_sha256": row["_sha256"], "review_date": datetime.now(UTC).date().isoformat(),
                                 "locked": True})

    def amend(self, principal: Any, round_id: str, image_id: str, answers: dict[str, Any], *, reason: str) -> dict[str, Any]:
        """A correction: appended next to the locked original, with a reason. Refused once adjudication began."""
        a = validate_answers(answers)
        if not reason.strip():
            raise BlindReviewError("an amendment states why")
        with self._lock():
            me, st = self._mine(principal)
            it = st["items"].get((round_id, image_id))
            if it is None or me not in it["submissions"]:
                raise BlindReviewError("there is no submission of yours to amend")
            if it["context"] or it["adjudication"]:
                raise BlindReviewError("adjudication has started; the assessment can no longer be amended")
            return self._append("amended", principal, "independent_review",
                                {"round_id": round_id, "image_id": image_id, "answers": a, "answers_sha256": sha256_json(a),
                                 "reason": reason.strip(), "supersedes": it["submissions"][me]["original"]["event_id"],
                                 # an amendment made after the pair locked may follow sight of restricted material
                                 "after_pair_locked": len(it["submissions"]) == len(it["assigned"])})

    def import_worksheet(self, principal: Any, round_id: str, text: str) -> dict[str, Any]:
        """A filled 12.1 worksheet CSV. All-or-nothing per file; only the caller's own rows; blank rows (no
        reviewer_id, everything unknown) are skipped - an unreviewed image stays UNKNOWN."""
        me, st = self._mine(principal)
        rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
        todo: list[tuple[str, dict[str, str]]] = []
        for r in rows:
            answers = {k: (r.get(k) or "") for k in ANSWER_DEFAULTS}
            who = (r.get("reviewer_id") or "").strip()
            untouched = all((answers[k] or d) == d for k, d in ANSWER_DEFAULTS.items())
            if not who:
                if not untouched:
                    raise BlindReviewError(f"W3: {r.get('image_id')}: review content without reviewer_id")
                continue
            if who != me:
                raise BlindReviewError(f"{r.get('image_id')}: the worksheet names {who!r}, not you ({me!r})")
            image_id = (r.get("image_id") or "").strip()
            it = st["items"].get((round_id, image_id))
            if it is None or me not in it["assigned"]:
                raise BlindReviewError(f"{image_id}: not assigned to you in round {round_id}")
            if me in it["submissions"]:
                raise BlindReviewError(f"{image_id}: your assessment is already locked; use an amendment")
            todo.append((image_id, validate_answers(answers)))
        done = [self.submit(principal, round_id, image_id, a)["image_id"] for image_id, a in todo]
        return {"submitted": done, "skipped_unreviewed": len(rows) - len(done)}

    def my_submissions(self, principal: Any) -> list[dict[str, Any]]:
        me, st = self._mine(principal)
        return [dict(e) for it in st["items"].values() for w, sub in it["submissions"].items() if w == me
                for e in [sub["original"], *sub["amendments"]]]

    # ------------------------------------------------------------------------------------------ stages 3-5
    def _adjudicator(self, principal: Any, round_id: str, image_id: str) -> tuple[str, dict[str, Any]]:
        r, _, _ = self._authorise(principal, "supersede_lower")
        it = self._state()["items"].get((round_id, image_id))
        if it is None or len(it["assigned"]) != 2 or set(it["submissions"]) != set(it["assigned"]):
            raise BlindReviewError("adjudication is locked until BOTH independent assessments are submitted and locked")
        if r.reviewer_id in it["assigned"]:
            raise BlindReviewError("the adjudicator did not review this item (no self-adjudication)")
        return r.reviewer_id, it

    @staticmethod
    def disagreements(submissions: dict[str, Any]) -> list[str]:
        """Fields on which the two (effective) assessments differ - computed, not judged."""
        a, b = [s["amendments"][-1] if s["amendments"] else s["original"] for _, s in sorted(submissions.items())]
        x, y = a["answers"], b["answers"]
        out = [k for k in ("inscription_present", "object_status") if x[k] != y[k]]
        if x["inscription_present"] in ("YES", "UNCERTAIN") or y["inscription_present"] in ("YES", "UNCERTAIN"):
            out += [k for k in ("script_identification", "reading_proposal") if x[k] != y[k]]
        return out

    def adjudication_case(self, principal: Any, round_id: str, image_id: str) -> dict[str, Any]:
        """Both originals and their amendments, the computed disagreements and, ONLY NOW, the controlled context."""
        with self._lock():
            me, it = self._adjudicator(principal, round_id, image_id)
            if not it["context"]:
                self._append("context_opened", principal, "supersede_lower", {"round_id": round_id, "image_id": image_id})
        return {"round_id": round_id, "image_id": image_id, "adjudicator": me, "assessments": it["submissions"],
                "disagreements": self.disagreements(it["submissions"]), "context": self._context(image_id)}

    def _context(self, image_id: str) -> dict[str, Any]:
        """Stage-4 material: computer-generated and project observations, labelled as such (never evidence)."""
        from . import access

        if access.withheld():          # never hand an adjudicator a silently emptied context
            raise BlindReviewError("restricted records are withheld from you while a blind assessment assigned "
                                   "to you is open; finish it before adjudicating")
        from src.annotation.ai_draft import load_ai_draft
        from src.annotation.pilot import load_review_flags

        row = self._source_rows()[image_id]
        aid = row["artifact_id"]
        out: dict[str, Any] = {"label": "COMPUTER-GENERATED AND PROJECT OBSERVATIONS - not evidence, not expert findings"}
        try:
            out["ai_drafts"] = [{"inscription": d.get("inscription"), "notes": d.get("notes", "")}
                                for d in load_ai_draft().get(aid, [])]
        except (ValueError, OSError) as exc:
            out["ai_drafts"] = f"unavailable: {exc}"
        try:
            out["project_flags"] = [{"kind": f.kind, "label": f.label, "observation": f.observation,
                                     "confirmed": f.confirmed} for f in load_review_flags().get(aid, [])]
        except (ValueError, OSError, KeyError) as exc:
            out["project_flags"] = f"unavailable: {exc}"
        return out

    def adjudicate(self, principal: Any, round_id: str, image_id: str, *, inscription_present: str,
                   script_identification: str, rationale: str, references: str) -> dict[str, Any]:
        """The adjudicator's decision. Both originals stay; disagreements are recorded, not removed."""
        if not rationale.strip():
            raise BlindReviewError("an adjudication states its rationale")
        final = validate_answers({"independent_review": "no", "inscription_present": inscription_present,
                                  "script_identification": script_identification,
                                  "evidence_and_references": references})
        with self._lock():
            _, it = self._adjudicator(principal, round_id, image_id)
            if it["adjudication"] is not None:
                raise BlindReviewError("this item is already adjudicated; the record is permanent")
            if not it["context"]:
                raise BlindReviewError("open the adjudication case before deciding")
            return self._append("adjudicated", principal, "supersede_lower", {
                "round_id": round_id, "image_id": image_id, "decision": {k: final[k] for k in ("inscription_present", "script_identification")},
                "rationale": rationale.strip(), "references": references.strip(),
                "disagreements": self.disagreements(it["submissions"]),
                "assessments_sha256": {w: s["original"]["answers_sha256"] for w, s in it["submissions"].items()}})


__all__ = ["ANSWER_DEFAULTS", "INSTRUCTIONS_PATH", "PACKET_FIELDS", "BlindReview", "BlindReviewError", "validate_answers"]
