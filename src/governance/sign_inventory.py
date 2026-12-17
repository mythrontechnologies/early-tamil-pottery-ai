"""Evidence-gated Tamil-Brahmi sign inventory: the ONLY source of approved sign mappings.

Implements the Milestone 12.3 design (``outputs/milestone_12_3/``): the schema ``sign-inventory-0.1.0``
(``sign_inventory.schema.json``, copied unchanged) and its eight states

    UNDOCUMENTED -> PROPOSED -> SOURCE_VERIFIED -> EXPERT_REVIEW_PENDING -> APPROVED
                             DISPUTED  REJECTED  DEPRECATED

on an append-only, hash-chained ledger (``<epigraphy>/sign_inventory.jsonl``, :mod:`src.integrity`: chained records,
cross-process lock, write-ahead journal, recovery of interrupted appends, tamper detection). Every event names its
actor, who must be a registered, active reviewer holding the event's permission at that moment (decision-time
authority is stamped from the registry) and - in a protected store - an authenticated :class:`~src.governance.auth.
Principal`. Nothing is edited: a revision, a dispute, a rejection or a deprecation is a new event.

**Approval (rule S1 and the 12.3 workflow).** An entry becomes APPROVED only when
  * every source it cites is ``verified_against_source`` (an authorised or open copy, an exact locator, a reuse /
    licence assessment, checked by a second person who did not consult it);
  * at least TWO independent ``approve`` verifications of the CURRENT revision exist, by distinct reviewers, none of
    them the proposer, each holding ``approve_sign_entry`` and a discipline recorded in the registry with an
    onboarding reference (``"<discipline>; verified per onboarding record OB-..."``, Milestone 12.2) - at least one an
    epigraphist, and a historical linguist when the entry proposes a transliteration or phonetic value;
  * no dispute is open; or an adjudicator who neither proposed nor reviewed it decides ``approve``.
Model / AI output cannot be evidence: ``basis`` has no such value, evidence must cite a references.yaml source, and
nothing promotes an entry except recorded human decisions.

**Use by software.** Only entries frozen into a RELEASED edition (:meth:`SignInventory.release_edition`) are ever
read by the application (:meth:`released_mapping`), never the YAML table in ``knowledge/transliteration``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import jsonschema

from src.integrity import IntegrityError, append_line, locked, read_consistent
from src.learning import LearningError, sha256_json, utc_now

SCHEMA = json.loads((Path(__file__).with_name("sign_inventory.schema.json")).read_text(encoding="utf-8"))
SCHEMA_VERSION = SCHEMA["properties"]["schema_version"]["const"]
STATES = tuple(SCHEMA["$defs"]["sign_status"]["enum"])
DISCIPLINES = ("epigraphist", "historical_linguist", "archaeologist_curator")
_ONBOARDING = re.compile(r"\bOB-[A-Za-z0-9._-]+")

#: event -> (states it may start from, resulting state or None = decided by the event, permission)
TRANSITIONS: dict[str, tuple[tuple[str | None, ...], str | None, str]] = {
    "entry_proposed": ((None,), "PROPOSED", "propose_sign_entry"),
    "entry_revised": (("PROPOSED", "SOURCE_VERIFIED", "EXPERT_REVIEW_PENDING", "DISPUTED"), "PROPOSED", "propose_sign_entry"),
    "sources_confirmed": (("PROPOSED",), "SOURCE_VERIFIED", "verify_source"),
    "review_requested": (("SOURCE_VERIFIED",), "EXPERT_REVIEW_PENDING", "coordinate_review"),
    "verification_recorded": (("EXPERT_REVIEW_PENDING",), None, "approve_sign_entry"),   # DISPUTED only once all assigned reviewers submitted
    "dispute_recorded": (("PROPOSED", "SOURCE_VERIFIED", "EXPERT_REVIEW_PENDING"), "DISPUTED", "propose_sign_entry"),
    "approved": (("EXPERT_REVIEW_PENDING",), "APPROVED", "approve_sign_entry"),
    "adjudicated": (("DISPUTED",), None, "approve_sign_entry"),
    "rejected": (("PROPOSED", "SOURCE_VERIFIED", "EXPERT_REVIEW_PENDING"), "REJECTED", "approve_sign_entry"),
    "deprecated": (("APPROVED",), "DEPRECATED", "approve_sign_entry"),
}
ADJUDICATION_RESULT = {"approve": "APPROVED", "reject": "REJECTED", "remains_disputed": "DISPUTED",
                       "request_further_evidence": "PROPOSED"}
#: ledger event -> revision-history action (schema ``revision.action``); adjudication follows its outcome
ACTIONS = {"entry_revised": "corrected", "sources_confirmed": "source_verified", "review_requested": "submitted_for_review",
           "verification_recorded": "disputed", "dispute_recorded": "disputed", "approved": "approved",
           "rejected": "rejected", "deprecated": "deprecated"}
OUTCOME_ACTIONS = {"APPROVED": "approved", "REJECTED": "rejected", "DISPUTED": "disputed", "PROPOSED": "corrected"}
REVISABLE = ("original_representation", "transliteration_proposals", "phonetic_proposals", "alternative_interpretations",
             "source_refs", "attestations", "uncertainty", "script_tradition", "sign_class")


class SignInventoryError(LearningError):
    """A sign-inventory change was refused."""


def _validator(defn: str) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator({"$schema": SCHEMA["$schema"], "$defs": SCHEMA["$defs"], **SCHEMA["$defs"][defn]})


def _check(defn: str, record: dict[str, Any]) -> None:
    errs = sorted(_validator(defn).iter_errors(record), key=lambda e: list(e.absolute_path))
    if errs:
        raise SignInventoryError(f"{defn} does not match sign-inventory-0.1.0: " + "; ".join(
            f"{'/'.join(map(str, e.absolute_path)) or '(record)'}: {e.message}" for e in errs[:5]))


def _utc() -> str:
    return utc_now().replace("+00:00", "Z")[:19] + "Z"


def discipline_of(reviewer: Any) -> str | None:
    """The reviewer's discipline, ONLY if the registry records it with an onboarding reference (12.2 format)."""
    qual = str(getattr(reviewer, "qualification", "") or "")
    head = qual.split(";")[0].strip()
    ref = str((getattr(reviewer, "authorization", {}) or {}).get("reference", ""))
    if head in DISCIPLINES and (_ONBOARDING.search(qual) or _ONBOARDING.search(ref)):
        return head
    return None


def free_text_sign(text: str) -> dict[str, Any]:
    """Legacy free-text sign readings (annotations, recogniser labels) are kept as UNVERIFIED evidence: no sign id
    is invented for them."""
    return {"sign_id": None, "text": text, "status": "unverified_free_text"}


class SignInventory:
    def __init__(self, epigraphy_paths: Any = None) -> None:
        if epigraphy_paths is None:
            from src.epigraphy.lexicon import EpigraphyPaths

            epigraphy_paths = EpigraphyPaths.research()
        self.paths = epigraphy_paths

    @property
    def path(self) -> Path:
        return Path(self.paths.ledgers) / "sign_inventory.jsonl"

    # ------------------------------------------------------------------------------------------ reading
    def events(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            return [json.loads(x) for x in read_consistent(self.path)]
        except IntegrityError as exc:                  # tampering or an unresolved interrupted write
            raise SignInventoryError(f"the sign-inventory ledger does not verify: {exc}") from exc

    def state(self) -> dict[str, Any]:
        st: dict[str, Any] = {"evidence": {}, "entries": {}, "variants": {}, "verifications": {}, "disputes": {},
                              "adjudications": {}, "reviewers": {}, "editions": []}
        for e in self.events():
            self._apply(st, e)
        return st

    @staticmethod
    def _apply(st: dict[str, Any], e: dict[str, Any]) -> None:
        ev = e["event"]
        if ev == "evidence_recorded":
            st["evidence"][e["evidence"]["evidence_id"]] = dict(e["evidence"])
        elif ev == "evidence_verified":
            st["evidence"][e["evidence_id"]].update(verification_status="verified_against_source",
                                                   verified_by=e["by"], verified_on=e["created_utc"][:10])
        elif ev == "entry_proposed":
            st["entries"][e["entry"]["sign_id"]] = dict(e["entry"])
        elif ev == "variant_recorded":
            v = dict(e["variant"])
            st["variants"][v["variant_id"]] = v
            st["entries"][v["sign_id"]]["variant_ids"].append(v["variant_id"])
        elif ev in TRANSITIONS or ev == "edition_released":
            if ev == "edition_released":
                st["editions"].append(e)
                return
            s = st["entries"][e["sign_id"]]
            if ev == "entry_revised":
                s.update(e["changes"])
                s["verification_ids"], s["adjudication_id"] = [], None
                st["reviewers"].pop(e["sign_id"], None)
            if ev == "review_requested":
                st["reviewers"][e["sign_id"]] = list(e["reviewers"])
            if ev == "verification_recorded":
                st["verifications"][e["verification"]["verification_id"]] = dict(e["verification"])
                s["verification_ids"].append(e["verification"]["verification_id"])
            if e.get("dispute"):
                st["disputes"][e["dispute"]["dispute_id"]] = dict(e["dispute"])
            if ev == "adjudicated":
                st["adjudications"][e["adjudication"]["adjudication_id"]] = dict(e["adjudication"])
                s["adjudication_id"] = e["adjudication"]["adjudication_id"]
                for d in st["disputes"].values():
                    if d["target_id"] == e["sign_id"] and d["status"] == "open":
                        d["status"] = ("adjudicated_remains_disputed" if e["to_status"] == "DISPUTED"
                                       else "adjudicated_resolved")
                        d["adjudication_id"] = e["adjudication"]["adjudication_id"]
            if ev == "approved":
                for tp in s["transliteration_proposals"] + s["phonetic_proposals"]:
                    if tp["status"] not in ("REJECTED", "DEPRECATED"):
                        tp["status"] = "APPROVED"
            if ev == "deprecated":
                s["superseded_by"] = e["superseded_by"]
            if e["from_status"] == e["to_status"] and ev != "entry_revised":
                return                                                   # no state change: not a revision
            s["revision_history"].append({"revision": len(s["revision_history"]) + 1, "utc": e["created_utc"],
                                          "actor_id": e["by"], "action": e["action"], "from_status": e["from_status"],
                                          "to_status": e["to_status"], "reason": e.get("reason") or e["action"],
                                          **({"record_ref": e["record_ref"]} if e.get("record_ref") else {})})
            s["status"] = e["to_status"]

    # ------------------------------------------------------------------------------------------ writing
    def _authorise(self, by: Any, permission: str) -> tuple[Any, dict[str, Any], dict[str, Any] | None]:
        from src.learning.reviewers import ReviewerRegistry

        from .auth import require_authenticated

        if getattr(self.paths.learning, "domain", None) != "research":
            raise SignInventoryError("the sign inventory is research material (synthetic labels never enter it)")
        authn = require_authenticated(self.path, by, self.paths.learning)
        reg = ReviewerRegistry(self.paths.learning)
        reviewer = reg.require(by, permission)
        _, auth = reg.authorization_context(by)
        assert auth is not None
        return reviewer, auth, authn

    def _append(self, by: Any, event: str, body: dict[str, Any], *, permission: str | None = None) -> dict[str, Any]:
        reviewer, auth, authn = self._authorise(by, permission or TRANSITIONS[event][2])
        rec = {"inventory_schema_version": SCHEMA_VERSION, "event": event, "by": reviewer.reviewer_id,
               "authorization": auth, "authentication": authn, "created_utc": utc_now(), **body}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        append_line(self.path, json.dumps(rec, ensure_ascii=False, sort_keys=True))
        return rec

    def _lock(self) -> Any:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return locked(self.path)

    @staticmethod
    def _next(prefix: str, existing: Any, width: int = 4) -> str:
        return f"{prefix}{len(existing) + 1:0{width}d}"

    def _transition(self, by: Any, event: str, sign_id: str, body: dict[str, Any], *, to_status: str | None = None,
                    reason: str = "", record_ref: str | None = None) -> dict[str, Any]:
        st = self.state()
        s = st["entries"].get(sign_id)
        if s is None:
            raise SignInventoryError(f"no sign entry {sign_id!r}")
        sources, result, _perm = TRANSITIONS[event]
        if s["status"] not in sources:
            raise SignInventoryError(f"{event} is not allowed from {s['status']} (allowed from {list(sources)})")
        to = to_status or result
        if to not in STATES:
            raise SignInventoryError(f"invalid resulting state {to!r}")
        action = OUTCOME_ACTIONS[str(to)] if event == "adjudicated" else ACTIONS[event]
        return self._append(by, event, {"sign_id": sign_id, "from_status": s["status"], "to_status": to,
                                        "action": action, "reason": reason, "record_ref": record_ref, **body})

    # ---- evidence ---------------------------------------------------------------------------------
    def record_evidence(self, by: Any, evidence: dict[str, Any], *, known_sources: set[str] | None = None) -> dict[str, Any]:
        """A locator in a cited source, as consulted by ``by`` (state transcribed_unverified, or NOT_VERIFIED when
        the source could not be consulted)."""
        if known_sources is None:
            from src.knowledge.base import reference_ids

            known_sources = set(reference_ids())
        with self._lock():
            st = self.state()
            rec = {**evidence, "evidence_id": self._next("EVD-", st["evidence"]), "consulted_by": str(by).strip(),
                   "verified_by": "", "verified_on": ""}
            if rec.get("source_id") not in known_sources:
                raise SignInventoryError(f"evidence must cite a knowledge/references/references.yaml source; "
                                         f"{rec.get('source_id')!r} is not one (model output is never a source)")
            if rec.get("verification_status") not in ("NOT_VERIFIED", "transcribed_unverified"):
                raise SignInventoryError("new evidence is NOT_VERIFIED or transcribed_unverified; verification is a "
                                         "separate step by a second person")
            if rec["verification_status"] == "transcribed_unverified" and (
                    not rec.get("locator") or rec.get("access") not in ("authorised_copy", "open_access")):
                raise SignInventoryError("transcribed evidence names an exact locator in an authorised or open copy")
            _check("source_evidence", rec)
            return self._append(by, "evidence_recorded", {"evidence": rec}, permission="propose_sign_entry")

    def verify_evidence(self, by: Any, evidence_id: str) -> dict[str, Any]:
        with self._lock():
            e = self.state()["evidence"].get(evidence_id)
            if e is None:
                raise SignInventoryError(f"no evidence {evidence_id!r}")
            if e["verification_status"] == "verified_against_source":
                raise SignInventoryError(f"{evidence_id} is already verified")
            if str(by).strip() == e["consulted_by"]:
                raise SignInventoryError("evidence is verified by a second person, not by whoever consulted it")
            if e["access"] not in ("authorised_copy", "open_access") or not e["locator"] or not e["consulted_copy"]:
                raise SignInventoryError("only evidence from an authorised or open copy, with an exact locator and the "
                                         "consulted copy recorded, can be verified")
            if e["reuse"]["status"] not in ("citation_only", "permission_required_not_obtained", "permission_obtained",
                                            "open_licence"):
                raise SignInventoryError("the reuse / licence position must be assessed before verification")
            return self._append(by, "evidence_verified", {"evidence_id": evidence_id}, permission="verify_source")

    # ---- entries ----------------------------------------------------------------------------------
    def _entry_rules(self, st: dict[str, Any], entry: dict[str, Any]) -> None:
        refs = [r["evidence_id"] for r in entry["source_refs"]]
        for tp in entry["transliteration_proposals"] + entry["phonetic_proposals"]:
            if tp["basis"] == "source_derived" and not tp["source_refs"]:
                raise SignInventoryError(f"a source_derived value {tp['value']!r} cites no evidence")
            if tp["status"] not in ("PROPOSED",):
                raise SignInventoryError("a proposed value starts as PROPOSED; approval is decided by reviewers")
            refs += [r["evidence_id"] for r in tp["source_refs"]]
        for a in entry["alternative_interpretations"]:
            refs += [r["evidence_id"] for r in a["source_refs"]]
        ro = entry["original_representation"]
        if ro.get("source_ref"):
            refs.append(ro["source_ref"]["evidence_id"])
        for r in refs:
            if r not in st["evidence"]:
                raise SignInventoryError(f"unknown evidence {r!r}")
        for a in entry["attestations"]:
            if a["linkage"] == "traceably_linked" and not all(a.get(k) for k in ("artifact_id", "image_id", "inscription_id", "region")):
                raise SignInventoryError("a traceably_linked attestation names artifact, image, inscription and region")
            if a["linkage"] == "published_only_not_linked" and (a.get("image_id") or a.get("region")):
                raise SignInventoryError("an unlinked published occurrence is never evidence for a project photograph")
        if not refs and not any(a["linkage"] == "traceably_linked" for a in entry["attestations"]):
            raise SignInventoryError("a proposal cites at least one source evidence record or a traceably linked attestation")

    def propose_entry(self, by: Any, entry: dict[str, Any], *, reason: str) -> dict[str, Any]:
        if not reason.strip():
            raise SignInventoryError("a proposal states why")
        with self._lock():
            st = self.state()
            e = {**entry, "sign_id": self._next("TB-SIGN-", st["entries"]), "status": "PROPOSED",
                 "proposed_by": str(by).strip(), "created_utc": _utc(),
                 "variant_ids": [], "verification_ids": [], "adjudication_id": None, "superseded_by": None,
                 "revision_history": [{"revision": 1, "utc": _utc(),
                                       "actor_id": str(by).strip(), "action": "proposed", "reason": reason,
                                       "from_status": "UNDOCUMENTED", "to_status": "PROPOSED"}]}
            _check("sign_entry", e)
            self._entry_rules(st, e)
            return self._append(by, "entry_proposed", {"entry": e, "reason": reason})

    def record_variant(self, by: Any, variant: dict[str, Any]) -> dict[str, Any]:
        with self._lock():
            st = self.state()
            if variant.get("sign_id") not in st["entries"]:
                raise SignInventoryError(f"unknown sign {variant.get('sign_id')!r}")
            v = {**variant, "variant_id": self._next("TB-VAR-", st["variants"]), "status": "PROPOSED"}
            _check("sign_variant", v)
            for r in v["source_refs"]:
                if r["evidence_id"] not in st["evidence"]:
                    raise SignInventoryError(f"unknown evidence {r['evidence_id']!r}")
            return self._append(by, "variant_recorded", {"variant": v}, permission="propose_sign_entry")

    def revise_entry(self, by: Any, sign_id: str, changes: dict[str, Any], *, reason: str) -> dict[str, Any]:
        bad = sorted(set(changes) - set(REVISABLE))
        if bad or not reason.strip():
            raise SignInventoryError(f"revisable fields are {REVISABLE} and a revision states why (got {bad})")
        with self._lock():
            st = self.state()
            cur = st["entries"].get(sign_id)
            if cur is None:
                raise SignInventoryError(f"no sign entry {sign_id!r}")
            trial = {**cur, **changes}
            _check("sign_entry", trial)
            self._entry_rules(st, trial)
            return self._transition(by, "entry_revised", sign_id, {"changes": changes}, reason=reason)

    def confirm_sources(self, by: Any, sign_id: str) -> dict[str, Any]:
        with self._lock():
            st = self.state()
            s = st["entries"].get(sign_id)
            if s is None:
                raise SignInventoryError(f"no sign entry {sign_id!r}")
            if str(by).strip() == s["proposed_by"]:
                raise SignInventoryError("sources are confirmed by someone other than the proposer")
            for r in self._cited(s):
                if st["evidence"][r]["verification_status"] != "verified_against_source":
                    raise SignInventoryError(f"evidence {r} is not verified_against_source; the entry stays PROPOSED")
            return self._transition(by, "sources_confirmed", sign_id, {}, reason="every cited source verified")

    def request_review(self, by: Any, sign_id: str, reviewers: list[str], *, reason: str = "assigned") -> dict[str, Any]:
        from src.learning.reviewers import ReviewerRegistry

        with self._lock():
            s = self.state()["entries"].get(sign_id)
            if s is None:
                raise SignInventoryError(f"no sign entry {sign_id!r}")
            names = [str(r).strip() for r in reviewers]
            if len(set(names)) < 2 or s["proposed_by"] in names or str(by).strip() in names:
                raise SignInventoryError("at least two distinct reviewers, neither the proposer nor the coordinator")
            st_reg = ReviewerRegistry(self.paths.learning).state()
            for n in names:
                r = st_reg.get(n)
                if r is None or not r.active or "approve_sign_entry" not in r.permissions or discipline_of(r) is None:
                    raise SignInventoryError(f"{n!r} is not an active reviewer holding approve_sign_entry with a "
                                             "discipline recorded against an onboarding reference")
            return self._transition(by, "review_requested", sign_id, {"reviewers": names}, reason=reason)

    @staticmethod
    def _cited(s: dict[str, Any]) -> list[str]:
        refs = [r["evidence_id"] for r in s["source_refs"]]
        for tp in s["transliteration_proposals"] + s["phonetic_proposals"]:
            refs += [r["evidence_id"] for r in tp["source_refs"]]
        for a in s["alternative_interpretations"]:
            refs += [r["evidence_id"] for r in a["source_refs"]]
        ro = s["original_representation"]
        if ro.get("source_ref"):
            refs.append(ro["source_ref"]["evidence_id"])
        return list(dict.fromkeys(refs))

    def visible_verifications(self, viewer: Any, sign_id: str) -> list[dict[str, Any]]:
        """Blind: an assigned reviewer sees other verifications only after recording their own."""
        st = self.state()
        mine = str(viewer).strip()
        vs = [st["verifications"][v] for v in st["entries"][sign_id]["verification_ids"]]
        if mine in st["reviewers"].get(sign_id, []) and not any(v["reviewer_id"] == mine for v in vs):
            return []
        return vs

    def record_verification(self, by: Any, sign_id: str, *, decision: str, rationale: str,
                            source_refs: list[dict[str, str]] | None = None, independent: bool = True) -> dict[str, Any]:
        from src.learning.reviewers import ReviewerRegistry

        with self._lock():
            st = self.state()
            s = st["entries"].get(sign_id)
            if s is None:
                raise SignInventoryError(f"no sign entry {sign_id!r}")
            me = str(by).strip()
            if me not in st["reviewers"].get(sign_id, []):
                raise SignInventoryError(f"{me!r} is not an assigned reviewer of {sign_id}")
            if me == s["proposed_by"]:
                raise SignInventoryError("a proposer never reviews their own entry")
            if any(st["verifications"][v]["reviewer_id"] == me for v in s["verification_ids"]):
                raise SignInventoryError("one verification per reviewer and revision; a second one is not independent")
            r = ReviewerRegistry(self.paths.learning).state().get(me)
            disc = discipline_of(r)
            if disc is None:
                raise SignInventoryError("the reviewer's discipline is not recorded against an onboarding reference")
            _, auth, _ = self._authorise(by, "approve_sign_entry")
            ver: dict[str, Any] = {"verification_id": self._next("VER-", st["verifications"]), "target_id": sign_id,
                   "reviewer_id": me, "reviewer_discipline": disc, "decision": decision, "independent": bool(independent),
                   "rationale": rationale, "source_refs": list(source_refs or []), "utc": _utc(),
                   "registry_authorization": auth}
            _check("expert_verification", ver)
            for x in ver["source_refs"]:
                if x["evidence_id"] not in st["evidence"]:
                    raise SignInventoryError(f"unknown evidence {x['evidence_id']!r}")
            body: dict[str, Any] = {"verification": ver}
            to = s["status"]
            # Disagreement is computed only when EVERY assigned reviewer has submitted, so the state never tells a
            # reviewer who has not yet submitted that somebody else disagreed (blind independence).
            done = [st["verifications"][v] for v in s["verification_ids"]] + [ver]
            if {d["reviewer_id"] for d in done} >= set(st["reviewers"][sign_id]):
                decisions = {d["decision"] for d in done}
                if "dispute" in decisions or ("approve" in decisions and len(decisions) > 1):
                    to = "DISPUTED"
                    positions = [{"interpretation": f"{d['decision']}: {d['rationale']}", "held_by": d["reviewer_id"],
                                  "basis": "expert_interpretation", "source_refs": d["source_refs"]} for d in done]
                    body["dispute"] = {"dispute_id": self._next("DSP-", st["disputes"]), "target_id": sign_id,
                                       "positions": positions, "raised_by": me, "raised_utc": _utc(), "status": "open",
                                       "adjudication_id": None}
                    _check("disputed_sign", body["dispute"])
            return self._transition(by, "verification_recorded", sign_id, body, to_status=to,
                                    reason=f"verification {decision}", record_ref=ver["verification_id"])

    def record_dispute(self, by: Any, sign_id: str, positions: list[dict[str, Any]], *, reason: str) -> dict[str, Any]:
        with self._lock():
            st = self.state()
            d: dict[str, Any] = {"dispute_id": self._next("DSP-", st["disputes"]), "target_id": sign_id, "positions": positions,
                 "raised_by": str(by).strip(), "raised_utc": _utc(),
                 "status": "open", "adjudication_id": None}
            _check("disputed_sign", d)
            return self._transition(by, "dispute_recorded", sign_id, {"dispute": d}, reason=reason,
                                    record_ref=d["dispute_id"])

    def approval_problems(self, sign_id: str, st: dict[str, Any] | None = None) -> list[str]:
        """Why ``sign_id`` cannot (yet) be APPROVED; empty = every S1 condition holds."""
        from src.learning.reviewers import ReviewerRegistry

        st = st or self.state()
        s = st["entries"][sign_id]
        p: list[str] = []
        for r in self._cited(s):
            e = st["evidence"][r]
            if e["verification_status"] != "verified_against_source":
                p.append(f"evidence {r} is not verified_against_source")
            if not e["locator"] or e["access"] not in ("authorised_copy", "open_access"):
                p.append(f"evidence {r} lacks an exact locator in an authorised / open copy")
        if not self._cited(s):
            p.append("no source evidence is cited")
        reg = ReviewerRegistry(self.paths.learning).state()
        approvals = [st["verifications"][v] for v in s["verification_ids"]
                     if st["verifications"][v]["decision"] == "approve" and st["verifications"][v]["independent"]]
        valid = []
        for v in approvals:
            who = reg.get(v["reviewer_id"])
            if (v["reviewer_id"] != s["proposed_by"] and who is not None and discipline_of(who) == v["reviewer_discipline"]
                    and v["reviewer_id"] in st["reviewers"].get(sign_id, [])):
                valid.append(v)
        people = {v["reviewer_id"] for v in valid}
        if len(people) < 2:
            p.append(f"{len(people)} valid independent approval(s) by distinct qualified reviewers; two are required")
        if not any(v["reviewer_discipline"] == "epigraphist" for v in valid):
            p.append("no approving epigraphist")
        if (s["transliteration_proposals"] or s["phonetic_proposals"]) and not any(
                v["reviewer_discipline"] == "historical_linguist" for v in valid):
            p.append("a transliteration / phonetic value needs an approving historical linguist")
        if any(st["verifications"][v]["decision"] in ("dispute", "reject") for v in s["verification_ids"]):
            p.append("a reviewer disputed or rejected this revision; it goes to adjudication")
        return p

    def approve(self, by: Any, sign_id: str, *, reason: str = "two independent approvals") -> dict[str, Any]:
        with self._lock():
            st = self.state()
            s = st["entries"].get(sign_id)
            if s is None:
                raise SignInventoryError(f"no sign entry {sign_id!r}")
            if str(by).strip() == s["proposed_by"]:
                raise SignInventoryError("self-approval is refused: the proposer never approves")
            probs = self.approval_problems(sign_id, st)
            if probs:
                raise SignInventoryError("not approvable: " + "; ".join(probs))
            return self._transition(by, "approved", sign_id, {}, reason=reason)

    def adjudicate(self, by: Any, sign_id: str, *, decision: str, rationale: str,
                   source_refs: list[dict[str, str]] | None = None) -> dict[str, Any]:
        from src.learning.reviewers import ReviewerRegistry

        with self._lock():
            st = self.state()
            s = st["entries"].get(sign_id)
            if s is None:
                raise SignInventoryError(f"no sign entry {sign_id!r}")
            me = str(by).strip()
            considered = [v for v in s["verification_ids"] if st["verifications"][v]["independent"]]
            reviewers = {st["verifications"][v]["reviewer_id"] for v in considered}
            if me == s["proposed_by"] or me in reviewers:
                raise SignInventoryError("the adjudicator neither proposed nor reviewed the entry")
            if len(reviewers) < 2:
                raise SignInventoryError("adjudication needs at least two independent reviews of the entry")
            ReviewerRegistry(self.paths.learning).require(by, "supersede_lower")
            to = ADJUDICATION_RESULT.get(decision)
            if to is None:
                raise SignInventoryError(f"unknown adjudication decision {decision!r}")
            if to == "APPROVED":
                ev_probs = [x for x in self.approval_problems(sign_id, st) if "evidence" in x or "no source" in x]
                if ev_probs:
                    raise SignInventoryError("an adjudicated approval still needs verified evidence: " + "; ".join(ev_probs))
            adj: dict[str, Any] = {"adjudication_id": self._next("ADJ-", st["adjudications"]), "target_id": sign_id,
                   "verification_ids_considered": considered, "adjudicator_id": me, "decision": decision,
                   "rationale": rationale, "source_refs": list(source_refs or []), "remains_uncertain": to == "DISPUTED",
                   "utc": _utc(), "registry_authorization": self._authorise(by, "approve_sign_entry")[1]}
            _check("adjudication", adj)
            return self._transition(by, "adjudicated", sign_id, {"adjudication": adj}, to_status=to,
                                    reason=rationale, record_ref=adj["adjudication_id"])

    def reject(self, by: Any, sign_id: str, *, reason: str) -> dict[str, Any]:
        with self._lock():
            s = self.state()["entries"].get(sign_id)
            if s is not None and str(by).strip() == s["proposed_by"]:
                raise SignInventoryError("a proposer withdraws through a revision, not by rejecting their own entry")
            return self._transition(by, "rejected", sign_id, {}, reason=reason)

    def deprecate(self, by: Any, sign_id: str, *, superseded_by: str, reason: str) -> dict[str, Any]:
        with self._lock():
            st = self.state()
            new = st["entries"].get(superseded_by)
            if new is None or new["status"] != "APPROVED" or superseded_by == sign_id:
                raise SignInventoryError("a deprecated entry names an APPROVED successor")
            return self._transition(by, "deprecated", sign_id, {"superseded_by": superseded_by}, reason=reason)

    # ---- editions and use by software ------------------------------------------------------------
    def release_edition(self, by: Any, *, reason: str) -> dict[str, Any]:
        """Freeze the currently APPROVED entries (with their evidence) into a released edition."""
        with self._lock():
            st = self.state()
            approved = {k: v for k, v in st["entries"].items() if v["status"] == "APPROVED"}
            if not approved:
                raise SignInventoryError("nothing is APPROVED; there is nothing to release")
            for k in approved:
                probs = [x for x in self.approval_problems(k, st) if "evidence" in x]
                if probs:
                    raise SignInventoryError(f"{k}: {probs}")
            frozen = {"entries": approved, "evidence": {r: st["evidence"][r] for k in approved for r in self._cited(approved[k])},
                      "variants": {v: st["variants"][v] for k in approved for v in approved[k]["variant_ids"]}}
            edition = {"edition_id": self._next("SIGNINV-ed-", st["editions"]), "fingerprint": sha256_json(frozen),
                       "approved": sorted(approved), "frozen": frozen, "reason": reason}
            return self._append(by, "edition_released", edition, permission="manage_registry")

    def released_mapping(self, scheme_id: str) -> dict[str, list[dict[str, Any]]] | None:
        """Typed-sign key (Unicode code points) -> approved transliteration values for ``scheme_id`` in the latest
        released edition, keeping orthographic system and context (several values = alternatives, never forced into
        one). None when no edition is released. Ledger problems propagate (fail closed)."""
        eds = self.state()["editions"]
        if not eds:
            return None
        frozen = eds[-1]["frozen"]
        out: dict[str, list[dict[str, Any]]] = {}
        for e in frozen["entries"].values():
            cps = e["original_representation"].get("unicode_codepoints") or []
            if not cps:
                continue
            key = "".join(chr(int(c[2:], 16)) for c in cps)
            for tp in e["transliteration_proposals"]:
                if tp["status"] == "APPROVED" and tp["scheme_id"] == scheme_id:
                    out.setdefault(key, []).append({"sign_id": e["sign_id"], "value": tp["value"],
                                                    "orthographic_system": tp["orthographic_system"],
                                                    "context_conditions": tp.get("context_conditions", ""),
                                                    "edition": eds[-1]["edition_id"]})
        return out

    def resolve_sign_text(self, text: str) -> dict[str, Any]:
        """A free-text sign reading -> an approved sign id only on an exact typed-form match in the released edition;
        otherwise the text is kept as unverified free text (never mapped by guess)."""
        eds = self.state()["editions"]
        if eds:
            for e in eds[-1]["frozen"]["entries"].values():
                cps = e["original_representation"].get("unicode_codepoints") or []
                if cps and "".join(chr(int(c[2:], 16)) for c in cps) == text:
                    return {"sign_id": e["sign_id"], "text": text, "status": "approved", "edition": eds[-1]["edition_id"]}
        return free_text_sign(text)


__all__ = ["DISCIPLINES", "SCHEMA", "SCHEMA_VERSION", "STATES", "TRANSITIONS", "SignInventory", "SignInventoryError",
           "discipline_of", "free_text_sign"]
