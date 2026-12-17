"""Milestone 12.4: authentication, two-person initialisation, blind review and the evidence-gated sign inventory.

Every store here is a temporary directory marked as protected; credentials live in another temporary directory.
The identities and evidence below are TEST fixtures: they are not people, sources or signs.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from src.annotation.store import AnnotationRejected, AnnotationStore
from src.epigraphy.lexicon import EpigraphyPaths
from src.epigraphy.review import InscriptionReviews
from src.epigraphy.transcription import normalize, parse
from src.governance import auth, policy
from src.governance.blind_review import BlindReview, BlindReviewError
from src.governance.sign_inventory import STATES, SignInventory, SignInventoryError, free_text_sign
from src.learning import LearningError, LearningPaths
from src.learning.project import ProjectError, approve_recovery, request_recovery
from src.learning.reviewers import ReviewerRegistry

PW = "test-password-only-123"
TEST_SIGN = "\U00011013"            # a Brahmi code point used as a typed key; no value is claimed for it


@pytest.fixture(autouse=True)
def _cheap_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from argon2 import PasswordHasher

    monkeypatch.setattr(auth, "HASHER_FACTORY", lambda: PasswordHasher(time_cost=1, memory_cost=64, parallelism=1))
    monkeypatch.setenv("ETPAI_CREDENTIAL_DIR", str(tmp_path / "secrets"))


@pytest.fixture
def paths(tmp_path: Path) -> Iterator[LearningPaths]:
    root = tmp_path / "store"
    with policy.protect(root):
        yield LearningPaths.for_domain("research", root)


def initialise(p: LearningPaths) -> auth.Principal:
    """The whole two-person procedure with TEST identities; returns the administrator's reviewer session."""
    for who in ("test_admin", "test_second"):
        auth.create_bootstrap_identity(p, who, PW)
    admin = auth.authenticate(p, "test_admin", PW, kind="bootstrap")
    second = auth.authenticate(p, "test_second", PW, kind="bootstrap")
    req = request_recovery(p, requested_by=admin, reason="test")
    approve_recovery(p, request_id=req["request_id"], inventory_fingerprint_=req["inventory_fingerprint"],
                     approved_by=second, reference="test minute")
    ReviewerRegistry(p).bootstrap(admin, qualification="epigraphist; verified per onboarding record OB-TEST-0",
                                  reference="test minute", reason="test", acknowledge_unauthenticated=True,
                                  recovery={"request_id": req["request_id"], "reviewed_by": str(second),
                                            "inventory_fingerprint": req["inventory_fingerprint"], "reference": "test"})
    return auth.authenticate(p, "test_admin", PW)


def add(p: LearningPaths, admin: auth.Principal, rid: str, *, discipline: str = "epigraphist",
        role: str = "expert", extra: tuple[str, ...] = ("approve_sign_entry",)) -> auth.Principal:
    from src.learning.reviewers import DEFAULT_WITHHELD, ROLE_PERMISSIONS

    perms = [x for x in ROLE_PERMISSIONS[role] if x not in DEFAULT_WITHHELD or x in extra]
    ReviewerRegistry(p).register(rid, role=role, qualification=f"{discipline}; verified per onboarding record OB-{rid}",
                                 granted_by=str(admin), reference=f"OB-{rid}", by=admin, reason="test", permissions=perms)
    auth.enrol(p, rid, auth.issue_enrolment(p, admin, rid), PW)
    return auth.authenticate(p, rid, PW)


# ------------------------------------------------------------------------------------------- authentication
class TestAuthentication:
    def test_two_person_initialisation_cannot_be_bypassed(self, paths: LearningPaths) -> None:
        reg = ReviewerRegistry(paths)
        kw: dict[str, Any] = {"qualification": "q", "reference": "r", "reason": "x", "acknowledge_unauthenticated": True}
        with pytest.raises(LearningError, match="two-person"):
            reg.bootstrap("test_admin", **kw)
        with pytest.raises(auth.AuthError):                              # a typed requester
            request_recovery(paths, requested_by="test_admin", reason="x")
        for who in ("test_admin", "test_second"):
            auth.create_bootstrap_identity(paths, who, PW)
        with pytest.raises(auth.AuthError, match="never overwritten"):
            auth.create_bootstrap_identity(paths, "test_admin", PW)
        admin = auth.authenticate(paths, "test_admin", PW, kind="bootstrap")
        second = auth.authenticate(paths, "test_second", PW, kind="bootstrap")
        req = request_recovery(paths, requested_by=admin, reason="x")
        recovery = {"request_id": req["request_id"], "inventory_fingerprint": req["inventory_fingerprint"],
                    "reviewed_by": "test_second", "reference": "m"}
        with pytest.raises(ProjectError, match="second person has not approved"):     # a typed reviewer name only
            reg.bootstrap(admin, recovery=recovery, **kw)
        with pytest.raises(ProjectError, match="other than the person who made it"):
            approve_recovery(paths, request_id=req["request_id"], inventory_fingerprint_=req["inventory_fingerprint"],
                             approved_by=admin, reference="m")
        approve_recovery(paths, request_id=req["request_id"], inventory_fingerprint_=req["inventory_fingerprint"],
                         approved_by=second, reference="m")
        with pytest.raises(auth.AuthError):                              # typed administrator id
            reg.bootstrap("test_admin", recovery=recovery, **kw)
        with pytest.raises(LearningError):                               # a ceremony session cannot register anyone
            reg.register("x", role="expert", qualification="q", granted_by="a", reference="r", by=admin, reason="x")
        assert not reg.events()

    def test_interrupted_initialisation_can_be_completed_by_the_same_administrator(
            self, paths: LearningPaths, monkeypatch: pytest.MonkeyPatch) -> None:
        real = ReviewerRegistry._append

        def crash(self: ReviewerRegistry, event: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("interrupted")

        monkeypatch.setattr(ReviewerRegistry, "_append", crash)
        with pytest.raises(RuntimeError):
            initialise(paths)
        monkeypatch.setattr(ReviewerRegistry, "_append", real)
        from src.learning.project import project_events

        req = next(e for e in project_events(paths) if e["event"] == "bootstrap_recovery_requested")
        admin = auth.authenticate(paths, "test_admin", PW, kind="bootstrap")
        ReviewerRegistry(paths).bootstrap(admin, qualification="q", reference="r", reason="x",
                                          acknowledge_unauthenticated=True,
                                          recovery={"request_id": req["request_id"], "reviewed_by": "test_second",
                                                    "inventory_fingerprint": req["inventory_fingerprint"],
                                                    "reference": "m"})
        assert len([e for e in project_events(paths) if e["event"] == "project_initialized"]) == 1
        assert len(ReviewerRegistry(paths).events()) == 1

    def test_typed_ids_bad_passwords_expiry_logout_and_revocation_are_rejected(
            self, paths: LearningPaths, monkeypatch: pytest.MonkeyPatch) -> None:
        admin = initialise(paths)
        rev = add(paths, admin, "test_a")
        reviews = InscriptionReviews(EpigraphyPaths(paths))
        for typed in ("test_a", "test_admin", str(rev), copy.copy(rev), rev.strip()):
            with pytest.raises(LearningError, match="authentication required"):
                reviews.propose_reading("ins_x_01", "ka", by=typed)
        assert reviews.propose_reading("ins_x_01", "ka", by=rev)["authorization"]["identity"] == "authenticated_session"
        with pytest.raises(auth.AuthError, match="invalid credentials"):
            auth.authenticate(paths, "test_a", "wrong-password-000")
        with pytest.raises(auth.AuthError):
            auth.authenticate(paths, "nobody", PW)
        forged = auth.Principal("test_admin", token=rev.token, scope=auth.scope_of(paths), kind="reviewer")
        with pytest.raises(auth.AuthError):                              # another identity on a real token
            auth.verify(forged, paths)
        auth.logout(rev.token)
        with pytest.raises(LearningError, match="not valid"):
            reviews.propose_reading("ins_x_01", "ka", by=rev)
        rev = auth.authenticate(paths, "test_a", PW)
        monkeypatch.setattr(auth, "SESSION_IDLE_SECONDS", -1)
        with pytest.raises(auth.AuthError, match="expired"):
            auth.verify(rev, paths)
        monkeypatch.setattr(auth, "SESSION_IDLE_SECONDS", 1800)
        rev = auth.authenticate(paths, "test_a", PW)
        ReviewerRegistry(paths).deactivate("test_a", by=admin, reason="test")
        with pytest.raises(auth.AuthError):
            auth.verify(rev, paths)
        with pytest.raises(auth.AuthError, match="invalid credentials"):
            auth.authenticate(paths, "test_a", PW)

    def test_no_self_escalation_and_no_self_issued_enrolment(self, paths: LearningPaths) -> None:
        admin = initialise(paths)
        rev = add(paths, admin, "test_a")
        with pytest.raises(LearningError):
            ReviewerRegistry(paths).change_role("test_a", role="senior_expert", by=rev, reason="me")
        with pytest.raises(LearningError):
            auth.issue_enrolment(paths, rev, "test_admin")
        with pytest.raises(auth.AuthError):
            auth.issue_enrolment(paths, admin, "test_admin")

    def test_secrets_are_hashed_and_never_inside_the_repository(self, paths: LearningPaths,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
        initialise(paths)
        text = "".join(f.read_text(encoding="utf-8") for f in auth.credential_dir().glob("*.json"))
        assert PW not in text and "$argon2id$" in text
        monkeypatch.setenv("ETPAI_CREDENTIAL_DIR", str(policy.ROOT / "data" / "secrets"))
        with pytest.raises(auth.AuthError, match="inside the repository"):
            auth.credential_dir()

    def test_an_expert_annotation_needs_an_expert_session_not_a_form_value(self, paths: LearningPaths,
                                                                           tmp_path: Path) -> None:
        admin = initialise(paths)
        store = AnnotationStore(tmp_path / "store" / "annotations.jsonl", learning_paths=paths)
        store.validate = lambda *a, **k: type("Ok", (), {"problems": []})()  # type: ignore[method-assign]
        junior = add(paths, admin, "test_junior", role="project_annotator", extra=())
        record = {"annotation_id": "a1", "provenance_type": "expert_annotation",
                  "annotator": {"annotator_id": "test_junior", "role": "expert"}}
        for actor in (None, "test_junior", junior):
            with pytest.raises(AnnotationRejected, match="N17"):
                store.append(record, knowledge_ref_ids=set(), verified_ref_ids=set(), actor=actor)
        assert not store.path.exists()


# ------------------------------------------------------------------------------------------- blind review
def research_files(tmp_path: Path) -> dict[str, Any]:
    data = tmp_path / "raw"
    data.mkdir()
    (data / "p.jpg").write_bytes(b"photograph-bytes")
    sha = hashlib.sha256(b"photograph-bytes").hexdigest()
    (tmp_path / "records.jsonl").write_text(json.dumps(
        {"image_id": "img1", "artifact_id": "ART_1", "image_path": "p.jpg", "image_sha256": sha, "license": "CC",
         "site": "site", "notes": "SECRET-NOTE"}) + "\n", encoding="utf-8")
    (tmp_path / "provenance.jsonl").write_text(json.dumps(
        {"image_sha256": sha, "source_url": "u", "find_site": "s", "curation_note": "SECRET-AI-OBSERVATION"}) + "\n",
        encoding="utf-8")
    return {"records_path": tmp_path / "records.jsonl", "provenance_path": tmp_path / "provenance.jsonl",
            "data_root": data}


ANSWERS = {"independent_review": "yes", "inscription_present": "UNCERTAIN", "script_identification": "uncertain",
           "reviewer_comments": "FIRST-REVIEWER-WORDS"}


class TestBlindReview:
    def test_blind_two_reviewer_workflow(self, paths: LearningPaths, tmp_path: Path) -> None:
        admin = initialise(paths)
        a = add(paths, admin, "test_a")
        b = add(paths, admin, "test_b")
        c = add(paths, admin, "test_c")
        review = BlindReview(EpigraphyPaths(paths), **research_files(tmp_path))
        review.open_round(admin, "R1", ["img1"])
        for bad in (["test_a", "test_a"], ["test_a"]):
            with pytest.raises(BlindReviewError, match="two DIFFERENT"):
                review.assign(admin, "R1", "img1", bad)
        review.assign(admin, "R1", "img1", ["test_a", "test_b"])
        assert review.open_assignments("test_a") == [("R1", "img1")]

        packet = review.packet(a)
        assert set(packet[0]) == {"round_id", "image_id", "artifact_id", "image_path", "source_url", "licence",
                                  "site_as_stated_by_source", "submitted", "my_answers"}
        assert "SECRET" not in json.dumps(packet) and review.packet(c) == []
        assert review.photograph(a, "img1") == b"photograph-bytes"
        with pytest.raises(BlindReviewError):
            review.photograph(c, "img1")
        with pytest.raises(LearningError, match="authentication required"):
            review.packet("test_a")

        with pytest.raises(BlindReviewError, match="BOTH"):
            review.adjudication_case(c, "R1", "img1")
        review.submit(a, "R1", "img1", ANSWERS)
        with pytest.raises(BlindReviewError, match="BOTH"):
            review.adjudication_case(c, "R1", "img1")
        assert "FIRST-REVIEWER-WORDS" not in json.dumps(review.packet(b)) + json.dumps(review.my_submissions(b))
        with pytest.raises(BlindReviewError, match="locked"):
            review.submit(a, "R1", "img1", ANSWERS)
        review.amend(a, "R1", "img1", {**ANSWERS, "reviewer_comments": "corrected"}, reason="typo")
        review.submit(b, "R1", "img1", {"independent_review": "yes"})          # unanswered stays UNKNOWN
        assert review.my_submissions(b)[0]["answers"]["inscription_present"] == "UNKNOWN"
        with pytest.raises(BlindReviewError, match="no self-adjudication"):
            review.adjudication_case(a, "R1", "img1")

        case = review.adjudication_case(c, "R1", "img1")
        assert case["assessments"]["test_a"]["original"]["answers"]["reviewer_comments"] == "FIRST-REVIEWER-WORDS"
        assert case["assessments"]["test_a"]["amendments"][0]["reason"] == "typo"
        assert "inscription_present" in case["disagreements"] and "not evidence" in case["context"]["label"]
        with pytest.raises(BlindReviewError, match="no longer be amended"):
            review.amend(a, "R1", "img1", ANSWERS, reason="late")
        out = review.adjudicate(c, "R1", "img1", inscription_present="UNCERTAIN", script_identification="uncertain",
                                rationale="test", references="visual inspection only")
        assert out["disagreements"] and len(out["assessments_sha256"]) == 2

    def test_worksheet_import_keeps_unreviewed_images_unknown(self, paths: LearningPaths, tmp_path: Path) -> None:
        admin = initialise(paths)
        a = add(paths, admin, "test_a")
        add(paths, admin, "test_b")
        review = BlindReview(EpigraphyPaths(paths), **research_files(tmp_path))
        review.open_round(admin, "R1", ["img1"])
        review.assign(admin, "R1", "img1", ["test_a", "test_b"])
        head = "image_id,reviewer_id,independent_review,inscription_present\n"
        assert review.import_worksheet(a, "R1", head + "img1,,,UNKNOWN\n")["submitted"] == []
        for row, why in (("img1,,,YES\n", "without reviewer_id"), ("img1,test_b,yes,YES\n", "not you"),
                         ("img1,test_a,yes,MAYBE\n", "W2")):
            with pytest.raises(BlindReviewError, match=why):
                review.import_worksheet(a, "R1", head + row)
        assert review.import_worksheet(a, "R1", head + "img1,test_a,yes,UNCERTAIN\n")["submitted"] == ["img1"]

    def test_stage_one_module_does_not_load_restricted_material(self) -> None:
        src = (policy.ROOT / "src" / "governance" / "blind_review.py").read_text(encoding="utf-8")
        head = src[:src.index("def _context")]
        for name in ("ai_draft", "PredictionLedger", "AnnotationStore", "load_review_flags", "curation_note"):
            assert name not in head.replace("curation notes", "")
        page = (policy.ROOT / "app" / "views" / "blind_review.py").read_text(encoding="utf-8")
        assert "adjudication_case" not in page and "src.annotation" not in page and "src.learning." not in page


# ------------------------------------------------------------------------------------------- sign inventory
def evidence() -> dict[str, Any]:
    return {"source_id": "R1", "locator": "TEST locator", "evidence_type": "other", "what_it_supports": "TEST",
            "access": "authorised_copy", "consulted_copy": "TEST copy", "consulted_on": "2027-01-01",
            "reuse": {"status": "citation_only", "reference": ""}, "verification_status": "transcribed_unverified"}


def entry(eid: str = "EVD-0001", values: tuple[str, ...] = ("TEST-A",)) -> dict[str, Any]:
    ref = [{"evidence_id": eid}]
    return {"script_tradition": "uncertain", "sign_class": "uncertain",
            "original_representation": {"kind": "unicode_sequence", "description": "TEST",
                                        "unicode_codepoints": ["U+11013"]},
            "transliteration_proposals": [{"value": v, "scheme_id": "mahadevan_2003", "orthographic_system": "unknown",
                                           "basis": "source_derived", "source_refs": ref, "status": "PROPOSED"}
                                          for v in values],
            "phonetic_proposals": [], "alternative_interpretations": [], "source_refs": ref, "attestations": [],
            "uncertainty": {"confidence": "low", "description": "TEST"}}


class Team:
    def __init__(self, paths: LearningPaths) -> None:
        self.admin = initialise(paths)
        self.proposer = add(paths, self.admin, "test_proposer")
        self.second = add(paths, self.admin, "test_checker", extra=("approve_sign_entry",))
        self.epi = add(paths, self.admin, "test_epi")
        self.ling = add(paths, self.admin, "test_ling", discipline="historical_linguist")
        self.other = add(paths, self.admin, "test_other")
        self.signs = SignInventory(EpigraphyPaths(paths))

    def to_review(self, values: tuple[str, ...] = ("TEST-A",)) -> str:
        eid = self.signs.record_evidence(self.proposer, evidence())["evidence"]["evidence_id"]
        sid = self.signs.propose_entry(self.proposer, entry(eid, values), reason="test")["entry"]["sign_id"]
        self.signs.verify_evidence(self.second, eid)
        self.signs.confirm_sources(self.second, sid)
        self.signs.request_review(self.admin, sid, ["test_epi", "test_ling"])
        return sid


class TestSignInventory:
    def test_the_schema_states_are_the_ones_delivered(self) -> None:
        assert STATES == ("UNDOCUMENTED", "PROPOSED", "SOURCE_VERIFIED", "EXPERT_REVIEW_PENDING", "APPROVED",
                          "DISPUTED", "REJECTED", "DEPRECATED")

    def test_full_approval_release_and_use(self, paths: LearningPaths) -> None:
        t = Team(paths)
        s = t.signs
        sid = t.to_review(("TEST-A", "TEST-B"))
        with pytest.raises(SignInventoryError, match="not approvable"):
            s.approve(t.other, sid)
        s.record_verification(t.epi, sid, decision="approve", rationale="test")
        assert s.visible_verifications(t.ling, sid) == []                    # blind until own submission
        with pytest.raises(SignInventoryError, match="one verification"):
            s.record_verification(t.epi, sid, decision="approve", rationale="again")
        with pytest.raises(SignInventoryError, match="two are required"):
            s.approve(t.other, sid)
        assert normalize(parse(TEST_SIGN), inventory=s).status == "not_available"
        s.record_verification(t.ling, sid, decision="approve", rationale="test")
        with pytest.raises(SignInventoryError, match="self-approval"):
            s.approve(t.proposer, sid)
        s.approve(t.other, sid)
        assert normalize(parse(TEST_SIGN), inventory=s).status == "not_available"     # approved but not released
        s.release_edition(t.admin, reason="test")
        n = normalize(parse(TEST_SIGN), inventory=s)
        assert n.status == "normalized" and n.text == "[ALTERNATIVE: TEST-A / TEST-B]"
        assert s.resolve_sign_text(TEST_SIGN)["status"] == "approved"
        assert s.resolve_sign_text("some free reading") == free_text_sign("some free reading")
        states = [r["to_status"] for r in s.state()["entries"][sid]["revision_history"]]
        assert states == ["PROPOSED", "SOURCE_VERIFIED", "EXPERT_REVIEW_PENDING", "APPROVED"]

    def test_approval_needs_authentication_qualification_and_verified_sources(self, paths: LearningPaths) -> None:
        t = Team(paths)
        s = t.signs
        with pytest.raises(SignInventoryError, match="not one"):
            s.record_evidence(t.proposer, {**evidence(), "source_id": "model-v1"})
        eid = s.record_evidence(t.proposer, evidence())["evidence"]["evidence_id"]
        with pytest.raises(SignInventoryError, match="source_derived"):
            bad = entry(eid)
            bad["transliteration_proposals"][0]["source_refs"] = []
            s.propose_entry(t.proposer, bad, reason="x")
        with pytest.raises(SignInventoryError, match="does not match"):
            ai = entry(eid)
            ai["transliteration_proposals"][0]["basis"] = "ai_prediction"
            s.propose_entry(t.proposer, ai, reason="x")
        sid = s.propose_entry(t.proposer, entry(eid), reason="x")["entry"]["sign_id"]
        with pytest.raises(SignInventoryError, match="not allowed from PROPOSED"):
            s.approve(t.other, sid) if not s.approval_problems(sid) else s.request_review(
                t.admin, sid, ["test_epi", "test_ling"])
        with pytest.raises(SignInventoryError, match="second person"):
            s.verify_evidence(t.proposer, eid)
        with pytest.raises(SignInventoryError, match="stays PROPOSED"):
            s.confirm_sources(t.second, sid)
        with pytest.raises(LearningError, match="authentication required"):
            s.verify_evidence("test_checker", eid)
        junior = add(paths, t.admin, "test_junior", role="project_annotator", extra=())
        with pytest.raises(LearningError, match="permission"):
            s.verify_evidence(junior, eid)

    def test_disagreement_goes_to_adjudication(self, paths: LearningPaths) -> None:
        t = Team(paths)
        s = t.signs
        sid = t.to_review()
        s.record_verification(t.epi, sid, decision="dispute", rationale="I read it otherwise")
        assert s.state()["entries"][sid]["status"] == "EXPERT_REVIEW_PENDING"    # nothing leaks to the other reviewer
        s.record_verification(t.ling, sid, decision="approve", rationale="ok")
        assert s.state()["entries"][sid]["status"] == "DISPUTED"
        with pytest.raises(SignInventoryError, match="neither proposed nor reviewed"):
            s.adjudicate(t.epi, sid, decision="approve", rationale="mine")
        s.adjudicate(t.other, sid, decision="remains_disputed", rationale="both possible")
        st = s.state()
        assert st["entries"][sid]["status"] == "DISPUTED" and st["disputes"]["DSP-0001"]["positions"]

    def test_a_tampered_ledger_is_detected_and_grants_nothing(self, paths: LearningPaths) -> None:
        t = Team(paths)
        t.to_review()
        p = t.signs.path
        p.write_text(p.read_text(encoding="utf-8").replace("TEST-A", "TEST-Z"), encoding="utf-8")
        with pytest.raises(SignInventoryError, match="does not verify"):
            t.signs.state()
        n = normalize(parse(TEST_SIGN), inventory=t.signs)
        assert n.status == "not_available" and "cannot be verified" in n.reason


# ------------------------------------------------------------------------------------------- integrity
def test_the_real_research_store_is_protected_and_untouched() -> None:
    meta = policy.REAL_RESEARCH_METADATA
    assert policy.is_protected(meta / "learning" / "ledgers")
    for name in ("learning/reviewers.jsonl", "learning/project.jsonl", "epigraphy", "annotations"):
        assert not (meta / name).exists()
    import yaml

    scheme = yaml.safe_load((policy.ROOT / "knowledge" / "transliteration" / "mahadevan_2003.yaml").read_text(encoding="utf-8"))
    assert scheme["status"] == "pending_verification" and scheme["entries"] == []


def test_real_store_pages_offer_no_typed_identity_or_expert_control() -> None:
    """The app on the project's real (protected, registry-less) store: nothing can be recorded."""
    from streamlit.testing.v1 import AppTest

    app = policy.ROOT / "app"
    at = AppTest.from_file(str(app / "annotate.py"), default_timeout=300).run()
    assert not at.exception
    assert not [t for t in at.text_input if t.label in ("Annotator id", "Qualification and affiliation (required for experts)")]
    assert not any("Expert" in str(o) for r in at.radio if r.label == "I am recording" for o in r.options)
    assert not [c for c in at.checkbox if "ADJUDICATING" in c.label]
    for view, menu in (("review.py", "reviewer_id"), ("inscription_review.py", "ir_reviewer")):
        at = AppTest.from_file(str(app / "views" / view), default_timeout=300).run()
        assert not at.exception and not [s for s in at.selectbox if s.key == menu], view
    at = AppTest.from_file(str(app / "views" / "blind_review.py"), default_timeout=300).run()
    assert not at.exception and any("Sign in" in i.value for i in at.info) and not at.selectbox
