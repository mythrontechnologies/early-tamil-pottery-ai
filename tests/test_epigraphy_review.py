"""T5 - collaborative inscription review: authorised contributors, append-only history, disagreement kept,
authorised resolution, no self-resolution, no automatic verification of model output."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from test_learning_integrity import _registry

from src.epigraphy.lexicon import EpigraphyPaths
from src.epigraphy.model import text_sha256
from src.epigraphy.review import InscriptionReviewError, InscriptionReviews
from src.learning import LearningPaths
from src.learning.reviewers import ReviewerError

INS = "ins_A1_01"
APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture
def rev(tmp_path: Path) -> InscriptionReviews:
    lp = LearningPaths.for_domain("research", tmp_path / "learn")
    _registry(lp)                                   # pi (senior), e1 + e2 (experts), ann (annotator)
    return InscriptionReviews(EpigraphyPaths(lp))


class TestContributions:
    def test_readings_are_kept_exactly_with_authority(self, rev: InscriptionReviews) -> None:
        t = "ka[UNCLEAR LETTER]ṉ  [ALTERNATIVE: a / b]"
        p = rev.propose_reading(INS, t, by="ann", comment="from the photograph",
                                references=[{"source": "ref:S03", "locator": "p. 62"}])
        assert p["reading"] == t and p["reading_sha256"] == text_sha256(t)
        assert p["authorization"]["role"] == "project_annotator" and p["provenance"] == "contributor_proposal"
        assert {u["kind"] for u in p["uncertain_portions"]} == {"unclear_letter", "alternative"}

    def test_only_registered_permitted_reviewers_contribute(self, rev: InscriptionReviews) -> None:
        for who in ("stranger", "model_v1"):
            with pytest.raises(ReviewerError):
                rev.propose_reading(INS, "ka", by=who)
        p = rev.propose_reading(INS, "ka", by="ann")["proposal_id"]
        with pytest.raises(ReviewerError, match="supersede_lower"):
            rev.resolve(INS, by="ann", reason="I think so", accepted_proposal=p)     # an annotator cannot resolve

    def test_comments_positions_and_grapheme_corrections(self, rev: InscriptionReviews) -> None:
        p = rev.propose_reading(INS, "kaṉ", by="ann")["proposal_id"]
        rev.comment(INS, "the second sign could be ṇa", by="e1", target=p,
                    references=[{"source": "ref:S01", "locator": "Vol. I p. 80"}])
        rev.take_position(INS, p, "agree", by="e2")
        rev.take_position(INS, p, "disagree", by="e1")
        rev.take_position(INS, p, "agree", by="e1")                             # e1 changes their mind
        rev.correct_grapheme(INS, position=1, sign="ṇa", by="e1", comment="reading of the photograph")
        st = rev.state(INS)
        prop = st["proposals"][p]
        assert prop["agree"] == 2 and prop["disagree"] == 0 and len(prop["comments"]) == 1
        assert len(st["graphemes"]) == 1 and len(st["history"]) == 6              # every event kept
        with pytest.raises(InscriptionReviewError, match="own proposal"):
            rev.take_position(INS, p, "agree", by="ann")
        with pytest.raises(InscriptionReviewError, match="not a proposal"):
            rev.comment(INS, "x", by="e1", target="prop_nope")

    def test_revisions_only_by_the_proposer(self, rev: InscriptionReviews) -> None:
        p = rev.propose_reading(INS, "kaṉ", by="ann")["proposal_id"]
        with pytest.raises(InscriptionReviewError, match="only the proposer"):
            rev.propose_reading(INS, "kaṇ", by="e1", revises=p)
        q = rev.propose_reading(INS, "kaṇ", by="ann", revises=p)["proposal_id"]
        st = rev.state(INS)
        assert st["proposals"][p]["revised_by"] == q and st["proposals"][p]["reading"] == "kaṉ"   # kept


class TestDisagreementAndResolution:
    def test_disagreement_is_kept_and_resolved_by_authority(self, rev: InscriptionReviews) -> None:
        a = rev.propose_reading(INS, "cātaṉ", by="ann")["proposal_id"]
        b = rev.propose_reading(INS, "cāttaṉ", by="e2")["proposal_id"]
        assert rev.state(INS)["disagreement"] and rev.state(INS)["status"] == "open"
        with pytest.raises(InscriptionReviewError, match="own proposal"):
            rev.resolve(INS, by="e2", reason="mine", accepted_proposal=b)
        r = rev.resolve(INS, by="e1", reason="the photograph shows a doubled consonant", accepted_proposal=b)
        st = rev.state(INS)
        assert st["status"] == "resolved" and st["accepted_reading"] == "cāttaṉ" and r["considered"] == sorted([a, b])
        assert st["proposals"][a]["reading"] == "cātaṉ"                             # the other reading is not lost
        rev.resolve(INS, by="pi", reason="evidence is insufficient", accepted_proposal=None)   # higher authority
        st = rev.state(INS)
        assert st["status"] == "unresolved_by_decision" and st["accepted_reading"] is None
        assert len(st["resolutions"]) == 2 and st["resolutions"][1]["supersedes"] == st["resolutions"][0]["event_id"]

    def test_a_lower_authority_cannot_replace_a_resolution(self, rev: InscriptionReviews) -> None:
        a = rev.propose_reading(INS, "x", by="ann")["proposal_id"]
        rev.resolve(INS, by="pi", reason="r", accepted_proposal=a)
        with pytest.raises(InscriptionReviewError, match="higher authority"):
            rev.resolve(INS, by="e1", reason="r", accepted_proposal=None)

    def test_a_revised_proposal_is_not_resolved_and_nothing_to_resolve(self, rev: InscriptionReviews) -> None:
        with pytest.raises(InscriptionReviewError, match="nothing to resolve"):
            rev.resolve(INS, by="e1", reason="r", accepted_proposal=None)
        p = rev.propose_reading(INS, "x", by="ann")["proposal_id"]
        rev.propose_reading(INS, "y", by="ann", revises=p)
        with pytest.raises(InscriptionReviewError, match="was revised"):
            rev.resolve(INS, by="e1", reason="r", accepted_proposal=p)

    def test_an_ai_draft_never_becomes_accepted_by_itself(self, rev: InscriptionReviews) -> None:
        p = rev.propose_reading(INS, "ka[UNCLEAR LETTER]", by="ann", from_ai_draft="recognizer-glyph-v001")
        st = rev.state(INS)
        assert p["from_ai_draft"] and st["accepted_reading"] is None and st["status"] == "open"


def test_the_history_is_tamper_evident(rev: InscriptionReviews) -> None:
    rev.propose_reading(INS, "kaṉ", by="ann")
    p = rev.path
    p.write_text(p.read_text(encoding="utf-8").replace("kaṉ", "kaṇ"), encoding="utf-8")
    with pytest.raises(InscriptionReviewError, match="integrity"):
        rev.state(INS)


def test_review_activity_blocks_an_ordinary_bootstrap(rev: InscriptionReviews) -> None:
    from src.learning.project import research_activity

    rev.propose_reading(INS, "kaṉ", by="ann")
    assert "epigraphy/inscription_reviews.jsonl" in [a["source"] for a in research_activity(rev.paths.learning)]


def test_the_review_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    monkeypatch.setenv("ETPAI_LEARNING_ROOT", str(tmp_path / "learn"))
    monkeypatch.setenv("ETPAI_ANNOTATIONS_PATH", str(tmp_path / "annotations.jsonl"))
    lp = LearningPaths.for_domain("research", tmp_path / "learn")
    _registry(lp)
    rev = InscriptionReviews(EpigraphyPaths(lp))
    at = AppTest.from_file(str(APP / "views/inscription_review.py"), default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    at.selectbox(key="ir_reviewer").set_value("ann").run()
    at.text_area(key="ir_reading").set_value("ka[UNCLEAR WORD]")
    next(b for b in at.button if b.label == "Propose reading").click().run()
    assert not at.exception, [e.value for e in at.exception]
    iid = at.selectbox(key="ir_inscription").value
    assert rev.state(iid)["proposals"] and next(iter(rev.state(iid)["proposals"].values()))["by"] == "ann"
    assert not any(b.label == "Record resolution" for b in at.button)          # an annotator cannot resolve
