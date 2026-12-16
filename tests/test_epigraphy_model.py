"""T1 - epigraphic data model: stable ids, record validation, licence policy, the reviewed lexicon."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from test_learning_integrity import _registry

from src.epigraphy.inscriptions import inscriptions_from_records
from src.epigraphy.lexicon import EpigraphyPaths, Lexicon, LexiconError
from src.epigraphy.model import (
    grapheme_problems,
    inscription_id,
    inscription_problems,
    lexical_problems,
    text_sha256,
    translation_problems,
)
from src.epigraphy.sources import SOURCES, bulk_import_problems
from src.learning import LearningPaths
from src.learning.reviewers import DEFAULT_WITHHELD, ROLE_PERMISSIONS, ReviewerError, ReviewerRegistry


def _v(e: dict) -> list[str]:
    """Validate an entry as the ledger would (it assigns the lexical_id on proposal)."""
    return lexical_problems({"lexical_id": "lex_test", **e})


def _entry(**kw: object) -> dict:
    base = {"form": "kaṇi", "category": "common_word", "meaning_en": "(contributor's own gloss)",
            "meaning_ta": "(பங்களிப்பாளர் விளக்கம்)", "source_id": "project_authored", "locator": "project note 1",
            "licence": SOURCES["project_authored"]["licence"], "period": "as stated in the cited evidence",
            "contributor": "ann"}
    return {**base, **kw}


# --------------------------------------------------------------------------- ids and records


class TestRecords:
    def test_inscription_ids_are_stable_and_derived(self) -> None:
        assert inscription_id("WMC_KEELADI_X") == "ins_WMC_KEELADI_X_01" == inscription_id("WMC_KEELADI_X", 1)
        assert inscription_id("A1", 2) == "ins_A1_02"
        for bad in ("", "a b", "x/../y"):
            with pytest.raises(ValueError):
                inscription_id(bad)

    def test_inscription_rules(self) -> None:
        ok = {"inscription_id": "ins_A1_01", "artifact_id": "A1", "script": "tamil_brahmi", "domain": "pottery",
              "original_transcription": "sātaṉ", "transcription_status": "complete", "provenance": "published_source"}
        assert inscription_problems(ok) == []
        assert any("scheme" in x for x in inscription_problems({**ok, "normalized_reading": "cātaṉ"}))
        assert inscription_problems({**ok, "normalized_reading": "cātaṉ", "normalization_scheme": "mahadevan_2003"}) == []
        assert any("needs an original" in x for x in inscription_problems({**ok, "original_transcription": None}))
        assert any("derived" in x for x in inscription_problems({**ok, "inscription_id": "ins_OTHER_01"}))
        assert any("domain" in x for x in inscription_problems({**ok, "domain": "metal"}))

    def test_graphemes_keep_predictions_apart(self) -> None:
        g = {"grapheme_id": "g1", "inscription_id": "ins_A1_01", "image_id": "i1",
             "region": {"x": 0.1, "y": 0.1, "width": 0.2, "height": 0.2}, "candidates": [{"sign": "ka", "score": 0.6}],
             "score_kind": "uncalibrated_softmax", "uncertainty": "unclear", "provenance": "ai_prediction"}
        assert grapheme_problems(g) == []
        assert any("never marked verified" in x for x in grapheme_problems({**g, "verified_by_review": "rev_1"}))
        assert any("names the review" in x for x in grapheme_problems({**g, "provenance": "expert_verified"}))
        assert any("score_kind" in x for x in grapheme_problems({**g, "score_kind": "none"}))
        assert any("inside the image" in x for x in grapheme_problems({**g, "region": {"x": 0.9, "y": 0, "width": 0.5,
                                                                                    "height": 0.1}}))
        assert any("names its sign" in x for x in grapheme_problems({**g, "uncertainty": "clear", "candidates": []}))

    def test_translations_are_bound_to_the_exact_reading(self) -> None:
        reading = "ce n ta n a va (ta) thi"
        t = {"translation_id": "t1", "inscription_id": "ins_A1_01", "reading": reading, "reading_sha256": text_sha256(reading),
             "tamil": "", "english": "", "state": "unresolved", "engine_version": "t"}
        assert translation_problems(t) == []
        assert any("never alters" in x for x in translation_problems({**t, "reading": reading.replace("(ta)", "ta")}))
        assert any("carries no translated text" in x for x in translation_problems({**t, "english": "Centan"}))
        assert any("cites its lexical evidence" in x for x in translation_problems({**t, "state": "supported"}))
        assert any("unresolved spans" in x for x in translation_problems(
            {**t, "state": "supported", "lexical_refs": ["lex_1"], "unresolved_spans": ["[UNCLEAR WORD]"]}))
        assert text_sha256("\u0101") != text_sha256("a\u0304")      # composed vs decomposed: never normalised


class TestLicencePolicy:
    def test_restricted_sources_are_citation_only(self) -> None:
        for sid in ("tamil_lexicon_dsal", "tamilex_hamburg", "R1", "ref:S03"):
            lic = SOURCES[sid]["licence"] if sid in SOURCES else \
                "cited work (knowledge/references/references.yaml); no reuse licence held by the project"
            e = _entry(source_id=sid, licence=lic)
            assert _v(e) == [], sid
            assert any("citation only" in x for x in _v({**e, "verbatim_from_source": True})), sid
            assert bulk_import_problems(sid, 2), sid                  # never bulk-ingested
        assert bulk_import_problems("tamil_lexicon_dsal", 1) == []   # one cited entry at a time

    def test_licence_labels_cannot_be_loosened(self) -> None:
        e = _entry(source_id="tamil_lexicon_dsal", licence="CC0")
        assert any("licence must be" in x for x in _v(e))

    def test_unknown_sources_and_permissions(self) -> None:
        assert any("unknown source" in x for x in _v(_entry(source_id="ref:NO_SUCH_REF")))
        assert any("unknown source" in x for x in _v(_entry(source_id="wikipedia")))
        pc = _entry(source_id="permission_cleared", licence=SOURCES["permission_cleared"]["licence"])
        assert any("permission_reference" in x for x in _v(pc))
        assert _v({**pc, "permission_reference": "letter 2026-12-20"}) == []
        assert bulk_import_problems("project_authored", 50) == []

    def test_meanings_are_required_for_words_not_for_names(self) -> None:
        assert any("states a meaning" in x for x in _v(_entry(meaning_en="", meaning_ta="")))
        assert _v(_entry(category="personal_name", meaning_en="", meaning_ta="")) == []


# --------------------------------------------------------------------------- derived inscriptions


def test_inscriptions_derived_read_only_from_the_research_records() -> None:
    from src.dataset.schema import RESEARCH_RECORDS_PATH

    if not RESEARCH_RECORDS_PATH.exists():
        pytest.skip("no research records")
    before = hashlib.sha256(RESEARCH_RECORDS_PATH.read_bytes()).hexdigest()
    ins, problems = inscriptions_from_records()
    assert hashlib.sha256(RESEARCH_RECORDS_PATH.read_bytes()).hexdigest() == before
    arts = {json.loads(x)["artifact_id"] for x in RESEARCH_RECORDS_PATH.read_text(encoding="utf-8").splitlines() if x}
    assert {i.artifact_id for i in ins} == arts and len({i.inscription_id for i in ins}) == len(arts)
    assert all(inscription_problems(i.to_dict()) == [] for i in ins)
    # today no research record states a reading: nothing is invented
    assert all(i.original_transcription is None and i.transcription_status == "not_read" for i in ins)
    assert all(i.domain in ("pottery", "unknown") for i in ins) and problems == []


def test_disagreeing_records_are_reported_not_resolved() -> None:
    recs = [{"artifact_id": "A1", "transcription": "x", "artifact_type": "pottery_sherd", "reading_status": "partial"},
            {"artifact_id": "A1", "transcription": "y", "artifact_type": "pottery_sherd", "reading_status": "partial"}]
    ins, problems = inscriptions_from_records(recs)
    assert ins[0].original_transcription is None and ins[0].transcription_status == "not_read"
    assert ins[0].domain == "pottery" and any("disagree on transcription" in p for p in problems)


def test_a_recorded_reading_is_kept_exactly() -> None:
    recs = [{"artifact_id": "A2", "transcription": "ce n ta n a va (ta) thi", "transliteration": "centan avati",
             "transliteration_scheme": "mahadevan_2003", "reading_status": "partial", "label_source": "expert_annotation"}]
    [i], _ = inscriptions_from_records(recs)
    assert i.original_transcription == "ce n ta n a va (ta) thi" and i.normalized_reading == "centan avati"
    assert i.normalization_scheme == "mahadevan_2003" and i.provenance == "expert_verified"


# --------------------------------------------------------------------------- the reviewed lexicon


@pytest.fixture
def lex(tmp_path: Path) -> Lexicon:
    lp = LearningPaths.for_domain("research", tmp_path / "learn")
    reg = _registry(lp)
    perms = [p for p in ROLE_PERMISSIONS["expert"]]
    reg.register("ling", role="expert", qualification="PhD, Tamil historical linguistics", granted_by="pi",
                 reference="letter", by="pi", reason="lexicon reviewer", permissions=perms)
    return Lexicon(EpigraphyPaths(lp))


class TestLexicon:
    def test_approval_is_withheld_from_experts_by_default(self, lex: Lexicon) -> None:
        reg = ReviewerRegistry(lex.paths.learning)
        assert "approve_lexical_entry" in DEFAULT_WITHHELD
        assert not reg.get("e1").can("approve_lexical_entry") and reg.get("ling").can("approve_lexical_entry")
        assert reg.get("ann").can("propose_lexical_entry")

    def test_propose_review_and_only_approved_entries_are_evidence(self, lex: Lexicon) -> None:
        p = lex.propose(_entry(), by="ann", reason="from the field notebook")
        lid = p["lexical_id"]
        assert p["authorization"]["role"] == "project_annotator" and lex.approved() == []
        with pytest.raises(ReviewerError, match="approve_lexical_entry"):
            lex.review(lid, decision="approved", by="e1", reason="looks right")       # an expert without the grant
        with pytest.raises(ReviewerError):
            lex.review(lid, decision="approved", by="stranger", reason="r")
        r = lex.review(lid, decision="approved", by="ling", reason="checked against the cited evidence")
        assert r["authorization"]["registry_fingerprint"] and lex.approved()[0]["lexical_id"] == lid
        with pytest.raises(LexiconError, match="only a proposal"):
            lex.review(lid, decision="rejected", by="ling", reason="again")

    def test_no_self_review(self, lex: Lexicon) -> None:
        lid = lex.propose(_entry(contributor="ling"), by="ling", reason="r")["lexical_id"]
        with pytest.raises(LexiconError, match="own proposal"):
            lex.review(lid, decision="approved", by="ling", reason="mine")

    def test_revisions_withdrawals_and_rejections_keep_history(self, lex: Lexicon) -> None:
        a = lex.propose(_entry(), by="ann", reason="r")["lexical_id"]
        lex.review(a, decision="approved", by="ling", reason="ok")
        b = lex.propose(_entry(meaning_en="(revised gloss)"), by="ann", reason="better evidence", revises=a)["lexical_id"]
        assert [e["lexical_id"] for e in lex.approved()] == [a]                      # until the revision is approved
        lex.review(b, decision="approved", by="ling", reason="ok")
        assert [e["lexical_id"] for e in lex.approved()] == [b]
        lex.withdraw(b, by="ling", reason="misread attestation")
        c = lex.propose(_entry(form="x"), by="ann", reason="r")["lexical_id"]
        lex.review(c, decision="rejected", by="ling", reason="no attestation")
        st = lex.state()
        assert st[a]["status"] == "approved" and st[b]["status"] == "withdrawn" and st[c]["status"] == "rejected"
        assert len(lex.events()) == 7                                                 # nothing edited, all kept
        assert lex.approved() == [st[a]["entry"]]                                     # a's replacement was withdrawn

    def test_licence_policy_and_bulk_import_enforced(self, lex: Lexicon) -> None:
        with pytest.raises(LexiconError, match="citation only"):
            lex.propose(_entry(source_id="tamil_lexicon_dsal", licence=SOURCES["tamil_lexicon_dsal"]["licence"],
                               verbatim_from_source=True), by="ann", reason="copied")
        tl = [_entry(source_id="tamil_lexicon_dsal", licence=SOURCES["tamil_lexicon_dsal"]["licence"], form=f"w{i}")
              for i in range(3)]
        with pytest.raises(LexiconError, match="bulk ingestion"):
            lex.import_entries(tl, by="ann", reason="import")
        assert lex.events() == []
        assert len(lex.import_entries([_entry(form=f"p{i}") for i in range(3)], by="ann", reason="own notes")) == 3

    def test_the_lexicon_is_tamper_evident_and_research_only(self, lex: Lexicon, tmp_path: Path) -> None:
        lex.propose(_entry(), by="ann", reason="r")
        p = lex.paths.lexicon
        p.write_text(p.read_text(encoding="utf-8").replace("kaṇi", "kani"), encoding="utf-8")
        with pytest.raises(LexiconError, match="integrity"):
            lex.state()
        syn = Lexicon(EpigraphyPaths(LearningPaths.for_domain("synthetic", tmp_path / "s")))
        with pytest.raises(LexiconError, match="research"):
            syn.propose(_entry(), by="ann", reason="r")

    def test_lexicon_activity_blocks_an_ordinary_bootstrap(self, lex: Lexicon) -> None:
        from src.learning.project import research_activity

        lex.propose(_entry(), by="ann", reason="r")
        assert "epigraphy/lexicon.jsonl" in [a["source"] for a in research_activity(lex.paths.learning)]
