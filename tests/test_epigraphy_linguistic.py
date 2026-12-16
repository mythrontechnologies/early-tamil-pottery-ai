"""T3 - evidence-first linguistic engine. Lexical fixtures use INVENTED forms (zqa, zname ...) with
placeholder glosses, so no test asserts a meaning for any real Tamil word."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_learning_integrity import _registry

from src.epigraphy.lexicon import EpigraphyPaths, Lexicon
from src.epigraphy.linguistic import LexicalIndex, interpret
from src.epigraphy.model import text_sha256, translation_problems
from src.epigraphy.sources import SOURCES
from src.epigraphy.transcription import parse
from src.learning import LearningPaths
from src.learning.reviewers import ROLE_PERMISSIONS


def _e(form: str, **kw: object) -> dict:
    return {"form": form, "category": "common_word", "meaning_en": f"<gloss of {form}>", "meaning_ta": f"<{form} பொருள்>",
            "source_id": "project_authored", "locator": "test fixture", "licence": SOURCES["project_authored"]["licence"],
            "period": "test", **kw}


@pytest.fixture
def lex(tmp_path: Path) -> Lexicon:
    lp = LearningPaths.for_domain("research", tmp_path / "learn")
    reg = _registry(lp)
    reg.register("ling", role="expert", qualification="PhD, Tamil historical linguistics", granted_by="pi",
                 reference="letter", by="pi", reason="lexicon reviewer", permissions=list(ROLE_PERMISSIONS["expert"]))
    return Lexicon(EpigraphyPaths(lp))


def _approve(lex: Lexicon, entry: dict) -> str:
    lid = lex.propose(entry, by="ann", reason="fixture")["lexical_id"]
    lex.review(lid, decision="approved", by="ling", reason="fixture")
    return lid


def _run(text: str, lex: Lexicon | None = None):  # type: ignore[no-untyped-def]
    p = parse(text)
    r = interpret(p, LexicalIndex.load(lex))
    assert r.reading == text and r.reading_sha256 == text_sha256(text) == p.sha256
    assert r.translation["reading"] == text and translation_problems(r.translation) == []
    return r


class TestWithTheProjectsRealEvidence:
    """Today's knowledge base: no approved lexicon, four published readings transcribed but unverified."""

    def test_an_unknown_word_is_unresolved_and_untranslated(self) -> None:
        r = _run("zzqqxx")
        assert r.state == "unresolved" and r.translation["english"] == r.translation["tamil"] == ""
        assert "no reliable interpretation" in " ".join(r.notes)

    def test_a_published_reading_is_only_uncertain_evidence(self) -> None:
        r = _run("sathan")                                   # S03, as printed; transcribed_unverified
        [w] = r.words
        assert w.state == "uncertain" and w.category == "personal_name"
        assert w.evidence[0]["kind"] == "published_reading" and w.evidence[0]["status"] == "transcribed_unverified"
        assert r.state == "uncertain" and r.translation["english"] == "[UNCERTAIN: sathan]"

    def test_a_whole_published_reading_with_editorial_marks(self) -> None:
        r = _run("ce n ta n a va (ta) thi")
        assert r.whole_reading_evidence and r.whole_reading_evidence[0]["ref"] == "s03_keeladi_fig17"
        assert r.state == "uncertain"
        assert next(w for w in r.words if w.text == "(ta)").state == "unresolved"


class TestWithApprovedEntries:
    def test_supported_word(self, lex: Lexicon) -> None:
        lid = _approve(lex, _e("zqa"))
        r = _run("zqa", lex)
        assert r.state == "supported" and r.translation["english"] == "<gloss of zqa>"
        assert r.translation["tamil"] == "<zqa பொருள்>" and r.translation["lexical_refs"] == [lid]
        assert "approved by ling" in r.words[0].reasoning[0]

    def test_only_the_supported_portion_is_translated(self, lex: Lexicon) -> None:
        _approve(lex, _e("zqa"))
        r = _run("zqa [UNCLEAR WORD] zqb", lex)
        assert r.state == "uncertain"
        assert r.translation["english"] == "<gloss of zqa> [UNRESOLVED: [UNCLEAR WORD]] [UNRESOLVED: zqb]"
        assert r.translation["unresolved_spans"] == ["[UNCLEAR WORD]", "zqb"]

    def test_incomplete_words_are_never_completed(self, lex: Lexicon) -> None:
        _approve(lex, _e("zqa"))
        r = _run("zq[UNCLEAR LETTER]", lex)
        assert r.state == "unresolved" and r.words[0].evidence == [] and "not completed" in r.words[0].reasoning[0]

    def test_alternatives_are_never_chosen(self, lex: Lexicon) -> None:
        _approve(lex, _e("zqa"))
        r = _run("[ALTERNATIVE: zqa / zqe]", lex)
        [w] = r.words
        assert w.state == "uncertain" and [a["state"] for a in w.alternatives] == ["supported", "unresolved"]
        assert r.translation["english"].startswith("[UNCERTAIN:")

    def test_exact_matching_only(self, lex: Lexicon) -> None:
        _approve(lex, _e("zqā"))
        for near in ("Zqā", "zqa", "zqā", "zqā."):
            assert _run(near, lex).state == "unresolved", near

    def test_names_are_not_translated(self, lex: Lexicon) -> None:
        _approve(lex, _e("zname", category="personal_name", meaning_en="", meaning_ta=""))
        r = _run("zname", lex)
        assert r.state == "supported" and r.translation["english"] == "zname (name)"
        assert r.translation["tamil"] == "zname (பெயர்)"

    def test_conflicting_approved_meanings_are_uncertain(self, lex: Lexicon) -> None:
        _approve(lex, _e("zqo"))
        _approve(lex, _e("zqo", meaning_en="<another gloss>"))
        assert _run("zqo", lex).state == "uncertain"

    def test_proposals_and_withdrawn_entries_are_not_evidence(self, lex: Lexicon) -> None:
        lex.propose(_e("zqp"), by="ann", reason="only proposed")
        assert _run("zqp", lex).state == "unresolved"
        lid = _approve(lex, _e("zqw"))
        assert _run("zqw", lex).state == "supported"
        lex.withdraw(lid, by="ling", reason="bad attestation")
        assert _run("zqw", lex).state == "unresolved"

    def test_prakrit_and_titles_keep_their_category(self, lex: Lexicon) -> None:
        _approve(lex, _e("zpk", category="prakrit_form"))
        assert _run("zpk", lex).words[0].category == "prakrit_form"

    def test_a_parse_problem_prevents_a_fully_supported_result(self, lex: Lexicon) -> None:
        _approve(lex, _e("zqa"))
        r = _run("zqa]", lex)
        assert r.problems and r.state != "supported"
