"""T2 - diplomatic transcription: exact text kept, uncertainty explicit, normalisation separate."""

from __future__ import annotations

import pytest

from src.epigraphy.transcription import (
    EDITORIAL_NOTE,
    UNCLEAR_LETTER,
    UNICODE_SOURCE,
    from_graphemes,
    load_scheme,
    normalize,
    parse,
    scheme_usable,
)

SAMPLES = [
    "ka[UNCLEAR LETTER]ṉ [ALTERNATIVE: cātaṉ / cāttaṉ] [UNCLEAR WORD]",
    "ce n ta n a va (ta) thi",                       # S03 Fig. 17 as printed (knowledge/inscriptions)
    "visāki",
    "\U00011013\U00011038\U00011022\U00011046",      # Brahmi KA, vowel sign AA, TA, virama
    "சாத்தன்",
    "āta   ·  x?",                             # decomposed ā, several spaces, divider, editorial '?'
    "[unclear letter][Unclear Word]",
]


class TestExactness:
    @pytest.mark.parametrize("text", SAMPLES)
    def test_tokens_rejoin_to_the_exact_original(self, text: str) -> None:
        p = parse(text)
        assert p.original == text and "".join(t.text for t in p.tokens) == text
        assert all(text[t.start:t.end] == t.text for t in p.tokens)

    def test_unicode_is_never_normalised(self) -> None:
        a, b = parse("ā"), parse("ā")
        assert a.original != b.original and a.sha256 != b.sha256


class TestMarkers:
    def test_the_three_markers(self) -> None:
        p = parse(SAMPLES[0])
        kinds = [t.kind for t in p.tokens if t.kind != "space"]
        assert "unclear_letter" in kinds and "unclear_word" in kinds and "alternative" in kinds
        alt = next(t for t in p.tokens if t.kind == "alternative")
        assert alt.options == ["cātaṉ", "cāttaṉ"] and alt.uncertain and p.problems == []
        assert {u["kind"] for u in p.uncertain_portions()} == {"unclear_letter", "unclear_word", "alternative"}

    def test_markers_are_case_insensitive_but_kept_as_written(self) -> None:
        p = parse(SAMPLES[6])
        assert [t.kind for t in p.tokens] == ["unclear_letter", "unclear_word"]
        assert [t.text for t in p.tokens] == ["[unclear letter]", "[Unclear Word]"]

    @pytest.mark.parametrize("bad", ["[ALTERNATIVE: one]", "[ALTERNATIVE: a / ]", "[ALTERNATIVE:]"])
    def test_malformed_alternatives_are_reported_not_guessed(self, bad: str) -> None:
        assert any("malformed alternative" in x for x in parse(bad).problems)

    @pytest.mark.parametrize("bad,where", [("ka[UNCLEAR LETTER", "'['"), ("kaṉ]", "']'"), ("(ta", "'('"), ("ta)", "')'")])
    def test_unbalanced_brackets(self, bad: str, where: str) -> None:
        p = parse(bad)
        assert any(where in x for x in p.problems) and "".join(t.text for t in p.tokens) == bad

    def test_editorial_notation_is_preserved_and_flagged_not_interpreted(self) -> None:
        p = parse(SAMPLES[1])
        ed = [t for t in p.tokens if t.kind == "editorial"]
        assert [t.text for t in ed] == ["(ta)"] and ed[0].uncertain and ed[0].note == EDITORIAL_NOTE
        for other in ("[lost]", "x?", "ka..."):
            assert any(t.kind == "editorial" for t in parse(other).tokens)

    def test_empty_reading(self) -> None:
        assert "the reading is empty" in parse("   ").problems


class TestScripts:
    def test_brahmi_signs_carry_unicode_names(self) -> None:
        p = parse(SAMPLES[3])
        signs = [t for t in p.tokens if t.kind == "sign"]
        assert p.scripts == ["brahmi"] and len(signs) == 2               # KA+AA, TA+VIRAMA (clusters)
        assert signs[0].unicode_names == ["BRAHMI LETTER KA", "BRAHMI VOWEL SIGN AA"]
        assert signs[1].unicode_names == ["BRAHMI LETTER TA", "BRAHMI VIRAMA"]
        assert "Unicode Standard" in UNICODE_SOURCE

    def test_tamil_and_latin(self) -> None:
        assert parse(SAMPLES[4]).scripts == ["tamil"]
        assert parse("visāki").scripts == ["latin"]

    def test_words(self) -> None:
        p = parse(SAMPLES[5])
        assert len(p.words()) == 2                                     # the divider separates words

    def test_tb_system_is_only_recorded_when_stated(self) -> None:
        assert parse("ka").tb_system == "unknown" and parse("ka", tb_system="TB-II").tb_system == "TB-II"
        p = parse("ka", tb_system="TB-IV")
        assert p.tb_system == "unknown" and p.problems


class TestNormalisation:
    def test_the_default_scheme_is_pending_so_nothing_is_normalised(self) -> None:
        sch = load_scheme()
        assert sch["reference"] == "R1" and sch["status"] == "pending_verification" and sch["entries"] == []
        ok, why = scheme_usable(sch)
        assert not ok and "authorised copy" in why
        n = normalize(parse("cātaṉ"))
        assert n.text is None and n.status == "not_available" and "authorised copy" in n.reason

    def test_an_approved_scheme_normalises_separately_and_passes_markers_through(self, monkeypatch) -> None:  # type: ignore[no-untyped-def]
        import src.epigraphy.transcription as T

        fake = {"name": "test scheme", "reference": "test", "status": "approved",
                "entries": [{"sign": "a", "transliteration": "A", "review_status": "approved",
                             "verification_status": "verified_against_source"},
                            {"sign": "b", "transliteration": "B", "review_status": "pending",
                             "verification_status": "verified_against_source"}]}
        monkeypatch.setattr(T, "load_scheme", lambda scheme_id="x": fake)
        p = parse("a [UNCLEAR LETTER] a")
        n = T.normalize(p, "test")
        assert n.text == "A [UNCLEAR LETTER] A" and p.original == "a [UNCLEAR LETTER] a"
        assert T.normalize(parse("ab"), "test").status == "not_available"      # b is not approved

    def test_unknown_scheme(self) -> None:
        assert normalize(parse("x"), "no_such_scheme").status == "not_available"


class TestFromGraphemes:
    def test_abstentions_become_unclear_letters_never_guesses(self) -> None:
        gs = [{"position": 2, "uncertainty": "unclear", "candidates": [{"sign": "ta", "score": 0.4}]},
              {"position": 0, "uncertainty": "clear", "candidates": [{"sign": "ka", "score": 0.97}]},
              {"position": 1, "uncertainty": "alternative", "candidates": [{"sign": "ṉa"}, {"sign": "ṇa"}]},
              {"position": 3, "uncertainty": "clear", "candidates": []}]
        text = from_graphemes(gs)
        assert text == f"ka[ALTERNATIVE: ṉa / ṇa]{UNCLEAR_LETTER}{UNCLEAR_LETTER}"
        assert "ta" not in text                                        # the abstained candidate is not used
        p = parse(text)
        assert p.problems == [] and len(p.uncertain_portions()) == 3
