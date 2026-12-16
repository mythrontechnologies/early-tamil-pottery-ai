"""Historical linguistic engine: evidence retrieval BEFORE any translation (T3).

    result = interpret(parse(text), index=LexicalIndex.load())
    result.words          # per word: state, lexical matches, sources, reasoning, alternatives
    result.translation    # a Translation record (src.epigraphy.model), bound to the exact reading

Pipeline (specification section 5): supplied transcription -> validation (``parse`` problems) ->
historical lexical retrieval -> word-level analysis -> contextual interpretation -> Tamil and English.

**Retrieval is exact.** A word matches a lexical record only if its text is identical to the
record's attested ``form`` / ``alternative_forms`` (or, when the reading was normalised with the same
scheme, its ``normalized_form``). No fuzzy, case-folded or "modernised" matching: a near match is not
evidence, and a modern Tamil word is never assumed to mean the same in an Early Historic inscription.

**Evidence and states** (section 6):

* ``supported``  - the word matches exactly one meaning among the APPROVED entries of the project's
  reviewed lexicon (src.epigraphy.lexicon), each citing its source;
* ``uncertain``  - the only evidence is a published reading transcribed but not verified
  (knowledge/inscriptions/published_readings.yaml), or approved entries disagree, or the word is
  given as alternatives (none is chosen);
* ``unresolved`` - no record matches, or the word is incomplete (an unclear letter, editorial
  notation) or unclear. An incomplete word is never completed.

**Translation.** The Tamil and English texts are assembled ONLY from the supported words' approved
meanings, in reading order, with every other word carried through as an explicit marker; they are a
word-by-word rendering, not a free composition. Names, titles, kinship terms and Prakrit forms are
reported by category (a proper name is not translated). The inscription is ``supported`` only if
every word is. The reading is never modified: the translation stores it and its SHA-256.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .model import Translation, new_id, translation_problems
from .transcription import ParsedReading, Token

ENGINE_VERSION = "epigraphy-linguistic-1.0.0"
PUBLISHED_READINGS = Path(__file__).resolve().parents[2] / "knowledge" / "inscriptions" / "published_readings.yaml"
UNRESOLVED_MARK = "[UNRESOLVED: {}]"
UNCERTAIN_MARK = "[UNCERTAIN: {}]"
NAME_CATEGORIES = ("personal_name", "place_name")
_LOCATOR_SUFFIX = re.compile(r"\s*\((?:p{1,2}\.|re-reading)[^)]*\)\s*$")


@dataclass
class Evidence:
    kind: str                    # approved_lexical_entry | published_reading
    ref: str                     # lexical_id | published reading id
    form: str
    category: str
    meaning_en: str
    meaning_ta: str
    source: str                  # source id / reference ids
    locator: str
    status: str                  # approved | transcribed_unverified
    reviewer: str = ""
    period: str = ""


@dataclass
class WordAnalysis:
    text: str                    # the word exactly as in the reading
    position: int
    state: str                   # supported | uncertain | unresolved
    category: str = "unknown"
    evidence: list[dict[str, Any]] = field(default_factory=list)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    meaning_en: str = ""
    meaning_ta: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Interpretation:
    reading: str
    reading_sha256: str
    state: str
    words: list[WordAnalysis]
    whole_reading_evidence: list[dict[str, Any]]
    translation: dict[str, Any]
    problems: list[str]
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "words": [w.to_dict() for w in self.words]}


class LexicalIndex:
    """Exact-form index over approved lexicon entries and published readings (as printed)."""

    def __init__(self, entries: list[dict[str, Any]], published: list[dict[str, Any]],
                 reviewers: dict[str, str] | None = None) -> None:
        self.by_form: dict[str, list[Evidence]] = {}
        self.whole: dict[str, list[Evidence]] = {}
        for e in entries:
            ev = Evidence("approved_lexical_entry", e["lexical_id"], e["form"], e["category"], e.get("meaning_en", ""),
                          e.get("meaning_ta", ""), e["source_id"], e["locator"], "approved",
                          (reviewers or {}).get(e["lexical_id"], ""), e.get("period", ""))
            for f in {e["form"], *(e.get("alternative_forms") or [])}:
                self.by_form.setdefault(f, []).append(ev)
            if e.get("normalized_form") and e.get("normalization_scheme"):
                self.by_form.setdefault(f"{e['normalization_scheme']}::{e['normalized_form']}", []).append(ev)
        for r in published:
            cat = "personal_name" if "personal name" in str(r.get("interpretation_as_printed", "")).lower() or \
                "name of an individual" in str(r.get("interpretation_as_printed", "")).lower() else "unknown"
            forms = [str(r["reading_as_printed"])] + [_LOCATOR_SUFFIX.sub("", str(a))
                                                      for a in r.get("alternative_readings_as_printed") or []]
            for f in forms:
                ev = Evidence("published_reading", r["id"], f, cat, "", "", ",".join(r.get("reference_ids", [])),
                              str(r.get("locator", "")), str(r.get("verification_status", "transcribed_unverified")),
                              "", "")
                (self.by_form if " " not in f.strip() else self.whole).setdefault(f, []).append(ev)

    @classmethod
    def load(cls, lexicon: Any | None = None) -> LexicalIndex:
        """The project's evidence: approved entries of ``lexicon`` (a src.epigraphy.lexicon.Lexicon) plus
        the published readings in the knowledge base."""
        import yaml

        pub: list[dict[str, Any]] = []
        if PUBLISHED_READINGS.exists():
            pub = list((yaml.safe_load(PUBLISHED_READINGS.read_text(encoding="utf-8")) or {}).get("entries") or [])
        entries, reviewers = [], {}
        if lexicon is not None:
            entries = lexicon.approved()
            st = lexicon.state()
            reviewers = {lid: next((h["by"] for h in reversed(v["history"]) if h["event"] == "reviewed"), "")
                         for lid, v in st.items()}
        return cls(entries, pub, reviewers)

    def lookup(self, form: str, scheme: str | None = None, normalized: str | None = None) -> list[Evidence]:
        out = list(self.by_form.get(form, []))
        if scheme and normalized:
            out += [e for e in self.by_form.get(f"{scheme}::{normalized}", []) if e not in out]
        return out


def _analyse_word(tokens: list[Token], pos: int, index: LexicalIndex) -> WordAnalysis:
    text = "".join(t.text for t in tokens)
    kinds = {t.kind for t in tokens}
    w = WordAnalysis(text=text, position=pos, state="unresolved")
    if "unclear_word" in kinds:
        w.reasoning.append("the word is marked unclear; nothing is read or translated")
        return w
    if kinds & {"unclear_letter", "editorial"}:
        w.reasoning.append("the word is incomplete or carries editorial uncertainty; it is not completed or "
                           "guessed, so it is not looked up")
        return w
    if "alternative" in kinds:
        alt = next(t for t in tokens if t.kind == "alternative")
        prefix = "".join(t.text for t in tokens[:tokens.index(alt)])
        suffix = "".join(t.text for t in tokens[tokens.index(alt) + 1:])
        for opt in alt.options:
            full = prefix + opt + suffix
            evs = index.lookup(full)
            w.alternatives.append({"reading": full, "evidence": [asdict(e) for e in evs],
                                   "state": "supported" if any(e.kind == "approved_lexical_entry" for e in evs)
                                   else ("uncertain" if evs else "unresolved")})
        found = [a for a in w.alternatives if a["evidence"]]
        w.state = "uncertain" if found else "unresolved"
        w.reasoning.append(f"{len(alt.options)} alternative readings are recorded; none is chosen"
                           + (f"; {len(found)} of them match lexical evidence" if found else "; none matches lexical "
                              "evidence"))
        return w
    evs = index.lookup(text)
    w.evidence = [asdict(e) for e in evs]
    approved = [e for e in evs if e.kind == "approved_lexical_entry"]
    published = [e for e in evs if e.kind == "published_reading"]
    if approved:
        meanings = {(e.category, e.meaning_en, e.meaning_ta) for e in approved}
        if len(meanings) == 1:
            e = approved[0]
            w.state, w.category = "supported", e.category
            w.meaning_en, w.meaning_ta = e.meaning_en, e.meaning_ta
            w.reasoning.append(f"exact match to approved lexical entry {e.ref} ({e.category}; source {e.source}, "
                               f"{e.locator}" + (f"; approved by {e.reviewer}" if e.reviewer else "") + ")")
        else:
            w.state, w.category = "uncertain", "unknown"
            w.reasoning.append(f"{len(approved)} approved entries match with different meanings; the context does "
                               "not decide between them here")
        return w
    if published:
        w.state, w.category = "uncertain", published[0].category
        w.reasoning.append("matches a published reading as printed (" + ", ".join(f"{e.ref}: {e.source} {e.locator}"
                                                                                for e in published)
                           + "), transcribed but not verified; no approved lexical entry exists")
        return w
    w.reasoning.append("no lexical record matches this exact form; it is not interpreted")
    return w


def _render(words: list[WordAnalysis], lang: str) -> str:
    parts = []
    for w in words:
        if w.state == "supported":
            if w.category in NAME_CATEGORIES:
                parts.append(f"{w.text} ({'பெயர்' if lang == 'ta' else 'name'})")
            else:
                parts.append(w.meaning_ta if lang == "ta" else w.meaning_en)
        elif w.state == "uncertain":
            parts.append(UNCERTAIN_MARK.format(w.text))
        else:
            parts.append(UNRESOLVED_MARK.format(w.text))
    return " ".join(p for p in parts if p)


def interpret(parsed: ParsedReading, index: LexicalIndex, *, inscription_id: str = "ins_unregistered_01") -> Interpretation:
    """Word-level, evidence-first interpretation of ``parsed``. Never changes ``parsed.original``."""
    words = [_analyse_word(ws, i, index) for i, ws in enumerate(parsed.words())]
    whole = [asdict(e) for e in index.whole.get(parsed.original.strip(), [])]
    states = {w.state for w in words}
    state = "unresolved" if not words or states == {"unresolved"} else \
        ("supported" if states == {"supported"} and not parsed.problems else "uncertain")
    if whole and state == "unresolved":
        state = "uncertain"                       # the whole reading is attested as printed (unverified)
    notes = ["word-by-word rendering from approved lexical entries; not a free composition"]
    supported = [w for w in words if w.state == "supported"]
    unresolved = [w.text for w in words if w.state != "supported"]
    if state == "unresolved":
        ta = en = ""
        notes.append("no reliable interpretation is available for any part of this reading")
    else:
        ta, en = _render(words, "ta"), _render(words, "en")
    refs = sorted({e["ref"] for w in supported for e in w.evidence if e["kind"] == "approved_lexical_entry"})
    tr = Translation(translation_id=new_id("tr"), inscription_id=inscription_id, reading=parsed.original,
                     reading_sha256=parsed.sha256, tamil=ta, english=en, state=state, lexical_refs=refs,
                     unresolved_spans=unresolved, engine_version=ENGINE_VERSION,
                     reasoning=[f"{w.text}: {'; '.join(w.reasoning)}" for w in words]).to_dict()
    if whole:
        tr["reasoning"].append("the whole reading matches a published reading as printed: "
                               + ", ".join(f"{e['ref']} ({e['source']} {e['locator']}, {e['status']})" for e in whole))
    probs = translation_problems(tr)
    if probs:                                     # an internal guarantee; never shown as a result
        raise AssertionError(f"engine produced an invalid translation: {probs}")
    return Interpretation(parsed.original, parsed.sha256, state, words, whole, tr, list(parsed.problems), notes)


__all__ = ["ENGINE_VERSION", "NAME_CATEGORIES", "UNCERTAIN_MARK", "UNRESOLVED_MARK", "Evidence", "Interpretation",
           "LexicalIndex", "WordAnalysis", "interpret"]
