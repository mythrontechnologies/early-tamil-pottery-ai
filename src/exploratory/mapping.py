"""One sequence and sign-to-word service for Image Mode and Text Mode.

    text = assemble_signs(signs)                       # sign values + word ends -> diplomatic transcription
    result = map_reading(text, vocabulary=..., index=LexicalIndex.load(lexicon))

Evidence categories are kept strictly separate:
* APPROVED (``EXPERT-VERIFIED``): backed by an approved entry in the reviewed lexicon.
* SOURCE_SUPPORTED: a traceable published reading supports the match, but project approval is pending (supplies no
  verified meaning on its own).
* USER_SUPPLIED (``PROVISIONAL``): meaning entered by the user for this session only.
* MACHINE_GENERATED (``MACHINE-GENERATED``): AI hypothesis filling an otherwise unresolved word.
* UNRESOLVED (``UNRESOLVED``): insufficient evidence.

The Tamil and English lines are word-by-word glosses, never composed sentences. Reviewer and contributor
identities are never carried into a result."""

from __future__ import annotations

import itertools
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from src.epigraphy.linguistic import PUBLISHED_READINGS, LexicalIndex
from src.epigraphy.transcription import Token, from_graphemes, parse

MACHINE, USER, PROVISIONAL = "MACHINE-GENERATED", "USER-ENTERED", "PROVISIONAL"
VERIFIED, UNRESOLVED = "EXPERT-VERIFIED", "UNRESOLVED"

CATEGORY_APPROVED = "APPROVED"
CATEGORY_SOURCE_SUPPORTED = "SOURCE_SUPPORTED"
CATEGORY_MACHINE_GENERATED = "MACHINE_GENERATED"
CATEGORY_USER_SUPPLIED = "USER_SUPPLIED"
CATEGORY_UNRESOLVED = "UNRESOLVED"

MAX_FORMS = 24
BANNER = ("Exploratory analysis: temporary and unverified. Not an expert reading or an approved translation, "
          "and nothing here is written to any research record.")


def sign_values(text: str) -> list[str]:
    """``"ka / ta"`` typed for one crop -> ``["ka", "ta"]``. Spaces and brackets would change the transcription's
    structure, so they are removed."""
    cleaned = "".join(c for c in text if not c.isspace() and c not in "[]")
    return [v for v in cleaned.split("/") if v]


def assemble_signs(signs: list[dict[str, Any]]) -> str:
    """Signs in reading order, each ``{"value": str, "word_end": bool}`` -> a transcription. An empty value stays
    ``[UNCLEAR LETTER]``; ``a/b`` stays an alternative; word breaks are only the ones the user set."""
    words: list[list[dict[str, Any]]] = [[]]
    for s in signs:
        v = sign_values(s.get("value", ""))
        words[-1].append({"position": len(words[-1]), "candidates": [{"sign": x} for x in v],
                          "uncertainty": "unclear" if not v else "clear" if len(v) == 1 else "alternative"})
        if s.get("word_end"):
            words.append([])
    return " ".join(from_graphemes(w) for w in words if w)


def _forms(tokens: list[Token]) -> list[str]:
    """Every reading the alternatives of one word allow; none when part of the word cannot be read."""
    if any(t.kind in ("unclear_letter", "unclear_word", "editorial") for t in tokens):
        return []
    choices = [t.options if t.kind == "alternative" else [t.text] for t in tokens]
    return ["".join(c) for c in itertools.islice(itertools.product(*choices), MAX_FORMS)]


def _published_interpretations() -> dict[str, str]:
    import yaml

    if not PUBLISHED_READINGS.exists():
        return {}
    doc = yaml.safe_load(PUBLISHED_READINGS.read_text(encoding="utf-8")) or {}
    return {str(e["id"]): str(e.get("interpretation_as_printed", "")) for e in doc.get("entries") or []}


def _candidates(form: str, vocabulary: list[dict[str, str]], index: LexicalIndex,
                printed: dict[str, str]) -> list[dict[str, str]]:
    out = []
    for ev in index.lookup(form):
        d = {k: str(v) for k, v in asdict(ev).items() if k != "reviewer"}
        approved = ev.kind == "approved_lexical_entry"
        out.append({"form": form,
                    "status": VERIFIED if approved else PROVISIONAL,
                    "category": CATEGORY_APPROVED if approved else CATEGORY_SOURCE_SUPPORTED,
                    "basis": "approved lexicon entry" if approved else "published reading (transcribed, unverified)",
                    "meaning_ta": d.get("meaning_ta", ""), "meaning_en": d.get("meaning_en", ""),
                    "source": f"{d['ref']}: {d['source']} {d['locator']}".strip(),
                    "as_printed": "" if approved else printed.get(ev.ref, "")})
    for v in vocabulary:
        if v.get("form", "").strip() == form:
            out.append({"form": form,
                        "status": PROVISIONAL,
                        "category": CATEGORY_USER_SUPPLIED,
                        "basis": "supplied by the user in this session",
                        "meaning_ta": v.get("meaning_ta", "").strip(), "meaning_en": v.get("meaning_en", "").strip(),
                        "source": v.get("basis", "").strip() or "no source stated", "as_printed": ""})
    return out


def _choose(cands: list[dict[str, str]]) -> tuple[str, str, str, str]:
    """(status, meaning_ta, meaning_en, why). Approved entries first, then the user's; disagreement resolves
    nothing."""
    for status in (VERIFIED, PROVISIONAL):
        have = {(c["meaning_ta"], c["meaning_en"]) for c in cands
                if c["status"] == status and (c["meaning_ta"] or c["meaning_en"])}
        if len(have) == 1:
            ta, en = next(iter(have))
            return status, ta, en, ("approved lexicon entry" if status == VERIFIED
                                    else "user-supplied meaning, not verified")
        if have:
            return UNRESOLVED, "", "", f"{len(have)} different meanings match; none is chosen"
    if cands:
        return UNRESOLVED, "", "", "matches a published reading, which supplies no approved meaning"
    return UNRESOLVED, "", "", "no lexicon entry or user mapping for this form"


def _evidence_category(status: str, cands: list[dict[str, str]]) -> str:
    if status == VERIFIED:
        return CATEGORY_APPROVED
    if status == PROVISIONAL:
        return CATEGORY_USER_SUPPLIED
    if status == MACHINE:
        return CATEGORY_MACHINE_GENERATED
    if any(c.get("category") == CATEGORY_SOURCE_SUPPORTED for c in cands):
        return CATEGORY_SOURCE_SUPPORTED
    return CATEGORY_UNRESOLVED


def map_reading(text: str, *, vocabulary: list[dict[str, str]] | None = None,
                index: LexicalIndex | None = None,
                hypotheses: dict[str, dict[str, str]] | None = None) -> dict[str, Any]:
    """``text`` is never changed. ``index`` None: no reviewed evidence, user vocabulary only."""
    parsed = parse(text)
    index = index or LexicalIndex([], [])
    printed = _published_interpretations()
    words: list[dict[str, Any]] = []
    for tokens in parsed.words():
        word = "".join(t.text for t in tokens)
        forms = _forms(tokens)
        cands = [c for f in forms for c in _candidates(f, vocabulary or [], index, printed)]
        if forms:
            status, ta, en, why = _choose(cands)
        else:
            status, ta, en, why = UNRESOLVED, "", "", "part of this word is unclear; it is not completed by guess"
        guess = (hypotheses or {}).get(word)
        if status == UNRESOLVED and forms and guess and (guess.get("meaning_ta") or guess.get("meaning_en")):
            status, ta, en = MACHINE, guess.get("meaning_ta", ""), guess.get("meaning_en", "")
            why = f"machine-generated hypothesis, unverified: {guess.get('reason') or 'no reason given'}"
        category = _evidence_category(status, cands)
        words.append({
            "word": word,
            "forms": forms,
            "status": status,
            "evidence_category": category,
            "meaning_ta": ta,
            "meaning_en": en,
            "why": why,
            "candidates": cands,
        })

    def line(key: str) -> str:
        if not any(w[key] for w in words):
            return ""
        return " ".join(w[key] or f"⟨{w['word']}: unresolved⟩" for w in words)

    resolved = [w for w in words if w["status"] != UNRESOLVED]
    overall = (UNRESOLVED if not resolved else VERIFIED if all(w["status"] == VERIFIED for w in words)
               else MACHINE if any(w["status"] == MACHINE for w in words) else PROVISIONAL)
    whole = [{"source": f"{e.ref}: {e.source} {e.locator}", "status": "transcribed, unverified",
              "category": CATEGORY_SOURCE_SUPPORTED,
              "as_printed": printed.get(e.ref, "")} for e in index.whole.get(text, [])]
    return {"reading": text, "problems": parsed.problems, "status": overall, "words": words,
            "tamil": line("meaning_ta"), "english": line("meaning_en"),
            "unresolved": [w["word"] for w in words if w["status"] == UNRESOLVED],
            "alternative_readings": [w["forms"] for w in words if len(w["forms"]) > 1],
            "published_whole_reading_matches": whole}


def lookup_signs(values: list[str]) -> list[dict[str, str]]:
    """Exact lookup of each distinct sign value in the released sign inventory."""
    from src.governance.sign_inventory import SignInventory, SignInventoryError

    distinct = list(dict.fromkeys(values))
    try:
        inventory = SignInventory()
        found = [inventory.resolve_sign_text(v) for v in distinct]
    except (SignInventoryError, OSError) as exc:
        return [{"sign": v, "status": UNRESOLVED, "entry": f"inventory cannot be verified: {exc}"} for v in distinct]
    return [{"sign": v, "status": VERIFIED if f["status"] == "approved" else UNRESOLVED,
             "entry": str(f.get("sign_id") or "not in the approved inventory")}
            for v, f in zip(distinct, found, strict=True)]


def report(mapping: dict[str, Any], *, mode: str, signs: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    """The downloadable evidence report."""
    return {"report": "exploratory_reading", "banner": BANNER, "verification": "UNVERIFIED",
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"), "mode": mode, "signs": signs,
            "sign_inventory_lookup": lookup_signs([v for s in signs for v in sign_values(s.get("value", ""))]),
            "extracted_text": {"provisional_reading": mapping["reading"],
                               "alternative_readings": mapping["alternative_readings"],
                               "problems": mapping["problems"]},
            "word_mapping": mapping["words"], "tamil_interpretation": mapping["tamil"],
            "english_translation": mapping["english"], "overall_status": mapping["status"],
            "unresolved_words": mapping["unresolved"],
            "published_whole_reading_matches": mapping["published_whole_reading_matches"], **extra}


__all__ = [
    "BANNER",
    "CATEGORY_APPROVED",
    "CATEGORY_MACHINE_GENERATED",
    "CATEGORY_SOURCE_SUPPORTED",
    "CATEGORY_UNRESOLVED",
    "CATEGORY_USER_SUPPLIED",
    "MACHINE",
    "PROVISIONAL",
    "UNRESOLVED",
    "USER",
    "VERIFIED",
    "assemble_signs",
    "lookup_signs",
    "map_reading",
    "report",
    "sign_values",
]
