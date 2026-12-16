"""Epigraphic records: Inscription, Grapheme, LexicalEntry, Translation (T1, additive).

These records connect what is SEEN (an image region, a grapheme with candidate readings) to what is
READ (an inscription's transcription) and what is UNDERSTOOD (lexical evidence, a translation),
through stable identifiers that never change once issued:

    artifact_id (records.jsonl) -> inscription_id -> grapheme_id
                                                  -> translation_id -> lexical_id

Rules every record obeys (checked by the ``*_problems`` validators):

* **The original text is kept exactly.** ``original_transcription`` is the text as recorded or as a
  user typed it; a normalised reading, when one is justified, is stored SEPARATELY with the scheme it
  follows (``normalized_reading`` + ``normalization_scheme``). Nothing is silently normalised.
* **Predictions are not readings.** A grapheme's candidates are ``ai_prediction`` unless an
  authorised reviewer verified them; a candidate score is a model score, never a historical
  probability (``score_kind`` names it).
* **Evidence states.** Interpretations are ``supported`` (sufficient evidence), ``uncertain``
  (incomplete or ambiguous evidence) or ``unresolved`` (no reliable interpretation). Only
  ``supported`` may be presented as an established translation.
* **Lexical entries keep provenance, source, licence, period and review status**, and an entry from
  a restricted source may only CITE it (``src.epigraphy.sources``).
* **A translation is bound to the exact reading it was made from** (``reading_sha256``); it can never
  modify that reading.

This module is pure data + validation (no I/O, no torch).
"""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

MODEL_VERSION = "epigraphy-records-1.0.0"
#: Where an inscription was written. Pottery and stone are separate recognition domains.
DOMAINS = ("pottery", "stone", "other", "unknown")
SCRIPTS = ("tamil_brahmi", "brahmi", "tamil", "vatteluttu", "grantha", "graffiti_marks", "unknown")
#: How far an inscription has been read.
TRANSCRIPTION_STATUS = ("not_read", "partial", "complete", "illegible", "disputed")
#: The three interpretation states of the specification (section 6).
INTERPRETATION_STATES = ("supported", "uncertain", "unresolved")
#: Who / what asserts a record.
PROVENANCE = ("ai_prediction", "contributor_proposal", "expert_verified", "published_source", "user_supplied")
UNCERTAINTY = ("clear", "unclear", "alternative")
REVIEW_STATUS = ("proposed", "approved", "rejected", "withdrawn")
LEXICAL_CATEGORIES = ("common_word", "personal_name", "title", "kinship_term", "place_name", "prakrit_form",
                      "grammatical_ending", "incomplete_form", "unknown")
SCORE_KINDS = ("calibrated_probability", "uncalibrated_softmax", "heuristic_score", "none")

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


def text_sha256(text: str) -> str:
    """The identity of an exact text (UTF-8 bytes, no normalisation of any kind)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inscription_id(artifact_id: str, index: int = 1) -> str:
    """The stable id of the ``index``-th inscription on an artifact (derived, never renamed)."""
    if not _ID.match(artifact_id) or index < 1:
        raise ValueError(f"cannot derive an inscription id from {artifact_id!r} / {index}")
    return f"ins_{artifact_id}_{index:02d}"


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _req(d: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    return [f"{k} is required" for k in keys if d.get(k) in (None, "")]


def _enum(d: dict[str, Any], key: str, allowed: tuple[str, ...]) -> list[str]:
    v = d.get(key)
    return [] if v in allowed else [f"{key} {v!r} is not one of {allowed}"]


# --------------------------------------------------------------------------- Inscription


@dataclass
class Inscription:
    inscription_id: str
    artifact_id: str
    script: str = "unknown"
    domain: str = "unknown"
    original_transcription: str | None = None     # exactly as recorded; None = no reading recorded
    transcription_source: str = "none"            # who / what recorded it (a reading tier)
    normalized_reading: str | None = None         # separate; only with a scheme
    normalization_scheme: str | None = None
    transcription_status: str = "not_read"
    provenance: str = "published_source"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inscription_problems(d: dict[str, Any]) -> list[str]:
    p = _req(d, ("inscription_id", "artifact_id"))
    p += _enum(d, "script", SCRIPTS) + _enum(d, "domain", DOMAINS)
    p += _enum(d, "transcription_status", TRANSCRIPTION_STATUS) + _enum(d, "provenance", PROVENANCE)
    if d.get("normalized_reading") is not None and not d.get("normalization_scheme"):
        p.append("a normalised reading names the scheme it follows (normalization_scheme)")
    if d.get("normalized_reading") is not None and d.get("original_transcription") is None:
        p.append("a normalised reading needs the original transcription it normalises")
    if d.get("transcription_status") in ("partial", "complete") and not d.get("original_transcription"):
        p.append(f"status {d.get('transcription_status')} needs an original transcription")
    if d.get("inscription_id") and d.get("artifact_id") and \
            not str(d["inscription_id"]).startswith(f"ins_{d['artifact_id']}_"):
        p.append("inscription_id must be derived from its artifact_id (inscription_id())")
    return p


# --------------------------------------------------------------------------- Grapheme


@dataclass
class Grapheme:
    grapheme_id: str
    inscription_id: str
    image_id: str
    region: dict[str, float]                       # normalised x, y, width, height on the image
    candidates: list[dict[str, Any]] = field(default_factory=list)   # [{"sign", "score"}] best first
    score_kind: str = "none"
    uncertainty: str = "unclear"                   # clear | unclear | alternative
    position: int | None = None                    # order within the inscription, when known
    provenance: str = "ai_prediction"
    verified_by_review: str | None = None          # review id that verified it (expert_verified only)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def grapheme_problems(d: dict[str, Any]) -> list[str]:
    p = _req(d, ("grapheme_id", "inscription_id", "image_id"))
    p += _enum(d, "uncertainty", UNCERTAINTY) + _enum(d, "provenance", PROVENANCE)
    p += _enum(d, "score_kind", SCORE_KINDS)
    r = d.get("region") or {}
    try:
        x, y, w, h = (float(r[k]) for k in ("x", "y", "width", "height"))
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1 and x + w <= 1 + 1e-9 and y + h <= 1 + 1e-9):
            p.append("region must be a normalised box inside the image")
    except (KeyError, TypeError, ValueError):
        p.append("region needs numeric x, y, width, height")
    cands = d.get("candidates") or []
    if not isinstance(cands, list) or any(not isinstance(c, dict) or not str(c.get("sign", "")).strip()
                                          for c in cands):
        p.append("candidates are [{'sign': ..., 'score': ...}]")
    if d.get("uncertainty") == "clear" and not cands:
        p.append("a clear grapheme names its sign (a candidate)")
    if d.get("provenance") == "expert_verified" and not d.get("verified_by_review"):
        p.append("an expert_verified grapheme names the review that verified it")
    if d.get("provenance") == "ai_prediction" and d.get("verified_by_review"):
        p.append("an AI prediction is never marked verified; a review creates a new verified record")
    if d.get("score_kind") == "none" and any(c.get("score") is not None for c in cands):
        p.append("scores need a score_kind (a model score is not a historical probability)")
    return p


# --------------------------------------------------------------------------- Lexical evidence


@dataclass
class LexicalEntry:
    lexical_id: str
    form: str                                      # the historical word as attested (exact)
    category: str
    meaning_en: str                                # in the contributor's own words, or "" (unknown)
    meaning_ta: str
    source_id: str                                 # a key of src.epigraphy.sources.SOURCES
    locator: str                                   # page / entry / line in that source
    licence: str
    period: str                                    # e.g. "Early Historic (c. 3rd c. BCE - 3rd c. CE)" as the source states
    normalized_form: str | None = None
    normalization_scheme: str | None = None
    contextual_notes: str = ""
    alternative_forms: list[str] = field(default_factory=list)
    attestations: list[str] = field(default_factory=list)   # inscription ids / published reading ids
    verbatim_from_source: bool = False             # True only where the source's licence allows copying
    permission_reference: str = ""                 # permission_cleared sources: the written permission
    contributor: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def lexical_problems(d: dict[str, Any]) -> list[str]:
    from .sources import source_problems

    p = _req(d, ("lexical_id", "form", "category", "source_id", "locator", "licence", "period", "contributor"))
    p += _enum(d, "category", LEXICAL_CATEGORIES)
    if d.get("normalized_form") is not None and not d.get("normalization_scheme"):
        p.append("a normalised form names its scheme")
    if d.get("category") in ("common_word", "title", "kinship_term") and not (d.get("meaning_en") or d.get("meaning_ta")):
        p.append(f"a {d.get('category')} entry states a meaning (or is recorded as category 'unknown')")
    p += source_problems(d)
    return p


# --------------------------------------------------------------------------- Translation


@dataclass
class Translation:
    translation_id: str
    inscription_id: str
    reading: str                                   # the exact reading translated
    reading_sha256: str
    tamil: str
    english: str
    state: str                                     # supported | uncertain | unresolved
    lexical_refs: list[str] = field(default_factory=list)
    unresolved_spans: list[str] = field(default_factory=list)
    engine_version: str = ""
    reasoning: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def translation_problems(d: dict[str, Any]) -> list[str]:
    p = _req(d, ("translation_id", "inscription_id", "reading", "reading_sha256", "engine_version"))
    p += _enum(d, "state", INTERPRETATION_STATES)
    if d.get("reading") is not None and d.get("reading_sha256") != text_sha256(str(d.get("reading"))):
        p.append("reading_sha256 does not match the reading: a translation never alters the reading it was made from")
    if d.get("state") == "supported" and not d.get("lexical_refs"):
        p.append("a supported translation cites its lexical evidence (lexical_refs)")
    if d.get("state") == "supported" and d.get("unresolved_spans"):
        p.append("a translation with unresolved spans is not 'supported' as a whole")
    if d.get("state") == "unresolved" and (str(d.get("tamil", "")).strip() or str(d.get("english", "")).strip()):
        p.append("an unresolved translation carries no translated text")
    if d.get("reading_sha256") and not _SHA.match(str(d["reading_sha256"])):
        p.append("reading_sha256 is a SHA-256 hex digest")
    return p


__all__ = ["DOMAINS", "INTERPRETATION_STATES", "LEXICAL_CATEGORIES", "MODEL_VERSION", "PROVENANCE", "REVIEW_STATUS",
           "SCORE_KINDS", "SCRIPTS", "TRANSCRIPTION_STATUS", "UNCERTAINTY", "Grapheme", "Inscription", "LexicalEntry",
           "Translation", "grapheme_problems", "inscription_id", "inscription_problems", "lexical_problems", "new_id",
           "text_sha256", "translation_problems"]
