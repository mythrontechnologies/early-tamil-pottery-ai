"""Inscription records derived, read-only, from the research records (T1).

Nothing is written: each research artifact gets a stable ``inscription_id`` (``ins_<artifact_id>_01``,
:func:`src.epigraphy.model.inscription_id`) and an :class:`~src.epigraphy.model.Inscription` built
from what its records ALREADY state:

* ``original_transcription`` is the record's ``transcription`` exactly as stored, only when one is
  recorded (``not_available`` / ``unknown`` mean none); a transliteration is the separate,
  normalised reading, with the scheme the record names;
* ``domain`` is ``pottery`` only when the record's ``artifact_type`` is a pottery form; an unknown
  artifact type stays ``unknown`` (it is never assumed from the collection);
* ``script`` is the record's ``script_type`` when it names a known script, otherwise ``unknown``.

An artifact photographed several times has one inscription view (its records must agree; a
disagreement is reported, never resolved here).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .model import SCRIPTS, Inscription, inscription_id

POTTERY_TYPES = ("pottery_sherd", "complete_vessel", "lid", "ring_stand")
_NONE = ("", "not_available", "unknown", "not_applicable", None)
_STATUS = {"complete": "complete", "partial": "partial", "fragmentary": "partial", "illegible": "illegible",
           "disputed": "disputed"}


def _val(v: Any) -> str | None:
    return None if v in _NONE else str(v)


def inscriptions_from_records(records: list[dict[str, Any]] | None = None) -> tuple[list[Inscription], list[str]]:
    """(one Inscription per research artifact, disagreements between an artifact's records)."""
    if records is None:
        from src.dataset.convert import read_jsonl
        from src.dataset.schema import RESEARCH_RECORDS_PATH

        records = read_jsonl(RESEARCH_RECORDS_PATH) if RESEARCH_RECORDS_PATH.exists() else []
    by_art: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_art[str(r["artifact_id"])].append(r)
    out, problems = [], []
    for art, rs in sorted(by_art.items()):
        def one(key: str, art: str = art, rs: list[dict[str, Any]] = rs) -> str | None:
            vals = {v for v in (_val(r.get(key)) for r in rs) if v is not None}
            if len(vals) > 1:
                problems.append(f"{art}: its records disagree on {key} ({sorted(vals)}); not resolved here")
                return None
            return next(iter(vals), None)

        text = one("transcription")
        translit = one("transliteration")
        scheme = one("transliteration_scheme")
        atype = one("artifact_type")
        script = one("script_type")
        status = _STATUS.get(one("reading_status") or "", "not_read")
        if text is None and status in ("partial", "complete"):
            status = "not_read"
        out.append(Inscription(
            inscription_id=inscription_id(art), artifact_id=art,
            script=script if script in SCRIPTS else "unknown",
            domain="pottery" if atype in POTTERY_TYPES else ("other" if atype == "other" else "unknown"),
            original_transcription=text, transcription_source=one("reading_source") or ("none" if text is None else "record"),
            normalized_reading=translit if text is not None and translit and scheme else None,
            normalization_scheme=scheme if text is not None and translit and scheme else None,
            transcription_status=status,
            # a record's transcription is expert-verified only when it was promoted from expert consensus
            provenance="expert_verified" if text and one("label_source") == "expert_annotation" else "published_source",
            notes="derived read-only from data/metadata/records.jsonl"))
    return out, problems


__all__ = ["POTTERY_TYPES", "inscriptions_from_records"]
