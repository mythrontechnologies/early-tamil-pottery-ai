"""Lexical source policies: which sources a lexical entry may draw on, and how (T1).

The project lead's decisions of 2026-12-16 are encoded here and enforced on every lexical entry
(:func:`source_problems`) and every import (:func:`bulk_import_problems`):

* **Tamil Lexicon** (University of Madras; online at Digital Dictionaries of South Asia, University
  of Chicago): consultation and citation only. Licence as stated by the project lead: CC BY-NC-ND
  2.0. No bulk ingestion, no redistribution, no bundled derivative database; deeper integration
  needs written permission.
* **Tamilex** (University of Hamburg): consultation and citation only until its reuse and licensing
  terms are confirmed; no bulk ingestion.
* **Mahadevan 2003, Early Tamil Epigraphy** (``knowledge/references/references.yaml`` R1): an
  important scholarly reference; citation only, no bulk extraction of its content. (The project has
  not yet consulted a copy - R1 is ``bibliographic_only``.)
* Any other reference in ``knowledge/references/references.yaml`` (``ref:<ID>``): citation only.
* **project_authored**: an entry written by a project contributor in their own words from
  independently authored, properly sourced material. **permission_cleared**: material whose reuse
  was granted in writing; the entry names the permission (``permission_reference``).

"Citation only" means: the entry may name the source and a locator, and its meaning must be written
by the contributor (``verbatim_from_source`` is refused). Licence labels are the policy's, copied onto
every entry, so an entry can never claim a looser licence than its source. The licence texts here are
recorded statements; this software has not checked them against the publishers' terms.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

CITE = "consult_and_cite"
AUTHORED = "authored"
PERMITTED = "permitted"

SOURCES: dict[str, dict[str, Any]] = {
    "tamil_lexicon_dsal": {
        "title": "Tamil Lexicon (University of Madras), online edition, Digital Dictionaries of South Asia, University of Chicago",
        "licence": "CC BY-NC-ND 2.0 (as stated by the project lead, 2026-12-16)",
        "use": CITE, "bulk_ingest": False, "verbatim": False,
        "note": "consultation and citation only; written permission needed for deeper integration"},
    "tamilex_hamburg": {
        "title": "Tamilex (University of Hamburg)",
        "licence": "reuse terms unconfirmed (to be confirmed with the University of Hamburg)",
        "use": CITE, "bulk_ingest": False, "verbatim": False,
        "note": "no bulk ingestion until permitted reuse is confirmed"},
    "R1": {
        "title": "Mahadevan, I. 2003. Early Tamil Epigraphy (knowledge/references/references.yaml R1)",
        "licence": "copyright work; no reuse licence held by the project",
        "use": CITE, "bulk_ingest": False, "verbatim": False,
        "note": "scholarly reference; no bulk extraction; the project has not yet consulted a copy"},
    "project_authored": {
        "title": "Entry written by a project contributor from independently authored, properly sourced material",
        "licence": "project-authored record", "use": AUTHORED, "bulk_ingest": True, "verbatim": True,
        "note": "cite the underlying evidence in contextual_notes / attestations"},
    "permission_cleared": {
        "title": "Material whose reuse was granted in writing",
        "licence": "used under written permission (see permission_reference)", "use": PERMITTED,
        "bulk_ingest": True, "verbatim": True, "note": "the entry names the permission"},
}
REFERENCES_PATH = Path(__file__).resolve().parents[2] / "knowledge" / "references" / "references.yaml"
REFERENCE_LICENCE = "cited work (knowledge/references/references.yaml); no reuse licence held by the project"


@lru_cache(maxsize=1)
def _reference_ids() -> frozenset[str]:
    import yaml

    if not REFERENCES_PATH.exists():
        return frozenset()
    doc = yaml.safe_load(REFERENCES_PATH.read_text(encoding="utf-8")) or {}
    return frozenset(str(e["id"]) for e in doc.get("entries", []) if e.get("id"))


def policy(source_id: str) -> dict[str, Any] | None:
    """The policy for ``source_id`` (a key of :data:`SOURCES`, or ``ref:<ID>`` of a known reference)."""
    if source_id in SOURCES:
        return SOURCES[source_id]
    if source_id.startswith("ref:") and source_id[4:] in _reference_ids():
        return {"title": f"knowledge/references/references.yaml {source_id[4:]}", "licence": REFERENCE_LICENCE,
                "use": CITE, "bulk_ingest": False, "verbatim": False, "note": "citation only"}
    return None


def source_problems(entry: dict[str, Any]) -> list[str]:
    """Why a lexical entry's use of its source breaks the policy (empty = compliant)."""
    sid = str(entry.get("source_id") or "")
    pol = policy(sid)
    if pol is None:
        return [f"unknown source {sid!r}: use one of {sorted(SOURCES)} or ref:<ID> from references.yaml"]
    p: list[str] = []
    if entry.get("licence") != pol["licence"]:
        p.append(f"licence must be the source policy's: {pol['licence']!r}")
    if entry.get("verbatim_from_source") and not pol["verbatim"]:
        p.append(f"{sid} is consultation and citation only: the meaning must be written by the contributor, not "
                 "copied (verbatim_from_source refused)")
    if pol["use"] == PERMITTED and not str(entry.get("permission_reference") or "").strip():
        p.append("permission_cleared material names its written permission (permission_reference)")
    return p


def bulk_import_problems(source_id: str, n_entries: int) -> list[str]:
    """Why importing ``n_entries`` from ``source_id`` at once is refused (empty = allowed)."""
    pol = policy(source_id)
    if pol is None:
        return [f"unknown source {source_id!r}"]
    if n_entries > 1 and not pol["bulk_ingest"]:
        return [f"bulk ingestion from {source_id} is not permitted ({pol['note']}); entries are proposed one at a time, "
                "in the contributor's own words, with a citation"]
    return []


__all__ = ["AUTHORED", "CITE", "PERMITTED", "REFERENCE_LICENCE", "SOURCES", "bulk_import_problems", "policy",
           "source_problems"]
