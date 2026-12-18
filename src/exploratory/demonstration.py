"""Unregistered, temporary image demonstrations. This module never writes research data."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from typing import Any

from src.governance import access

DEMO_NOTICE = "DEMONSTRATION OUTPUT — NOT EXPERT VERIFIED — NOT RESEARCH EVIDENCE"
PROVISIONAL_TRANSLATION_NOTICE = "PROVISIONAL AI TRANSLATION — NOT EXPERT VERIFIED"
PUBLISHED_TISSAMAHARAMA_LABEL = "PUBLISHED PROVISIONAL INTERPRETATION — NOT A CONSENSUS READING"
TISSAMAHARAMA_IMAGE_ID = "wmc_88977179"
TISSAMAHARAMA_SHA256 = "1320b50c7f9ea04124d93f38f4833deaee6340633e11d4c8d87bc185f1344491"


class DemonstrationRefused(PermissionError):
    """A demonstration image failed consent, corpus, or blind-review checks."""


def published_tissamaharama_interpretation(
    image_bytes: bytes,
    provenance_rows: Iterable[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the publication interpretation only for the exact, provenance-verified Commons photograph."""
    digest = hashlib.sha256(image_bytes).hexdigest()
    if digest != TISSAMAHARAMA_SHA256:
        return None
    row = next((item for item in provenance_rows
                if item.get("image_id") == TISSAMAHARAMA_IMAGE_ID
                and str(item.get("image_sha256", "")).lower() == digest
                and item.get("artifact_group_id") == "WMC_TISSAMAHARAMA_TB_SHERD"
                and item.get("source_url") == "https://commons.wikimedia.org/wiki/File:Tamil_Brahmi_potsherd_Tissamaharama.jpg"),
               None)
    if row is None:
        return None
    return {
        "label": PUBLISHED_TISSAMAHARAMA_LABEL,
        "image_id": TISSAMAHARAMA_IMAGE_ID,
        "image_sha256": digest,
        "collection_scope": "External supporting photograph; not one of the 34 registered research photographs.",
        "artifact_identity": "Tissamaharama sherd No. 53; drawing label 3F, context 211, square 46/86, layer 26",
        "proposed_reading": "Porati [two symbols] mudri",
        "translation_ta": "ஒரு முட்ரி அளவு சுட்ட பயறு",
        "translation_en": "One mudri of baked beans",
        "interpretive_note": ("The 2021 article explains porati as baked beans and mudri as a historical measure; "
                              "it states that 96 mudris make one yava."),
        "unicode_transcription": None,
        "unicode_note": ("The published transcription retains two unidentified symbols. No Tamil-Brahmi Unicode "
                         "sequence is supplied or manufactured, and this Roman reading is not sent to Aksharamukha."),
        "alternatives": [
            {"author": "I. Mahadevan (2010)", "reading": "tiraḷi muṟi",
             "interpretation": "written agreement of the assembly",
             "citation": "An Epigraphic Perspective on the Antiquity of Tamil, The Hindu, 24 June 2010",
             "url": "https://www.thehindu.com/todays-paper/tp-opinion/an-epigraphic-perspective-on-the-antiquity-of-tamil/article483319.ece"},
            {"author": "P. Ragupathy (2010)", "reading": "tiraḷi muṟi",
             "interpretation": "a vessel/measure for serving rice portions",
             "citation": "Tissamaharama potsherd evidences ordinary early Tamils among population, TamilNet, 28 June 2010",
             "url": "https://www.tamilnet.com/art.html?artid=32303"},
            {"author": "Harry Falk (2014)", "reading": "śamuda",
             "interpretation": "a personal name, Samudrā; Falk rejects a simple Tamil transcription of the full legend",
             "citation": "Owners’ graffiti on pottery from Tissamaharama, Zeitschrift für Archäologie Außereuropäischer Kulturen 6, pp. 45–94, especially p. 65",
             "url": "https://publications.dainst.org/journals/zaak/article/view/4229"},
        ],
        "source": {
            "author": "Dr. Malini Dias",
            "title": "The South Indian Ascendancy Depicted in the Tamil Inscriptions in Sri Lanka from the 3rd Century BCE to 12th Century ACE",
            "publication": "Journal of the Department of Archaeology, Sri Lanka, Ancient Ceylon No. 27, October 2021",
            "page": "46 (PDF page 47), Figure 1",
            "url": "https://archaeology.gov.lk/media/attachments/2022/09/07/ac27updated.pdf#page=47",
        },
        "provenance": {"image_id": row["image_id"], "sha256": row["image_sha256"],
                       "source_url": row["source_url"], "license": row.get("license")},
    }


def provisional_language_output(recognition: dict[str, Any]) -> dict[str, Any]:
    """Prepare isolated, explicitly machine-proposed glosses and safe per-sign script conversions.

    Empty reviewed lexical stores do not suppress provider hypotheses. Only clear signs whose ``brahmi``
    value is valid Tamil-Brahmi Unicode are sent to Aksharamukha; uncertainty markers and ISO readings never are.
    """
    from src.epigraphy.aksharamukha import TransliterationError, convert_tamil_brahmi_to_tamil

    converted_signs: list[dict[str, str]] = []
    for sign in recognition.get("signs", []):
        source = str(sign.get("brahmi", ""))
        output = ""
        error = ""
        if sign.get("status") == "clear" and source:
            try:
                output = convert_tamil_brahmi_to_tamil(source).output_text
            except TransliterationError as exc:
                error = str(exc)
        converted_signs.append({"index": str(sign.get("index", "")), "source": source,
                                "output": output, "error": error,
                                "status": str(sign.get("status", "unreadable"))})

    # These word and sentence fields are provider hypotheses, not lexicon assertions or approved readings.
    return {
        "notice": PROVISIONAL_TRANSLATION_NOTICE,
        "source": "AI hypothesis from the selected vision provider; not reviewed lexical evidence",
        "words": list(recognition.get("words", [])),
        "sentence_ta": str(recognition.get("sentence_ta", "")),
        "sentence_en": str(recognition.get("sentence_en", "")),
        "tamil_brahmi_unicode_by_sign": converted_signs,
    }


def authorize_demonstration_image(
    image_bytes: bytes,
    *,
    corpus_hashes: Iterable[str],
    confirms_not_corpus: bool,
    confirms_not_blind: bool,
    confirms_provider_permission: bool,
) -> str:
    """Validate explicit user consent and reject exact corpus or blind-locked image hashes."""
    if not all((confirms_not_corpus, confirms_not_blind, confirms_provider_permission)):
        raise DemonstrationRefused("Confirm all three demonstration-image statements before processing.")
    if not image_bytes:
        raise DemonstrationRefused("The demonstration image is empty.")
    digest = hashlib.sha256(image_bytes).hexdigest()
    protected = {str(value).lower() for value in corpus_hashes}
    if digest.lower() in protected:
        raise DemonstrationRefused("This image matches a registered research photograph and cannot use the demo path.")
    if access.blind_locked(digest):
        raise DemonstrationRefused(access.LOCKED_REASON)
    return digest


def run_demonstration(
    image_bytes: bytes,
    *,
    provider_name: str,
    corpus_hashes: Iterable[str],
    confirms_not_corpus: bool,
    confirms_not_blind: bool,
    confirms_provider_permission: bool,
    analyzer: Callable[[bytes, str], dict[str, Any]],
) -> dict[str, Any]:
    """Run the explicit provider on an authorized non-corpus image; return a temporary labelled result."""
    if not provider_name.strip():
        raise DemonstrationRefused("Select a recognition provider before processing.")
    digest = authorize_demonstration_image(
        image_bytes,
        corpus_hashes=corpus_hashes,
        confirms_not_corpus=confirms_not_corpus,
        confirms_not_blind=confirms_not_blind,
        confirms_provider_permission=confirms_provider_permission,
    )
    try:
        access.require_machine_output(digest)
    except access.Withheld as exc:
        raise DemonstrationRefused(str(exc)) from exc
    result = analyzer(image_bytes, provider_name)
    actual_provider = result.get("provider")
    if actual_provider and actual_provider != provider_name:
        raise DemonstrationRefused("Provider mismatch: no fallback or provider substitution is allowed.")
    return {
        "label": DEMO_NOTICE,
        "scope": "temporary demonstration session only",
        "image_sha256": digest,
        "provider": provider_name,
        "recognition": result,
    }


__all__ = ["DEMO_NOTICE", "PROVISIONAL_TRANSLATION_NOTICE", "PUBLISHED_TISSAMAHARAMA_LABEL",
           "DemonstrationRefused", "authorize_demonstration_image", "provisional_language_output",
           "published_tissamaharama_interpretation", "run_demonstration"]
