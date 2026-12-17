"""Where the pipeline stands for one photograph, stage by stage, and why it stops."""

from __future__ import annotations

from typing import Any

from src.epigraphy.recognition import NO_MODEL

NOT_REVIEWED = "NOT_REVIEWED"
PRESENCE_UNKNOWN = "INSCRIPTION_PRESENCE_UNKNOWN"
PRESENCE_RECORDED = "INSCRIPTION_PRESENT_RECORDED"
NO_INSCRIPTION = "NO_INSCRIPTION_CONFIRMED"
REGION_PROPOSED = "INSCRIPTION_REGION_PROPOSED"
REGION_MARKED = "INSCRIPTION_REGION_MARKED_UNCONFIRMED"
REGION_CONFIRMED = "INSCRIPTION_REGION_CONFIRMED"
SEGMENTATION_PENDING = "SEGMENTATION_PENDING"
SIGNS_MARKED = "SIGNS_MARKED_BY_PERSON"
MODEL_MISSING = "RECOGNITION_MODEL_NOT_AVAILABLE"
MODEL_AVAILABLE = "RECOGNITION_MODEL_AVAILABLE"
SIGN_UNRESOLVED = "SIGN_UNRESOLVED"
TRANSCRIPTION_INCOMPLETE = "TRANSCRIPTION_INCOMPLETE"
TRANSCRIPTION_PROVISIONAL = "TRANSCRIPTION_PROVISIONAL"
NO_TRANSLITERATION = "TRANSLITERATION_UNAVAILABLE"
TRANSLITERATED = "TRANSLITERATION_FROM_APPROVED_SIGNS"
NO_INTERPRETATION = "LINGUISTIC_INTERPRETATION_UNAVAILABLE"
INTERPRETATION_UNCERTAIN = "LINGUISTIC_INTERPRETATION_UNCERTAIN"
INTERPRETED = "LINGUISTIC_INTERPRETATION_SUPPORTED"
REVIEW_PENDING = "EXPERT_REVIEW_PENDING"


def _row(stage: str, code: str, detail: str) -> dict[str, str]:
    return {"stage": stage, "code": code, "detail": detail}


def pipeline_status(*, presence: str = "unknown", regions: list[dict[str, Any]] | None = None,
                    signs: list[dict[str, Any]] | None = None, model: dict[str, Any] | None = None,
                    result: Any = None) -> list[dict[str, str]]:
    """``presence``: the recorded human finding (yes / no / unknown), never derived from marks or proposals."""
    open_regions = [r for r in regions or [] if r.get("status") != "rejected"]
    signs = signs or []
    if presence == "no":
        out = [_row("Inscription presence", NO_INSCRIPTION, "Recorded by a person.")]
    elif presence == "yes":
        out = [_row("Inscription presence", PRESENCE_RECORDED, "Recorded by a person.")]
    else:
        out = [_row("Inscription presence", PRESENCE_UNKNOWN,
                    "No person has recorded whether an inscription is present; marks and proposals do not decide it.")]
    states = {r.get("status") for r in open_regions}
    if "expert_confirmed" in states:
        out.append(_row("Region", REGION_CONFIRMED, "A second, qualified person confirmed a marked region."))
    elif "human_marked" in states:
        out.append(_row("Region", REGION_MARKED, "A person marked a region; no second person has confirmed it."))
    elif "machine_proposed" in states:
        out.append(_row("Region", REGION_PROPOSED, "Machine proposals only; none is an inscription until reviewed."))
    else:
        out.append(_row("Region", NOT_REVIEWED, "No region has been marked."))
    out.append(_row("Segmentation", SIGNS_MARKED, f"{len(signs)} sign(s) marked by a person.") if signs else
               _row("Segmentation", SEGMENTATION_PENDING, "No sign has been marked by a person."))
    out.append(_row("Automatic recognition", MODEL_AVAILABLE, str(model["version_id"])) if model else
               _row("Automatic recognition", MODEL_MISSING, NO_MODEL))
    if any(s.get("certainty", "unclear") != "clear" for s in signs):
        out.append(_row("Signs", SIGN_UNRESOLVED, "At least one sign is unclear or has alternatives."))
    text = getattr(result, "text", None)
    if not text:
        out.append(_row("Transcription", TRANSCRIPTION_INCOMPLETE, "There is no transcription yet."))
    else:
        incomplete = "[UNCLEAR" in text or "[ALTERNATIVE" in text
        out.append(_row("Transcription", TRANSCRIPTION_INCOMPLETE if incomplete else TRANSCRIPTION_PROVISIONAL,
                        "Provisional; not an approved reading."))
    n = getattr(result, "normalized", None) or {}
    out.append(_row("Transliteration", TRANSLITERATED, "From a released sign-inventory edition.")
               if n.get("status") == "normalized" else
               _row("Transliteration", NO_TRANSLITERATION, n.get("reason") or "There is nothing to transliterate."))
    state = getattr(result, "state", "unresolved") if text else "unresolved"
    code, detail = {"supported": (INTERPRETED, "From reviewed lexical entries."),
                    "uncertain": (INTERPRETATION_UNCERTAIN, "Evidence is incomplete or unverified.")
                    }.get(state, (NO_INTERPRETATION, "No reviewed lexical evidence supports an interpretation."))
    out.append(_row("Interpretation", code, detail))
    out.append(_row("Expert review", REVIEW_PENDING, "Nothing shown here is an approved reading."))
    return out
