"""Image Mode recognition: inscription regions -> graphemes -> an assembled diplomatic reading.

    extract_reading(blob, analysis) -> {"text": str | None, "reason": str, "graphemes": [...], "model": ...}

Recognition works at two levels (specification section 4):

* **grapheme recognition** - a PROMOTED research glyph recogniser (src.learning registry; gated,
  expert-verified training data only) predicts top-k candidates per grapheme crop, and ABSTAINS below
  its validated threshold;
* **inscription recognition** - :func:`src.epigraphy.transcription.from_graphemes` assembles the
  graphemes in reading order: a clear grapheme gives its sign, an ambiguous one
  ``[ALTERNATIVE: a / b]``, an abstained one ``[UNCLEAR LETTER]``.

Candidate scores are kept (``graphemes``) and labelled by kind; they are model scores, never proof of
historical correctness. Without a promoted research recogniser - the situation today: 0 expert-verified
signs - nothing is extracted and the reason says so; no placeholder or synthetic model is ever used for a
real photograph.
"""

from __future__ import annotations

from typing import Any

NO_MODEL = ("No reading was extracted: no validated Tamil-Brahmi grapheme recogniser exists yet. A recogniser is "
            "trained only from expert-verified signs (there are none yet) and must pass its validation gate and a "
            "named approval before it reads photographs.")


def admission_problems(model: dict[str, Any]) -> list[str]:
    """Why a registered version may NOT act as the real recogniser (empty = admissible). Promotion already
    demands the gate, the evaluation evidence and a named approver (src.learning.registry); this re-checks, at
    the moment of use, that the pixels were real and the training data traceable."""
    from src.learning.registry import exposure_problems

    out: list[str] = []
    if model.get("kind", "recognizer") != "recognizer":
        out.append("an encoder or region scorer is not a sign recogniser")
    if model.get("data_domain") != "real_archaeological":
        out.append(f"training data domain is {model.get('data_domain') or 'unknown'}, not real_archaeological")
    if model.get("dataset_version") is None:
        out.append("no training dataset version is recorded")
    out += exposure_problems(model.get("exposure"))
    return out


def promoted_recogniser(paths: Any = None) -> dict[str, Any] | None:
    """The promoted research glyph recogniser, if any (registry: data/metadata/learning, or ``paths``)."""
    from src.learning import LearningPaths
    from src.learning.registry import Registry

    try:
        model = Registry(paths or LearningPaths.for_domain("research")).current("glyph")
        return model if model is not None and not admission_problems(model) else None
    except Exception:  # noqa: BLE001 - an unreadable registry means no usable model, reported as such
        return None


def extract_reading(blob: bytes, analysis: dict[str, Any], paths: Any = None) -> dict[str, Any]:
    """``paths``: the research LearningPaths (default: the project's)."""
    if paths is not None and paths.domain != "research":
        raise ValueError("Image Mode reads real photographs with research models only; never a synthetic model")
    model = promoted_recogniser(paths)
    if model is None:
        return {"text": None, "reason": NO_MODEL, "graphemes": [], "model": None}
    from .segmentation import graphemes_from_image

    return graphemes_from_image(blob, analysis, model, paths)


__all__ = ["NO_MODEL", "admission_problems", "extract_reading", "promoted_recogniser"]
