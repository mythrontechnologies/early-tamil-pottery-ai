"""Reading evaluation hooks: CER / WER of Image Mode readings against expert-resolved gold readings (T6).

* **References** are only readings an authorised reviewer RESOLVED (src.epigraphy.review) for inscriptions
  of artifacts in the frozen research GOLD set (src.learning.datasets). Anything else - a proposal, an
  AI draft, a training or validation artifact - is never a reference. With no such reference the
  evaluation is BLOCKED (src.evaluation.ocr), which is the situation today.
* **Hypotheses** keep their uncertainty: each ``[UNCLEAR LETTER]``, ``[UNCLEAR WORD]`` or
  ``[ALTERNATIVE: ...]`` counts as ONE unread position (U+FFFD), so an abstention is neither free nor
  inflated by the length of the marker's text. A missing reading is an abstention.

Scores measure agreement with the resolved readings; they are not proof of historical correctness.
"""

from __future__ import annotations

from typing import Any

from src.evaluation.ocr import evaluate_ocr

from .transcription import parse

UNREAD = "�"


def marker_symbols(text: str) -> str:
    """``text`` with every uncertainty marker replaced by one U+FFFD (for scoring only)."""
    return "".join(UNREAD if t.kind in ("unclear_letter", "unclear_word", "alternative") else t.text
                   for t in parse(text).tokens)


def gold_references(learning_paths: Any, task: str = "glyph") -> dict[str, str]:
    """inscription_id -> the expert-resolved reading, for frozen GOLD artifacts only."""
    from src.learning.datasets import gold_artifacts

    from .lexicon import EpigraphyPaths
    from .model import inscription_id
    from .review import InscriptionReviews

    rev = InscriptionReviews(EpigraphyPaths(learning_paths))
    out: dict[str, str] = {}
    for art in sorted(gold_artifacts(learning_paths, task)):
        iid = inscription_id(art)
        st = rev.state(iid)
        if st["status"] == "resolved" and st["accepted_reading"]:
            out[iid] = st["accepted_reading"]
    return out


def score_readings(learning_paths: Any, hypotheses: dict[str, str | None], task: str = "glyph") -> dict[str, Any]:
    """CER / WER of ``hypotheses`` (inscription_id -> extracted reading or None) against gold references."""
    refs = gold_references(learning_paths, task)
    pairs = [(marker_symbols(refs[i]), marker_symbols(h) if h else None) for i, h in sorted(hypotheses.items())
             if i in refs]
    rep = evaluate_ocr(pairs)
    rep["references"] = len(refs)
    rep["scored"] = len(pairs)
    rep["ignored_not_gold_or_unresolved"] = sorted(set(hypotheses) - set(refs))
    return rep


__all__ = ["UNREAD", "gold_references", "marker_symbols", "score_readings"]
