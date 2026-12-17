"""Grapheme regions -> recognised graphemes -> an assembled reading (T6; Image Mode).

Only used when a PROMOTED research glyph recogniser exists (src.epigraphy.recognition).

**Where grapheme regions come from.** No validated automatic Tamil-Brahmi grapheme segmenter exists in
this project. Grapheme regions are therefore the character regions a PERSON marked for a REGISTERED
photograph (its glyph items in the learning catalogue, matched by the photograph's SHA-256). An
unregistered upload has none, and nothing is extracted from it; the reason is reported.

**Reading order** is assumed left to right by region position, and the result says so; a person
must check it against the photograph.

**Per grapheme** the recogniser's top-k candidates and scores are kept (``score_kind`` says whether
they are calibrated). A grapheme the recogniser ABSTAINS on becomes ``[UNCLEAR LETTER]``; one whose
top two candidates are within :data:`ALTERNATIVE_MARGIN` becomes ``[ALTERNATIVE: a / b]`` (a display
rule, not a validated threshold); otherwise its top candidate. Scores are never presented as proof
of historical correctness.
"""

from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any

import numpy as np

from .transcription import from_graphemes

ALTERNATIVE_MARGIN = 0.15
ORDER_NOTE = "reading order assumed left to right by region position; check it against the photograph"
NO_REGIONS = ("No reading was extracted: no validated automatic grapheme segmenter exists, and no character regions "
              "have been marked by a person for this photograph (character regions apply only to a registered "
              "research photograph; mark them on the Annotation page).")


def grapheme_regions(sha256: str, paths: Any = None) -> list[Any]:
    """The human-marked glyph items of the registered photograph with this SHA-256."""
    from src.learning import LearningPaths
    from src.learning.catalog import load_catalog

    cat = load_catalog(paths or LearningPaths.for_domain("research"))
    return [it for it in cat.items.values() if it.task == "glyph" and it.image_sha256 == sha256]


def marked_regions(sha256: str, paths: Any = None) -> list[Any]:
    """Sign regions a person marked in the workbench, in reading order (human or confirmed marks only)."""
    from src.learning import LearningPaths
    from src.workbench.marks import Marks

    from .lexicon import EpigraphyPaths

    marks = Marks(EpigraphyPaths(paths or LearningPaths.for_domain("research"))).signs_in_order(sha256)
    return [SimpleNamespace(item_id=m["mark_id"], artifact_id=m["artifact_id"], image_id=m["image_id"],
                            region=m["box"], ordered=True) for m in marks]


def classify(gray: np.ndarray, items: list[Any], model: dict[str, Any], paths: Any = None) -> list[dict[str, Any]]:
    """Recognise each region's crop with the promoted model; graphemes in reading order."""
    from pathlib import Path

    import torch

    from src.learning import LearningPaths
    from src.learning.items import crop_rect
    from src.learning.recognition import load_recognizer, predict

    from .model import inscription_id

    paths = paths or LearningPaths.for_domain("research")
    w = Path(model["weights"])
    bundle = load_recognizer(w if w.is_absolute() else paths.models.parent / w, model["fingerprint"])
    px = int(bundle.meta.get("input_px", 64))
    # marks arrive already in the order a person recorded; catalogue items are ordered by position
    ordered = list(items) if all(getattr(it, "ordered", False) for it in items) \
        else sorted(items, key=lambda it: (it.region["x"], it.region["y"]))
    crops = np.stack([crop_rect(gray, it.region, px) for it in ordered]) if ordered else np.zeros((0, px, px))
    preds = predict(bundle, crops, k=3, mc_samples=0)     # leaves the model on the CPU
    score_kind = "calibrated_probability" if bundle.calibrated else "uncalibrated_softmax"
    out = []
    for i, (it, pr) in enumerate(zip(ordered, preds, strict=True)):
        cands = [{"sign": c["label"], "score": c["score"]} for c in pr["top_k"]]
        if pr["abstained"]:
            unc = "unclear"
        elif len(cands) > 1 and cands[0]["score"] - cands[1]["score"] < ALTERNATIVE_MARGIN:
            unc = "alternative"
        else:
            unc = "clear"
        out.append({"grapheme_id": f"g_{it.item_id}", "inscription_id": inscription_id(it.artifact_id),
                    "image_id": it.image_id, "region": dict(it.region),
                    "position": i, "candidates": cands, "score_kind": score_kind, "uncertainty": unc,
                    "provenance": "ai_prediction", "model_version": model["version_id"]})
    del bundle                                             # loaded per photograph, never kept resident
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def graphemes_from_image(blob: bytes, analysis: dict[str, Any], model: dict[str, Any],
                         paths: Any = None) -> dict[str, Any]:
    from PIL import Image, ImageOps

    sha = (analysis.get("image") or {}).get("sha256")
    registered = bool(sha and (analysis.get("image") or {}).get("registered"))
    items = (marked_regions(str(sha), paths) or grapheme_regions(str(sha), paths)) if registered else []
    if not items:
        return {"text": None, "reason": NO_REGIONS, "graphemes": [], "model": model["version_id"]}
    with Image.open(io.BytesIO(blob)) as im:
        gray = np.asarray(ImageOps.exif_transpose(im).convert("L"))
    gs = classify(gray, items, model, paths)
    return {"text": from_graphemes(gs), "reason": ORDER_NOTE, "graphemes": gs, "model": model["version_id"]}


__all__ = ["ALTERNATIVE_MARGIN", "NO_REGIONS", "ORDER_NOTE", "classify", "grapheme_regions", "graphemes_from_image"]
