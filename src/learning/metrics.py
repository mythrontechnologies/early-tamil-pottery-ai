"""Evaluation for the learning system, built on :mod:`src.evaluation` (no second implementation).

* recognition: top-1, top-3, macro-F1, per-class P/R/F1, confusion matrix, ECE / Brier
  (:func:`src.evaluation.metrics.compute_metrics`, :func:`src.evaluation.calibration.calibration_report`);
* reliability: coverage, abstention rate and selective risk at a threshold, and the risk-coverage
  curve;
* regression: old-class recall and accuracy of a new model against its parent on the same items;
* sequences: CER / WER (:func:`src.evaluation.ocr.evaluate_ocr`);
* ranking (lexicon candidates): top-k accuracy and mean reciprocal rank.

A score here is a model probability on a stated split of a stated dataset version. It is never an
archaeological confidence; synthetic results are labelled as such by the caller.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from src.evaluation.metrics import EmptyEvaluationError, compute_metrics
from src.evaluation.ocr import evaluate_ocr


def _r(v: float | None, n: int = 4) -> float | None:
    return None if v is None else round(float(v), n)


def recognition_report(y_true: Sequence[int], probs: np.ndarray, classes: Sequence[str]) -> dict[str, Any]:
    """Top-1 / top-3 / macro-F1 / per-class / confusion / calibration. ``{"n": 0}`` when empty."""
    probs = np.asarray(probs, np.float64)
    if len(y_true) == 0:
        return {"n": 0, "status": "no samples"}
    try:
        m = compute_metrics(list(y_true), probs.argmax(axis=1).tolist(), list(classes), y_prob=probs, top_k=(3,))
    except EmptyEvaluationError:
        return {"n": 0, "status": "no samples"}
    top3 = m.top_k_accuracy.get(3, 1.0 if len(classes) <= 3 else None)
    return {
        "n": m.n_samples, "top1": _r(m.accuracy), "top3": _r(top3), "macro_f1": _r(m.macro_f1),
        "balanced_accuracy": _r(m.balanced_accuracy),
        "per_class": {c: {"precision": _r(v.precision), "recall": _r(v.recall), "f1": _r(v.f1), "support": v.support}
                      for c, v in m.per_class.items()},
        "confusion_matrix": m.confusion_matrix, "classes": list(classes),
        "ece": _r((m.calibration or {}).get("ece")), "brier": _r((m.calibration or {}).get("brier")),
        "reliability": (m.calibration or {}).get("reliability"),
    }


def selective(probs: np.ndarray, y_true: Sequence[int], threshold: float) -> dict[str, Any]:
    """Coverage (answered fraction), abstention rate and selective risk (error among answered)."""
    probs = np.asarray(probs, np.float64)
    y = np.asarray(y_true)
    if y.size == 0:
        return {"n": 0}
    conf = probs.max(axis=1)
    answered = conf >= threshold
    wrong = probs.argmax(axis=1) != y
    cov = float(answered.mean())
    return {"n": int(y.size), "threshold": round(float(threshold), 4), "coverage": round(cov, 4),
            "abstention_rate": round(1 - cov, 4),
            "selective_risk": round(float(wrong[answered].mean()), 4) if answered.any() else None,
            "risk_without_abstention": round(float(wrong.mean()), 4)}


def risk_coverage_curve(probs: np.ndarray, y_true: Sequence[int], points: int = 11) -> list[dict[str, Any]]:
    probs = np.asarray(probs, np.float64)
    if len(y_true) == 0:
        return []
    return [selective(probs, y_true, float(t)) for t in np.linspace(0.0, 0.95, points)]


def choose_abstention_threshold(probs: np.ndarray, y_true: Sequence[int], *, target_risk: float = 0.05,
                                min_coverage: float = 0.2) -> dict[str, Any]:
    """The lowest confidence threshold whose selective risk on these (VALIDATION) predictions is <=
    ``target_risk``. If none reaches it with coverage >= ``min_coverage``, the threshold with the lowest
    risk at that coverage is used and ``target_met`` is False."""
    probs = np.asarray(probs, np.float64)
    if len(y_true) == 0:
        return {"threshold": 0.5, "target_met": False, "basis": "no validation data; default 0.5"}
    conf = np.sort(np.unique(np.round(probs.max(axis=1), 4)))
    best: dict[str, Any] | None = None
    for t in conf:
        s = selective(probs, y_true, float(t))
        if s["coverage"] < min_coverage or s["selective_risk"] is None:
            continue
        if s["selective_risk"] <= target_risk:
            return {"threshold": float(t), "target_met": True, "target_risk": target_risk, **s}
        if best is None or s["selective_risk"] < best["selective_risk"]:
            best = s
    if best is None:
        return {"threshold": 0.5, "target_met": False, "basis": "coverage too low at every threshold; default 0.5"}
    return {**best, "threshold": best["threshold"], "target_met": False, "target_risk": target_risk}


def regression_report(old: dict[str, Any], new: dict[str, Any], old_classes: Sequence[str]) -> dict[str, Any]:
    """Compare two recognition reports on the SAME items: per old class recall change, and accuracy
    restricted to old-class items (from the confusion matrices)."""
    out: dict[str, Any] = {"per_class_recall_delta": {}, "worst_class": None, "worst_drop": 0.0}
    for c in old_classes:
        o = (old.get("per_class") or {}).get(c, {}).get("recall")
        n = (new.get("per_class") or {}).get(c, {}).get("recall")
        if o is None or n is None:
            continue
        d = round(n - o, 4)
        out["per_class_recall_delta"][c] = d
        if d < out["worst_drop"]:
            out["worst_drop"], out["worst_class"] = d, c

    def old_acc(rep: dict[str, Any]) -> float | None:
        cm, cls = rep.get("confusion_matrix"), rep.get("classes")
        if not cm or not cls:
            return None
        idx = [cls.index(c) for c in old_classes if c in cls]
        tot = sum(sum(cm[i]) for i in idx)
        return round(sum(cm[i][i] for i in idx) / tot, 4) if tot else None

    out["old_class_accuracy"] = {"parent": old_acc(old), "candidate": old_acc(new)}
    a, b = out["old_class_accuracy"]["parent"], out["old_class_accuracy"]["candidate"]
    out["old_class_accuracy_delta"] = round(b - a, 4) if a is not None and b is not None else None
    return out


def sequence_report(pairs: Sequence[tuple[str, str | None]]) -> dict[str, Any]:
    """CER / WER over (reference, hypothesis) pairs (hypothesis None = no output)."""
    return evaluate_ocr(list(pairs))


def ranking_report(ranks: Sequence[int | None], ks: Sequence[int] = (1, 3, 5)) -> dict[str, Any]:
    """``ranks`` = 1-based rank of the correct candidate per query (None = not in the list)."""
    n = len(ranks)
    if n == 0:
        return {"n": 0}
    out: dict[str, Any] = {"n": n, "mrr": round(float(np.mean([1.0 / r if r else 0.0 for r in ranks])), 4)}
    for k in ks:
        out[f"top{k}"] = round(float(np.mean([bool(r and r <= k) for r in ranks])), 4)
    return out


__all__ = ["choose_abstention_threshold", "ranking_report", "recognition_report", "regression_report",
           "risk_coverage_curve", "selective", "sequence_report"]
