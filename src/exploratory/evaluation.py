"""Evaluation of automatic readings against labelled signs - BEFORE any claim of accuracy.

Label tiers are kept apart and never pooled into one score:

* ``verified_archaeological`` - expert-verified readings of real artifacts (the only tier that can support a claim
  about archaeological reading accuracy);
* ``human_exploratory`` - readings entered by a person in exploratory work, not expert-verified;
* ``synthetic`` - generated engineering data (SYNTHETIC - NOT ARCHAEOLOGICAL EVIDENCE);
* ``unlabelled`` - photographs without labels: nothing can be scored.

Metrics (per item, per artifact, per site where given, and overall within one tier):

* sign error rate (edit distance over sign tokens / reference signs), CER (code points, src.evaluation.ocr) and WER;
* segmentation precision / recall (boxes matched at IoU >= 0.5) with merge and split counts;
* sign-level precision / recall / F1 (matched box AND primary reading equal to the label);
* word-boundary precision / recall / F1 over matched signs;
* alternative-candidate recall (the label is among the candidates of a matched sign);
* abstention: coverage, accuracy on answered signs, and how often an abstention was justified (label unreadable or
  the best candidate would have been wrong);
* calibration (src.evaluation.calibration) only when predictions carry numeric probabilities - the vision model's
  certainty words are not probabilities, so for it calibration is reported as not meaningful.

With fewer verified labels than :data:`MIN_VERIFIED_ARTIFACTS` / :data:`MIN_VERIFIED_SIGNS` the numbers are
withheld and the report says so. No threshold here has been calibrated.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from src.evaluation.ocr import character_error_rate, edit_distance, word_error_rate

TIERS = ("verified_archaeological", "human_exploratory", "synthetic", "unlabelled")
MIN_VERIFIED_ARTIFACTS = 10
MIN_VERIFIED_SIGNS = 100
IOU_MATCH = 0.5
UNREADABLE = ""


class EvaluationError(ValueError):
    """The evaluation cannot be run as asked (mixed tiers, leaked splits, missing provenance)."""


@dataclass
class LabelledSign:
    box: dict[str, float]          # normalised to the same frame as the predictions (region or photograph)
    value: str                     # transliteration; "" = the labeller judged it unreadable
    word_end: bool = False


@dataclass
class Item:
    artifact_id: str
    image_sha256: str
    tier: str
    provenance: str                # who / what produced the labels (expert record id, generator version...)
    signs: list[LabelledSign] = field(default_factory=list)
    site: str | None = None
    split: str | None = None


def _iou(a: dict[str, float], b: dict[str, float]) -> float:
    iw = max(0.0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    ih = max(0.0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    inter = iw * ih
    union = a["width"] * a["height"] + b["width"] * b["height"] - inter
    return inter / union if union > 0 else 0.0


def primary(value: str) -> str:
    """First reading of a value like ``ka/kā`` (the transcription's own alternative form); '' stays ''."""
    return value.split("/")[0].strip()


def match_boxes(pred: Sequence[dict[str, float]], truth: Sequence[dict[str, float]],
                iou: float = IOU_MATCH) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matching by IoU (highest first): (pred index, truth index, IoU)."""
    pairs = sorted(((_iou(p, t), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)), reverse=True)
    used_p: set[int] = set()
    used_t: set[int] = set()
    out = []
    for v, i, j in pairs:
        if v < iou:
            break
        if i not in used_p and j not in used_t:
            used_p.add(i)
            used_t.add(j)
            out.append((i, j, v))
    return out


def _words(values: list[str], ends: list[bool]) -> str:
    words, cur = [], []
    for v, e in zip(values, ends, strict=True):
        cur.append(v or "?")
        if e:
            words.append("".join(cur))
            cur = []
    if cur:
        words.append("".join(cur))
    return " ".join(words)


def _prf(tp: int, n_pred: int, n_true: int) -> dict[str, float | None]:
    p = tp / n_pred if n_pred else None
    r = tp / n_true if n_true else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"precision": _r(p), "recall": _r(r), "f1": _r(f)}


def _r(v: float | None) -> float | None:
    return None if v is None else round(v, 4)


def score_item(pred: list[dict[str, Any]], truth: list[LabelledSign]) -> dict[str, Any]:
    """Counts and rates for one item. ``pred``: signs in reading order, each with ``box``, ``value`` (may be
    'a/b' or ''), optional ``candidates`` and ``word_end``."""
    t_vals = [t.value for t in truth]
    p_vals = [primary(p.get("value", "")) for p in pred]
    t_tokens = [v or "∅" for v in t_vals]
    p_tokens = [v or "∅" for v in p_vals]
    out: dict[str, Any] = {"n_truth": len(truth), "n_pred": len(pred)}
    out["sign_edit_distance"] = edit_distance(t_tokens, p_tokens)
    ref_text, hyp_text = "".join(t_vals), "".join(p_vals)
    out["cer"] = _r(character_error_rate(ref_text, hyp_text)) if ref_text.strip() else None
    ref_w = _words(t_vals, [t.word_end for t in truth])
    hyp_w = _words(p_vals, [bool(p.get("word_end")) for p in pred])
    out["wer"] = _r(word_error_rate(ref_w, hyp_w)) if ref_w.strip() else None
    matches = match_boxes([p["box"] for p in pred], [t.box for t in truth])
    out["segmentation"] = {"matched": len(matches), **_prf(len(matches), len(pred), len(truth))}
    out["segmentation"]["merges"] = sum(1 for p in pred if sum(_iou(p["box"], t.box) > 0.1 for t in truth) >= 2)
    out["segmentation"]["splits"] = sum(1 for t in truth if sum(_iou(p["box"], t.box) > 0.1 for p in pred) >= 2)
    correct = answered = alt_hit = alt_n = justified = abstained = 0
    readable_truth = sum(1 for t in truth if t.value)
    readable_pred = sum(1 for v in p_vals if v)
    bound_tp = bound_p = bound_t = 0
    for i, j, _ in matches:
        p, t = pred[i], truth[j]
        pv = p_vals[i]
        written = [v.strip() for v in str(p.get("value", "")).split("/") if v.strip()]   # 'a/b': both readings
        cands = list(dict.fromkeys([*written, *(primary(c) for c in p.get("candidates", []))]))
        if pv:
            answered += 1
            correct += int(bool(t.value) and pv == t.value)
        else:
            abstained += 1
            wrong_best = bool(cands) and cands[0] != t.value
            justified += int(not t.value or wrong_best or not cands)
        if t.value:
            alt_n += 1
            alt_hit += int(t.value in cands)
        pe, te = bool(p.get("word_end")), t.word_end
        bound_tp += int(pe and te)
        bound_p += int(pe)
        bound_t += int(te)
    out["signs"] = {"correct": correct, **_prf(correct, readable_pred, readable_truth)}
    out["word_boundaries"] = _prf(bound_tp, bound_p, bound_t)
    out["alternative_recall"] = _r(alt_hit / alt_n) if alt_n else None
    out["abstention"] = {"matched": len(matches), "answered": answered, "abstained": abstained,
                         "coverage": _r(answered / len(matches)) if matches else None,
                         "accuracy_when_answered": _r(correct / answered) if answered else None,
                         "abstentions_justified": _r(justified / abstained) if abstained else None}
    out["_counts"] = {"correct": correct, "readable_pred": readable_pred, "readable_truth": readable_truth,
                      "matched": len(matches), "alt_hit": alt_hit, "alt_n": alt_n, "answered": answered,
                      "abstained": abstained, "justified": justified, "bound_tp": bound_tp, "bound_p": bound_p,
                      "bound_t": bound_t, "edit": out["sign_edit_distance"]}
    return out


def _aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    c: dict[str, int] = defaultdict(int)
    n_truth = n_pred = 0
    for s in scores:
        n_truth += s["n_truth"]
        n_pred += s["n_pred"]
        for k, v in s["_counts"].items():
            c[k] += v
    cers = [s["cer"] for s in scores if s["cer"] is not None]
    wers = [s["wer"] for s in scores if s["wer"] is not None]
    return {"items": len(scores), "truth_signs": n_truth, "predicted_signs": n_pred,
            "sign_error_rate": _r(c["edit"] / n_truth) if n_truth else None,
            "mean_cer": _r(sum(cers) / len(cers)) if cers else None,
            "mean_wer": _r(sum(wers) / len(wers)) if wers else None,
            "segmentation": _prf(c["matched"], n_pred, n_truth),
            "signs": _prf(c["correct"], c["readable_pred"], c["readable_truth"]),
            "word_boundaries": _prf(c["bound_tp"], c["bound_p"], c["bound_t"]),
            "alternative_recall": _r(c["alt_hit"] / c["alt_n"]) if c["alt_n"] else None,
            "abstention": {"coverage": _r(c["answered"] / c["matched"]) if c["matched"] else None,
                           "accuracy_when_answered": _r(c["correct"] / c["answered"]) if c["answered"] else None,
                           "abstentions_justified": _r(c["justified"] / c["abstained"]) if c["abstained"] else None}}


def split_leaks(items: Sequence[Item]) -> list[str]:
    """Artifacts that appear in more than one split (crops of one artifact must stay on one side)."""
    seen: dict[str, set[str]] = defaultdict(set)
    for it in items:
        if it.split:
            seen[it.artifact_id].add(it.split)
    return sorted(a for a, s in seen.items() if len(s) > 1)


def evaluate(items: Sequence[Item], predictions: dict[str, list[dict[str, Any]]], *,
             run: dict[str, Any] | None = None, split: str | None = None) -> dict[str, Any]:
    """Score predictions (keyed by image SHA-256) against ONE tier of labelled items.

    Refuses mixed tiers, items without provenance and leaked splits. For the verified tier, numbers are withheld
    below the minimum label counts. ``run`` describes what produced the predictions (model, prompt version,
    processing configuration, cost, time) and is copied into the report."""
    tiers = {it.tier for it in items}
    if len(tiers) != 1:
        raise EvaluationError(f"one tier per evaluation; got {sorted(tiers) or 'none'}")
    tier = tiers.pop()
    if tier not in TIERS:
        raise EvaluationError(f"unknown tier {tier!r}; known: {TIERS}")
    if any(not it.provenance for it in items):
        raise EvaluationError("every labelled item needs the provenance of its labels")
    leaks = split_leaks(items)
    if leaks:
        raise EvaluationError(f"artifacts in more than one split (leakage): {leaks}")
    chosen = [it for it in items if split is None or it.split == split]
    report: dict[str, Any] = {"tier": tier, "split": split, "run": run or {},
                              "dataset": {"items": len(chosen), "artifacts": len({i.artifact_id for i in chosen}),
                                          "sites": sorted({i.site for i in chosen if i.site}),
                                          "label_provenance": sorted({i.provenance for i in chosen}),
                                          "labelled_signs": sum(len(i.signs) for i in chosen)},
                              "calibration": "not meaningful: predictions carry no numeric probabilities"}
    if tier == "unlabelled":
        return {**report, "status": "NOT SCORABLE", "message": "unlabelled photographs cannot be scored"}
    if tier == "verified_archaeological" and (report["dataset"]["artifacts"] < MIN_VERIFIED_ARTIFACTS
                                               or report["dataset"]["labelled_signs"] < MIN_VERIFIED_SIGNS):
        return {**report, "status": "INSUFFICIENT VERIFIED LABELS",
                "message": (f"numbers withheld: {report['dataset']['artifacts']} verified artifacts and "
                            f"{report['dataset']['labelled_signs']} verified signs; at least "
                            f"{MIN_VERIFIED_ARTIFACTS} and {MIN_VERIFIED_SIGNS} are required before any accuracy "
                            "figure is published")}
    per_item, missing = {}, []
    for it in chosen:
        if it.image_sha256 not in predictions:
            missing.append(it.image_sha256)
            per_item[it.image_sha256] = score_item([], it.signs)
        else:
            per_item[it.image_sha256] = score_item(predictions[it.image_sha256], it.signs)
    by_artifact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in chosen:
        by_artifact[it.artifact_id].append(per_item[it.image_sha256])
        if it.site:
            by_site[it.site].append(per_item[it.image_sha256])
    strip = [{k: v for k, v in s.items() if k != "_counts"} for s in per_item.values()]
    return {**report, "status": "COMPLETED",
            "label": "SYNTHETIC - NOT ARCHAEOLOGICAL EVIDENCE" if tier == "synthetic" else
            ("NOT EXPERT-VERIFIED" if tier == "human_exploratory" else "EXPERT-VERIFIED LABELS"),
            "overall": _aggregate(list(per_item.values())),
            "per_artifact": {a: _aggregate(v) for a, v in sorted(by_artifact.items())},
            "per_site": {s: _aggregate(v) for s, v in sorted(by_site.items())},
            "per_item": dict(zip(per_item, strip, strict=True)), "items_without_prediction": missing}


def corpus_label_status(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What the research records can support today: how many carry an expert or published reading."""
    with_reading = [r for r in records if r.get("reading_source") not in (None, "", "not_available", "unknown")]
    return {"records": len(records), "with_reading": len(with_reading),
            "verified_tier_available": len(with_reading) > 0,
            "accuracy_claim_possible": len({r.get("artifact_id") for r in with_reading}) >= MIN_VERIFIED_ARTIFACTS,
            "message": ("no record carries a verified reading: no recognition accuracy can be computed"
                        if not with_reading else f"{len(with_reading)} record(s) carry a reading")}


__all__ = ["IOU_MATCH", "MIN_VERIFIED_ARTIFACTS", "MIN_VERIFIED_SIGNS", "TIERS", "EvaluationError", "Item",
           "LabelledSign", "corpus_label_status", "evaluate", "match_boxes", "primary", "score_item", "split_leaks"]
