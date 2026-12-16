"""The validation / regression gate (torch-free, so the registry can RECOMPUTE a gate verdict from the
metrics recorded in an evaluation, instead of trusting a caller's ``passed: true``).

The gate uses the VALIDATION partition only:

* enough validation items to judge at all;
* a first model must beat the majority-class baseline;
* against the parent, on the same validation items: top-1 may not drop by more than a tolerance, no
  old class's recall may drop by more than a tolerance, old-class accuracy may not drop, and
  calibration error may not grow by more than a tolerance.

Research promotions also require the gate configuration to be at least as strict as the project
policy (:data:`POLICY`, the defaults below): a looser configuration recorded with an evaluation is
reported and blocks promotion (:func:`policy_problems`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class GateConfig:
    min_val_items: int = 20
    max_val_top1_drop: float = 0.02
    max_old_class_recall_drop: float = 0.10
    max_old_class_accuracy_drop: float = 0.03
    max_ece_increase: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)



#: The research gate policy: a promotion's gate configuration may be stricter, never looser.
POLICY = GateConfig()


def policy_problems(cfg: dict[str, Any]) -> list[str]:
    """Why a recorded gate configuration is looser than :data:`POLICY` (empty = at least as strict)."""
    p: list[str] = []
    pol = POLICY.to_dict()
    if set(cfg) != set(pol):
        return [f"gate configuration fields {sorted(cfg)} differ from the policy's {sorted(pol)}"]
    if cfg["min_val_items"] < pol["min_val_items"]:
        p.append(f"min_val_items {cfg['min_val_items']} < policy {pol['min_val_items']}")
    for k in ("max_val_top1_drop", "max_old_class_recall_drop", "max_old_class_accuracy_drop", "max_ece_increase"):
        if cfg[k] > pol[k]:
            p.append(f"{k} {cfg[k]} > policy {pol[k]}")
    return p


def gate(cand_val: dict[str, Any], parent_val: dict[str, Any] | None, regression: dict[str, Any] | None,
         majority_baseline: float | None, cfg: GateConfig) -> dict[str, Any]:
    reasons, checks = [], {}
    n = cand_val.get("n", 0)
    checks["validation_items"] = n
    if n < cfg.min_val_items:
        reasons.append(f"only {n} validation items (< {cfg.min_val_items}): too few to judge the model")
    top1 = cand_val.get("top1") or 0.0
    if parent_val is None:
        checks["majority_baseline"] = majority_baseline
        if majority_baseline is not None and top1 <= majority_baseline:
            reasons.append(f"top-1 {top1:.3f} does not beat the majority-class baseline {majority_baseline:.3f}")
    else:
        d = top1 - (parent_val.get("top1") or 0.0)
        checks["val_top1_delta"] = round(d, 4)
        if d < -cfg.max_val_top1_drop:
            reasons.append(f"validation top-1 dropped by {-d:.3f} (> {cfg.max_val_top1_drop})")
        if regression:
            wd, wc = regression.get("worst_drop", 0.0), regression.get("worst_class")
            checks["worst_old_class_recall_drop"] = wd
            if wd < -cfg.max_old_class_recall_drop:
                reasons.append(f"old class {wc!r} recall dropped by {-wd:.3f} (> {cfg.max_old_class_recall_drop}): forgetting")
            od = regression.get("old_class_accuracy_delta")
            checks["old_class_accuracy_delta"] = od
            if od is not None and od < -cfg.max_old_class_accuracy_drop:
                reasons.append(f"old-class accuracy dropped by {-od:.3f} (> {cfg.max_old_class_accuracy_drop})")
        pe, ce = parent_val.get("ece"), cand_val.get("ece")
        if pe is not None and ce is not None:
            checks["ece_delta"] = round(ce - pe, 4)
            if ce - pe > cfg.max_ece_increase:
                reasons.append(f"calibration error grew by {ce - pe:.3f} (> {cfg.max_ece_increase})")
    return {"passed": not reasons, "reasons": reasons, "checks": checks, "config": cfg.to_dict(),
            "basis": "validation partition only; the gold test set is never used for this decision"}


__all__ = ["POLICY", "GateConfig", "gate", "policy_problems"]
