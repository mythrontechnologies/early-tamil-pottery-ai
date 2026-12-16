"""Hybrid self-learning: self-supervised representations, active learning with expert review,
and controlled incremental training.

    python -m src.learning status            # what exists, per domain, from the records only

The package keeps three things apart that are easy to blur:

* **Visual representation** (``ssl``): what an encoder learned from UNLABELLED pixels. It knows
  nothing about Tamil-Brahmi, a reading or a meaning.
* **Model prediction** (``predictions`` ledger): an ``ai_prediction``. Never a label, never
  evidence, never training data by itself.
* **Verified label** (``reviews`` ledger + expert annotations): a decision a named human made.
  Only an expert's *accepted* or *corrected* decision makes an item training-eligible
  (:mod:`src.learning.labels`). The model can never review its own output (rule L2).

Two **domains** never mix:

* ``research`` - real photographs (``data/raw``). Ledgers are tracked in git under
  ``data/metadata/learning/``; weights live under ``models/learning/`` (ignored).
* ``synthetic`` - the procedural engineering dataset. Everything lives under
  ``models/synthetic/learning/`` (checked by :func:`src.synthetic.assert_synthetic_model_destination`),
  every report carries :data:`src.synthetic.MARKER`, and "expert" decisions there are a
  *simulated oracle* reading the generator's ground truth - never a person, never evidence.

This module imports only the standard library and lightweight project modules.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.dataset.schema import ROOT

DOMAINS = ("research", "synthetic")
TASKS = ("glyph", "region")
#: Banner on every synthetic learning output.
SIMULATION_NOTE = ("SIMULATED ORACLE - synthetic ground truth stands in for an expert. "
                   "Measures the learning machinery only; not archaeological performance.")
AWAITING_DATA = "awaiting_data"

RESEARCH_LEDGER_DIR = ROOT / "data" / "metadata" / "learning"
RESEARCH_MODEL_DIR = ROOT / "models" / "learning"
SYNTHETIC_LEARNING_DIR = ROOT / "models" / "synthetic" / "learning"


class LearningError(RuntimeError):
    """A learning operation was refused (with the reason)."""


class DomainError(LearningError):
    """Research and synthetic learning material would mix."""


def check_domain(domain: str) -> str:
    if domain not in DOMAINS:
        raise DomainError(f"unknown learning domain {domain!r}; use one of {DOMAINS}")
    return domain


def check_task(task: str) -> str:
    if task not in TASKS:
        raise LearningError(f"unknown learning task {task!r}; use one of {TASKS}")
    return task


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


@dataclass(frozen=True)
class LearningPaths:
    """Where one domain keeps its ledgers, dataset versions, weights and reports.

    ``root`` (tests, experiments) relocates everything below one directory; the domain
    separation checks still apply to the default locations."""

    domain: str
    ledgers: Path
    models: Path

    @classmethod
    def for_domain(cls, domain: str, root: Path | str | None = None) -> LearningPaths:
        check_domain(domain)
        if root is not None:
            base = Path(root) / domain
            return cls(domain, base / "ledgers", base / "models")
        if domain == "research":
            return cls(domain, RESEARCH_LEDGER_DIR, RESEARCH_MODEL_DIR)
        return cls(domain, SYNTHETIC_LEARNING_DIR / "ledgers", SYNTHETIC_LEARNING_DIR / "models")

    def __post_init__(self) -> None:
        from src.synthetic import SYNTHETIC_MODELS_ROOT, SyntheticSeparationError, assert_synthetic_model_destination

        for p in (self.ledgers, self.models):
            if self.domain == "synthetic":
                try:
                    assert_synthetic_model_destination(p)
                except SyntheticSeparationError as exc:
                    raise DomainError(str(exc)) from exc
                if _inside(p, ROOT / "data"):
                    raise DomainError(f"synthetic learning material may not be written under data/: {p}")
            elif _inside(p, SYNTHETIC_MODELS_ROOT):
                raise DomainError(f"research learning material may not be written into {SYNTHETIC_MODELS_ROOT}: {p}")

    # ledgers (append-only, hash-chained)
    @property
    def predictions(self) -> Path:
        return self.ledgers / "predictions.jsonl"

    @property
    def reviews(self) -> Path:
        return self.ledgers / "reviews.jsonl"

    @property
    def registry(self) -> Path:
        return self.ledgers / "model_registry.jsonl"

    @property
    def gold_test(self) -> Path:
        return self.ledgers / "gold_test.jsonl"

    @property
    def datasets(self) -> Path:
        return self.ledgers / "datasets"

    @property
    def queues(self) -> Path:
        return self.ledgers / "queues"

    # weights and derived material (ignored by git)
    @property
    def ssl(self) -> Path:
        return self.models / "ssl"

    @property
    def embeddings(self) -> Path:
        return self.models / "embeddings"

    @property
    def recognizers(self) -> Path:
        return self.models / "recognizers"

    @property
    def reports(self) -> Path:
        return self.models / "reports"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def write_json_once(path: Path, obj: Any) -> Path:
    """Write an immutable JSON document; refuses to overwrite (versions are never edited)."""
    path = Path(path)
    if path.exists():
        raise LearningError(f"{path} already exists; versioned documents are immutable")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def domain_marker(domain: str) -> dict[str, Any]:
    """The block every learning document carries: which domain, and for synthetic the warning."""
    check_domain(domain)
    if domain == "synthetic":
        from src.synthetic import MARKER

        return {"domain": domain, "dataset_type": "synthetic", "marker": MARKER, "note": SIMULATION_NOTE}
    return {"domain": domain, "dataset_type": "research"}


__all__ = [
    "AWAITING_DATA",
    "DOMAINS",
    "RESEARCH_LEDGER_DIR",
    "RESEARCH_MODEL_DIR",
    "SIMULATION_NOTE",
    "SYNTHETIC_LEARNING_DIR",
    "TASKS",
    "DomainError",
    "LearningError",
    "LearningPaths",
    "check_domain",
    "check_task",
    "domain_marker",
    "sha256_json",
    "utc_now",
    "utc_stamp",
    "write_json_once",
]
