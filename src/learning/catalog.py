"""The item catalogue of a domain: every item, its review status, and partition constraints.

* research: items from current human annotations + items first seen in the predictions ledger;
  near-duplicate photographs link artifacts (so they share a partition).
* synthetic: glyph items from the synthetic dataset; the synthetic split manifest's ``test``
  artifacts are the gold test set and its train / val assignment is the partition override.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from . import LearningPaths, check_domain
from .items import Item, items_from_annotations, items_from_predictions, research_records, synthetic_glyph_items
from .labels import ItemStatus, statuses
from .ledger import PredictionLedger, ReviewLedger

log = logging.getLogger(__name__)


@dataclass
class Catalog:
    paths: LearningPaths
    items: dict[str, Item]
    predictions: dict[str, dict[str, Any]]
    heads: dict[str, list[dict[str, Any]]]
    status: dict[str, ItemStatus]
    links: list[tuple[str, str]] = field(default_factory=list)
    override: dict[str, str] | None = None            # synthetic split manifest partitions
    gold_hint: set[str] = field(default_factory=set)  # synthetic: the manifest's test artifacts

    def of_task(self, task: str) -> dict[str, Item]:
        return {i: it for i, it in self.items.items() if it.task == task}


@dataclass(frozen=True)
class SyntheticSource:
    items: tuple[Item, ...]
    partitions: dict[str, str]            # artifact -> train | val | test
    manifest_digest: str
    images: dict[str, tuple[tuple[str, str, str], ...]] = field(default_factory=dict)  # artifact -> (image_id, path, sha256)


@lru_cache(maxsize=2)
def synthetic_source(root: str | None = None) -> SyntheticSource:
    """Synthetic glyph items and the verified synthetic split (loaded once per process)."""
    from src.dataset.splits import partition_records
    from src.synthetic.dataset import find_manifest, load_synthetic_dataset

    ds = load_synthetic_dataset(root, verify_hashes=False)
    manifest = find_manifest(ds, root)
    parts = partition_records(manifest, ds)
    where = {r.artifact_id: p for p, recs in parts.items() for r in recs}
    items = synthetic_glyph_items(r for recs in parts.values() for r in recs)
    images: dict[str, list[tuple[str, str, str]]] = {}
    for recs in parts.values():
        for r in recs:
            images.setdefault(r.artifact_id, []).append((r.image_id, str(r.image_path), r.image_sha256))
    log.info("synthetic source: %d glyph items, %d artifacts", len(items), len(where))
    return SyntheticSource(tuple(items), where, manifest.digest, {a: tuple(v) for a, v in images.items()})


def research_links(items: list[Item]) -> list[tuple[str, str]]:
    """Artifact pairs joined by near-duplicate photographs (the project's dHash guard)."""
    from src.dataset.near_duplicates import exceptions, find_near_duplicates

    seen: dict[str, tuple[str, str, Path]] = {}
    for it in items:
        seen.setdefault(it.image_id, (it.image_id, it.artifact_id, Path(it.image_path)))
    if len(seen) < 2:
        return []
    pairs, _ = find_near_duplicates(seen.values(), allowed=exceptions())
    return [(p.artifact_a, p.artifact_b) for p in pairs]


def load_catalog(paths: LearningPaths, *, synthetic_root: str | None = None,
                 annotations: list[dict[str, Any]] | None = None,
                 records: dict[str, dict[str, Any]] | None = None) -> Catalog:
    """``annotations`` / ``records`` (research) default to the live annotation store and records."""
    check_domain(paths.domain)
    pred_ledger = PredictionLedger(paths)
    preds = pred_ledger.all()
    if paths.domain == "research":
        if annotations is None:
            from src.annotation.store import AnnotationStore

            annotations = AnnotationStore().current()
        recs = research_records() if records is None else records
        items = {i.item_id: i for i in items_from_annotations(annotations, recs)}
        override, gold_hint = None, set()
    else:
        src = synthetic_source(synthetic_root)
        items = {i.item_id: i for i in src.items}
        override = {a: p for a, p in src.partitions.items() if p in ("train", "val")}
        gold_hint = {a for a, p in src.partitions.items() if p == "test"}
    for it in items_from_predictions(preds, paths.domain):
        items.setdefault(it.item_id, it)
    by_id = {p["prediction_id"]: p for p in preds}
    heads = ReviewLedger(paths).heads()
    links = research_links(list(items.values())) if paths.domain == "research" else []
    return Catalog(paths, items, by_id, heads, statuses(items, heads, by_id), links, override, gold_hint)


__all__ = ["Catalog", "SyntheticSource", "load_catalog", "research_links", "synthetic_source"]
