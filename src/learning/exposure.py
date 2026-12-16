"""The ONE authority for data exposure: the near-duplicate graph and what each model has seen.

Every operation that must know whether an artifact is "clean" asks this module, with the same rules:

    gold freezing           freeze_gold_test            ExposureResolver.artifact_report
    gold scoring            incremental.evaluate_gold   ExposureResolver.contaminated_gold
    SSL training            ssl.eligibility_manifest    ExposureResolver.gold_closure
    recogniser training     incremental.train_version   ExposureResolver.training_violations
    incremental training    (same: the replay pool comes from the same snapshot)
    promotion eligibility   evaluation evidence must name the CURRENT graph and gold fingerprints

**The near-duplicate graph** joins artifacts whose photographs are near-duplicates (the dHash guard,
:mod:`src.dataset.near_duplicates`). Exposure is transitive over it: whatever saw one member of a
group has, for evaluation purposes, seen every member (cycles and several paths to the same artifact
are handled by a visited-set closure). The graph is **fingerprinted and versioned** in its own
hash-chained ledger (``duplicate_graphs.jsonl``): :func:`refresh_graph` records a new version when
the graph changes and appends an ``invalidated`` event to the evaluation ledger for every recorded
evaluation made under an older graph, listing the gold artifacts that the new graph shows were not
clean. Old evaluation records are never edited; a clean score is reported only from an evaluation
made under the current graph.

**Rules.** A model's exposure is a manifest of image and artifact ids
(:func:`src.learning.registry.exposure_problems`); a missing or incomplete manifest is UNKNOWN, and
unknown exposure is never clean. A gold artifact is excluded from a model's clean result if its
near-duplicate group intersects what the model saw, or if it (or any member of its group) was frozen
with an acknowledged encoder exposure - acknowledged contamination is never clean for ANY model,
whatever encoder it used. Supervised, self-supervised and mixed-domain exposure are all exposure.

A relocated learning root (tests, experiments) has no photograph index of its own: its graph is
whatever was recorded with :func:`refresh_graph` (``graph=``); the project's research root computes
the graph from every registered photograph.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.integrity import append_line, read_consistent

from . import RESEARCH_LEDGER_DIR, LearningPaths, check_task, domain_marker, sha256_json, utc_now

log = logging.getLogger(__name__)

GRAPH_FORMAT = "near-duplicate-graph-1.0.0"


@dataclass(frozen=True)
class DuplicateGraph:
    """An undirected graph of artifact ids joined by near-duplicate photographs."""

    links: tuple[tuple[str, str], ...]
    method: str = "supplied"

    @staticmethod
    def of(links: Iterable[tuple[str, str]], method: str = "supplied") -> DuplicateGraph:
        norm = sorted({tuple(sorted((str(a), str(b)))) for a, b in links if a != b})
        return DuplicateGraph(tuple((a, b) for a, b in norm), method)

    @property
    def fingerprint(self) -> str:
        return sha256_json({"format": GRAPH_FORMAT, "method": self.method, "links": [list(p) for p in self.links]})

    def _adj(self) -> dict[str, set[str]]:
        adj: dict[str, set[str]] = defaultdict(set)
        for a, b in self.links:
            adj[a].add(b)
            adj[b].add(a)
        return adj

    def group(self, artifact: str) -> frozenset[str]:
        """``artifact`` and everything transitively linked to it (cycles terminate: visited set)."""
        adj = self._adj()
        seen, stack = {artifact}, [artifact]
        while stack:
            for n in adj.get(stack.pop(), ()):
                if n not in seen:
                    seen.add(n)
                    stack.append(n)
        return frozenset(seen)

    def closure(self, seeds: Iterable[str]) -> set[str]:
        out: set[str] = set()
        for s in seeds:
            if s not in out:
                out |= self.group(s)
        return out


EMPTY_GRAPH = DuplicateGraph((), "empty")


# --------------------------------------------------------------------------- graph versions


def graph_ledger(paths: LearningPaths) -> Path:
    return paths.ledgers / "duplicate_graphs.jsonl"


def recorded_graphs(paths: LearningPaths) -> list[dict[str, Any]]:
    p = graph_ledger(paths)
    if not p.exists():
        return []
    return [json.loads(x) for x in read_consistent(p)]


def latest_graph(paths: LearningPaths) -> DuplicateGraph:
    """The most recently recorded graph (the empty graph before any is recorded)."""
    rows = recorded_graphs(paths)
    if not rows:
        return EMPTY_GRAPH
    r = rows[-1]
    return DuplicateGraph(tuple((a, b) for a, b in r["links"]), r["method"])


def compute_graph(paths: LearningPaths) -> DuplicateGraph:
    """The graph from the domain's own photographs: research (project root) - every registered
    photograph; synthetic - none (the synthetic split manifest is near-duplicate safe); a relocated
    root - the latest recorded graph (it has no photograph index of its own)."""
    if paths.domain == "research" and paths.ledgers.resolve() == RESEARCH_LEDGER_DIR.resolve():
        from .datasets import artifact_links, research_artifact_index

        return DuplicateGraph.of(artifact_links(research_artifact_index()), "dhash_all_registered_photographs")
    if paths.domain == "synthetic":
        return EMPTY_GRAPH
    return latest_graph(paths)


def graph_with(paths: LearningPaths, extra_links: Iterable[tuple[str, str]] = ()) -> DuplicateGraph:
    """:func:`compute_graph` plus any further links (e.g. the catalogue's own near-duplicate check)."""
    base = compute_graph(paths)
    extra = set(DuplicateGraph.of(extra_links).links) - set(base.links)
    return base if not extra else DuplicateGraph.of([*base.links, *extra], base.method + "+catalog")


def effective_graph(paths: LearningPaths, graph: DuplicateGraph | None = None) -> DuplicateGraph:
    """``graph`` (default: :func:`compute_graph`) UNION every link already recorded. The recorded graph
    is monotonic: a link, once recorded, is never dropped because a later computation (or a caller's
    ``links=``) omits it - dropping links could make a contaminated artifact look clean again. Removing
    a recorded link is not supported by any API (it would need a reviewed procedure; see
    docs/IMPLEMENTATION_STATUS.md)."""
    g = graph if graph is not None else compute_graph(paths)
    prev = latest_graph(paths)
    missing = set(prev.links) - set(g.links)
    if not missing:
        return g
    method = g.method if g.method.endswith("+retained") else g.method + "+retained"
    return DuplicateGraph.of([*g.links, *missing], method)


def refresh_graph(paths: LearningPaths, graph: DuplicateGraph | None = None, *, task: str | None = None) -> DuplicateGraph:
    """Record the :func:`effective_graph` (``graph`` plus every link already recorded) if it differs
    from the latest recorded one, then invalidate every evaluation made under an older graph (new
    events; nothing rewritten). Returns the graph now current."""
    g = effective_graph(paths, graph)
    prev = latest_graph(paths)
    if g.fingerprint != prev.fingerprint or not recorded_graphs(paths):
        added = sorted(set(g.links) - set(prev.links))
        removed = sorted(set(prev.links) - set(g.links))
        append_line(graph_ledger(paths), json.dumps({
            "event": "graph_recorded", "format": GRAPH_FORMAT, "fingerprint": g.fingerprint,
            "previous_fingerprint": prev.fingerprint, "method": g.method, "links": [list(p) for p in g.links],
            "added_links": [list(p) for p in added], "removed_links": [list(p) for p in removed],
            "created_utc": utc_now(), **domain_marker(paths.domain)}, ensure_ascii=False, sort_keys=True))
        log.info("near-duplicate graph %s recorded (+%d / -%d links)", g.fingerprint[:12], len(added), len(removed))
    from .evaluation import invalidate_stale_evaluations

    for t in ([task] if task else ["glyph", "region"]):
        invalidate_stale_evaluations(paths, t, g)
    return g


# --------------------------------------------------------------------------- the resolver


class ExposureResolver:
    """Exposure facts for one domain + task under one graph. Build it once per operation."""

    def __init__(self, paths: LearningPaths, task: str, graph: DuplicateGraph | None = None) -> None:
        from .datasets import acknowledged_exposure, gold_artifacts, used_artifacts
        from .registry import Registry

        check_task(task)
        self.paths, self.task = paths, task
        self.graph = graph if graph is not None else latest_graph(paths)
        self.gold = gold_artifacts(paths, task)
        self.acknowledged = acknowledged_exposure(paths, task)
        self.used = used_artifacts(paths, task)
        by_art, self.unknown_versions = Registry(paths).exposure_by_artifact()
        self.seen_by = by_art                                  # artifact -> [(version_id, kind)]

    @property
    def graph_fingerprint(self) -> str:
        return self.graph.fingerprint

    def gold_closure(self) -> set[str]:
        """Gold artifacts and every artifact linked to one (never SSL-, AL- or training-eligible)."""
        return self.graph.closure(self.gold)

    def artifact_report(self, artifact: str) -> dict[str, Any]:
        """Everything known about an artifact's exposure, over its near-duplicate group."""
        group = self.graph.group(artifact)
        return {
            "artifact": artifact, "group": sorted(group),
            "used": sorted(b for b in group if b in self.used),
            "supervised": sorted({(v, b) for b in group for v, k in self.seen_by.get(b, []) if k != "ssl_encoder"}),
            "ssl": sorted({(v, b) for b in group for v, k in self.seen_by.get(b, []) if k == "ssl_encoder"}),
            "acknowledged": sorted(b for b in group if b in self.acknowledged),
            "gold_linked": sorted(b for b in group - {artifact} if b in self.gold),
        }

    def contaminated_gold(self, exposure: dict[str, Any] | None, gold_ids: Iterable[str]) -> dict[str, str] | None:
        """gold artifact -> why it is NOT clean for a model with ``exposure``; None = exposure unknown
        (then nothing is clean)."""
        from .registry import exposure_problems

        if exposure is None or exposure_problems(exposure):
            return None
        seen = set(exposure["artifact_ids"])
        out: dict[str, str] = {}
        for a in gold_ids:
            group = self.graph.group(a)
            hit = sorted(group & seen)
            if hit:
                out[a] = ("seen by this model" if a in seen else f"near-duplicate of {hit} which this model saw")
            elif group & set(self.acknowledged):
                out[a] = f"acknowledged contamination ({sorted(group & set(self.acknowledged))}); never clean"
        return out

    def training_violations(self, snap: dict[str, Any]) -> list[str]:
        """Train / validation entries whose artifact is gold or linked to gold under the current graph."""
        gc = self.gold_closure()
        bad = sorted({e["artifact_id"] for e in snap["items"] if e["partition"] in ("train", "val")
                      and e["artifact_id"] in gc})
        return [f"{a} is in train / validation but is gold or a near-duplicate of gold under graph "
                f"{self.graph.fingerprint[:12]}" for a in bad]


__all__ = ["EMPTY_GRAPH", "GRAPH_FORMAT", "DuplicateGraph", "ExposureResolver", "compute_graph", "effective_graph",
           "graph_ledger", "graph_with",
           "latest_graph", "recorded_graphs", "refresh_graph"]
