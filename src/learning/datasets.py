"""Versioned training datasets, the frozen gold test set, artifact-level partitions and replay.

A **dataset version** is an immutable JSON snapshot (``ledgers/datasets/<task>_v0001.json``) of
the VERIFIED items only (:mod:`src.learning.labels`), each with its label, the decision that made
it a label, and its partition. Every version names its parent, so what changed between two
models is always answerable. Unverified, disputed and unreadable items are counted, never
included.

**Partitions are artifact-level and inherited.** Every photograph and every item of one physical
artifact (and of any artifact a near-duplicate photograph links to it) lands in one partition. A
snapshot records the partition of EVERY artifact it knows (``assignments``); the next snapshot
inherits them. Only artifacts never assigned before are placed afresh (joining their linked group's
partition, else a stable hash of the group key). A new near-duplicate link that joins artifacts in
different partitions, or a link that would pull a train / validation artifact into the gold group,
is a :class:`PartitionConflict`: nothing is moved silently. A person resolves it with a reviewed
partition migration (:func:`record_partition_migration`), which the next snapshot applies and
records. Gold artifacts never leave ``gold_test``.

**The gold test set** is cumulative and frozen in its own hash-chained ledger by named people. Each
freeze ADDS artifacts; the gold set is the union of every freeze, so it can never shrink and the
original freeze records stay as they were. A freeze is refused for an unknown artifact, an artifact
with a missing or altered photograph, an artifact that any dataset version put in train or
validation, an artifact any registered model or encoder has seen (its exposure manifest), and an
artifact linked by a near-duplicate photograph to a used, exposed or already-gold artifact.

**Pseudo-labels** (if ever explored) go to a separate quarantine snapshot kind and can never be
merged into a verified version (:func:`build_snapshot` reads only verified statuses).
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from src.integrity import IntegrityError, append_line, read_consistent

from . import LearningError, LearningPaths, check_task, domain_marker, sha256_json, utc_now, write_json_once
from .labels import ItemStatus

log = logging.getLogger(__name__)

SNAPSHOT_FORMAT = "learning-dataset-1.2.0"
LEGACY_SNAPSHOT_FORMATS = ("learning-dataset-1.0.0",)
#: Verifiable formats that predate reviewer-registry provenance (cannot be trained on in research).
PRE_PROVENANCE_FORMATS = ("learning-dataset-1.1.0",)
PARTITIONS = ("train", "val", "gold_test")
DEFAULT_VAL_FRACTION = 0.2
DEFAULT_SEED = 20261215

#: artifact_id -> its registered photographs: [{"image_id", "path", "sha256"}]
ArtifactIndex = dict[str, list[dict[str, Any]]]


class PartitionConflict(LearningError):
    """Assigning partitions would move an artifact or split a linked group; needs a reviewed migration."""

    def __init__(self, conflicts: list[str]) -> None:
        self.conflicts = conflicts
        super().__init__("partition conflict (nothing was moved; record a reviewed partition migration with "
                         "python -m src.learning partition-migrate):\n  - " + "\n  - ".join(conflicts))


def _ledger_rows(p: Path) -> list[dict[str, Any]]:
    """Records read under the ledger lock, after recovery, only if the file verifies."""
    if not p.exists():
        return []
    try:
        return [json.loads(x) for x in read_consistent(p)]
    except IntegrityError as exc:
        raise LearningError(str(exc)) from exc


# --------------------------------------------------------------------------- #
# Artifact index and near-duplicate links (validation of gold freezes)
# --------------------------------------------------------------------------- #


def research_artifact_index() -> ArtifactIndex:
    from src.dataset.schema import RESEARCH_DATA_ROOT

    from .items import research_records

    out: ArtifactIndex = defaultdict(list)
    for r in research_records().values():
        out[r["artifact_id"]].append({"image_id": r["image_id"], "path": str(RESEARCH_DATA_ROOT / r["image_path"]),
                                      "sha256": r["image_sha256"]})
    return dict(out)


def synthetic_artifact_index() -> ArtifactIndex:
    from .catalog import synthetic_source

    src = synthetic_source()
    return {a: [{"image_id": i, "path": pth, "sha256": sha} for i, pth, sha in imgs] for a, imgs in src.images.items()}


def artifact_links(index: ArtifactIndex) -> list[tuple[str, str]]:
    """Artifact pairs joined by near-duplicate photographs over EVERY registered image (dHash guard)."""
    from src.dataset.near_duplicates import exceptions, find_near_duplicates

    images = [(i["image_id"], a, Path(i["path"])) for a, imgs in sorted(index.items()) for i in imgs
              if Path(i["path"]).is_file()]
    if len(images) < 2:
        return []
    pairs, _ = find_near_duplicates(images, allowed=exceptions())
    return sorted({(p.artifact_a, p.artifact_b) for p in pairs})


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Gold test set (cumulative)
# --------------------------------------------------------------------------- #


def gold_entries(paths: LearningPaths) -> list[dict[str, Any]]:
    return _ledger_rows(paths.gold_test)


def gold_artifacts(paths: LearningPaths, task: str) -> set[str]:
    """The cumulative gold set: the union of every freeze of ``task`` (it never shrinks)."""
    check_task(task)
    out: set[str] = set()
    for e in gold_entries(paths):
        if e["task"] == task:
            out |= set(e.get("artifact_ids", [])) | set(e.get("added_artifact_ids", []))
    return out


def current_gold(paths: LearningPaths, task: str) -> dict[str, Any] | None:
    """The cumulative gold set of ``task`` with its freeze history (None before the first freeze)."""
    check_task(task)
    rows = [e for e in gold_entries(paths) if e["task"] == task]
    if not rows:
        return None
    ids = sorted(gold_artifacts(paths, task))
    return {"entry_id": rows[-1]["entry_id"], "entry_ids": [e["entry_id"] for e in rows], "task": task,
            "artifact_ids": ids, "fingerprint": sha256_json(ids), "frozen_by": rows[-1]["frozen_by"],
            "freezes": len(rows), "created_utc": rows[-1]["created_utc"]}


def acknowledged_exposure(paths: LearningPaths, task: str) -> dict[str, list[str]]:
    """Gold artifacts frozen with an acknowledged encoder exposure -> the encoders that saw them.
    They are never part of a clean gold-test result."""
    out: dict[str, set[str]] = defaultdict(set)
    for e in gold_entries(paths):
        if e["task"] == task:
            for a, encs in (e.get("encoder_exposed_acknowledged") or {}).items():
                out[a] |= set(encs)
    return {a: sorted(v) for a, v in out.items()}


def trained_artifacts(paths: LearningPaths, task: str) -> set[str]:
    """Artifacts any dataset version put in the TRAIN partition."""
    return used_artifacts(paths, task, partitions=("train",))


def used_artifacts(paths: LearningPaths, task: str, partitions: tuple[str, ...] = ("train", "val")) -> set[str]:
    """Artifacts whose verified items any dataset version put in ``partitions`` (validation counts:
    it selects models and fits calibration). An artifact merely *assigned* a partition, with no item
    in it, has not been used."""
    out: set[str] = set()
    for snap in list_snapshots(paths, task):
        out |= {e["artifact_id"] for e in snap["items"] if e["partition"] in partitions}
    return out


def freeze_gold_test(paths: LearningPaths, task: str, artifact_ids: Iterable[str], *, frozen_by: str,
                     reason: str, source: str = "human_selection", index: ArtifactIndex | None = None,
                     links: Iterable[tuple[str, str]] | None = None, verify_files: bool = True,
                     commit: bool = True, acknowledge_encoder_exposure: bool = False) -> dict[str, Any]:
    """ADD artifacts to the cumulative gold set of ``task`` (validated; see the module docstring).

    ``index`` / ``links`` default to the domain's registered artifacts and (research) the
    near-duplicate links over every registered photograph. Research freezes need a registered
    reviewer with ``freeze_gold``. ``commit=False`` runs every check and returns the entry unwritten.

    Exposure is judged over the artifact's near-duplicate group (transitive links). An artifact whose
    group a SUPERVISED model (recogniser, region scorer) trained or validated on is always refused. An
    artifact whose group only a self-supervised ENCODER saw (unlabelled pixels) is refused too, unless
    ``acknowledge_encoder_exposure``; the entry then records which encoders saw it and through which
    artifacts, and the artifact is permanently outside the CLEAN gold result of every model
    (:func:`acknowledged_exposure`, :func:`src.learning.incremental.evaluate_gold`). Acknowledgement
    admits it to the gold partition; it never makes it clean, and nothing is declared unseen."""
    from .reviewers import require_actor

    check_task(task)
    if not frozen_by.strip() or not reason.strip():
        raise LearningError("freezing a gold test set names who froze it and why")
    require_actor(paths, frozen_by, "freeze_gold")
    ids = sorted({a.strip() for a in artifact_ids if a.strip()})
    if not ids:
        raise LearningError("a gold test set names at least one artifact")
    if index is None:
        index = research_artifact_index() if paths.domain == "research" else synthetic_artifact_index()
    from .exposure import DuplicateGraph, ExposureResolver, effective_graph, refresh_graph

    # supplied / computed links PLUS every link already recorded (the recorded graph never loses a link)
    graph = effective_graph(paths, DuplicateGraph.of(links, "supplied") if links is not None else None)
    links = list(graph.links)
    resolver = ExposureResolver(paths, task, graph)       # the one exposure authority (src/learning/exposure.py)
    gold = resolver.gold
    used = resolver.used
    exposed = set(resolver.seen_by)
    unknown_exposure = resolver.unknown_versions
    encoder_exposed: dict[str, list[str]] = {}
    encoder_exposure_via: dict[str, dict[str, list[str]]] = {}
    problems: list[str] = []
    if unknown_exposure:
        problems.append(f"the data exposure of {unknown_exposure} is not recorded, so no artifact can be certified "
                        "unseen (python -m src.learning record-provenance)")
    already = [a for a in ids if a in gold]
    new = [a for a in ids if a not in gold]
    for a in new:
        if a not in index:
            problems.append(f"{a}: unknown artifact id (not a registered {paths.domain} artifact)")
            continue
        for img in index[a]:
            pth = Path(img["path"])
            if not pth.is_file():
                problems.append(f"{a}: photograph {img['image_id']} is missing")
            elif verify_files and _sha256_file(pth) != img["sha256"]:
                problems.append(f"{a}: photograph {img['image_id']} does not match its recorded SHA-256")
        # Exposure is judged over the artifact's whole near-duplicate group (transitive links): a model or
        # encoder that saw a near-duplicate photograph has, for evaluation purposes, seen this artifact.
        rep = resolver.artifact_report(a)
        linked = [b for b in rep["group"] if b != a]
        if a in used:
            problems.append(f"{a}: a dataset version already used it for training or validation")
        used_linked = [b for b in rep["used"] if b != a]
        if used_linked:
            problems.append(f"{a}: linked by near-duplicate photographs to {used_linked}, which a dataset version used "
                            "for training or validation")
        sup = [tuple(x) for x in rep["supervised"]]
        enc = [tuple(x) for x in rep["ssl"]]
        if sup:
            problems.append(f"{a}: supervised model(s) {sorted({v for v, _ in sup})} have already seen it"
                            + (f" or its near-duplicate(s) {sorted({b for _, b in sup if b != a})}"
                               if any(b != a for _, b in sup) else "") + " (exposure manifest)")
        if enc and not acknowledge_encoder_exposure:
            via = sorted({b for _, b in enc if b != a})
            problems.append(f"{a}: self-supervised encoder(s) {sorted({v for v, _ in enc})} have already seen it"
                            + (f" (through near-duplicate(s) {via})" if via else "") + " (unlabelled pixels). Freezing "
                            "it needs an explicit acknowledgement (--acknowledge-encoder-exposure); it then stays in "
                            "the gold set but is NEVER part of the clean gold result")
        elif enc:
            encoder_exposed[a] = sorted({v for v, _ in enc})
            encoder_exposure_via[a] = {v: sorted({b for w, b in enc if w == v}) for v in encoder_exposed[a]}
        g_linked = [b for b in linked if b in gold]
        if g_linked:
            problems.append(f"{a}: linked by near-duplicate photographs to gold artifact(s) {g_linked}; it is already "
                            "held out with them (its items fall in gold_test) and is not frozen separately")
    if not new and not problems:
        problems.append(f"every named artifact is already gold ({already}); nothing to add")
    if problems:
        raise LearningError("refusing to freeze the gold test set:\n  - " + "\n  - ".join(problems))
    rows = [e for e in gold_entries(paths) if e["task"] == task]
    prev_ids = sorted(gold)
    cumulative = sorted(gold | set(new))
    entry = {"entry_id": f"gold_{task}_{len(rows) + 1:03d}", "task": task, "added_artifact_ids": new,
             "already_gold": already, "artifact_ids": cumulative, "fingerprint": sha256_json(cumulative),
             "previous_fingerprint": sha256_json(prev_ids) if prev_ids else None, "frozen_by": frozen_by.strip(),
             "reason": reason.strip(), "source": source, "created_utc": utc_now(),
             "encoder_exposed_acknowledged": encoder_exposed,
             "encoder_exposure_via": encoder_exposure_via,
             "checks": {"known_artifacts": len(index), "near_duplicate_links": len(links),
                        "used_artifacts": len(used), "exposed_artifacts": len(exposed)},
             **domain_marker(paths.domain)}
    entry["graph_fingerprint"] = graph.fingerprint
    if not commit:
        return {**entry, "dry_run": True}
    refresh_graph(paths, graph, task=task)          # the freeze's graph becomes the recorded current graph
    append_line(paths.gold_test, json.dumps(entry, ensure_ascii=False, sort_keys=True))
    log.info("gold test %s: +%d artifacts (%d total) by %s", entry["entry_id"], len(new), len(cumulative), frozen_by)
    return entry


# --------------------------------------------------------------------------- #
# Partition migrations (reviewed, recorded)
# --------------------------------------------------------------------------- #


def partition_migrations_path(paths: LearningPaths) -> Path:
    return paths.ledgers / "partition_migrations.jsonl"


def partition_migrations(paths: LearningPaths, task: str | None = None) -> list[dict[str, Any]]:
    rows = _ledger_rows(partition_migrations_path(paths))
    return [r for r in rows if task is None or r["task"] == task]


def record_partition_migration(paths: LearningPaths, task: str, artifact_ids: Iterable[str], to: str, *, by: str,
                               reason: str) -> dict[str, Any]:
    """A reviewed decision to move artifacts to partition ``to`` in the NEXT dataset version.
    Gold artifacts never leave gold_test; research needs ``migrate_partition``."""
    from .reviewers import require_actor

    check_task(task)
    if to not in PARTITIONS:
        raise LearningError(f"unknown partition {to!r}; use one of {PARTITIONS}")
    if not by.strip() or not reason.strip():
        raise LearningError("a partition migration names who decided it and why")
    require_actor(paths, by, "migrate_partition")
    ids = sorted({a.strip() for a in artifact_ids if a.strip()})
    if not ids:
        raise LearningError("a partition migration names at least one artifact")
    gold = gold_artifacts(paths, task)
    if to != "gold_test" and set(ids) & gold:
        raise LearningError(f"gold artifacts never leave gold_test: {sorted(set(ids) & gold)}")
    rec = {"migration_id": f"pm_{task}_{len(partition_migrations(paths, task)) + 1:04d}", "task": task,
           "artifact_ids": ids, "to": to, "by": by.strip(), "reason": reason.strip(), "created_utc": utc_now(),
           **domain_marker(paths.domain)}
    append_line(partition_migrations_path(paths), json.dumps(rec, ensure_ascii=False, sort_keys=True))
    return rec


# --------------------------------------------------------------------------- #
# Partitions
# --------------------------------------------------------------------------- #


def _stable_fraction(seed: int, key: str) -> float:
    h = hashlib.sha256(f"{seed}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def artifact_groups(items: Iterable[Any], *, group_by: str = "artifact",
                    links: Iterable[tuple[str, str]] = (), extra_artifacts: Iterable[str] = ()) -> dict[str, str]:
    """artifact_id -> group key. ``links`` (artifact pairs, e.g. near-duplicate photographs) join
    groups; ``group_by="site"`` groups by the item's site."""
    if group_by not in ("artifact", "site"):
        raise LearningError("group_by is 'artifact' or 'site'")
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    site_of: dict[str, str] = {}
    for it in items:
        find(it.artifact_id)
        site_of.setdefault(it.artifact_id, it.site)
    for a in extra_artifacts:
        find(a)
    for a, b in links:
        if a in parent or b in parent:
            union(a, b)
    if group_by == "site":
        first: dict[str, str] = {}
        for a, s in sorted(site_of.items()):
            if s in first:
                union(a, first[s])
            else:
                first[s] = a
    return {a: find(a) for a in parent}


def assign_partitions(items: Iterable[Any], *, gold: set[str], val_fraction: float = DEFAULT_VAL_FRACTION,
                      seed: int = DEFAULT_SEED, group_by: str = "artifact", links: Iterable[tuple[str, str]] = (),
                      override: dict[str, str] | None = None, inherited: dict[str, str] | None = None,
                      migrations: dict[str, str] | None = None, used: set[str] | None = None) -> dict[str, str]:
    """artifact_id -> train | val | gold_test.

    ``inherited`` (the parent snapshot's assignments) wins for every artifact it names, except where
    ``migrations`` (reviewed: artifact -> partition) says otherwise. Fresh groups take the override
    (synthetic split manifest) or a stable hash. Raises :class:`PartitionConflict` instead of moving
    an inherited artifact, splitting a linked group across partitions, or pulling a train /
    validation artifact into gold through a link.

    ``used`` (artifacts whose items a dataset version trained or validated on) makes an inherited
    assignment binding; an inherited artifact that was never used may follow its group (e.g. into a
    newly frozen gold set). ``used=None`` treats every inherited assignment as binding."""
    items = list(items)
    inherited = dict(inherited or {})
    migrations = dict(migrations or {})
    links = list(links)
    groups = artifact_groups(items, group_by=group_by, links=links, extra_artifacts=list(inherited) + list(gold & {
        a for pair in links for a in pair}))
    members: dict[str, set[str]] = defaultdict(set)
    for a, g in groups.items():
        members[g].add(a)
    gold_groups = {groups[a] for a in gold if a in groups}
    conflicts: list[str] = []
    out: dict[str, str] = {}
    for g, arts in sorted(members.items()):
        fixed = {a: migrations.get(a, inherited.get(a, "")) for a in arts
                 if a in migrations or (a in inherited and (used is None or a in used))}
        soft = {a: inherited[a] for a in arts if a in inherited and a not in fixed and inherited[a] != "gold_test"}
        if g in gold_groups:
            for a, p in sorted(fixed.items()):
                if p != "gold_test":
                    conflicts.append(f"{a} is in {p} but is linked to gold artifact(s) "
                                     f"{sorted(x for x in arts if x in gold)}: moving it into gold_test needs a reviewed "
                                     "migration (and models that saw it lose a clean gold evaluation on it)")
            for a in arts:
                out[a] = "gold_test"
            continue
        values = set(fixed.values())
        if len(values) > 1:
            conflicts.append(f"near-duplicate / site group {sorted(arts)} spans partitions {fixed}; a reviewed migration "
                             "must put the group in one partition")
            continue
        if values:
            target = values.pop()
        elif soft:
            target = soft[min(soft)]
        elif override and any(a in override for a in arts):
            ov = {override[a] for a in arts if a in override}
            if len(ov) > 1:
                conflicts.append(f"group {sorted(arts)} straddles override partitions {sorted(ov)}")
                continue
            target = ov.pop()
        else:
            target = "val" if _stable_fraction(seed, g) < val_fraction else "train"
        if target == "gold_test":
            conflicts.append(f"{sorted(arts)}: not in the frozen gold set, so they cannot be gold_test")
            continue
        for a in arts:
            out[a] = target
    if conflicts:
        raise PartitionConflict(conflicts)
    return out


# --------------------------------------------------------------------------- #
# Snapshots
# --------------------------------------------------------------------------- #


def snapshot_path(paths: LearningPaths, task: str, version: int) -> Path:
    return paths.datasets / f"{task}_v{version:04d}.json"


def list_snapshots(paths: LearningPaths, task: str) -> list[dict[str, Any]]:
    check_task(task)
    if not paths.datasets.exists():
        return []
    out = []
    for p in sorted(paths.datasets.glob(f"{task}_v*.json")):
        snap = json.loads(p.read_text(encoding="utf-8"))
        problems = verify_snapshot(snap)
        if problems:
            raise LearningError(f"{p.name} does not verify: {problems[:3]}")
        out.append(snap)
    return out


def latest_snapshot(paths: LearningPaths, task: str) -> dict[str, Any] | None:
    snaps = list_snapshots(paths, task)
    return snaps[-1] if snaps else None


def load_snapshot(paths: LearningPaths, task: str, version: int | None = None) -> dict[str, Any]:
    snaps = list_snapshots(paths, task)
    if not snaps:
        raise LearningError(f"no {task} dataset version exists in {paths.datasets}")
    if version is None:
        return snaps[-1]
    for s in snaps:
        if s["version"] == version:
            return s
    raise LearningError(f"{task} dataset version {version} does not exist")


def _fingerprint_legacy(entries: list[dict[str, Any]], classes: list[str], gold_fp: str | None) -> str:
    core = [[e["item_id"], e["label"], e["partition"], e["image_sha256"]] for e in sorted(entries, key=lambda e: e["item_id"])]
    return sha256_json({"entries": core, "classes": classes, "gold": gold_fp})


def _fingerprint(snap: dict[str, Any]) -> str:
    """Covers every field a training run reads: entries (ids, labels, partitions, artifacts, images,
    regions), classes, assignments, settings, gold, parent and applied migrations."""
    core = [[e["item_id"], e["artifact_id"], e["image_id"], e["image_sha256"], e["label"], e["partition"],
             [round(float(e["region"][k]), 6) for k in ("x", "y", "width", "height")]]
            for e in sorted(snap["items"], key=lambda e: e["item_id"])]
    doc = {"format": snap["format"], "task": snap["task"], "domain": snap.get("domain"),
           "version": snap["version"], "parent_version": snap["parent_version"],
           "parent_fingerprint": snap["parent_fingerprint"], "entries": core, "classes": snap["classes"],
           "assignments": snap["assignments"], "settings": snap["settings"],
           "gold": (snap.get("gold_test") or {}).get("fingerprint"),
           "applied_migrations": snap.get("applied_migrations", [])}
    if snap["format"] not in PRE_PROVENANCE_FORMATS:          # 1.2.0+: the reviewer provenance is covered too
        doc["reviewer_provenance"] = snap.get("reviewer_provenance")
    return sha256_json(doc)


def reviewer_provenance(paths: LearningPaths, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Research: which reviewer-registry state authorised the labels of ``entries`` - the registry's
    chain head and event count now, and for every label decision its decision-time authorisation
    record (stamped by the review ledger). What is NOT established is said explicitly."""
    if paths.domain != "research":
        return None
    from src.integrity import GENESIS, verify

    from .ledger import ReviewLedger
    from .reviewers import QUALIFICATION_STATUS, ReviewerRegistry

    reg = ReviewerRegistry(paths)
    evs = reg.events()
    revs = {r["review_id"]: r for r in ReviewLedger(paths).all()}
    decisions: dict[str, Any] = {}
    for e in entries:
        for src in e.get("label_source", []):
            if src.startswith("annotation:"):
                decisions[src] = {"source": "expert_annotation_record", "authorization": None}
                continue
            r = revs.get(src)
            decisions[src] = ({"source": "review", "reviewer_id": r["reviewer"]["reviewer_id"], "decision": r["decision"],
                               "authorization": r.get("authorization")} if r else {"source": "missing"})
    return {"registry_fingerprint": verify(reg.path).head if evs else GENESIS, "registry_events": len(evs),
            "identity": "selected_unauthenticated", "qualification_status": QUALIFICATION_STATUS,
            "decisions": dict(sorted(decisions.items()))}


def verify_reviewer_provenance(paths: LearningPaths, snap: dict[str, Any]) -> list[str]:
    """Research: re-establish, from the reviewer registry's history, the authority every label decision
    in ``snap`` had WHEN IT WAS MADE (empty = every label is backed by reproducible provenance). A later
    role change or deactivation does not change the answer; a missing or inconsistent record does."""
    if paths.domain != "research":
        return []
    if snap.get("format") in (*LEGACY_SNAPSHOT_FORMATS, *PRE_PROVENANCE_FORMATS):
        return [f"dataset v{snap.get('version')} ({snap.get('format')}) predates reviewer-registry provenance; build a "
                "new dataset version"]
    from .reviewers import ReviewerRegistry

    reg = ReviewerRegistry(paths)
    prov = snap.get("reviewer_provenance") or {}
    p: list[str] = []
    if reg.chain_at(int(prov.get("registry_events", -1))) != prov.get("registry_fingerprint"):
        p.append("the reviewer registry's history does not contain the state this snapshot recorded")
    dec = prov.get("decisions") or {}
    replays: dict[int, Any] = {}
    for e in snap["items"]:
        for src in e.get("label_source", []):
            d = dec.get(src)
            if d is None or d.get("source") == "missing":
                p.append(f"{e['item_id']}: label decision {src} has no recorded provenance")
                continue
            if d.get("source") == "expert_annotation_record":
                continue
            a = d.get("authorization")
            if not a:
                p.append(f"{e['item_id']}: review {src} has no reviewer-registry provenance (decision-time authority "
                         "unknown); it cannot make clean training data")
                continue
            n = int(a.get("registry_events", -1))
            if reg.chain_at(n) != a.get("registry_fingerprint"):
                p.append(f"{e['item_id']}: review {src} cites a registry state that its history does not contain")
                continue
            st = replays.setdefault(n, reg.state_at(n))
            r = st.get(str(a.get("reviewer_id")))
            if r is None or r.role != a.get("role") or list(r.permissions) != list(a.get("permissions") or []) \
                    or not r.active:
                p.append(f"{e['item_id']}: review {src}: the registry as it was then does not give "
                         f"{a.get('reviewer_id')} the recorded role / permissions")
    return sorted(set(p))


def build_snapshot(paths: LearningPaths, task: str, items: dict[str, Any], status: dict[str, ItemStatus], *,
                   val_fraction: float = DEFAULT_VAL_FRACTION, seed: int = DEFAULT_SEED, group_by: str = "artifact",
                   links: Iterable[tuple[str, str]] = (), override: dict[str, str] | None = None,
                   note: str = "") -> dict[str, Any]:
    """A dataset version of the verified ``task`` items (not yet written: see :func:`save_snapshot`).
    Raises :class:`PartitionConflict` rather than moving an artifact the parent already placed."""
    check_task(task)
    task_items = {i: it for i, it in items.items() if it.task == task}
    for iid, it in task_items.items():
        if it.domain != paths.domain:
            raise LearningError(f"{iid} is a {it.domain} item; this is the {paths.domain} learning store")
    gold = current_gold(paths, task)
    gold_ids = set(gold["artifact_ids"]) if gold else set()
    prev = latest_snapshot(paths, task)
    inherited = dict((prev or {}).get("assignments") or {})
    if prev and not inherited:   # a legacy (1.0.0) parent: inherit what its entries say
        inherited = {e["artifact_id"]: e["partition"] for e in prev["items"]}
    applied_before = {m for s in list_snapshots(paths, task) for m in s.get("applied_migrations", [])}
    pending = [m for m in partition_migrations(paths, task) if m["migration_id"] not in applied_before]
    migrations = {a: m["to"] for m in pending for a in m["artifact_ids"]}
    part = assign_partitions(task_items.values(), gold=gold_ids, val_fraction=val_fraction, seed=seed,
                             group_by=group_by, links=links, override=override, inherited=inherited,
                             migrations=migrations, used=used_artifacts(paths, task))
    assignments = {**inherited, **part}
    used_before = used_artifacts(paths, task)
    changes = [{"artifact_id": a, "from": inherited[a], "to": assignments[a],
                "migration_ids": [m["migration_id"] for m in pending if a in m["artifact_ids"]],
                "unused": a not in used_before}
               for a in sorted(inherited) if assignments.get(a) != inherited[a]]
    entries: list[dict[str, Any]] = []
    excluded: defaultdict[str, int] = defaultdict(int)
    for iid, it in sorted(task_items.items()):
        st = status.get(iid)
        if st is None or not st.verified or st.label is None:
            excluded["awaiting_expert" if st and st.state in ("accepted", "corrected") else (st.state if st else "unreviewed")] += 1
            continue
        entries.append({"item_id": iid, "artifact_id": it.artifact_id, "image_id": it.image_id,
                        "image_sha256": it.image_sha256, "site": it.site, "label": st.label,
                        "region": st.region or dict(it.region), "label_source": st.label_source,
                        "partition": assignments[it.artifact_id]})
    classes = sorted({e["label"] for e in entries})
    counts: dict[str, defaultdict[str, int]] = {p: defaultdict(int) for p in PARTITIONS}
    for e in entries:
        counts[e["partition"]][e["label"]] += 1
    snap: dict[str, Any] = {
        "format": SNAPSHOT_FORMAT, "task": task, **domain_marker(paths.domain),
        "version": (prev["version"] + 1) if prev else 1,
        "parent_version": prev["version"] if prev else None,
        "parent_fingerprint": prev["fingerprint"] if prev else None,
        "created_utc": utc_now(), "note": note,
        "settings": {"val_fraction": val_fraction, "seed": seed, "group_by": group_by,
                     "partition_source": "override" if override else "stable_hash",
                     "inherited_from_parent": len(inherited), "near_duplicate_links": len(list(links))},
        "gold_test": {"entry_id": gold["entry_id"], "entry_ids": gold["entry_ids"], "fingerprint": gold["fingerprint"]}
        if gold else None,
        "assignments": dict(sorted(assignments.items())),
        "applied_migrations": [m["migration_id"] for m in pending],
        "partition_changes": changes,
        "classes": classes,
        "counts": {p: dict(sorted(c.items())) for p, c in counts.items()},
        "artifacts": {p: len({e["artifact_id"] for e in entries if e["partition"] == p}) for p in PARTITIONS},
        "excluded": dict(sorted(excluded.items())),
        "items": entries,
    }
    snap["reviewer_provenance"] = reviewer_provenance(paths, entries)
    snap["fingerprint"] = _fingerprint(snap)
    return snap


def verify_snapshot(snap: dict[str, Any]) -> list[str]:
    """Structural checks: format, fingerprint, one partition per artifact, entries match assignments,
    labels in classes, no unreviewed partition change."""
    p: list[str] = []
    fmt = snap.get("format")
    if fmt in LEGACY_SNAPSHOT_FORMATS:
        gold_fp = (snap.get("gold_test") or {}).get("fingerprint")
        if _fingerprint_legacy(snap["items"], snap["classes"], gold_fp) != snap["fingerprint"]:
            p.append("fingerprint does not match the items (edited after it was written)")
    elif fmt == SNAPSHOT_FORMAT or fmt in PRE_PROVENANCE_FORMATS:
        if _fingerprint(snap) != snap["fingerprint"]:
            p.append("fingerprint does not match the snapshot (edited after it was written)")
        for e in snap["items"]:
            if snap["assignments"].get(e["artifact_id"]) != e["partition"]:
                p.append(f"{e['item_id']}: partition differs from the artifact's assignment")
        for c in snap.get("partition_changes", []):
            if not c.get("migration_ids") and not c.get("unused") and c["to"] != "gold_test":
                p.append(f"{c['artifact_id']}: moved {c['from']} -> {c['to']} without a reviewed migration")
    else:
        return [f"format is not {SNAPSHOT_FORMAT}"]
    where: dict[str, set[str]] = defaultdict(set)
    for e in snap["items"]:
        where[e["artifact_id"]].add(e["partition"])
        if e["partition"] not in PARTITIONS:
            p.append(f"{e['item_id']}: unknown partition {e['partition']}")
        if e["label"] not in snap["classes"]:
            p.append(f"{e['item_id']}: label not in classes")
    leaks = sorted(a for a, ps in where.items() if len(ps) > 1)
    if leaks:
        p.append(f"artifact(s) in more than one partition (leakage): {leaks[:5]}")
    return p


def save_snapshot(paths: LearningPaths, snap: dict[str, Any]) -> tuple[Path, bool]:
    """Write a new version unless its content equals the latest. Returns (path, created)."""
    problems = verify_snapshot(snap)
    if problems:
        raise LearningError(f"refusing to save an invalid dataset version: {problems}")
    prev = latest_snapshot(paths, snap["task"])
    if prev and same_content(prev, snap):
        return snapshot_path(paths, snap["task"], prev["version"]), False
    path = write_json_once(snapshot_path(paths, snap["task"], snap["version"]), snap)
    log.info("dataset %s v%d written: %d items (%s)", snap["task"], snap["version"], len(snap["items"]), path.name)
    return path, True


def same_content(a: dict[str, Any], b: dict[str, Any]) -> bool:
    """Two snapshots hold the same data (entries, classes, assignments, gold) - version fields aside."""
    def key(s: dict[str, Any]) -> str:
        core = sorted([e["item_id"], e["label"], e["partition"], e["image_sha256"]] for e in s["items"])
        return sha256_json({"entries": core, "classes": s["classes"], "assignments": s.get("assignments"),
                            "gold": (s.get("gold_test") or {}).get("fingerprint")})
    return key(a) == key(b)


def entries(snap: dict[str, Any], partition: str) -> list[dict[str, Any]]:
    return [e for e in snap["items"] if e["partition"] == partition]


def new_entries(prev: dict[str, Any] | None, snap: dict[str, Any], partition: str = "train") -> list[dict[str, Any]]:
    """Entries of ``snap`` that ``prev`` did not train on (new or relabelled)."""
    if prev is None:
        return entries(snap, partition)
    old = {(e["item_id"], e["label"]) for e in prev["items"]}
    return [e for e in entries(snap, partition) if (e["item_id"], e["label"]) not in old]


# --------------------------------------------------------------------------- #
# Replay
# --------------------------------------------------------------------------- #


def replay_buffer(pool: list[dict[str, Any]], size: int, *, seed: int = DEFAULT_SEED,
                  per_artifact_cap: int | None = None) -> list[dict[str, Any]]:
    """A class-balanced, artifact-aware sample of previously verified training entries.

    Classes are visited round-robin (rare classes are not crowded out); within a class, artifacts
    are interleaved so one heavily photographed artifact cannot dominate; ``per_artifact_cap``
    bounds any single artifact's share. Deterministic for a given seed."""
    if size <= 0 or not pool:
        return []
    rng = random.Random(seed)
    by_class: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for e in sorted(pool, key=lambda e: e["item_id"]):
        by_class[e["label"]][e["artifact_id"]].append(e)
    queues: dict[str, list[dict[str, Any]]] = {}
    for label, arts in sorted(by_class.items()):
        for lst in arts.values():
            rng.shuffle(lst)
        order = sorted(arts)
        rng.shuffle(order)
        q, depth = [], 0
        while any(depth < len(arts[a]) for a in order):
            q += [arts[a][depth] for a in order if depth < len(arts[a])]
            depth += 1
        queues[label] = q
    out: list[dict[str, Any]] = []
    per_art: dict[str, int] = defaultdict(int)
    labels = sorted(queues)
    while len(out) < size and any(queues.values()):
        for label in labels:
            q = queues[label]
            while q:
                e = q.pop(0)
                if per_artifact_cap is None or per_art[e["artifact_id"]] < per_artifact_cap:
                    out.append(e)
                    per_art[e["artifact_id"]] += 1
                    break
            if len(out) >= size:
                break
    return out


__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_VAL_FRACTION",
    "LEGACY_SNAPSHOT_FORMATS",
    "PARTITIONS",
    "PRE_PROVENANCE_FORMATS",
    "SNAPSHOT_FORMAT",
    "ArtifactIndex",
    "PartitionConflict",
    "acknowledged_exposure",
    "artifact_groups",
    "artifact_links",
    "assign_partitions",
    "build_snapshot",
    "current_gold",
    "entries",
    "freeze_gold_test",
    "gold_artifacts",
    "gold_entries",
    "latest_snapshot",
    "list_snapshots",
    "load_snapshot",
    "new_entries",
    "partition_migrations",
    "partition_migrations_path",
    "record_partition_migration",
    "replay_buffer",
    "research_artifact_index",
    "reviewer_provenance",
    "same_content",
    "save_snapshot",
    "snapshot_path",
    "synthetic_artifact_index",
    "trained_artifacts",
    "used_artifacts",
    "verify_reviewer_provenance",
    "verify_snapshot",
]
