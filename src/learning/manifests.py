"""Integrity manifests for review queues and metadata backups (files that are not append-only ledgers).

**Queues.** Every queue written by :func:`src.learning.active.save_queue` is recorded in the
hash-chained ledger ``queue_manifests.jsonl``: its path, SHA-256, size, creation time, the queue
format, and the fingerprint of what it was built from (the prediction and review ledgers' chain
heads). :func:`verify_queues` reports queue files that are missing, changed, or present without a
manifest. Queues written before manifests existed are reported as unmanifested until a person
adopts them (:func:`adopt_queues`, recorded with who and why, and marked ``adopted`` - hashed at
adoption, NOT at creation, so it attests only that they have not changed since).

**Backups.** :func:`make_backup` copies a directory and writes ``<backup>.manifest.json`` beside it at
creation. :func:`manifest_existing_backup` writes a manifest for an older backup WITHOUT touching it
(marked ``adopted``). :func:`verify_backups` checks every backup against its manifest (and the legacy
``<backup>.sha256`` list where one exists): missing, changed and additional files.

These are SHA-256 hashes, not signatures: they detect accidental or unrecorded change; someone who
rewrites both a file and its manifest is detected only by the hash-chained ledger (queues) or by
version control (backups).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from src.integrity import append_line, build_manifest, read_consistent, verify, verify_manifest

from . import LearningError, LearningPaths, sha256_json, utc_now

BACKUP_SCHEMA = "learning-metadata-backup-1.0.0"


def queue_manifest_path(paths: LearningPaths) -> Path:
    return paths.ledgers / "queue_manifests.jsonl"


def _rows(paths: LearningPaths) -> list[dict[str, Any]]:
    p = queue_manifest_path(paths)
    return [json.loads(x) for x in read_consistent(p)] if p.exists() else []


def ledger_sources(paths: LearningPaths) -> str:
    """The fingerprint of what a queue is built from: the prediction and review ledgers' chain heads."""
    return sha256_json({"predictions": verify(paths.predictions).head, "reviews": verify(paths.reviews).head})


def record_queue(paths: LearningPaths, queue_file: Path, *, schema: str, adopted_by: str | None = None,
                 reason: str | None = None) -> dict[str, Any]:
    m = build_manifest(paths.queues, files=[queue_file], source_fingerprint=ledger_sources(paths), schema=schema,
                       note="adopted: hashed at adoption, not at creation" if adopted_by else "written with the queue")
    row = {"event": "queue_adopted" if adopted_by else "queue_written", "manifest": m, "created_utc": utc_now(),
           **({"by": adopted_by, "reason": reason} if adopted_by else {})}
    append_line(queue_manifest_path(paths), json.dumps(row, ensure_ascii=False, sort_keys=True))
    return row


def _manifested(paths: LearningPaths) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in _rows(paths):
        for f in r["manifest"]["files"]:
            out[f["path"]] = {**f, "event": r["event"]}
    return out


def verify_queues(paths: LearningPaths) -> dict[str, Any]:
    """Queue files vs their manifests: missing, changed, unmanifested (additional)."""
    files = sorted(paths.queues.glob("*.json")) if paths.queues.is_dir() else []
    want = _manifested(paths)
    rows = list(want.values())
    combined = {"manifest_schema": "queue-manifest-ledger", "files": rows}
    # verify_manifest's own-hash check does not apply to a ledger-derived view (the ledger is hash-chained)
    rep = verify_manifest({**combined, "manifest_sha256": None}, paths.queues, files=files)
    rep["problems"] = [x for x in rep["problems"] if not x.startswith("the manifest itself")]
    rep["ok"] = not rep["problems"]
    rep["adopted"] = sorted(k for k, v in want.items() if v["event"] == "queue_adopted")
    rep["unmanifested"] = rep.pop("additional")
    rep["ledger_ok"] = verify(queue_manifest_path(paths)).ok if queue_manifest_path(paths).exists() else None
    return rep


def adopt_queues(paths: LearningPaths, *, by: str, reason: str) -> list[dict[str, Any]]:
    """Record a manifest for every queue file that has none (a person's explicit decision)."""
    from src.governance import policy

    from .reviewers import require_actor

    if policy.is_protected(paths.ledgers):                # a recorded human decision: authenticated administrator
        require_actor(paths, by, "manage_registry")
    if not by.strip() or not reason.strip():
        raise LearningError("adopting queues names who did it and why")
    want = _manifested(paths)
    out = []
    for f in sorted(paths.queues.glob("*.json")) if paths.queues.is_dir() else []:
        if f.name not in want:
            out.append(record_queue(paths, f, schema="learning-queue (adopted)", adopted_by=by.strip(),
                                    reason=reason.strip()))
    return out


# --------------------------------------------------------------------------- backups


def backup_manifest_path(backup_dir: Path) -> Path:
    return backup_dir.with_name(backup_dir.name + ".manifest.json")


def _write_once(p: Path, doc: dict[str, Any]) -> None:
    if p.exists():
        raise LearningError(f"{p} already exists; manifests are never overwritten")
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def make_backup(src: Path, dest: Path, *, source_fingerprint: str | None) -> dict[str, Any]:
    """Copy ``src`` to ``dest`` (which must not exist) and write its manifest at creation."""
    if dest.exists():
        raise LearningError(f"{dest} exists; a backup is never written over")
    shutil.copytree(src, dest)
    m = build_manifest(dest, source_fingerprint=source_fingerprint, schema=BACKUP_SCHEMA,
                       note=f"written at backup creation from {src.as_posix()}")
    _write_once(backup_manifest_path(dest), m)
    return m


def manifest_existing_backup(backup_dir: Path, *, by: str, reason: str) -> dict[str, Any]:
    """Write a manifest beside an older backup, without touching it (``adopted``: attests only that it
    has not changed since now)."""
    if not by.strip() or not reason.strip():
        raise LearningError("adopting a backup names who did it and why")
    m = build_manifest(backup_dir, source_fingerprint=None, schema=BACKUP_SCHEMA,
                       note=f"adopted {utc_now()} by {by.strip()}: hashed after creation, not at creation ({reason.strip()})")
    _write_once(backup_manifest_path(backup_dir), m)
    return m


def _legacy_sha256(backup_dir: Path) -> dict[str, Any] | None:
    """Check a ``<backup>.sha256`` list (``<hash>  <path>`` lines), if present."""
    lst = backup_dir.with_name(backup_dir.name + ".sha256")
    if not lst.exists():
        return None
    import hashlib

    bad, missing, listed = [], [], 0
    for ln in lst.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        h, _, rel = ln.strip().partition(" ")
        rel = rel.strip().lstrip("*")                         # sha256sum text (" ") or binary ("*") mode
        listed += 1
        f = backup_dir / rel
        if not f.is_file():
            missing.append(rel)
        elif hashlib.sha256(f.read_bytes()).hexdigest() != h.strip():
            bad.append(rel)
    return {"listed": listed, "missing": missing, "changed": bad, "ok": not bad and not missing}


def verify_backups(root: Path) -> list[dict[str, Any]]:
    """Every backup directory under ``root`` against its manifest (read-only)."""
    out = []
    for d in sorted(x for x in root.iterdir() if x.is_dir() and not x.name.startswith("_")) if root.is_dir() else []:
        mp = backup_manifest_path(d)
        row: dict[str, Any] = {"backup": d.name, "legacy_sha256": _legacy_sha256(d)}
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            row |= {"manifest": mp.name, "adopted": str(m.get("note", "")).startswith("adopted"),
                    **verify_manifest(m, d)}
        else:
            row |= {"manifest": None, "ok": False, "problems": ["no manifest"]}
        out.append(row)
    return out


__all__ = ["BACKUP_SCHEMA", "adopt_queues", "backup_manifest_path", "ledger_sources", "make_backup",
           "manifest_existing_backup", "queue_manifest_path", "record_queue", "verify_backups", "verify_queues"]
