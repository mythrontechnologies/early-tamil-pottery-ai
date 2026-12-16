"""Tamper evidence for the project's append-only JSONL files.

The annotation store, the reference-verification registry and the promotion log hold human
evidence and decisions. They are append-only by design; this module makes that *checkable*.

Every append writes the record line to ``<file>`` and one entry to ``<file>.ledger``::

    {"n": 3, "line_sha256": "...", "chain": sha256(previous chain + line_sha256), "utc": "..."}

``verify(path)`` recomputes the chain over the file and compares it with the ledger. It
detects an edited, deleted, reordered or inserted line, a line appended without the ledger
(e.g. by hand), and a truncated ledger. It cannot stop a determined person who rewrites both
files, but that leaves a different final chain hash, which is recorded in every promotion
audit entry and in git history.

A file that predates the ledger (or was deliberately adopted) is *sealed* explicitly with
``seal(path)`` by a human; nothing seals silently.

Concurrency and interruption: every append holds an exclusive cross-process lock
(``<file>.lock``) and writes a journal (``<file>.pending``) before touching either file. Writers are
therefore serialised, and an append interrupted between the record and its ledger entry is rolled
back (to the journalled sizes and chain head) by the next append - while a line added by hand,
which leaves no journal, is still reported as tampering. Readers that must not see a half-written
append use :func:`read_consistent` (it reads under the same lock).

**Recovery never discards evidence silently.** The journal records the exact bytes the append was
going to write. Before anything is truncated, the unexpected trailing bytes of both files (and the
journal itself) are copied to a recovery artifact directory
``<dir>/_recovery/<file>/<incident id>/`` with their SHA-256 hashes, and an incident is appended to
``<dir>/_recovery/incidents.jsonl`` - a different ledger from the one being repaired - naming the
original sizes, the journal, the time, the action and the outcome:

    preserved   the trailing bytes are exactly (a prefix of) what the journalled append was writing:
                they were saved, verified, and the interrupted append was rolled back
    rejected    the trailing bytes are NOT what the journal says was being written (or the journal is
                corrupt, or the files are shorter than it recorded): they are saved and LEFT IN PLACE,
                and the file is put on a recovery hold (``<file>.recovery_hold``) - every append and
                consistent read is refused until :func:`resolve_recovery_hold` records a named
                person's decision
    restored    (a hold resolution) the bytes were kept in the file by that decision

Recovery is idempotent: the incident id is derived from the journal and the trailing bytes, so a
repeated attempt reuses the same artifact and records nothing twice, and nothing it removes was not
saved first. The hold resolution names a person but cannot authenticate them.

**Machines.** The lock is a local OS file lock: it serialises processes on ONE machine. It does not
protect a ledger in a folder shared between machines (network shares, synced folders), so appends to
a network location are refused unless the caller explicitly accepts single-writer use
(:data:`ALLOW_SHARED_ENV`). Ledger histories that diverged on two machines are compared with
:func:`compare_ledgers` and preserved side by side with :func:`preserve_divergence`; they are never
concatenated (that would break the chain) and never merged automatically.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import platform
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS = "0" * 64
LOCK_TIMEOUT_S = 30.0
JOURNAL_VERSION = 2
RECOVERY_DIR = "_recovery"
#: Set to "1" to accept appending to a ledger on a network / shared location (single writer only).
ALLOW_SHARED_ENV = "TAMIL_POTTERY_ALLOW_SHARED_LEDGER"
MANIFEST_SCHEMA = "integrity-manifest-1.0.0"


class IntegrityError(RuntimeError):
    """An append-only file does not match its ledger."""


def ledger_path(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + ".ledger")


def lock_path(path: Path) -> Path:
    return Path(path).with_name(Path(path).name + ".lock")


def journal_path(path: Path) -> Path:
    """Write-ahead journal of an append in progress; its presence means the append did not finish."""
    return Path(path).with_name(Path(path).name + ".pending")


def hold_path(path: Path) -> Path:
    """Recovery hold: an interrupted append whose bytes could not be interpreted awaits a decision."""
    return Path(path).with_name(Path(path).name + ".recovery_hold")


def recovery_dir(path: Path) -> Path:
    return Path(path).parent / RECOVERY_DIR


def incidents_path(path: Path) -> Path:
    """The incident ledger for every file in ``path``'s directory (never the file being repaired)."""
    return recovery_dir(path) / "incidents.jsonl"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def writer_id() -> str:
    """A non-identifying id of this machine (SHA-256 of the host name), recorded per ledger entry."""
    return _sha(("tamil-pottery-writer:" + platform.node()).encode("utf-8"))[:12]


def _lines(path: Path) -> list[bytes]:
    if not path.exists():
        return []
    # A trailing CR is normalised away: converting line endings (LF <-> CRLF) is not tampering.
    return [ln.rstrip(b"\r") for ln in path.read_bytes().split(b"\n") if ln.strip()]


def _entries(path: Path) -> list[dict[str, Any]]:
    lp = ledger_path(path)
    if not lp.exists():
        return []
    return [json.loads(x) for x in lp.read_text(encoding="utf-8").splitlines() if x.strip()]


def _link(prev: str, line: bytes) -> tuple[str, str]:
    h = hashlib.sha256(line).hexdigest()
    return h, hashlib.sha256((prev + h).encode("ascii")).hexdigest()


def _fsync_append(path: Path, data: bytes) -> None:
    with path.open("ab") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


@dataclass
class IntegrityReport:
    path: str
    lines: int
    ledger_entries: int
    sealed: bool
    head: str
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def status(self) -> str:
        if not self.lines and not self.ledger_entries:
            return "EMPTY"
        return "INTACT" if self.ok else "TAMPERED_OR_UNSEALED"


def verify(path: Path | str) -> IntegrityReport:
    """Recompute the chain and compare it with the ledger (read-only). A pending journal (an append
    that was interrupted) is reported; the next append, or :func:`recover_interrupted`, rolls it back."""
    path = Path(path)
    rep = _verify_files(path)
    if hold_path(path).exists():
        rep.problems.append(f"{path.name}: on a recovery hold (an interrupted append left bytes that could not be "
                            "interpreted; preserved under _recovery/); resolve_recovery_hold() records the decision")
    elif journal_path(path).exists():
        rep.problems.append(f"{path.name}: an append was interrupted (journal present); it is rolled back by the "
                            "next append or by recover_interrupted()")
    return rep


def _verify_files(path: Path) -> IntegrityReport:
    lines, entries = _lines(path), _entries(path)
    rep = IntegrityReport(path.as_posix(), len(lines), len(entries), bool(entries), GENESIS)
    if lines and not entries:
        rep.problems.append(f"{path.name} has {len(lines)} line(s) but no ledger: written outside the "
                            "append API, or never sealed (a human may adopt it with `seal`)")
        return rep
    chain = GENESIS
    for i, line in enumerate(lines):
        h, chain = _link(chain, line)
        if i >= len(entries):
            rep.problems.append(f"line {i + 1} is not in the ledger (appended outside the append API)")
            break
        e = entries[i]
        if e.get("n") != i + 1 or e.get("line_sha256") != h:
            rep.problems.append(f"line {i + 1} differs from the ledger (edited, deleted or reordered)")
            break
        if e.get("chain") != chain:
            rep.problems.append(f"ledger chain broken at entry {i + 1}")
            break
    if len(entries) > len(lines) and not rep.problems:
        rep.problems.append(f"ledger lists {len(entries)} line(s) but the file has {len(lines)} (lines removed)")
    rep.head = chain
    return rep


_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}
_HELD: dict[str, int] = {}


@contextmanager
def locked(path: Path | str, timeout: float | None = None) -> Iterator[None]:
    """Exclusive cross-process lock for one append-only file (``<file>.lock``; ``msvcrt`` on
    Windows, ``fcntl`` elsewhere). Every append holds it, so concurrent writers are serialised and
    the record file and its ledger can never interleave.

    Re-entrant within one thread (a caller may hold it around a check AND the append that depends on
    the check, e.g. model promotion), exclusive across threads and processes."""
    path = Path(path)
    key = str(path.resolve())
    with _LOCKS_GUARD:
        rl = _THREAD_LOCKS.setdefault(key, threading.RLock())
    budget = LOCK_TIMEOUT_S if timeout is None else timeout
    if not rl.acquire(timeout=budget):
        raise IntegrityError(f"{path.name}: timed out waiting for the write lock (another thread)")
    try:
        if _HELD.get(key, 0):
            _HELD[key] += 1
            try:
                yield
            finally:
                _HELD[key] -= 1
            return
        with _os_lock(path, budget):
            _HELD[key] = 1
            try:
                yield
            finally:
                _HELD[key] = 0
    finally:
        rl.release()


@contextmanager
def _os_lock(path: Path, budget: float) -> Iterator[None]:
    lp = lock_path(path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + budget
    with lp.open("a+b") as fh:
        if sys.platform == "win32":
            import msvcrt

            while True:
                fh.seek(0)
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise IntegrityError(f"{path.name}: timed out waiting for the write lock") from None
                    time.sleep(0.02)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise IntegrityError(f"{path.name}: timed out waiting for the write lock") from None
                    time.sleep(0.02)
            try:
                yield
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _size(p: Path) -> int:
    return p.stat().st_size if p.exists() else 0


def _truncate(p: Path, size: int) -> None:
    if not p.exists():
        return
    with p.open("r+b") as fh:
        fh.truncate(size)
        fh.flush()
        os.fsync(fh.fileno())


class RecoveryHold(IntegrityError):
    """A ledger is on a recovery hold: normal operations stop until a person decides."""


def _check_hold(path: Path) -> None:
    hp = hold_path(path)
    if hp.exists():
        try:
            h = json.loads(hp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            h = {}
        raise RecoveryHold(f"{path.name} is on a recovery hold (incident {h.get('incident_id', '?')}: "
                           f"{h.get('reason', 'unreadable hold record')}). The bytes are preserved in "
                           f"{h.get('artifact_dir', RECOVERY_DIR)}; a person must decide with resolve_recovery_hold()")


def _write_artifact(adir: Path, files: dict[str, bytes], incident: dict[str, Any]) -> None:
    """Write the recovery artifact (idempotent: an existing identical artifact is reused) and verify it."""
    adir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        f = adir / name
        if f.exists():
            if _sha(f.read_bytes()) != _sha(data):
                raise IntegrityError(f"recovery artifact {f} already exists with different content; nothing is "
                                     "overwritten - a person must inspect it")
            continue
        tmp = f.with_name(f.name + ".tmp")
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(f)
    inc = adir / "incident.json"
    if not inc.exists():
        inc.write_text(json.dumps(incident, sort_keys=True, indent=2), encoding="utf-8")
    for name, data in files.items():            # re-read: the evidence must be on disk before anything is removed
        if _sha((adir / name).read_bytes()) != _sha(data):
            raise IntegrityError(f"recovery artifact {adir / name} does not match the preserved bytes")


def _record_incident(path: Path, incident: dict[str, Any]) -> None:
    """Append the incident to the directory's incident ledger, once (idempotent by incident id). For the
    incident ledger itself only the artifact's incident.json is written (no recursion)."""
    ip = incidents_path(path)
    if Path(path).resolve() == ip.resolve():
        return
    ip.parent.mkdir(parents=True, exist_ok=True)
    with locked(ip):                               # lock order: the repaired file, then the incident ledger
        _recover(ip)
        for x in _lines(ip):
            r = json.loads(x)
            if r.get("incident_id") == incident["incident_id"] and r.get("event") == incident["event"]:
                return
        append_lines(ip, [json.dumps(incident, sort_keys=True)])


def _incident(path: Path, kind: str, *, journal_raw: bytes, tails: dict[str, bytes], action: str, status: str,
              detail: str, extra: dict[str, Any] | None = None) -> tuple[dict[str, Any], Path]:
    iid = _sha(json.dumps({"file": path.name, "kind": kind, "journal": _sha(journal_raw),
                           "tails": {k: _sha(v) for k, v in sorted(tails.items())}}, sort_keys=True).encode())[:20]
    adir = recovery_dir(path) / path.name / iid
    inc = {"event": "recovery_incident", "incident_id": iid, "file": path.name, "kind": kind,
           "file_size": _size(path), "ledger_size": _size(ledger_path(path)),
           "journal_ref": journal_path(path).name, "journal_sha256": _sha(journal_raw),
           "preserved": {k: {"sha256": _sha(v), "size": len(v), "artifact": k} for k, v in sorted(tails.items())},
           "artifact_dir": adir.relative_to(path.parent).as_posix(), "action": action, "status": status,
           "detail": detail, "writer": writer_id(),
           "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **(extra or {})}
    return inc, adir


def _hold(path: Path, inc: dict[str, Any], adir: Path, files: dict[str, bytes]) -> None:
    _write_artifact(adir, files, inc)
    _record_incident(path, inc)
    hp = hold_path(path)
    if not hp.exists():
        hp.write_text(json.dumps({"incident_id": inc["incident_id"], "reason": inc["detail"],
                                  "artifact_dir": inc["artifact_dir"], "utc": inc["utc"]}, sort_keys=True),
                      encoding="utf-8")
    raise RecoveryHold(f"{path.name}: {inc['detail']}. The bytes are preserved in {inc['artifact_dir']} (incident "
                       f"{inc['incident_id']}); normal operations on this file stop until a person decides "
                       "(resolve_recovery_hold)")


def _recover(path: Path) -> str | None:
    """Recover an append that was interrupted (its journal still exists). Caller holds the lock.

    Evidence first: the trailing bytes beyond the journalled sizes (and the journal) are preserved as
    a verified recovery artifact and an incident is recorded OUTSIDE this file; only then is the
    interrupted append rolled back - and only if the trailing bytes are exactly (a prefix of) what the
    journal says was being written. Anything else is put on a recovery hold, untouched. A line added
    without the API leaves no journal, so it is still reported as tampering, never repaired."""
    _check_hold(path)
    jp = journal_path(path)
    tmp = jp.with_name(jp.name + ".tmp")
    if not jp.exists():
        if tmp.exists():                          # the journal was never completed: no file was touched yet
            raw = tmp.read_bytes()
            inc, adir = _incident(path, "interrupted_journal_creation", journal_raw=raw, tails={},
                                  action="discarded_incomplete_journal", status="preserved",
                                  detail="an append was interrupted while writing its journal; neither file was "
                                         "touched")
            _write_artifact(adir, {"journal.tmp": raw}, inc)
            _record_incident(path, inc)
            tmp.unlink()
            return f"{path.name}: removed an incomplete journal (preserved in {inc['artifact_dir']})"
        return None
    raw = jp.read_bytes()
    lp = ledger_path(path)
    try:
        j = json.loads(raw.decode("utf-8"))
        data_size, ledger_size, head, n_lines = int(j["data_size"]), int(j["ledger_size"]), j["head"], int(j["lines"])
    except (ValueError, KeyError, TypeError, UnicodeDecodeError):
        inc, adir = _incident(path, "corrupted_journal", journal_raw=raw, tails={}, action="hold", status="rejected",
                              detail="the append journal is corrupt and cannot be interpreted")
        _hold(path, inc, adir, {"journal.json": raw})
    data, ledger = (path.read_bytes() if path.exists() else b""), (lp.read_bytes() if lp.exists() else b"")
    if len(data) < data_size or len(ledger) < ledger_size:
        inc, adir = _incident(path, "files_shorter_than_journal", journal_raw=raw, tails={}, action="hold",
                              status="rejected", detail="the files are shorter than the journal recorded (bytes "
                              "were removed by something other than this append)",
                              extra={"journal_data_size": data_size, "journal_ledger_size": ledger_size})
        _hold(path, inc, adir, {"journal.json": raw})
    tails = {"data_tail.bin": data[data_size:], "ledger_tail.bin": ledger[ledger_size:]}
    intended = ({"data_tail.bin": base64.b64decode(j["data_b64"]), "ledger_tail.bin": base64.b64decode(j["ledger_b64"])}
                if j.get("version") == JOURNAL_VERSION else None)
    files = {"journal.json": raw, **{k: v for k, v in tails.items() if v}}
    interpretable = intended is not None and all(intended[k].startswith(v) for k, v in tails.items()) and \
        (not tails["ledger_tail.bin"] or tails["data_tail.bin"] == intended["data_tail.bin"])
    if not interpretable and any(tails.values()):
        inc, adir = _incident(path, "uninterpretable_trailing_bytes", journal_raw=raw, tails=tails, action="hold",
                              status="rejected", detail="the bytes after the journalled sizes are not the interrupted "
                              "append's own bytes" + ("" if intended is not None else " (legacy journal: the intended "
                                                      "bytes were not recorded)"))
        _hold(path, inc, adir, files)
    inc, adir = _incident(path, "interrupted_append", journal_raw=raw, tails=tails, action="rolled_back",
                          status="preserved", detail=f"an append of {j.get('appending')} line(s) was interrupted; its "
                          "partial bytes were preserved and the append was rolled back")
    _write_artifact(adir, files, inc)
    _record_incident(path, inc)
    _truncate(path, data_size)
    _truncate(lp, ledger_size)
    rep = _verify_files(path)
    if not rep.ok or rep.head != head or rep.lines != n_lines:
        raise IntegrityError(f"{path.name}: after rolling back an interrupted append the file does not match the "
                             f"journal ({'; '.join(rep.problems) or 'different head'}); a person must inspect it "
                             f"(preserved in {inc['artifact_dir']})")
    jp.unlink()
    return (f"rolled back an interrupted append of {j.get('appending')} line(s) to {path.name} "
            f"(trailing bytes preserved in {inc['artifact_dir']}, incident {inc['incident_id']})")


def resolve_recovery_hold(path: Path | str, *, decided_by: str, reason: str, action: str) -> dict[str, Any]:
    """Record a person's decision on a recovery hold and act on it (the evidence is already preserved).

    ``action``: ``roll_back`` - truncate both files to the journalled sizes (the bytes stay in the
    artifact); ``keep`` - leave the bytes in place and discard the journal (only if the file then
    verifies). The decision is appended to the incident ledger; ``decided_by`` is a recorded name,
    not an authenticated identity."""
    path = Path(path)
    if action not in ("roll_back", "keep"):
        raise ValueError("action is 'roll_back' or 'keep'")
    if not decided_by.strip() or not reason.strip():
        raise IntegrityError("a recovery decision names who made it and why")
    with locked(path):
        hp = hold_path(path)
        if not hp.exists():
            raise IntegrityError(f"{path.name} is not on a recovery hold")
        h = json.loads(hp.read_text(encoding="utf-8"))
        jp = journal_path(path)
        if action == "roll_back":
            try:
                j = json.loads(jp.read_text(encoding="utf-8"))
                sizes = int(j["data_size"]), int(j["ledger_size"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise IntegrityError(f"{path.name}: the journal cannot be read, so there is nothing to roll back to; "
                                     "use action='keep' if the file verifies, or repair by hand") from exc
            if _size(path) < sizes[0] or _size(ledger_path(path)) < sizes[1]:
                raise IntegrityError(f"{path.name}: the files are shorter than the journal; rolling back is "
                                     "impossible - a person must repair it by hand from the preserved artifact")
            _truncate(path, sizes[0])
            _truncate(ledger_path(path), sizes[1])
        rep = _verify_files(path)
        if not rep.ok:
            raise IntegrityError(f"{path.name}: after '{action}' the file does not verify ({'; '.join(rep.problems)});"
                                 " the hold stays")
        rec = {"event": "hold_resolved", "incident_id": h.get("incident_id"), "file": path.name, "action": action,
               "status": "restored" if action == "keep" else "preserved", "decided_by": decided_by.strip(),
               "reason": reason.strip(), "writer": writer_id(),
               "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        _record_incident(path, rec)
        if jp.exists():
            jp.unlink()
        hp.unlink()
        return rec


def incidents(path: Path | str) -> list[dict[str, Any]]:
    """Recovery incidents recorded for files in ``path``'s directory."""
    ip = incidents_path(Path(path))
    return [json.loads(x) for x in read_consistent(ip)] if ip.exists() else []


def recover_interrupted(path: Path | str) -> str | None:
    """Public, locked form of the interrupted-append rollback (no-op without a journal)."""
    path = Path(path)
    jp = journal_path(path)
    if not jp.exists() and not jp.with_name(jp.name + ".tmp").exists() and not hold_path(path).exists():
        return None
    with locked(path):
        return _recover(path)


def append_line(path: Path | str, line: str) -> str:
    """Append one record line and its ledger entry. Refuses if the file is already inconsistent.
    Returns the new chain head."""
    return append_lines(path, [line])


def append_lines(path: Path | str, lines: list[str]) -> str:
    """Append record lines and their ledger entries atomically with respect to other writers and to
    interruption: under the file lock, an earlier interrupted append is rolled back, the file is
    verified, a journal is written, both files are appended, and the journal is removed.
    Returns the new chain head."""
    path = Path(path)
    if any("\n" in line for line in lines):
        raise ValueError("a record must be a single line")
    path.parent.mkdir(parents=True, exist_ok=True)
    shared = shared_location_problem(path)
    if shared and os.environ.get(ALLOW_SHARED_ENV) != "1":
        raise IntegrityError(f"{path.name}: {shared}. The ledger lock only serialises processes on one machine, so "
                             "concurrent writes from several machines could interleave. Write on a local disk, or "
                             f"set {ALLOW_SHARED_ENV}=1 to accept that exactly one machine writes here")
    with locked(path):
        _recover(path)
        rep = _verify_files(path)
        if not rep.ok:
            raise IntegrityError(f"{path.name}: refusing to append to a file that fails its integrity check: "
                                 + "; ".join(rep.problems))
        if not lines:
            return rep.head
        chain, n = rep.head, rep.lines
        data, ledger = [], []
        for line in lines:
            raw = line.encode("utf-8")
            h, chain = _link(chain, raw)
            n += 1
            data.append(raw + b"\n")
            ledger.append((json.dumps({"n": n, "line_sha256": h, "chain": chain, "writer": writer_id(),
                                       "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                      sort_keys=True) + "\n").encode("utf-8"))
        lp = ledger_path(path)
        dbytes, lbytes = b"".join(data), b"".join(ledger)
        journal = {"version": JOURNAL_VERSION, "data_size": _size(path), "ledger_size": _size(lp), "head": rep.head,
                   "lines": rep.lines, "appending": len(lines), "writer": writer_id(),
                   "data_b64": base64.b64encode(dbytes).decode("ascii"), "data_sha256": _sha(dbytes),
                   "ledger_b64": base64.b64encode(lbytes).decode("ascii"), "ledger_sha256": _sha(lbytes),
                   "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        jp = journal_path(path)
        tmp = jp.with_name(jp.name + ".tmp")
        tmp.write_text(json.dumps(journal, sort_keys=True), encoding="utf-8")
        tmp.replace(jp)
        _fsync_append(path, dbytes)
        _fsync_append(lp, lbytes)
        jp.unlink()
        return chain


def read_consistent(path: Path | str) -> list[str]:
    """The record lines of an append-only file, read UNDER its lock (so never a half-written append),
    after any interrupted append was recovered, and only if the file verifies. Raises IntegrityError."""
    path = Path(path)
    if not path.exists() and not ledger_path(path).exists() and not journal_path(path).exists():
        return []
    with locked(path):
        _recover(path)
        rep = _verify_files(path)
        if not rep.ok:
            raise IntegrityError(f"{path.name} fails its integrity check: " + "; ".join(rep.problems))
        return [ln.decode("utf-8") for ln in _lines(path)]


# --------------------------------------------------------------------------- machines


def shared_location_problem(path: Path | str) -> str | None:
    """Why ``path`` is on a location shared between machines (None = a local disk, as far as the OS
    says). Windows: UNC paths and network (remote) drives; elsewhere: network / FUSE file systems."""
    p = Path(path).absolute()
    s = str(p)
    if s.startswith(("\\\\", "//")):
        return f"{s} is a network (UNC) path"
    if sys.platform == "win32":
        import ctypes

        drive = p.drive
        if drive:
            kind = ctypes.windll.kernel32.GetDriveTypeW(drive + "\\")
            if kind == 4:                                         # DRIVE_REMOTE
                return f"{drive} is a network drive"
        return None
    try:
        mounts = [ln.split() for ln in Path("/proc/mounts").read_text(encoding="utf-8").splitlines()]
    except OSError:
        return None
    best: tuple[int, str] = (-1, "")
    for m in mounts:
        if len(m) >= 3 and (s == m[1] or s.startswith(m[1].rstrip("/") + "/")) and len(m[1]) > best[0]:
            best = (len(m[1]), m[2])
    if best[1] in ("nfs", "nfs4", "cifs", "smbfs", "smb3", "fuse.sshfs", "9p", "afs", "ceph", "glusterfs"):
        return f"{s} is on a {best[1]} network file system"
    return None


def compare_ledgers(a: Path | str, b: Path | str) -> dict[str, Any]:
    """Compare two copies of one append-only file (e.g. from two machines). Read-only.

    ``status``: ``identical``; ``a_extends_b`` / ``b_extends_a`` (one is a strict continuation of the
    other - safe to keep the longer one); ``divergent`` (they share ``common`` entries, then differ:
    never concatenate - :func:`preserve_divergence` and reconcile by hand); ``invalid`` (a copy does
    not verify on its own)."""
    a, b = Path(a), Path(b)
    ra, rb = _verify_files(a), _verify_files(b)
    out: dict[str, Any] = {"a": a.as_posix(), "b": b.as_posix(), "a_lines": ra.lines, "b_lines": rb.lines,
                           "a_head": ra.head, "b_head": rb.head, "problems": ra.problems + rb.problems}
    if not ra.ok or not rb.ok:
        return {**out, "status": "invalid", "common": None}
    ca, cb = [e["chain"] for e in _entries(a)], [e["chain"] for e in _entries(b)]
    common = 0
    while common < min(len(ca), len(cb)) and ca[common] == cb[common]:
        common += 1
    if len(ca) == len(cb) == common:
        status = "identical"
    elif common == len(cb):
        status = "a_extends_b"
    elif common == len(ca):
        status = "b_extends_a"
    else:
        status = "divergent"
    return {**out, "status": status, "common": common}


def preserve_divergence(a: Path | str, b: Path | str, out_dir: Path | str, *, by: str, reason: str) -> dict[str, Any]:
    """Copy both histories of a divergent file (record file + ledger) side by side into ``out_dir`` with
    a SHA-256 manifest, for a person to reconcile. Neither input is modified; nothing is merged."""
    if not by.strip() or not reason.strip():
        raise IntegrityError("preserving a divergence names who did it and why")
    a, b, out = Path(a), Path(b), Path(out_dir)
    cmp = compare_ledgers(a, b)
    files: list[dict[str, Any]] = []
    for side, src in (("a", a), ("b", b)):
        d = out / side
        d.mkdir(parents=True, exist_ok=True)
        for f in (src, ledger_path(src)):
            if f.exists():
                if (d / f.name).exists():
                    raise IntegrityError(f"{d / f.name} exists; preserve into a new directory")
                shutil.copy2(f, d / f.name)
                files.append({"path": f"{side}/{f.name}", "source": f.as_posix(), "sha256": _sha(f.read_bytes()),
                              "size": f.stat().st_size})
    rep = {"event": "divergence_preserved", "comparison": cmp, "files": files, "by": by.strip(),
           "reason": reason.strip(), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "next_step": "reconcile by hand: re-append the records unique to one history to the other through the API "
                        "(never concatenate files), or keep one history and record why"}
    (out / "divergence.json").write_text(json.dumps(rep, sort_keys=True, indent=2), encoding="utf-8")
    return rep


# --------------------------------------------------------------------------- file-set manifests


def build_manifest(root: Path | str, *, source_fingerprint: str | None, schema: str, files: list[Path] | None = None,
                   note: str = "") -> dict[str, Any]:
    """A SHA-256 manifest of a directory (or of ``files`` under it): paths, hashes, sizes, creation time,
    the fingerprint of what the files were derived from, and a schema identifier."""
    root = Path(root)
    fs = sorted(files if files is not None else (f for f in root.rglob("*") if f.is_file()))
    rows = [{"path": f.relative_to(root).as_posix(), "sha256": _sha(f.read_bytes()), "size": f.stat().st_size}
            for f in fs]
    m = {"manifest_schema": MANIFEST_SCHEMA, "content_schema": schema, "root": root.as_posix(),
         "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "source_fingerprint": source_fingerprint, "note": note, "files": rows}
    m["manifest_sha256"] = _sha(json.dumps({k: v for k, v in m.items() if k != "manifest_sha256"},
                                           sort_keys=True).encode("utf-8"))
    return m


def verify_manifest(manifest: dict[str, Any], root: Path | str, *, files: list[Path] | None = None) -> dict[str, Any]:
    """Compare a directory with its manifest: missing, changed and additional files (read-only)."""
    root = Path(root)
    problems: list[str] = []
    if manifest.get("manifest_sha256") != _sha(json.dumps({k: v for k, v in manifest.items()
                                                           if k != "manifest_sha256"}, sort_keys=True).encode("utf-8")):
        problems.append("the manifest itself was edited (its SHA-256 does not match)")
    want = {r["path"]: r for r in manifest.get("files", [])}
    have = {f.relative_to(root).as_posix(): f
            for f in (files if files is not None else (x for x in root.rglob("*") if x.is_file()))}
    missing = sorted(set(want) - set(have))
    additional = sorted(set(have) - set(want))
    changed = sorted(k for k in set(want) & set(have)
                     if have[k].stat().st_size != want[k]["size"] or _sha(have[k].read_bytes()) != want[k]["sha256"])
    problems += [f"missing: {x}" for x in missing] + [f"changed: {x}" for x in changed] + \
        [f"additional: {x}" for x in additional]
    return {"ok": not problems, "missing": missing, "changed": changed, "additional": additional,
            "problems": problems, "files": len(want)}


def seal(path: Path | str) -> IntegrityReport:
    """Adopt an existing ledger-less file as it stands NOW (an explicit human action)."""
    path = Path(path)
    with locked(path):
        if ledger_path(path).exists():
            raise IntegrityError(f"{path.name} already has a ledger; nothing to seal")
        chain, rows = GENESIS, []
        for i, line in enumerate(_lines(path)):
            h, chain = _link(chain, line)
            rows.append(json.dumps({"n": i + 1, "line_sha256": h, "chain": chain, "sealed": True,
                                    "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                   sort_keys=True))
        ledger_path(path).write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    return verify(path)


__all__ = ["ALLOW_SHARED_ENV", "GENESIS", "JOURNAL_VERSION", "LOCK_TIMEOUT_S", "MANIFEST_SCHEMA", "RECOVERY_DIR",
           "IntegrityError", "IntegrityReport", "RecoveryHold", "append_line", "append_lines", "build_manifest",
           "compare_ledgers", "hold_path", "incidents", "incidents_path", "journal_path", "ledger_path", "lock_path",
           "locked", "preserve_divergence", "read_consistent", "recover_interrupted", "recovery_dir",
           "resolve_recovery_hold", "seal", "shared_location_problem", "verify", "verify_manifest", "writer_id"]
