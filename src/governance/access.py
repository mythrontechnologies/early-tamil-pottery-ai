"""Read authorisation for the application (who may see restricted research records).

Restricted: annotations, AI drafts, internal review flags, model predictions, review and inscription-review
ledgers, region / sign marks. They are withheld from a UI session that is anonymous (or whose session expired or
was revoked) and from a reviewer who still has a blind assessment to submit.

The check sits in the LOADERS, not in the widgets: the application declares its viewer once per script run
(:func:`set_viewer`) and every restricted loader asks :func:`withheld`, so an alternate page, export or URL
reaches the same refusal. Command-line tools and libraries declare no viewer and are unaffected: they run with the
operator's own filesystem access, which software permissions cannot restrict anyway.
"""

from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path

from . import policy

#: "open" (no restriction declared / cleared reviewer) | "anonymous" | "blind_pending"
_VIEWER: ContextVar[str] = ContextVar("etp_viewer", default="open")

REASONS = {
    "anonymous": "Restricted research records (annotations, AI drafts, internal flags, model output, review "
                 "history, region marks) are hidden until a registered reviewer signs in. What you see here is "
                 "not the whole record.",
    "blind_pending": "A blind assessment assigned to you is still open (yours, or your co-reviewer's, is not "
                     "yet submitted). Restricted research records stay hidden until both are locked.",
}
#: None: exploratory mode off. A set: it is on, and these photograph hashes are locked for blind review.
_EXPLORATORY: ContextVar[frozenset[str] | None] = ContextVar("etp_exploratory", default=None)

LOCKED_REASON = ("This photograph is locked for blind independent assessment: no machine output is produced for it, "
                 "in any mode, until both independent assessments are submitted.")


def set_exploratory(locked: frozenset[str] | None) -> None:
    """Declared by the application per script run (src.exploratory.mode). It never changes what :func:`withheld`
    returns: restricted records stay hidden. It only lets a signed-out local user produce temporary machine output
    for photographs that are not locked for blind review."""
    _EXPLORATORY.set(locked)


def exploratory() -> bool:
    return _EXPLORATORY.get() is not None


def blind_locked(image_sha256: str | None) -> bool:
    locked = _EXPLORATORY.get()
    return locked is not None and image_sha256 in locked


def set_viewer(state: str) -> None:
    if state != "open" and state not in REASONS:
        raise ValueError(f"unknown viewer state {state!r}")
    _VIEWER.set(state)


def viewer() -> str:
    """The current viewer state; part of every cache key that holds restricted records."""
    return _VIEWER.get()


def withheld(path: Path | str | None = None) -> bool:
    """True when restricted records at ``path`` must not be returned to this viewer. ``path`` None: records that
    belong to the real research project wherever they are stored (AI drafts, internal flags)."""
    if _VIEWER.get() == "open":
        return False
    return path is None or policy.is_protected(path)


MACHINE_REASON = ("Machine output (region and sign proposals, recognition) is not produced for a registered research "
                  "photograph until a registered reviewer with no pending blind assessment signs in: any research "
                  "photograph may be under independent review.")


class Withheld(PermissionError):
    """Machine output was refused to this viewer."""


def require_machine_output(image_sha256: str | None) -> None:
    """Call before producing machine output for a photograph. Signed-out and blind-pending viewers get none for a
    registered research photograph (or for an image whose identity is not stated: fail closed). Their own
    unregistered files are unaffected. A re-encoded copy of a research photograph has another SHA-256 and is not
    recognised: that needs the reviewer's own declaration.

    In exploratory mode the protection is per artifact: a locked photograph is refused to everyone, and a signed-out
    user may process any other. A signed-in reviewer with an open blind assessment still gets nothing."""
    if blind_locked(image_sha256):
        raise Withheld(LOCKED_REASON)
    if _VIEWER.get() == "anonymous" and exploratory() and image_sha256 is not None:
        return
    if _VIEWER.get() == "open":
        return
    if image_sha256 is None or image_sha256 in _registered():
        raise Withheld(MACHINE_REASON)


def _registered() -> set[str]:
    from src.dataset.convert import read_jsonl
    from src.dataset.schema import RESEARCH_RECORDS_PATH

    if not RESEARCH_RECORDS_PATH.exists():
        return set()
    return {str(r.get("image_sha256")) for r in read_jsonl(RESEARCH_RECORDS_PATH)}


def reason() -> str:
    return REASONS.get(_VIEWER.get(), "")


__all__ = ["LOCKED_REASON", "MACHINE_REASON", "REASONS", "Withheld", "blind_locked", "exploratory", "reason",
           "require_machine_output", "set_exploratory", "set_viewer", "viewer", "withheld"]
