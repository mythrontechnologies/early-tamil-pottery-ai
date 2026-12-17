"""Which stores are protected.

The project's real research metadata (``data/metadata`` of this repository: reviewer registry, review ledgers,
annotation store, epigraphy ledgers, blind-review and sign-inventory ledgers) is PROTECTED: every human research
decision written there must come from an authenticated :class:`src.governance.auth.Principal`, never from a typed id.

Stores elsewhere (temporary test stores, synthetic experiments) keep their earlier behaviour unless a caller opts
them in with :func:`protect`. Protection can be added, never removed: there is no switch that turns it off for the
real store.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REAL_RESEARCH_METADATA = ROOT / "data" / "metadata"
_EXTRA: list[Path] = []


def protected_roots() -> tuple[Path, ...]:
    return (REAL_RESEARCH_METADATA.resolve(), *(p.resolve() for p in _EXTRA))


def is_protected(path: Path | str) -> bool:
    p = Path(path).resolve()
    return any(p == r or r in p.parents for r in protected_roots())


@contextmanager
def protect(path: Path | str) -> Iterator[None]:
    """Treat ``path`` (and everything below it) as protected while the context is open (tests, staging copies)."""
    p = Path(path).resolve()
    _EXTRA.append(p)
    try:
        yield
    finally:
        _EXTRA.remove(p)


__all__ = ["REAL_RESEARCH_METADATA", "ROOT", "is_protected", "protect", "protected_roots"]
