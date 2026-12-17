"""When exploratory analysis is available: asked for by the operator AND the server only listens on this computer."""

from __future__ import annotations

import os
from typing import Any

from src.governance import access

ENV = "ETPAI_EXPLORATORY"
LOOPBACK = ("127.0.0.1", "localhost", "::1")


def allowed(server_address: str | None, host_header: str | None = None) -> bool:
    """``server_address`` is the address the server is BOUND to (a client cannot spoof it); a Host header naming
    another machine (a proxy or tunnel in front of the server) also turns the mode off."""
    if os.environ.get(ENV) != "1" or server_address not in LOOPBACK:
        return False
    if not host_header:
        return True
    host = host_header if host_header.endswith("]") else host_header.rsplit(":", 1)[0]
    return host.strip("[]") in LOOPBACK


def declare(paths: Any, *, server_address: str | None, host_header: str | None = None) -> None:
    """Per script run. Fails closed: an unreadable blind-review ledger or record file leaves the mode off."""
    access.set_exploratory(None)
    if not allowed(server_address, host_header):
        return
    from src.epigraphy.lexicon import EpigraphyPaths
    from src.governance.blind_review import BlindReview

    try:
        access.set_exploratory(BlindReview(EpigraphyPaths(paths)).locked_images())
    except Exception:  # noqa: BLE001 - whatever cannot be verified keeps the protection on
        return


__all__ = ["ENV", "LOOPBACK", "allowed", "declare"]
