"""Bootstrap for the isolated, unregistered-image demonstration page.

It intentionally avoids reviewer identity and annotation loads. Only the blind-lock allowlist is read
so the demonstration can refuse a protected photograph.
"""

from __future__ import annotations

import contextlib
import os

import streamlit as st

from src.exploratory import mode as exploratory_mode
from src.governance import access
from src.learning import LearningPaths
from ui.components import inject_theme


def boot_demo() -> bool:
    """Return True only when this local app can verify and enforce blind-image locks."""
    with contextlib.suppress(Exception):
        st.set_page_config(page_title="Demonstration Image · Early Tamil Pottery AI", layout="wide")
    inject_theme()
    access.set_viewer("open")
    root = os.environ.get("ETPAI_LEARNING_ROOT")
    paths = LearningPaths.for_domain("research", root) if root else LearningPaths.for_domain("research")
    headers = st.context.headers
    host = headers.get("Host") if headers else None
    server = st.get_option("server.address") or "localhost"
    if not exploratory_mode.allowed(server, host):
        access.set_exploratory(None)
        return False
    exploratory_mode.declare(paths, server_address=server, host_header=host)
    return access.exploratory()


__all__ = ["boot_demo"]
