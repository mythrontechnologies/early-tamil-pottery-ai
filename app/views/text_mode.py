"""Text Mode: type or paste an inscription or a scholarly transcription; no image recognition runs."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.boot import boot

boot("Text Mode")

import streamlit as st
from ui import data
from ui.components import footer
from ui.reading_result import reading_header, render_result

from src.epigraphy.lexicon import EpigraphyPaths, Lexicon
from src.epigraphy.reader import read_text
from src.epigraphy.transcription import TB_SYSTEMS

reading_header("Text Mode", "Type or paste a Tamil-Brahmi inscription or a scholarly transcription. The text is kept "
                            "exactly as you enter it; unclear parts stay marked.")
with st.form("text_mode_form", border=True):
    text = st.text_area(
        "Inscription or transcription", key="tm_text", height=120,
        placeholder="e.g. ka[UNCLEAR LETTER]ṉ [ALTERNATIVE: reading A / reading B] [UNCLEAR WORD]",
        help="Tamil-Brahmi (Unicode), Tamil script, or a Latin transliteration (documented convention: Mahadevan "
             "2003). Mark what cannot be read: [UNCLEAR LETTER], [UNCLEAR WORD], [ALTERNATIVE: a / b].")
    tb = st.selectbox("Orthographic system, if known", TB_SYSTEMS, index=TB_SYSTEMS.index("unknown"), key="tm_tb",
                      format_func=lambda x: "Not stated" if x == "unknown" else x)
    go = st.form_submit_button("Read", type="primary")

if go and text.strip():
    st.session_state["tm_result"] = read_text(text, tb_system=tb,
                                              lexicon=Lexicon(EpigraphyPaths(data.learning_paths("research"))))
elif go:
    st.warning("Enter an inscription or transcription first.")
res = st.session_state.get("tm_result")
if res is not None:
    render_result(res)
footer()
