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
from src.epigraphy.transcription import TB_SYSTEMS, parse
from src.governance.sign_inventory import SignInventory, SignInventoryError


def check_signs(text: str) -> None:
    """Syntax check and lookup of each typed sign in the released sign inventory (exact match only)."""
    parsed = parse(text)
    with st.expander("Syntax and sign-inventory lookup"):
        if parsed.problems:
            for p in parsed.problems:
                st.warning(p)
        else:
            st.write("No syntax problem found in the markers.")
        signs = list(dict.fromkeys(t.text for t in parsed.tokens if t.kind == "sign"))
        try:
            inventory = SignInventory()
            found = [inventory.resolve_sign_text(s) for s in signs]
        except SignInventoryError as exc:
            st.error(f"The sign inventory cannot be verified, so no sign is looked up: {exc}")
            return
        approved = [f for f in found if f["status"] == "approved"]
        st.write(f"{len(approved)} of {len(signs)} distinct typed sign(s) match an approved inventory entry.")
        if approved:
            st.table([{"sign": f["text"], "inventory entry": f["sign_id"], "edition": f["edition"]} for f in approved])
        if len(approved) < len(signs):
            st.caption("Unmatched signs stay unverified free text. No value is assigned to them by guess.")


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
    st.subheader("Tamil-Brahmi transcription → Tamil script conversion")
    st.caption("Script conversion only; it is not a Tamil meaning or English translation. The source text is preserved.")
    if st.checkbox("This input is a user-supplied or verified Tamil-Brahmi Unicode transcription",
                   key="tm_tb_confirm"):
        if st.button("Convert verified transcription to Tamil script", key="tm_tb_convert"):
            from src.epigraphy.aksharamukha import TransliterationError, convert_tamil_brahmi_to_tamil

            try:
                st.session_state["tm_conversion"] = convert_tamil_brahmi_to_tamil(res.text or "").to_dict()
                st.session_state.pop("tm_conversion_error", None)
            except TransliterationError as exc:
                st.session_state.pop("tm_conversion", None)
                st.session_state["tm_conversion_error"] = str(exc)
        if st.session_state.get("tm_conversion_error"):
            st.error(st.session_state["tm_conversion_error"])
        if conversion := st.session_state.get("tm_conversion"):
            st.markdown("**Tamil-Brahmi transcription (source)**")
            st.code(conversion["source_text"], language=None)
            st.markdown("**Tamil script conversion (generated separately)**")
            st.code(conversion["output_text"], language=None)
            st.caption(f"Aksharamukha {conversion['engine_version']} · {conversion['source_script']} → "
                       f"{conversion['target_script']} · script conversion, not translation")
    else:
        st.info("No conversion run. Unverified text and unclear markers are never sent to the converter.")
    check_signs(res.text or "")
    from ui.exploratory import mapping_panel

    from src.exploratory.mapping import BANNER, USER

    st.divider()
    st.header("Exploratory word mapping")
    st.warning(f"**UNVERIFIED.** {BANNER} Separate words with spaces to set word boundaries.")
    typed = [{"value": t.text, "value_origin": USER} for t in parse(res.text or "").tokens if t.kind == "sign"]
    mapping_panel(res.text or "", lexicon=Lexicon(EpigraphyPaths(data.learning_paths("research"))), mode="text",
                  signs=typed, extra={"source": "text typed by the user"})
footer()
