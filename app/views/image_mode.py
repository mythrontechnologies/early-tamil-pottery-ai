"""Image Mode: upload an inscription photograph; the system locates, recognises and reads what it can."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.boot import boot

boot("Image Mode")

import streamlit as st
from ui import data
from ui.components import footer
from ui.reading_result import reading_header, render_result

from src.epigraphy.lexicon import EpigraphyPaths, Lexicon
from src.epigraphy.reader import read_image

reading_header("Image Mode", "Upload a photograph of an inscription. The system reads only what it can identify "
                             "reliably and marks every unclear letter or word.")
up = st.file_uploader("Inscription photograph (JPEG, PNG, TIFF, WebP or BMP; max 50 MB)",
                      type=["jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp"], key="im_upload")
if up is not None:
    blob = up.getvalue()
    key = hashlib.sha256(blob).hexdigest()
    st.image(blob, caption=up.name, width="stretch")
    if st.session_state.get("im_key") != key:              # read each photograph once per session
        with st.spinner("Reading the photograph…"):
            lp = data.learning_paths("research")
            st.session_state["im_result"] = read_image(blob, lexicon=Lexicon(EpigraphyPaths(lp)), learning_paths=lp)
        st.session_state["im_key"] = key
    render_result(st.session_state["im_result"])
footer()
