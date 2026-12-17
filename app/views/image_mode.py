"""Image Mode: the visual research workflow for one photograph - reading, quality, processing, regions, signs
and order, evidence. It states exactly where the pipeline stops and why."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.boot import boot

boot("Image Mode")

import streamlit as st
from ui import data
from ui.auth_ui import current_principal, sign_in_panel
from ui.components import footer
from ui.reading_result import reading_header

from src.dataset.schema import RESEARCH_DATA_ROOT, load_config
from src.epigraphy.lexicon import EpigraphyPaths, Lexicon
from src.epigraphy.reader import read_image
from src.epigraphy.recognition import promoted_recogniser
from src.governance import access, policy
from src.workbench import images as wb

reading_header("Image Mode", "Upload a photograph of an inscription. The system reads only what it can identify "
                             "reliably and marks every unclear letter or word.")
paths = data.learning_paths("research")
principal = None
if policy.is_protected(paths.ledgers):
    principal = sign_in_panel(paths) if st.toggle("Sign in to record marks", key="im_signin") else \
        current_principal(paths)
if access.viewer() == "blind_pending":
    st.warning("You have blind assessments to submit. Image Mode stays closed to you until then, because it shows "
               "machine output.")
    st.stop()

EXPLORE, BENCH = "Exploratory analysis (unverified)", "Research workbench"
exploring = access.exploratory() and st.radio("Workflow", (EXPLORE, BENCH), horizontal=True, key="im_flow") == EXPLORE

SOURCES = ("Upload a photograph", "A research photograph")
source = st.radio("Image source", SOURCES, horizontal=True, key="im_source")
records = data.records()
blob: bytes | None = None
name = ""
if source == SOURCES[0]:
    up = st.file_uploader("Inscription photograph (JPEG, PNG, TIFF, WebP or BMP; max 50 MB)",
                          type=["jpg", "jpeg", "png", "tif", "tiff", "webp", "bmp"], key="im_upload")
    if up is not None:
        blob, name = up.getvalue(), up.name
elif records:
    by_id = {r["image_id"]: r for r in records}
    pick = st.selectbox("Research photograph", sorted(by_id), key="im_record",
                        format_func=lambda i: f"{by_id[i]['artifact_id']}  ·  {i}")
    path = RESEARCH_DATA_ROOT / by_id[pick]["image_path"]
    if path.is_file():
        blob, name = path.read_bytes(), pick
    else:
        st.warning(f"The image file is not present on this machine: {by_id[pick]['image_path']}")

if blob is not None and exploring:
    from ui.exploratory import image_flow

    digest = hashlib.sha256(blob).hexdigest()
    image_flow(blob, name, next((r for r in records if r.get("image_sha256") == digest), None),
               lexicon=Lexicon(EpigraphyPaths(paths)), paths=paths)
elif blob is not None:
    from ui import workbench as ui  # OpenCV is loaded only when there is a photograph

    key = hashlib.sha256(blob).hexdigest()
    lexicon = Lexicon(EpigraphyPaths(paths))
    if st.session_state.get("im_key") != (key, access.viewer()):   # read each photograph once per session
        with st.spinner("Reading the photograph…"):
            st.session_state["im_result"] = read_image(blob, lexicon=lexicon, learning_paths=paths)
            try:
                st.session_state["im_image"] = wb.ingest(blob)
            except wb.ImageRefused as exc:
                st.session_state["im_image"] = str(exc)
        st.session_state["im_key"] = (key, access.viewer())
    result, img = st.session_state["im_result"], st.session_state["im_image"]
    if isinstance(img, str):
        ui.render_result(result)
        st.error(f"Processing stops at ingestion: {img}.")
    else:
        ui.fitted(img.rgb, f"Original · {name} · SHA-256 {key[:16]}…")
        record = next((r for r in records if r.get("image_sha256") == key), None)
        if record and principal is not None:
            store = ui.RecordedMarks(ui.Marks(EpigraphyPaths(paths)), {
                "sha256": key, "image_id": record["image_id"], "artifact_id": record["artifact_id"]}, principal)
        else:
            store = ui.DraftMarks()
            st.caption("Marks you make are a draft of this browser session. " +
                       ("Sign in as a registered reviewer to record them." if record else
                        "An upload is temporary and is never added to the research corpus."))
        findings = set()
        if record:
            findings = {a["inscription"]["inscription_present"]
                        for a in data.store().current(record["artifact_id"])} - {"unknown"}
        presence = findings.pop() if len(findings) == 1 else "unknown"
        model = promoted_recogniser(paths)
        marked, _ = ui.marked_reading(key, store, lexicon)
        tabs = st.tabs(["Reading", "Quality", "Processing", "Regions", "Signs & order", "Evidence"])
        with tabs[0]:
            ui.reading_tab(result, marked)
        with tabs[1]:
            ui.quality_tab(img, (load_config().get("preprocessing") or {}).get("quality_thresholds") or {})
        with tabs[2]:
            ui.processing_tab(img)
        with tabs[3]:
            ui.regions_tab(img, store)
        with tabs[4]:
            ui.signs_tab(img, store)
        with tabs[5]:
            ui.evidence_tab(img, store, record, result, marked, model, presence)
footer()
