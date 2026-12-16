"""Early Tamil Pottery AI - application entry point.

    streamlit run app/main.py

The primary interface exposes only the two reading modes: Image Mode (the default page) and Text Mode.
They share one result layout (extracted / supplied text, modern Tamil, English, uncertainty).

The nine research pages - Overview, Analysis, Annotation, Dataset, Evidence, Workflow, Learning, Review,
About - are kept unchanged in a secondary "Research & Review" menu, with the collaborative Inscription
review page beside them (out of the way of the reading interface). Analysis and the annotation tool keep their own files (and can run
alone); the other pages live in app/views/.

Three pages write data, each through its validated API; every other page, Image Mode and Text Mode
included, is read-only:

* Annotation appends to the annotation store (ledger-chained).
* Review appends reviewers' decisions to the research review ledger (src.learning.service.record_review), and its
  "Build a new queue" button writes a new active-learning queue file.
* Inscription review appends reading proposals (with their comments), agree / disagree positions and resolutions
  to the append-only, hash-chained inscription-review ledger (inscription_reviews.jsonl, src.epigraphy.review).
  Only registered, active reviewers act, each action needing its permission in the reviewer registry; identity
  is selected on the page, not authenticated.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
for p in (str(APP.parent), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st

st.set_page_config(page_title="Early Tamil Pottery AI", layout="wide")

pages = st.navigation({
    "": [st.Page("views/image_mode.py", title="Image Mode", default=True),
         st.Page("views/text_mode.py", title="Text Mode", url_path="text")],
    "Research & Review": [
    st.Page("views/overview.py", title="Overview", url_path="overview"),
    st.Page("analyze.py", title="Analysis", url_path="analysis"),
    st.Page("annotate.py", title="Annotation", url_path="annotation"),
    st.Page("views/dataset.py", title="Dataset", url_path="dataset"),
    st.Page("views/evidence.py", title="Evidence", url_path="evidence"),
    st.Page("views/workflow.py", title="Workflow", url_path="workflow"),
    st.Page("views/learning.py", title="Learning", url_path="learning"),
    st.Page("views/review.py", title="Review", url_path="review"),
    st.Page("views/inscription_review.py", title="Inscription review", url_path="inscription-review"),
    st.Page("views/about.py", title="About", url_path="about"),
    ],
}, position="top")
# No icons in the navigation: Streamlit renders Material icons as ligature text, which screen
# readers would announce as part of every link name ("center_focus_strong Analysis").
pages.run()
