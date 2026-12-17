"""Blind review (stage 1): an assigned reviewer assesses their photographs, seeing nothing else.

This page uses ONLY src.governance.blind_review's stage-1 surface (allowlisted identifiers, the photograph and the
reviewer's own answers). It never loads AI drafts, proposals, predictions, annotations, review flags or other
reviewers' work.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.boot import boot

boot("Blind review")

import streamlit as st
from ui import data
from ui.auth_ui import sign_in_panel
from ui.components import footer, page_header

from src.epigraphy.lexicon import EpigraphyPaths
from src.governance.blind_review import (
    ANSWER_DEFAULTS,
    CONFIDENCE,
    INSCRIPTION,
    INSTRUCTIONS_PATH,
    OBJECT_STATUS,
    SCRIPT,
    BlindReview,
    BlindReviewError,
)

page_header("Stage 1", "Blind review", "Independent assessment of your assigned photographs. Nothing about other "
            "reviewers, computer output or project suspicions is shown here.")
paths = data.learning_paths("research")
principal = sign_in_panel(paths)
if principal is None:
    st.info("Sign in to see your assignments. Only a registered reviewer assigned by the coordinator sees anything.")
    footer()
    st.stop()

review = BlindReview(EpigraphyPaths(paths))
with st.expander("Instructions (read before you start)"):
    st.markdown(INSTRUCTIONS_PATH.read_text(encoding="utf-8"))
try:
    items = review.packet(principal)
except BlindReviewError as exc:
    st.error(str(exc))
    footer()
    st.stop()
except Exception as exc:  # noqa: BLE001 - no permission or unreadable registry: fail closed with the reason
    st.error(f"Nothing can be shown: {exc}")
    footer()
    st.stop()
if not items:
    st.info("You have no assigned photographs.")
    footer()
    st.stop()

labels = {f"{i['round_id']} · {i['image_id']}" + (" (submitted)" if i["submitted"] else ""): i for i in items}
item = labels[st.selectbox("Assigned photograph", list(labels), key="br_item")]
st.caption(f"Artifact {item['artifact_id']} · licence {item['licence']} · source: {item['source_url']} · site as "
           f"stated by the source: {item['site_as_stated_by_source'] or 'not stated'}")
try:
    st.image(review.photograph(principal, item["image_id"]), width="stretch")
except (BlindReviewError, OSError) as exc:
    st.error(str(exc))
    footer()
    st.stop()

saved = item["my_answers"] or dict(ANSWER_DEFAULTS)
if item["submitted"]:
    st.success("Your assessment is locked. A correction is added as an amendment with a reason; the original stays.")


def _pick(label: str, key: str, options: tuple[str, ...]) -> str:
    cur = saved.get(key) or ANSWER_DEFAULTS[key]
    return str(st.selectbox(label, options, index=options.index(cur) if cur in options else 0, key=f"br_{key}"))


with st.form("br_form"):
    indep = st.radio("Did you assess this independently (no other reviewer, project file or AI tool)?", ["yes", "no"],
                     index=None if not saved.get("independent_review") else ["yes", "no"].index(saved["independent_review"]),
                     key="br_independent_review", horizontal=True)
    answers = {
        "independent_review": indep or "",
        "object_status": _pick("Object status", "object_status", OBJECT_STATUS),
        "inscription_present": _pick("Inscription present", "inscription_present", INSCRIPTION),
        "inscription_present_confidence": _pick("Confidence", "inscription_present_confidence", CONFIDENCE),
        "script_identification": _pick("Script", "script_identification", SCRIPT),
    }
    for key, label in (("visible_inscription_region", "Visible inscription region"),
                       ("reading_proposal", "Reading (only if supported; keep unclear marks)"),
                       ("uncertain_characters", "Uncertain characters"),
                       ("evidence_and_references", "Evidence and references"), ("reviewer_comments", "Comments")):
        answers[key] = st.text_input(label, value=saved.get(key, ""), key=f"br_{key}")
    reason = st.text_input("Reason for the amendment", key="br_reason") if item["submitted"] else ""
    send = st.form_submit_button("Record amendment" if item["submitted"] else "Submit and lock", type="primary")

if send:
    try:
        if item["submitted"]:
            review.amend(principal, item["round_id"], item["image_id"], answers, reason=reason)
        else:
            review.submit(principal, item["round_id"], item["image_id"], answers)
    except BlindReviewError as exc:
        st.error(str(exc))
    else:
        st.success("Recorded and locked.")
        st.rerun()

with st.expander("Submit a completed worksheet (CSV)"):
    up = st.file_uploader("Your filled expert_review_worksheet CSV", type=["csv"], key="br_csv")
    if up is not None and st.button("Import", key="br_import"):
        try:
            done = review.import_worksheet(principal, item["round_id"], up.getvalue().decode("utf-8"))
        except (BlindReviewError, UnicodeDecodeError) as exc:
            st.error(str(exc))
        else:
            st.success(f"Locked {len(done['submitted'])} assessment(s); {done['skipped_unreviewed']} unreviewed row(s) "
                       "left UNKNOWN.")
footer()
