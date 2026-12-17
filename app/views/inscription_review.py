"""Inscription review (Research & Review): propose readings, comment, agree / disagree, resolve.

Only registered, active reviewers act; each action needs its permission in the reviewer registry and is
appended to the hash-chained inscription-review ledger with the reviewer's decision-time authority.
Nothing is overwritten: the full history is shown. Identity is selected here, not authenticated.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.boot import boot

boot("Inscription review")

import streamlit as st
from ui import data
from ui.auth_ui import reviewer_gate
from ui.components import blocked_state, e, footer, note, page_header, section

from src.epigraphy.inscriptions import inscriptions_from_records
from src.epigraphy.lexicon import EpigraphyPaths
from src.epigraphy.review import InscriptionReviewError, InscriptionReviews
from src.learning import LearningError
from src.learning.reviewers import ReviewerRegistry

page_header("Research & Review", "Inscription review",
            "Propose complete readings or grapheme corrections, comment with references, record agreement or "
            "disagreement, and resolve through an authorised reviewer. Every contribution is kept.")
paths = EpigraphyPaths(data.learning_paths("research"))
rev = InscriptionReviews(paths)
protected, principal = reviewer_gate(paths.learning, paths.ledgers)
try:
    registered = {r.reviewer_id: r for r in ReviewerRegistry(paths.learning).state().values() if r.active}
except LearningError as exc:
    registered = {}
    st.html(blocked_state("blocked", "The reviewer registry could not be read", str(exc), []))

with st.sidebar:
    st.header("Reviewer")
    if protected:
        rid = str(principal or "")                        # the signed-in reviewer, never a menu choice
    else:
        rid = st.selectbox("Reviewer (from the registry)", [""] + sorted(registered), key="ir_reviewer",
                           format_func=lambda r: r or "— choose —")
    me = registered.get(rid or "")
    actor = principal if protected else rid
    if me:
        how = "signed in with a password" if protected else "chosen here, not logged in"
        st.markdown(f"**Identity:** `{me.reviewer_id}` — {how}")
        st.markdown(f"**Authorised role:** {me.role}")

ins, _ = inscriptions_from_records()
ids = sorted({i.inscription_id for i in ins} | {x["inscription_id"] for x in rev.events()})
if not ids:
    note("No inscriptions are registered yet.")
    footer()
    st.stop()
iid = st.selectbox("Inscription", ids, key="ir_inscription")
try:
    state = rev.state(iid)
except InscriptionReviewError as exc:
    st.html(blocked_state("blocked", "The review ledger could not be read", str(exc), []))
    st.stop()

status = {"unreviewed": "No reading proposed yet", "open": "Open — no resolution yet",
          "resolved": "Resolved by an authorised reviewer", "unresolved_by_decision": "Resolved as unresolved"}
note(f"<b>Status:</b> {e(status[state['status']])}"
     + (" · <b>disagreement recorded</b>" if state["disagreement"] else "")
     + (f"<br><b>Accepted reading:</b> {e(state['accepted_reading'])}" if state["accepted_reading"] else ""))

section("Proposed readings", "exactly as written; oldest first")
for pid, p in state["proposals"].items():
    with st.container(border=True):
        st.html(f'<p style="font-size:1.15rem;white-space:pre-wrap">{e(p["reading"])}</p>'
                f"<p>by {e(p['by'])} ({e((p.get('authorization') or {}).get('role'))}) · {e(p['created_utc'])}"
                + (f" · revises {e(p['revises'])}" if p.get("revises") else "")
                + (" · <b>revised</b>" if p.get("revised_by") else "")
                + (" · started from an AI draft" if p.get("from_ai_draft") else "")
                + f" · agree {p['agree']} / disagree {p['disagree']}</p>"
                + (f"<p>{e(p['comment'])}</p>" if p.get("comment") else "")
                + "".join(f"<p>↳ {e(c['by'])}: {e(c['text'])}</p>" for c in p["comments"]))
        if me and p["by"] != me.reviewer_id:
            c1, c2 = st.columns(2)
            if c1.button("Agree", key=f"agree_{pid}"):
                rev.take_position(iid, pid, "agree", by=actor)
                st.rerun()
            if c2.button("Disagree", key=f"disagree_{pid}"):
                rev.take_position(iid, pid, "disagree", by=actor)
                st.rerun()

if me:
    section("Contribute")
    with st.form("ir_propose"):
        reading = st.text_area("Propose a complete reading (kept exactly; mark [UNCLEAR LETTER], [UNCLEAR WORD], "
                               "[ALTERNATIVE: a / b])", key="ir_reading")
        comment = st.text_input("Comment / reasoning", key="ir_comment")
        src = st.text_input("Supporting reference (source and locator, optional)", key="ir_ref")
        if st.form_submit_button("Propose reading"):
            try:
                rev.propose_reading(iid, reading, by=actor, comment=comment,
                                    references=[{"source": src, "locator": ""}] if src.strip() else None)
                st.rerun()
            except LearningError as exc:
                st.error(str(exc))
    if me.can("supersede_lower") and state["proposals"]:
        with st.form("ir_resolve"):
            choice = st.selectbox("Resolution", ["remains unresolved", *state["proposals"]], key="ir_choice")
            why = st.text_input("Reason (required)", key="ir_why")
            if st.form_submit_button("Record resolution"):
                try:
                    rev.resolve(iid, by=actor, reason=why,
                                accepted_proposal=None if choice == "remains unresolved" else choice)
                    st.rerun()
                except LearningError as exc:
                    st.error(str(exc))
else:
    note("Sign in (or, in a test store, choose a registered reviewer) in the sidebar to contribute.")

with st.expander("Full history (append-only)"):
    st.json(state["history"], expanded=False)
footer()
