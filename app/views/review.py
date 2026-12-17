"""Active-learning review: the items the system most needs a person to look at, with the reason for
each, the model's candidates, and the decision form.

Decisions are appended to the research review ledger through ``src.learning.service.record_review``
(rules L1-L15, hash-chained). The reviewer is chosen from the reviewer registry; their role and
qualification come from it, not from what is typed here. The model's top-k candidates are shown as
AI observations; accepting one is a human decision, and only a registered expert's accept / correct
makes the item training data. A second decision on the same item by the same reviewer is recorded
as a versioned correction of the first; a higher-authority reviewer may supersede a lower one, never
the reverse. Every earlier decision stays in the history.
The synthetic domain is shown read-only: its decisions are made by the simulated oracle.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.boot import boot

boot("Review")

import pandas as pd
import streamlit as st
from ui import data
from ui.auth_ui import reviewer_gate
from ui.components import ai_panel, badge, blocked_state, dataset_badge, e, footer, kv, note, page_header, section

from src.learning import LearningError
from src.learning.items import REGION_CONVENTION, parse_region_text
from src.learning.ledger import CONFIDENCES, EVIDENCE_TYPES, ReviewLedger, ReviewRejected
from src.learning.reviewers import ReviewerRegistry, authority

page_header("Review", "What needs a person next",
            "Items chosen by active learning: the most ambiguous, most disputed, most novel or rarest. Each says why it "
            "was chosen. Accept, correct, reject, dispute or mark unreadable. Nothing is forced into a single reading.")

DOMAINS = {"Research (real photographs)": "research", "Synthetic (simulation, read-only)": "synthetic"}
c1, c2, c3 = st.columns([2.2, 1.2, 1.2])
with c1:
    dchoice = st.segmented_control("Data domain", list(DOMAINS), default=next(iter(DOMAINS)), key="review_domain",
                                   required=True)
domain = DOMAINS[dchoice or next(iter(DOMAINS))]
with c2:
    task = st.segmented_control("Task", ["region", "glyph"], default="region", key="review_task", required=True,
                                format_func=lambda t: "Inscription regions" if t == "region" else "Signs") or "region"
with c3:
    strategy = st.segmented_control("Selection", ["active", "random"], default="active", key="review_strategy",
                                    required=True) or "active"
st.html(f'<div class="etp-dataset-line">{dataset_badge(domain)}<span>'
        + ("Decisions you record here are archaeological review records: append-only, attributed to you, and "
           "tamper-evident." if domain == "research" else
           "SYNTHETIC — NOT ARCHAEOLOGICAL EVIDENCE. Read-only: synthetic items are reviewed by the simulated oracle "
           "in python -m src.learning experiments.") + "</span></div>")

paths = data.learning_paths(domain)
try:
    registered = {r.reviewer_id: r for r in ReviewerRegistry(paths).state().values() if r.active} \
        if domain == "research" else {}
except LearningError as exc:
    registered = {}
    st.html(blocked_state("blocked", "The reviewer registry could not be read", str(exc), []))
ROLE_LABEL = {"project_annotator": "Project annotator", "expert": "Expert", "senior_expert": "Senior expert"}
protected, principal = reviewer_gate(paths, paths.ledgers)
with st.sidebar:
    st.header("Reviewer")
    if domain == "research" and not registered:
        st.caption("No active reviewer is registered. The project lead starts the registry on the command line "
                   "(python -m src.learning project-status shows whether the ordinary reviewer-bootstrap or the "
                   "recorded recovery procedure applies), then registers reviewers with reviewer-add ... --commit")
    if protected:
        reviewer_id = str(principal or "")                # the signed-in reviewer, never a menu choice
    else:
        reviewer_id = st.selectbox("Reviewer (from the registry)", [""] + sorted(registered), key="reviewer_id",
                                   format_func=lambda r: (r and f"{r} · {ROLE_LABEL.get(registered[r].role, registered[r].role)}")
                                   or "— choose —")
    me = registered.get(reviewer_id or "")
    if me:
        # three different things, kept apart on purpose
        how = "signed in with a password" if protected else "chosen in this menu, not logged in"
        st.markdown(f"**Identity:** `{me.reviewer_id}` — {how}")
        st.markdown(f"**Authorised role:** {ROLE_LABEL.get(me.role, me.role)} — from the reviewer registry")
        st.caption(f"Qualification as stated at registration (self-declared, not verified): "
                   f"{me.qualification or 'none recorded'}")
        st.caption("Your decisions make training data." if "verify_training_label" in me.permissions else
                   "Your decisions are recorded as observations and wait for an expert before they can become "
                   "training data.")
    st.caption("A sign-in proves knowledge of a password, not who the person is; qualifications are recorded "
               "statements, not checked credentials. Each decision is stored with the role and permissions the "
               "registry gave this id at that moment.")

from src.learning.active import latest_queue

queue = latest_queue(paths, task)
build = st.button("Build a new queue", help="Rank the unreviewed items again with the current model and embeddings. "
                  "Writes a queue file; records no decision.", disabled=domain != "research" or (protected and principal is None))
if build:
    from src.learning.service import refresh_queue

    try:
        with st.spinner("Ranking unreviewed items…"):
            queue, _ = refresh_queue(paths, task, strategy=strategy)
        data.clear_learning_cache()
    except LearningError as exc:
        st.html(blocked_state("blocked", "The queue could not be built", str(exc), []))

if not queue or (queue.get("strategy") != strategy and not build):
    if queue and queue.get("strategy") != strategy:
        st.caption(f"The latest saved queue used the {queue['strategy']} strategy; build a new one for {strategy}.")
    if not queue:
        reasons = (["No region proposals recorded yet: python -m src.learning propose",
                    "Then build a queue here or with python -m src.learning queue --task region"] if task == "region" else
                   ["Sign items come from character regions marked on the Annotation page, or from a sign model's "
                    "predictions. None exist yet."])
        st.html(blocked_state("waiting", "No review queue yet", "Nothing has been ranked for review in this domain.",
                              reasons, why="How do items get here?"))
        footer()
        st.stop()

assert queue is not None
st.html(kv([("Strategy", queue["strategy"], False), ("Model", (queue.get("model") or {}).get("version_id") or "none yet", True),
            ("Embedding encoder", queue.get("embedding_encoder") or "none (novelty / diversity unavailable)", True),
            ("Eligible pool", queue["pool_size"], False),
            ("Excluded", ", ".join(f"{k}: {v}" for k, v in queue["excluded"].items()), False),
            ("Signals available", ", ".join(k for k, v in queue["signals_available"].items() if v) or "none", False),
            ("Built", queue["created_utc"], False)]))
note(e(queue["statement"]) + " Gold-test artifacts are never queued.")

entries = queue["entries"]
if not entries:
    st.html(blocked_state("pass", "Queue is empty", "Every eligible item has a decision.", []))
    footer()
    st.stop()

try:
    cat = data.learning_catalog(domain)
except (LearningError, OSError, ValueError, KeyError) as exc:
    st.html(blocked_state("blocked", "The learning records could not be read", str(exc), []))
    footer()
    st.stop()

labels = [f'#{x["rank"]} · {x["artifact_id"]} · {cat.status[x["item_id"]].state if x["item_id"] in cat.status else "?"}'
          for x in entries]
pick = st.selectbox("Item", range(len(entries)), format_func=lambda i: labels[i], key="review_pick")
entry = entries[pick]
item = cat.items.get(entry["item_id"])
if item is None:
    st.html(blocked_state("blocked", "Item not found", f"{entry['item_id']} is not in the current catalogue.", []))
    footer()
    st.stop()
st_now = cat.status[item.item_id]
pred = cat.predictions.get(entry.get("prediction_id") or "") or None

if st.session_state.get("_review_item") != item.item_id:
    st.session_state["_review_item"] = item.item_id
    st.session_state["_review_t0"] = time.time()

left, right = st.columns([1.6, 1])
with left:
    r = item.region
    full, crop = data.region_views(item.image_path, r["x"], r["y"], r["width"], r["height"])
    st.image(full, caption=f"{item.artifact_id} · {item.image_id} — the outlined {task} (orientation as stored, EXIF applied)")
with right:
    st.image(crop, caption="Enlarged crop (contrast-equalised viewing aid; the stored photograph is unchanged)", width=240)
    section("Why this item", f"score {entry['score']:.3f}")
    st.html("<ul>" + "".join(f"<li>{e(x)}</li>" for x in entry["reasons"]) + "</ul>")
    if entry.get("signals"):
        st.caption("Signals (0-1, rank within the pool): " + ", ".join(f"{k} {v:.2f}" for k, v in entry["signals"].items()))

section("Model candidates", "AI observation")
if pred:
    rows = "".join(f"<tr><td>{k + 1}</td><td>{e(t['label'])}</td><td>{t['score']:.3f}</td></tr>"
                   for k, t in enumerate(pred["top_k"]))
    unc = pred.get("uncertainty") or {}
    ai_panel(f'<table class="etp-table"><thead><tr><th>rank</th><th>candidate</th><th>score</th></tr></thead>'
             f"<tbody>{rows}</tbody></table>"
             f'<p>Score kind: <b>{e(pred["score_kind"].replace("_", " "))}</b>'
             + (" — a heuristic ranking value, not a probability." if pred["score_kind"] == "heuristic_score" else
                " — a raw softmax is not a probability of being right." if pred["score_kind"] == "uncalibrated_softmax" else
                " — calibrated on validation data; still a model probability, not an archaeological confidence.")
             + "</p>" + (f"<p>Uncertainty: {e(', '.join(f'{k} {v}' for k, v in unc.items() if v is not None))}</p>" if unc else "")
             + ("<p><b>The model abstained</b> (below its validated threshold).</p>" if pred.get("abstained") else "")
             + f'<p class="mono">{e(pred["model"]["version_id"])} · {e(pred["prediction_id"])}</p>')
else:
    st.caption("No model prediction for this item: record what you see.")

section("Current decisions", "the effective state")
heads = cat.heads.get(item.item_id, [])
st.html(f'<p>{badge("pass" if st_now.verified else "waiting", st_now.state)} {e(st_now.reason)}</p>')


def _rows(revs: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{"reviewer": h["reviewer"]["reviewer_id"], "role": h["reviewer"]["role"],
                          "decision": h["decision"], "label": h.get("label") or "—",
                          "readings": "; ".join(x["reading"] for x in h.get("readings", [])) or "—",
                          "supersedes": h.get("supersedes") or "—", "time": h["created_utc"], "review": h["review_id"]}
                         for h in revs])


if heads:
    st.dataframe(_rows(heads), hide_index=True, width="stretch")
history = ReviewLedger(paths).history(item.item_id)
if len(history) > len(heads):
    with st.expander(f"History: all {len(history)} decisions (superseded ones kept)"):
        st.dataframe(_rows(history), hide_index=True, width="stretch")

if domain != "research":
    note("Synthetic items are reviewed only by the simulated oracle; this view is read-only.")
    footer()
    st.stop()

section("Your decision")
if not me:
    note("Sign in (or, in a test store, choose a registered reviewer) in the sidebar to record a decision.")
    footer()
    st.stop()
assert me is not None
own = [h for h in heads if h["reviewer"]["reviewer_id"] == me.reviewer_id]
lower = [h for h in heads if h["reviewer"]["reviewer_id"] != me.reviewer_id
         and authority(h["reviewer"].get("role")) < me.authority and "supersede_lower" in me.permissions]
supersedes = own[-1]["review_id"] if own else None
if own:
    note(f"You already decided this item ({e(own[-1]['decision'])}, {e(own[-1]['review_id'])}). Recording again makes a "
         "versioned correction that supersedes it; the earlier decision stays in the history.")
elif lower:
    opts_sup = [""] + [h["review_id"] for h in lower]
    supersedes = st.selectbox("Supersede a lower-authority decision (optional)", opts_sup, key="review_supersede",
                              format_func=lambda r: (r and next(f"{h['reviewer']['reviewer_id']} ({h['reviewer']['role']}): "
                                                               f"{h['decision']}" for h in lower if h["review_id"] == r))
                              or "— no, add my own decision —") or None
DECISIONS = {"accepted": "Accept the top candidate", "corrected": "Correct it", "rejected": "Reject (no sign / no inscription here)",
             "disputed": "Disputed (record competing readings)", "unreadable": "Present but unreadable"}
opts = [d for d in DECISIONS if pred or d != "accepted"]
with st.form("review_form", clear_on_submit=False):
    decision = st.radio("Decision", opts, format_func=DECISIONS.get, key="review_decision")
    label = st.text_input("Correct label (sign reading) — for 'Correct it' on a sign", key="review_label") if task == "glyph" else ""
    region_txt = st.text_input("Corrected region x,y,width,height — for 'Correct it' on a region",
                               key="review_region", help=f"Four numbers: {REGION_CONVENTION}.",
                               placeholder="e.g. 0.12,0.30,0.25,0.10") if task == "region" else ""
    readings = st.data_editor(pd.DataFrame([{"reading": "", "confidence": "low", "source": "this_reviewer"}]),
                              num_rows="dynamic", key="review_readings", width="stretch",
                              column_config={"confidence": st.column_config.SelectboxColumn(options=list(CONFIDENCES))})
    ev_type = st.selectbox("Evidence type", ["", *EVIDENCE_TYPES], key="review_ev_type")
    ev_note = st.text_input("Evidence (what you saw, or a reference id)", key="review_ev_note")
    notes = st.text_area("Notes / unresolved uncertainty", key="review_notes")
    submitted = st.form_submit_button("Record decision")

region_problems: list[str] = []
if submitted:
    rd = [{"reading": str(x["reading"]).strip(), "confidence": x["confidence"], "source": str(x["source"]).strip()}
          for x in readings.to_dict("records") if str(x.get("reading") or "").strip()]
    region = None
    if region_txt.strip():
        region, region_problems = parse_region_text(region_txt)
    if ev_type and not ev_note.strip():
        region_problems = [*region_problems, "Evidence: describe what you saw (or a reference id) for the chosen type."]
    ev = [{"type": ev_type, "note": ev_note.strip()}] if ev_type and ev_note.strip() else []
if submitted and region_problems:
    st.html(blocked_state("blocked", "Not recorded", "Please fix the decision form:",
                          [f"Corrected region: {x}" if not x.startswith("Evidence") else x for x in region_problems],
                          why="Coordinate convention"))
    st.caption(f"Coordinate convention: {REGION_CONVENTION}.")
elif submitted:
    from src.learning.service import record_review

    try:
        rec = record_review(paths, item.item_id, decision, reviewer_id=principal or me.reviewer_id,
                            prediction_id=(pred or {}).get("prediction_id"),
                            label=(label.strip() or None) if decision == "corrected" else None, region=region,
                            readings=rd, evidence=ev, notes=notes.strip(), supersedes=supersedes,
                            seconds_spent=time.time() - st.session_state.get("_review_t0", time.time()), catalog=cat)
        data.clear_learning_cache()
        st.html(f'<p>{badge("pass", "Recorded")} {e(rec["review_id"])}: {e(rec["decision"])}'
                + (f' — label {e(rec["label"])}' if rec.get("label") else "") + "</p>")
    except ReviewRejected as exc:
        st.html(blocked_state("blocked", "Not recorded", "The decision breaks a review rule:", exc.problems,
                              why="Which rules?"))
    except LearningError as exc:
        st.html(blocked_state("blocked", "Not recorded", str(exc), []))

footer()
