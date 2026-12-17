"""Learning: the hybrid self-learning system's dashboard, model evaluation and synthetic experiments.

Every number on this page is read from the learning ledgers (``src.learning.service.status``), the
model registry, or the saved synthetic experiment report. Nothing is computed for display only and
nothing is invented: an empty store says so. Research and synthetic results are never mixed on screen.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ui.boot import boot, research

boot("Learning")

import pandas as pd
import streamlit as st
from ui import data
from ui.components import badge, blocked_state, dataset_badge, e, footer, grid, kv, note, page_header, section, stat

from src.governance import access
from src.learning import LearningError

page_header("Learning", "How the system learns",
            "Self-supervised visual representations, expert review of model output, and versioned, gated training. "
            "A model's prediction is never a label: only an expert's decision on the Review page becomes training data.")

DOMAINS = {"Research (real photographs)": "research", "Synthetic (simulation)": "synthetic"}
choice = st.segmented_control("Data domain", list(DOMAINS), default=next(iter(DOMAINS)), key="learning_domain",
                              required=True)
domain = DOMAINS[choice or next(iter(DOMAINS))]
st.html(f'<div class="etp-dataset-line">{dataset_badge(domain)}<span>'
        + ("Real research photographs. Labels come only from expert decisions; nothing synthetic is counted here."
           if domain == "research" else
           "SYNTHETIC — NOT ARCHAEOLOGICAL EVIDENCE. Decisions here are made by a simulated oracle reading the "
           "generator's ground truth; they measure the learning machinery only.") + "</span></div>")

try:
    s = data.learning_status(domain)
except (LearningError, OSError, ValueError, KeyError) as exc:  # a broken ledger must be visible, never hidden
    st.html(blocked_state("blocked", "The learning records could not be read", str(exc), []))
    footer()
    st.stop()

if s["integrity_problems"]:
    st.html(blocked_state("blocked", "A learning ledger fails its integrity check",
                          "Appends and dataset versions are refused until a person resolves this.", s["integrity_problems"]))

if domain == "research":
    with st.expander("Training readiness: verified material and blockers"):
        from src.workbench.readiness import report

        if access.viewer() == "open":
            st.json(report())
        else:
            st.info(access.reason())

tab_dash, tab_eval, tab_exp = st.tabs(["Dashboard", "Model evaluation", "Synthetic experiments"])


def _version_rows(models: list[dict]) -> pd.DataFrame:
    rows = []
    for m in models:
        val = (m.get("metrics") or {}).get("val") or {}
        rows.append({"version": m["version_id"], "status": m["status"], "strategy": m.get("strategy"),
                     "data domain": m.get("data_domain") or "unknown",
                     "dataset version": m.get("dataset_version"), "parent": m.get("parent_version") or "—",
                     "val top-1": val.get("top1"), "val macro-F1": val.get("macro_f1"),
                     "gate": "passed" if (m.get("gate") or {}).get("passed") else "failed",
                     "registered": m.get("created_utc")})
    return pd.DataFrame(rows)


with tab_dash:
    glyph, region = s["tasks"]["glyph"], s["tasks"]["region"]
    cur = glyph["current_model"]
    ssl = s.get("ssl_latest_run")
    latest_models = sorted(glyph["models"] + region["models"], key=lambda m: m.get("created_utc") or "")
    grid([
        stat(cur["version_id"] if cur else "none", "current sign-recognition model", word=True),
        stat(glyph["items"] + region["items"], "items (regions and signs)"),
        stat(glyph["verified"] + region["verified"], "verified annotations", "expert decisions only"),
        stat(glyph["states"]["unreviewed"] + region["states"]["unreviewed"], "unreviewed items"),
        stat(f'{len(ssl["history"])} epochs' if ssl else "not trained", "self-supervised encoder",
             e(f'final loss {ssl["history"][-1]["loss"]:.3f}') if ssl and ssl.get("history") else "", word=True),
        stat(latest_models[-1]["version_id"] if latest_models else "none", "latest training run", word=True),
    ], "cols-6")

    if domain == "research" and glyph["training"] == "awaiting_data":
        st.html(blocked_state(
            "waiting", "Sign recognition is awaiting expert-verified data",
            "No real Tamil-Brahmi recognition model exists. The infrastructure is in place; training starts when "
            "experts have verified enough signs in at least two classes.",
            [f"{glyph['verified']} verified sign item(s); {region['verified']} verified region item(s).",
             "A model prediction or a classical proposal is never a label.",
             "Next: review the queue on the Review page (python -m src.learning queue --task region), then "
             "python -m src.learning dataset --commit and python -m src.learning train."],
            why="What is needed?"))

    section("Review states", "every item, by its current human decision")
    st.dataframe(pd.DataFrame([{"task": t, **v["states"], "verified": v["verified"]} for t, v in s["tasks"].items()]),
                 hide_index=True, width="stretch")
    st.html(kv([("Predictions recorded (ai_prediction)", s["predictions"], False),
                ("Review decisions recorded", s["reviews"], False),
                ("Reviewers", ", ".join(s["reviewers"]) or "none yet", False),
                ("Review time recorded", f'{s["review_hours_recorded"]} h' if s["review_hours_recorded"] else "none", False)]))

    for task, t in s["tasks"].items():
        section(f"{'Signs' if task == 'glyph' else 'Inscription regions'} ({task})")
        g = t["gold_test"]
        st.html(kv([("Gold test set", f'{len(g["artifact_ids"])} artifacts from {g.get("freezes", 1)} freeze(s), cumulative '
                     f'(latest {g["entry_id"]} by {g["frozen_by"]})'
                     if g else "not frozen (python -m src.learning gold-freeze)", False),
                    ("Training", t["training"].replace("_", " "), False),
                    ("Current model", t["current_model"]["version_id"] if t["current_model"] else "none", True),
                    ("Self-supervised encoders", len(t["ssl_encoders"]), False)]))
        if t["dataset_versions"]:
            st.caption("Dataset versions (immutable; verified items only)")
            st.dataframe(pd.DataFrame([{"version": d["version"], "items": d["items"], "classes": d["classes"],
                                        "train": d["counts"]["train"], "val": d["counts"]["val"],
                                        "gold test": d["counts"]["gold_test"], "excluded": str(d["excluded"]),
                                        "fingerprint": d["fingerprint"], "created": d["created_utc"]}
                                       for d in t["dataset_versions"]]), hide_index=True, width="stretch")
        if t["models"]:
            st.caption("Model versions (registry; promotion is a named human decision)")
            st.dataframe(_version_rows(t["models"]), hide_index=True, width="stretch")
        if research() and t["history"]:
            with st.expander(f"Registry history ({len(t['history'])} events)"):
                st.dataframe(pd.DataFrame([{"event": h["event"], "version": h.get("version_id"),
                                            "by": h.get("approver") or h.get("by") or "—",
                                            "reason / note": h.get("reason") or h.get("note") or "; ".join(h.get("reasons", [])),
                                            "time": h["created_utc"]} for h in t["history"]]), hide_index=True,
                             width="stretch")
    if ssl:
        section("Self-supervised learning", "latest run")
        enc = ssl.get("encoder", {})
        st.html(kv([("Encoder", f'{enc.get("arch")} · {enc.get("parameters"):,} parameters · init {enc.get("init_used")}', False),
                    ("Pool", ssl.get("pool"), False),
                    ("Device", f'{enc.get("device")} · mixed precision {enc.get("amp")}', False),
                    ("Training time", f'{enc.get("train_seconds")} s', False),
                    ("Fingerprint", (enc.get("fingerprint") or "")[:16], True)]))
        hist = pd.DataFrame(ssl["history"]).set_index("epoch")
        st.line_chart(hist[["loss"]], y_label="contrastive loss (NT-Xent)", x_label="epoch", height=220)
        note("A self-supervised encoder learns what patches look like (strokes, texture, wear). It knows no sign, "
             "reading or meaning, and its loss is not an accuracy.")

with tab_eval:
    models = s["tasks"]["glyph"]["models"] + s["tasks"]["region"]["models"]
    if not models:
        st.html(blocked_state("waiting", "No model has been trained in this domain",
                              "Benchmark not yet available: there is nothing to evaluate."
                              + (" Real recognition needs expert-verified signs first." if domain == "research" else
                                 " Run python -m src.learning experiments to train synthetic models."), []))
    else:
        ids = [m["version_id"] for m in models]
        cur_id = (s["tasks"]["glyph"]["current_model"] or {}).get("version_id")
        vid = st.selectbox("Model version", ids, index=ids.index(cur_id) if cur_id in ids else len(ids) - 1)
        m = next(x for x in models if x["version_id"] == vid)
        met = m.get("metrics") or {}
        val, gold, tr = met.get("val") or {}, met.get("gold_test") or {}, met.get("training") or {}
        sel = val.get("selective") or {}
        grid([stat(val.get("top1"), "validation top-1"), stat(val.get("top3"), "validation top-3"),
              stat(val.get("macro_f1"), "validation macro-F1"), stat(val.get("ece"), "calibration error (ECE)"),
              stat(sel.get("coverage"), "coverage at threshold", e(f'low-confidence abstention {sel.get("abstention_rate")}')),
              stat(sel.get("selective_risk"), "selective risk", "error among answered")], "cols-6")
        cal = tr.get("calibration") or {}
        note(f"<b>Scores:</b> {e(cal.get('basis', 'not recorded'))}. A softmax score is not a probability of being "
             "right unless it was calibrated on held-out data, and even then it is a model probability on this dataset "
             "version, not an archaeological confidence. <b>Abstention</b> is low-confidence abstention below a threshold "
             "chosen on validation items of KNOWN classes; it is not open-set (unknown-class) recognition, which is not "
             "implemented: a sign of a class the model never saw can still receive a confident known-class answer.")
        g = m.get("gate") or {}
        st.html(f'<p>{badge("pass" if g.get("passed") else "blocked", "Gate passed" if g.get("passed") else "Gate failed")} '
                f'{e(g.get("basis", ""))}</p>' + "".join(f"<p>• {e(r)}</p>" for r in g.get("reasons", [])))
        c1, c2 = st.columns(2)
        with c1:
            section("Per-class (validation)")
            if val.get("per_class"):
                st.dataframe(pd.DataFrame(val["per_class"]).T, width="stretch")
        with c2:
            section("Confusion matrix (validation)", "rows = true, columns = predicted")
            if val.get("confusion_matrix"):
                st.dataframe(pd.DataFrame(val["confusion_matrix"], index=val["classes"], columns=val["classes"]),
                             width="stretch")
        if tr.get("history"):
            section("Training history")
            h = pd.DataFrame(tr["history"]).set_index("epoch")
            cols = [c for c in ("val_top1", "val_macro_f1") if c in h]
            if cols:
                st.line_chart(h[cols], y_label="validation score", x_label="epoch", height=220)
            st.caption(f"{tr.get('train_items')} training items · {tr.get('val_items')} validation items · "
                       f"{tr.get('train_seconds')} s on {tr.get('device')}"
                       + (f" · peak GPU {tr.get('peak_gpu_mib')} MiB" if tr.get("peak_gpu_mib") else ""))
        if val.get("reliability"):
            with st.expander("Reliability bins (calibration)"):
                st.dataframe(pd.DataFrame(val["reliability"]), hide_index=True, width="stretch")
        reg = m.get("regression")
        section("Regression against the parent model", "old classes, same validation items")
        if reg:
            st.html(kv([("Parent", m.get("parent_version"), True),
                        ("Old-class accuracy (parent → candidate)",
                         f'{reg["old_class_accuracy"]["parent"]} → {reg["old_class_accuracy"]["candidate"]}', False),
                        ("Worst old-class recall change", f'{reg.get("worst_drop")} ({reg.get("worst_class") or "—"})', False)]))
            if reg.get("per_class_recall_delta"):
                st.dataframe(pd.DataFrame({"recall change": reg["per_class_recall_delta"]}), width="stretch")
        else:
            st.caption("No parent model: this is a first version (gated against the majority-class baseline).")
        section("Gold test set", "reported only; never used to select or promote a model")
        if gold.get("n"):
            from src.learning.evaluation import clean_gold_status

            # a clean result stands only while its evaluation is current (no later near-duplicate link)
            clean, why = clean_gold_status(data.learning_paths(domain), vid, gold)
            st.html(kv([("Items", gold["n"], False), ("Top-1", gold.get("top1"), False), ("Top-3", gold.get("top3"), False),
                        ("Macro-F1", gold.get("macro_f1"), False), ("ECE", gold.get("ece"), False),
                        ("Clean unseen-artifact evaluation", "yes" if clean else "NO — " + why, False),
                        ("Gold items excluded (seen by this model)", gold.get("excluded_exposed_items", 0), False)]))
        else:
            st.caption(gold.get("status", "no gold-test items in this dataset version"))
        if m.get("experiment"):
            note(f"<b>Experiment-mode model</b> ({e(m['experiment'].get('mode', ''))}): reported separately, never a "
                 "real-only result, and never promotable.")
        st.caption("Sequence metrics (CER / WER) need expert readings of whole inscriptions; for real data they are "
                   "not yet available. Sign-level recognition is reported above.")

with tab_exp:
    rep = data.learning_experiments()
    if not rep:
        st.html(blocked_state("waiting", "No synthetic experiment report yet",
                              "Run python -m src.learning experiments (about 10-20 minutes on a 6 GB GPU).", []))
    else:
        st.html(f'<div class="etp-dataset-line">{dataset_badge("synthetic")}<span>{e(rep["marker"])} — '
                f'{e(rep["note"])}</span></div>')
        st.caption(f'Report {rep.get("created_utc")} · {rep.get("seconds")} s · device {rep["device"]["device"]}'
                   f' ({rep["device"].get("gpu_name") or "CPU"})')
        if any(not rep[k].get("disclosure") for k in ("A", "B", "C")):
            note("<b>This report predates the Phase 10 disclosures.</b> Read the A, B and C caveats in "
                 "docs/EVALUATION_GUIDE.md before using its numbers.")
        section("A. Self-supervised initialisation vs random initialisation", "gold-test top-1, mean ± std over seeds")
        if rep["A"].get("disclosure"):
            note(e(rep["A"]["disclosure"]))
        a = pd.DataFrame(rep["A"]["summary"])
        st.dataframe(a.pivot(index="labels_per_class", columns="arm", values="gold_top1_mean")
                     .rename_axis("labelled signs per class"), width="stretch")
        st.dataframe(a, hide_index=True, width="stretch")
        section("B. Active learning vs random selection", "EXPLORATORY · single seed · gold-test top-1 against verified labels")
        if rep["B"].get("disclosure"):
            note(e(rep["B"]["disclosure"]))
        b = pd.DataFrame(rep["B"]["comparison"])
        st.line_chart(b.set_index("verified_labels")[["active_gold_top1", "random_gold_top1"]]
                      .rename(columns={"active_gold_top1": "active", "random_gold_top1": "random"}),
                      x_label="verified labels (simulated oracle)", y_label="gold-test top-1", height=260,
                      color=["#E07A4A", "#5B9BD5"])   # orange / blue: distinct hue, colour-vision-deficiency safe
        st.dataframe(b, hide_index=True, width="stretch")
        st.caption(rep["B"].get("annotation_hours", ""))
        section("C. Incremental learning: six new classes added to a ten-class model", "EXPLORATORY · single seed")
        if rep["C"].get("disclosure"):
            note(e(rep["C"]["disclosure"]))
        st.dataframe(pd.DataFrame([{"strategy": k, "gate decision": v["decision"],
                                    "old-class accuracy (gold)": v.get("v2_gold_old_class_accuracy"),
                                    "new-class accuracy (gold)": v.get("v2_gold_new_class_accuracy"),
                                    "phase-1 model (gold)": v.get("v1_gold_old_class_accuracy"),
                                    "training items": str(v.get("composition")),
                                    "gate reasons": "; ".join((v.get("gate") or {}).get("reasons", []))}
                                   for k, v in rep["C"]["arms"].items()]), hide_index=True, width="stretch")
        note("Synthetic results are reported separately from real archaeological performance, which does not yet exist.")

footer()
