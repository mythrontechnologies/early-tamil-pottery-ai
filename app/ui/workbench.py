"""Image Mode workbench: quality, processed views, regions, signs and reading order, evidence.

Marks are RECORDED (src.workbench.marks) only for a registered photograph by a signed-in reviewer. Otherwise they
are a DRAFT that lives in this browser session and is never written anywhere."""

from __future__ import annotations

import io
import itertools
import json
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.detection.proposals import rectify_quad
from src.epigraphy.reader import ReadingResult, read_text
from src.governance import access
from src.workbench import images as wb
from src.workbench import segmentation as seg
from src.workbench.marks import CONDITIONS, Marks, assemble
from src.workbench.status import pipeline_status
from ui.components import e
from ui.reading_result import render_result

_ids = itertools.count(1)
PROVISIONAL = "Reading assembled from signs a person marked (provisional - not an approved reading)"


class DraftMarks:
    """The same interface as :class:`Marks`, kept in session state only."""

    recorded = False

    def __init__(self) -> None:
        self.data = st.session_state.setdefault("wb_draft", {})

    def _all(self, sha: str) -> list[dict[str, Any]]:
        return self.data.setdefault(sha, [])

    def current(self, sha: str, kind: str | None = None) -> list[dict[str, Any]]:
        return [m for m in self._all(sha) if not m["superseded_by"] and (kind is None or m["kind"] == kind)]

    def add(self, sha: str, *, kind: str, box: dict[str, float], origin: str = "human",
            method: dict[str, Any] | None = None, parent: str | None = None, condition: str = "intact",
            signs: list[str] | None = None, certainty: str = "unclear",
            supersedes: list[str] | None = None) -> None:
        mid = f"draft-{next(_ids)}"
        for m in self._all(sha):
            if m["mark_id"] in (supersedes or []):
                m["superseded_by"] = mid
        self._all(sha).append({
            "mark_id": mid, "kind": kind, "box": box, "origin": origin, "method": method, "parent": parent,
            "condition": condition, "signs": signs or [], "certainty": certainty, "superseded_by": None,
            "status": "machine_proposed" if origin == "machine_proposed" else "human_marked"})

    def reject(self, sha: str, mark_id: str) -> None:
        for m in self._all(sha):
            if m["mark_id"] == mark_id:
                m["status"] = "rejected"

    def set_order(self, sha: str, region_id: str, order: list[str]) -> None:
        st.session_state.setdefault("wb_order", {})[(sha, region_id)] = order

    def signs_in_order(self, sha: str) -> list[dict[str, Any]]:
        signs = [m for m in self.current(sha, "sign") if m["status"] != "rejected"]
        rank = {mid: i for (s, _), order in st.session_state.get("wb_order", {}).items() if s == sha
                for i, mid in enumerate(order)}
        done = sorted((m for m in signs if m["mark_id"] in rank), key=lambda m: (str(m["parent"]), rank[m["mark_id"]]))
        rest = seg.order_boxes([m for m in signs if m["mark_id"] not in rank], key=lambda m: m["box"])
        return [{**m, "order_recorded": True} for m in done] + [{**m, "order_recorded": False} for m in rest]


class RecordedMarks:
    """Marks in the append-only ledger, written by the signed-in reviewer."""

    recorded = True

    def __init__(self, ledger: Marks, image: dict[str, str], principal: Any) -> None:
        self.ledger, self.image, self.by = ledger, image, principal

    def current(self, sha: str, kind: str | None = None) -> list[dict[str, Any]]:
        return self.ledger.current(sha, kind=kind)

    def add(self, sha: str, **kw: Any) -> None:
        self.ledger.mark(by=self.by, image=self.image, **kw)

    def reject(self, sha: str, mark_id: str) -> None:
        self.ledger.reject(mark_id, by=self.by, reason="rejected in the workbench")

    def confirm(self, mark_id: str) -> None:
        self.ledger.confirm(mark_id, by=self.by, reason="confirmed against the photograph in the workbench")

    def set_order(self, sha: str, region_id: str, order: list[str]) -> None:
        self.ledger.set_order(region_id, order, by=self.by)

    def signs_in_order(self, sha: str) -> list[dict[str, Any]]:
        return self.ledger.signs_in_order(sha)


def _do(action: Any, *args: Any, **kwargs: Any) -> None:
    """Run a mark change; show the refusal instead of crashing."""
    try:
        action(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - permission, integrity or validation refusal, shown as-is
        st.error(f"Not recorded: {exc}")
    else:
        for key in ("wb_fix", "wb_replaces", "wb_region_pick", "wb_chosen"):   # they name marks that just changed
            st.session_state.pop(key, None)
        st.rerun()


def _box_inputs(prefix: str, label: str) -> dict[str, float]:
    st.caption(label)
    c = st.columns(2)
    x0, x1 = c[0].slider("Left – right (%)", 0.0, 100.0, (25.0, 75.0), 0.5, key=f"{prefix}_x")
    y0, y1 = c[1].slider("Top – bottom (%)", 0.0, 100.0, (25.0, 75.0), 0.5, key=f"{prefix}_y")
    return {"x": x0 / 100, "y": y0 / 100, "width": max(x1 - x0, 0.5) / 100, "height": max(y1 - y0, 0.5) / 100}


def _inside(region: dict[str, float], rel: dict[str, float]) -> dict[str, float]:
    return {"x": region["x"] + rel["x"] * region["width"], "y": region["y"] + rel["y"] * region["height"],
            "width": rel["width"] * region["width"], "height": rel["height"] * region["height"]}


def fitted(image: Image.Image, caption: str | None = None) -> None:
    """Show a viewing copy no taller than a screen (it still shrinks to the container on a phone)."""
    view = image.copy()
    view.thumbnail((960, 560))
    st.image(view, caption=caption, width="content")


# ------------------------------------------------------------------------------------------------- tabs


def quality_tab(img: wb.Ingested, thresholds: dict[str, float]) -> None:
    key = f"wb_quality_{img.sha256}"
    if key not in st.session_state:
        st.session_state[key] = wb.quality(img, thresholds)
    q = st.session_state[key]
    st.caption(q["_disclaimer"])
    st.write("**Flags** (uncalibrated thresholds): " + (", ".join(q["flags"]) or "none"))
    rows = {"Size": f"{q['width_px']} × {q['height_px']} ({q['megapixels']} MP)",
            "Blur (Laplacian variance, higher = sharper)": q["sharpness_laplacian_var"],
            "Contrast (std)": q["contrast_std"], "Brightness (mean of 255)": q["brightness_mean"],
            "Clipped shadows / highlights":
                f"{q['shadow_clip_fraction']:.2%} / {q['highlight_clip_fraction']:.2%}",
            **{k.replace("_", " "): v for k, v in q["observations"].items() if k != "note"}}
    st.html('<table class="etp-table"><tbody>' + "".join(
        f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in rows.items()) + "</tbody></table>")
    st.caption(q["observations"]["note"])


def processing_tab(img: wb.Ingested) -> None:
    gray = img.gray()
    c = st.columns(2)
    name = c[0].selectbox("Processed view", wb.VARIANT_NAMES, key="wb_variant")
    angle = c[1].slider("Rotate (degrees)", -180, 180, 0, key="wb_rotate")
    quad_text = st.text_input("Perspective correction: four corners as x,y percent (top-left; top-right; "
                              "bottom-right; bottom-left)", key="wb_quad", placeholder="10,10; 90,15; 88,80; 12,85")
    work = gray
    record: dict[str, Any] = {"source_sha256": img.sha256, "working_size": list(gray.shape)}
    if quad_text.strip():
        try:
            pts = [[float(v) for v in p.split(",")] for p in quad_text.split(";") if p.strip()]
            quad = [[x / 100 * work.shape[1], y / 100 * work.shape[0]] for x, y in pts]
            if len(quad) != 4:
                raise ValueError("four corners are needed")
            work = rectify_quad(work, quad)
            record["perspective_quad_percent"] = pts
        except (ValueError, cv2.error) as exc:
            st.warning(f"Perspective correction not applied: {exc}")
    if angle:
        work = wb.rotate(work, angle)
        record["rotation_degrees"] = angle
    out, identity = wb.variant(work, name)
    record.update(identity)
    st.session_state["wb_processing"] = record
    left, right = st.columns(2)
    left.image(gray, caption="Original (grayscale working copy)", width="stretch")
    right.image(out, caption=f"Derived: {name}", width="stretch")
    st.caption("Derived views are viewing aids. None is the correct representation, and the original is unchanged.")
    png = io.BytesIO()
    Image.fromarray(np.asarray(out)).save(png, "PNG")
    st.download_button("Download this derived view", png.getvalue(),
                       f"derived_{img.sha256[:12]}_{name}.png", "image/png", key="wb_dl_variant")


def regions_tab(img: wb.Ingested, store: Any) -> None:
    sha = img.sha256
    marks = store.current(sha, "inscription_region")
    proposals = st.session_state.get(f"wb_proposals_{sha}", [])
    boxes = [(m["box"], m["status"], f"R{i} {m['status']}") for i, m in enumerate(marks, 1)]
    boxes += [(p["box"], "machine_proposed", f"P{i} proposal") for i, p in enumerate(proposals, 1)]
    draw = st.toggle("Draw a region by hand", key="wb_draw")
    new_box = _box_inputs("wb_region", "New region (red box in the preview)") if draw else None
    if new_box:
        boxes.append((new_box, "new", "new"))
    fitted(wb.overlay(img.rgb, boxes))
    if new_box:
        replaces = st.selectbox("Replaces (resize an existing mark)", ["—", *[m["mark_id"] for m in marks]],
                                key="wb_replaces")
        if st.button("Save as human-marked region", key="wb_save_region"):
            _do(store.add, sha, kind="inscription_region", box=new_box,
                supersedes=[] if replaces == "—" else [replaces])
    try:
        access.require_machine_output(sha)
        allowed = True
    except access.Withheld as exc:
        allowed = False
        st.info(str(exc))
    if allowed and st.button("Propose regions (machine)", key="wb_propose"):
        st.session_state[f"wb_proposals_{sha}"] = wb.propose_regions(img)
        if not st.session_state[f"wb_proposals_{sha}"]:
            st.info("The method proposed nothing. That is not evidence that there is no inscription.")
        else:
            st.rerun()
    if proposals:
        st.caption("Machine proposals mark places with stroke-like texture. Cracks, shadows and decoration "
                   "produce them too. A proposal is not an inscription.")
    for i, p in enumerate(proposals, 1):
        c = st.columns([4, 1, 1])
        c[0].write(f"P{i} · {p['method']['name']} {p['method']['version']} · ranking value "
                   f"{p['method']['score']:.2f} (not a probability)")
        if c[1].button("Accept as mine", key=f"wb_acc_{sha[:8]}_{i}"):
            proposals.pop(i - 1)
            _do(store.add, sha, kind="inscription_region", box=p["box"], method=p["method"])
        if c[2].button("Discard", key=f"wb_dis_{sha[:8]}_{i}"):
            proposals.pop(i - 1)
            st.rerun()
    for i, m in enumerate(marks, 1):
        c = st.columns([4, 1, 1])
        c[0].write(f"R{i} · {m['status'].replace('_', ' ')}" + (f" · from {m['method']['name']}" if m["method"] else ""))
        if store.recorded and m["status"] == "human_marked" and c[1].button("Confirm", key=f"wb_cf_{m['mark_id']}"):
            _do(store.confirm, m["mark_id"])
        if m["status"] != "rejected" and c[2].button("Reject", key=f"wb_rj_{m['mark_id']}"):
            _do(store.reject, sha, m["mark_id"])


def _parse_signs(text: str) -> tuple[list[str], str]:
    signs = [s.strip() for s in text.split("/") if s.strip()]
    return signs, "unclear" if not signs else "clear" if len(signs) == 1 else "alternative"


def signs_tab(img: wb.Ingested, store: Any) -> None:
    sha, gray = img.sha256, img.gray()
    regions = [m for m in store.current(sha, "inscription_region")
               if m["status"] in ("human_marked", "expert_confirmed")]
    if not regions:
        st.info("Mark or accept a region first (Regions tab). Signs are marked inside a region.")
        return
    labels = {m["mark_id"]: f"Region {i} ({m['status'].replace('_', ' ')})" for i, m in enumerate(regions, 1)}
    rid = st.selectbox("Region", list(labels), format_func=labels.__getitem__, key="wb_region_pick")
    region = next(m for m in regions if m["mark_id"] == rid)["box"]
    signs = [m for m in store.signs_in_order(sha) if m["parent"] == rid]
    pkey = f"wb_signprops_{sha}_{rid}"
    gap = st.slider("Join strokes closer than (% of region)", 0, 20, 4, key="wb_gap")
    if st.button("Propose character boxes", key="wb_seg"):
        try:
            st.session_state[pkey] = seg.propose_signs(gray, region, image_sha256=sha, gap_fraction=gap / 100)
        except access.Withheld as exc:
            st.info(str(exc))
    props = st.session_state.get(pkey, [])
    draw = st.toggle("Draw a sign box by hand", key="wb_sign_draw")
    manual = _inside(region, _box_inputs("wb_sign", "Position inside the region")) if draw else None
    boxes = [(m["box"], m["status"], f"{i}") for i, m in enumerate(signs, 1)]
    boxes += [(b, "machine_proposed", f"c{i}") for i, b in enumerate(props, 1)]
    if manual:
        boxes.append((manual, "new", "new"))
    zoom = wb.crop_box(np.asarray(wb.overlay(img.rgb, boxes, max_side=2000)), region)
    fitted(Image.fromarray(zoom), "The selected region, with sign marks (1, 2 …) and candidates (c1 …)")

    condition = st.selectbox("Condition of the sign being added", CONDITIONS, key="wb_condition")
    text = st.text_input("Reading of the sign (leave empty if unclear; separate alternatives with /)",
                         key="wb_sign_text")
    values, certainty = _parse_signs(text)
    common = {"kind": "sign", "parent": rid, "condition": condition, "signs": values, "certainty": certainty}
    if manual and st.button("Save sign", key="wb_save_sign"):
        _do(store.add, sha, box=manual, **common)
    if props:
        chosen = st.multiselect("Candidates to use", range(len(props)), format_func=lambda i: f"c{i + 1}",
                                key="wb_chosen")
        c = st.columns(2)
        if chosen and c[0].button("Merge selected into one sign", key="wb_merge"):
            box = seg.merge([props[i] for i in chosen])
            st.session_state[pkey] = [b for i, b in enumerate(props) if i not in chosen]
            _do(store.add, sha, box=box, **common)
        if chosen and c[1].button("Add each selected as a sign", key="wb_add_each"):
            method = {"name": "connected_components", "version": "1.0.0", "parameters": {"gap_fraction": gap / 100}}
            picked = [props[i] for i in sorted(chosen)]
            st.session_state[pkey] = [b for i, b in enumerate(props) if i not in chosen]

            def add_all() -> None:
                for b in picked:      # unread: a box from a proposal says nothing about which sign it is
                    store.add(sha, box=b, kind="sign", parent=rid, method=method, condition=condition)

            _do(add_all)
    if not signs:
        st.caption("No sign is marked in this region yet.")
        return
    st.markdown("**Signs and reading order**")
    if not all(m["order_recorded"] for m in signs):
        st.caption("Order below is a proposal from position (left to right). Inscriptions need not read that way; "
                   "set the positions and save.")
    positions: dict[str, int] = {}
    for i, m in enumerate(signs, 1):
        c = st.columns([1, 1, 3, 1])
        c[0].image(wb.crop_box(gray, m["box"], upscale_to=96), width=72)
        positions[m["mark_id"]] = int(c[1].number_input("Position", 1, len(signs), i, key=f"wb_pos_{m['mark_id']}"))
        c[2].write(f"#{i} · {' / '.join(m['signs']) or 'unread'} · {m['certainty']} · {m['condition']} · "
                   f"{m['status'].replace('_', ' ')}")
        if c[3].button("Reject", key=f"wb_srj_{m['mark_id']}"):
            _do(store.reject, sha, m["mark_id"])
    if st.button("Save reading order", key="wb_order_save"):
        order = sorted(positions, key=lambda k: (positions[k], [s["mark_id"] for s in signs].index(k)))
        _do(store.set_order, sha, rid, order)
    with st.expander("Correct a reading or split a box"):
        target = st.selectbox("Sign", [m["mark_id"] for m in signs], key="wb_fix",
                              format_func=lambda k: f"#{[m['mark_id'] for m in signs].index(k) + 1}")
        m = next(s for s in signs if s["mark_id"] == target)
        if st.button("Replace its reading and condition with the fields above", key="wb_fix_save"):
            _do(store.add, sha, box=m["box"], method=m["method"], supersedes=[target], **common)
        at = st.slider("Split at (% of width)", 10, 90, 50, key="wb_split_at")
        if st.button("Split into two signs", key="wb_split"):
            a, b = seg.split(m["box"], at / 100)

            def cut() -> None:
                store.add(sha, box=a, kind="sign", parent=rid, supersedes=[target])
                store.add(sha, box=b, kind="sign", parent=rid)

            _do(cut)


def marked_reading(sha: str, store: Any, lexicon: Any) -> tuple[ReadingResult | None, list[dict[str, Any]]]:
    signs = store.signs_in_order(sha)
    if not signs:
        return None, signs
    res = read_text(assemble(signs), lexicon=lexicon)
    res.mode, res.text_label, res.text_status = "image", PROVISIONAL, "recorded" if store.recorded else "supplied"
    if not all(s["order_recorded"] for s in signs):
        res.notes.append("Reading order was not set by a person for every sign; it was proposed from position.")
    if not store.recorded:
        res.notes.append("Draft marks of this browser session; nothing has been recorded.")
    return res, signs


def status_table(rows: list[dict[str, str]]) -> None:
    """A list rather than a three-column table: long status codes stay readable on a phone."""
    st.html("<ul>" + "".join(
        f'<li style="margin-bottom:.6rem"><b>{e(r["stage"])}</b>: <code style="overflow-wrap:anywhere">'
        f'{e(r["code"])}</code><br><span style="color:var(--muted)">{e(r["detail"])}</span></li>' for r in rows)
        + "</ul>")


def evidence_tab(img: wb.Ingested, store: Any, record: dict[str, Any] | None, result: ReadingResult,
                 marked: ReadingResult | None, model: dict[str, Any] | None, presence: str) -> None:
    source = ({k: record.get(k) for k in ("image_id", "artifact_id", "source_reference", "license", "rights_notes")}
              if record else
              {"registered": False, "note": "temporary upload; not part of the research corpus",
               "user_stated_source": st.text_input("Source and licence of this upload (your statement)",
                                                   key="wb_source")})
    signs = store.signs_in_order(img.sha256)
    status = pipeline_status(presence=presence, regions=store.current(img.sha256, "inscription_region"),
                             signs=signs, model=model, result=marked or result)
    status_table(status)
    trail = {"image": img.facts(), "source": source, "processed_view": st.session_state.get("wb_processing"),
             "marks_recorded": store.recorded, "regions": store.current(img.sha256, "inscription_region"),
             "signs_in_reading_order": signs, "recognition_model": model,
             "reading_from_system": result.to_dict(),
             "reading_from_marked_signs": marked.to_dict() if marked else None, "status": status}
    st.download_button("Download the evidence trail (JSON)", json.dumps(trail, ensure_ascii=False, indent=2,
                                                                        default=str),
                       f"evidence_{img.sha256[:12]}.json", "application/json", key="wb_dl_trail")
    st.caption("To propose or dispute a reading as a named reviewer, use Inscription review; sign-inventory "
               "proposals use `python -m src.governance`.")


def candidates_table(recognition: dict[str, Any]) -> None:
    rows = recognition.get("candidates") or []
    if not rows:
        return
    st.markdown(f"**Ranked candidates** - model `{recognition.get('model_version')}`")
    st.html('<table class="etp-table"><thead><tr><th>Position</th><th>Candidates (best first)</th><th>Score kind</th>'
            '<th>Decision</th></tr></thead><tbody>' + "".join(
                f"<tr><td>{e(g['position'] + 1)}</td><td>"
                + e(", ".join(f"{c['sign']} {c['score']:.2f}" for c in g["candidates"]))
                + f"</td><td>{e(g['score_kind'])}</td><td>{e(g['uncertainty'])}</td></tr>" for g in rows)
            + "</tbody></table>")
    st.caption("The model only knows the signs of its training set: a sign it never saw can still receive a high "
               "score. An abstained sign is shown as unclear.")


def reading_tab(result: ReadingResult, marked: ReadingResult | None) -> None:
    render_result(result)
    candidates_table(result.recognition)
    if marked is not None:
        st.subheader("From marked signs")
        render_result(marked)
