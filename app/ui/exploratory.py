"""Exploratory workspace UI: photograph -> regions -> signs -> reading -> words -> Tamil / English -> report.

Everything lives in this browser session. Nothing here writes a file or a research record."""

from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.detection.proposals import rectify_quad
from src.epigraphy.linguistic import LexicalIndex
from src.exploratory import mapping as mp
from src.exploratory import recognise as rec
from src.governance import access
from src.workbench import images as wb
from src.workbench import segmentation as seg
from ui.components import badge, e

_ids = itertools.count(1)
VOCAB = "xp_vocab"
AUTO, WHOLE, HAND = "Find automatically", "Whole photograph", "Drawn by hand"
_KIND = {mp.VERIFIED: "expert", mp.PROVISIONAL: "insufficient", mp.UNRESOLVED: "neutral", mp.USER: "project",
         mp.MACHINE: "ai"}
_FULL = {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0}


def _tags(*statuses: str) -> None:
    st.html('<div class="etp-dataset-line">' + " ".join(badge(_KIND[s], s) for s in statuses) + "</div>")


def _table(head: list[str], rows: list[list[str]]) -> None:
    st.html('<div style="overflow-x:auto"><table class="etp-table"><thead><tr>'
            + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{e(c)}</td>" for c in r) + "</tr>" for r in rows)
            + "</tbody></table></div>")


def _sliders(key: str, box: dict[str, float]) -> dict[str, float]:
    """Position and size of a box, seeded from ``box``; moving them resizes it."""
    x0, y0 = round(box["x"] * 100, 1), round(box["y"] * 100, 1)
    x1 = min(100.0, round((box["x"] + box["width"]) * 100, 1))
    y1 = min(100.0, round((box["y"] + box["height"]) * 100, 1))
    c = st.columns(2)
    ax, bx = c[0].slider("Left – right (%)", 0.0, 100.0, (x0, x1), 0.1, key=f"{key}_x")
    ay, by = c[1].slider("Top – bottom (%)", 0.0, 100.0, (y0, y1), 0.1, key=f"{key}_y")
    return {"x": ax / 100, "y": ay / 100, "width": max(bx - ax, 0.5) / 100, "height": max(by - ay, 0.5) / 100}


def _state(sha: str) -> dict[str, Any]:
    return st.session_state.setdefault("xp_images", {}).setdefault(sha, {"regions": [], "signs": {}, "auto": {}})


def _sign(box: dict[str, float], origin: str) -> dict[str, Any]:
    return {"id": next(_ids), "box": box, "box_origin": origin, "value": "", "value_origin": mp.UNRESOLVED,
            "word_end": False, "candidates": []}


def _reset(*keys: str) -> None:
    for k in keys:
        st.session_state.pop(k, None)
    st.rerun()


def _fitted(image: Image.Image, caption: str) -> None:
    view = image.copy()
    view.thumbnail((960, 560))
    st.image(view, caption=caption, width="content")


# ------------------------------------------------------------------------------------------ steps


def _enhance(img: wb.Ingested) -> None:
    with st.expander("2. Image enhancement: processed views"):
        gray = img.gray(900)
        cols = st.columns(3)
        for i, name in enumerate(wb.VARIANT_NAMES):
            cols[i % 3].image(wb.variant(gray, name)[0], caption=name.replace("_", " "), width="stretch")
        st.caption("Derived viewing aids. None of them is the correct image; the photograph is not changed.")


def _region(img: wb.Ingested, xs: dict[str, Any]) -> tuple[dict[str, float], str]:
    st.subheader("3. Inscription region")
    light = st.toggle("The strokes are lighter than the surface (for the OpenCV tools)", key="xp_light")
    if st.button("Propose inscription regions (OpenCV)", key="xp_propose"):
        xs["regions"] = [{"box": p["box"], "origin": mp.MACHINE} for p in wb.propose_regions(img, light_strokes=light)]
        st.session_state.pop("xp_region", None)
        if not xs["regions"]:
            st.info("Nothing was proposed. That does not mean there is no inscription: draw the region by hand.")
    regions = xs["regions"]
    names = [AUTO, WHOLE, *[f"Region {i}" for i in range(1, len(regions) + 1)], HAND]
    pick = st.radio("Region to read", names, horizontal=True, key="xp_region", index=2 if regions else 0)
    if pick == AUTO:
        found = xs.get("located")
        base, origin = (dict(found), mp.MACHINE) if found else (dict(_FULL), mp.MACHINE)
    elif pick == WHOLE:
        base, origin = dict(_FULL), mp.USER
    elif pick == HAND:
        base, origin = {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5}, mp.USER
    else:
        r = regions[names.index(pick) - 2]
        base, origin = r["box"], r["origin"]
    box = dict(base) if pick in (AUTO, WHOLE) else _sliders(f"xp_rbox_{img.sha256[:8]}_{pick}_{len(regions)}", base)
    if pick not in (AUTO, WHOLE) and any(abs(box[k] - base[k]) > 0.002 for k in box):
        origin = mp.USER                                     # a person moved it
    boxes = [(r["box"], "machine_proposed", f"{i}") for i, r in enumerate(regions, 1)]
    if pick != AUTO or xs.get("located"):
        boxes.append((box, "new", "selected"))
    _fitted(wb.overlay(img.rgb, boxes),
            "Proposed regions (numbered) and the selected region (red)")
    with st.expander("Merge or split regions"):
        chosen = st.multiselect("Regions to merge", names[2:-1], key="xp_merge_regions")
        c = st.columns(2)
        if c[0].button("Merge these regions", key="xp_do_merge_regions", disabled=len(chosen) < 2):
            idx = [names.index(n) - 2 for n in chosen]
            merged = {"box": seg.merge([regions[i]["box"] for i in idx]), "origin": mp.USER}
            xs["regions"] = [merged, *[r for i, r in enumerate(regions) if i not in idx]]
            _reset("xp_region", "xp_merge_regions")
        if c[1].button("Split the selected region in two (left / right)", key="xp_split_region"):
            keep = [r for i, r in enumerate(regions) if pick != names[i + 2]]
            xs["regions"] = [{"box": b, "origin": mp.USER} for b in seg.split(box, 0.5)] + keep
            _reset("xp_region", "xp_merge_regions")
    return box, origin


def _working(img: wb.Ingested, box: dict[str, float]) -> tuple[np.ndarray, dict[str, Any]]:
    """The selected region at up to 2400 px, optionally perspective-corrected and rotated. A copy."""
    work = np.ascontiguousarray(wb.crop_box(img.gray(2400), box, upscale_to=640))
    record: dict[str, Any] = {"region": box}
    with st.expander("Perspective correction and rotation"):
        quad = st.text_input("Four corners of a tilted surface, x,y percent of the region (top-left; top-right; "
                             "bottom-right; bottom-left)", key="xp_quad", placeholder="10,10; 90,15; 88,80; 12,85")
        angle = st.slider("Rotate (degrees)", -180, 180, 0, key="xp_angle")
    if quad.strip():
        try:
            pts = [[float(v) for v in p.split(",")] for p in quad.split(";") if p.strip()]
            if len(pts) != 4:
                raise ValueError("four corners are needed")
            work = rectify_quad(work, [[x / 100 * work.shape[1], y / 100 * work.shape[0]] for x, y in pts])
            record["perspective_quad_percent"] = pts
        except (ValueError, cv2.error) as exc:
            st.warning(f"Perspective correction not applied: {exc}")
    if angle:
        work = wb.rotate(work, angle)
        record["rotation_degrees"] = angle
    if st.session_state.get("xp_light"):
        work = 255 - work
        record["inverted"] = True
    return work, record


def _key(record: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:10]


def _signs_step(img: wb.Ingested, work: np.ndarray, record: dict[str, Any], xs: dict[str, Any]) -> list[dict[str, Any]]:
    key = _key(record)
    c = st.columns(3)
    method = c[0].selectbox("Proposal method", seg.SIGN_METHODS, key="xp_method",
                            format_func={"components": "Connected components", "contours": "Contours"}.__getitem__)
    gap = c[1].slider("Join strokes closer than (%)", 0, 20, 0, key="xp_gap")
    direction = c[2].selectbox("Suggested reading direction", seg.DIRECTIONS, key="xp_dir",
                               format_func=lambda d: d.replace("_", " "))
    b = st.columns(3)
    signs: list[dict[str, Any]] = xs["signs"].setdefault(key, [])
    if b[0].button("Extract sign regions", key="xp_extract", type="primary"):
        found = seg.propose_signs(work, _FULL, image_sha256=img.sha256, gap_fraction=gap / 100, method=method,
                                  min_area_fraction=0.002)
        signs[:] = [_sign(x, mp.MACHINE) for x in seg.order_boxes(found, direction)]
        if not signs:
            st.info("No sign region was proposed. Try another method or gap, or add boxes by hand.")
    if b[1].button("Add a sign box by hand", key="xp_add"):
        signs.append(_sign({"x": 0.4, "y": 0.3, "width": 0.2, "height": 0.4}, mp.USER))
    if b[2].button("Re-order by direction", key="xp_reorder", disabled=not signs):
        signs[:] = seg.order_boxes(signs, direction, key=lambda s: s["box"])
    view = Image.fromarray(work).convert("RGB")
    _fitted(wb.overlay(view, [(s["box"], "machine_proposed" if s["box_origin"] == mp.MACHINE else "human_marked",
                               str(i)) for i, s in enumerate(signs, 1)], max_side=1600),
            "Selected region with numbered sign regions")
    if not signs:
        return signs
    label = {s["id"]: f"Sign {i}" for i, s in enumerate(signs, 1)}
    with st.expander("Correct the boxes: resize, merge, split, delete, reorder"):
        chosen = st.multiselect("Boxes", list(label), format_func=label.__getitem__, key=f"xp_sel_{key}")
        picked = [s for s in signs if s["id"] in chosen]
        c = st.columns(3)
        if c[0].button("Merge", key="xp_merge", disabled=len(picked) < 2):
            at = signs.index(picked[0])
            new = _sign(seg.merge([s["box"] for s in picked]), mp.USER)
            signs[:] = [s for s in signs if s["id"] not in chosen]
            signs.insert(at, new)
            _reset(f"xp_sel_{key}")
        if c[1].button("Split in two", key="xp_split", disabled=len(picked) != 1):
            at = signs.index(picked[0])
            signs[at:at + 1] = [_sign(x, mp.USER) for x in seg.split(picked[0]["box"], 0.5)]
            _reset(f"xp_sel_{key}")
        if c[2].button("Delete", key="xp_delete", disabled=not picked):
            signs[:] = [s for s in signs if s["id"] not in chosen]
            _reset(f"xp_sel_{key}")
        if len(picked) == 1:
            s = picked[0]
            box = _sliders(f"xp_sbox_{s['id']}", s["box"])
            to = int(st.number_input("Position in reading order", 1, len(signs), signs.index(s) + 1,
                                     key=f"xp_pos_{s['id']}_{signs.index(s)}"))
            if st.button("Apply size and position", key="xp_apply"):
                s["box"], s["box_origin"] = box, mp.USER
                signs.remove(s)
                signs.insert(to - 1, s)
                _reset(f"xp_sel_{key}")
    return signs


def _recognise(work: np.ndarray, signs: list[dict[str, Any]], model: dict[str, Any], paths: Any) -> None:
    """Only a promoted, admissible research recogniser reaches this (src.epigraphy.recognition)."""
    from types import SimpleNamespace

    from src.epigraphy.segmentation import classify

    items = [SimpleNamespace(item_id=str(s["id"]), artifact_id="exploratory", image_id="exploratory",
                             region=s["box"], ordered=True) for s in signs]
    for s, g in zip(signs, classify(work, items, model, paths), strict=True):
        s["candidates"] = [f"{c['sign']} {c['score']:.2f}" for c in g["candidates"]]
        top = [c["sign"] for c in g["candidates"][:2]]
        s["value"] = "" if g["uncertainty"] == "unclear" else "/".join(
            top if g["uncertainty"] == "alternative" else top[:1])
        s["value_origin"] = mp.MACHINE if s["value"] else mp.UNRESOLVED
        st.session_state[f"xp_v_{s['id']}"] = s["value"]


def _transcribe(work: np.ndarray, signs: list[dict[str, Any]], model: dict[str, Any] | None, paths: Any) -> None:
    st.caption("Change a value only where the image shows something else. Leave it empty if unclear; write a/b for "
               "alternatives. Tick 'word ends here' to set word boundaries.")
    if model is not None and st.button("Run the project's own recogniser on these crops", key="xp_recognise"):
        _recognise(work, signs, model, paths)
    for i, s in enumerate(signs, 1):
        c = st.columns([1, 3, 2], vertical_alignment="center")
        c[0].image(wb.crop_box(work, s["box"], upscale_to=96), width=80)
        vk, wk = f"xp_v_{s['id']}", f"xp_w_{s['id']}"
        st.session_state.setdefault(vk, s["value"])
        st.session_state.setdefault(wk, s["word_end"])
        value = c[1].text_input(f"Sign {i}", key=vk)
        if value != s["value"]:
            s["value"], s["value_origin"] = value, mp.USER if mp.sign_values(value) else mp.UNRESOLVED
        s["word_end"] = c[2].checkbox("word ends here", key=wk)
        note = f"{s['value_origin']} · box {s['box_origin']}"
        if s["candidates"]:
            note += " · candidates: " + ", ".join(s["candidates"])
        c[1].caption(note)


# ------------------------------------------------------------------------- shared by Image and Text Mode


def _vocabulary(words: list[str]) -> list[dict[str, str]]:
    vocab: dict[str, dict[str, str]] = st.session_state.setdefault(VOCAB, {})
    st.markdown("**Your provisional word mappings** (this session only; never added to the research lexicon)")
    with st.form("xp_vocab_form", clear_on_submit=True, border=True):
        c = st.columns(2)
        form = c[0].selectbox("Word form", words, index=None, accept_new_options=True, key="xp_vform",
                              placeholder="Choose or type a form")
        basis = c[1].text_input("Your basis or source", key="xp_vbasis")
        ta = c[0].text_input("Tamil meaning", key="xp_vta")
        en = c[1].text_input("English meaning", key="xp_ven")
        if st.form_submit_button("Add or replace mapping"):
            if form and (ta.strip() or en.strip()):
                vocab[form.strip()] = {"form": form.strip(), "meaning_ta": ta.strip(), "meaning_en": en.strip(),
                                       "basis": basis.strip()}
            else:
                st.warning("Give the word form and at least one meaning.")
    if vocab:
        c = st.columns([3, 1], vertical_alignment="bottom")
        drop = c[0].selectbox("Remove a mapping", list(vocab), key="xp_vdrop")
        if c[1].button("Remove", key="xp_vremove"):
            vocab.pop(drop, None)
            _reset("xp_vdrop")
    return list(vocab.values())


def mapping_panel(text: str, *, lexicon: Any, mode: str, signs: list[dict[str, Any]], extra: dict[str, Any],
                  hypotheses: dict[str, dict[str, str]] | None = None,
                  sentence: tuple[str, str] = ("", "")) -> None:
    """Words, Tamil, English, uncertainty and the report, for a reading from either mode."""
    index = LexicalIndex.load(lexicon)
    forms = [f for w in mp.map_reading(text)["words"] for f in w["forms"]]
    vocab = _vocabulary(list(dict.fromkeys(forms)))
    res = mp.map_reading(text, vocabulary=vocab, index=index, hypotheses=hypotheses)

    st.subheader("A. Extracted text")
    _tags(*dict.fromkeys([*(s.get("value_origin", mp.USER) for s in signs), res["status"]]))
    st.markdown("Provisional reading")
    st.code(text or " ", language=None, wrap_lines=True)
    if res["alternative_readings"]:
        st.write("Alternative readings: " + "; ".join(" / ".join(a) for a in res["alternative_readings"]))
    for p in res["problems"]:
        st.warning(p)
    values = [v for s in signs for v in mp.sign_values(s.get("value", ""))]
    if values:
        _table(["Sign", "Approved sign inventory", "Entry"],
               [[r["sign"], r["status"], r["entry"]] for r in mp.lookup_signs(values)])

    st.subheader("Word-by-word mapping")
    _table(["Word", "Status", "Tamil", "English", "Why"],
           [[w["word"], w["status"], w["meaning_ta"] or "—", w["meaning_en"] or "—", w["why"]] for w in res["words"]])
    evidence = [[c["form"], c["basis"], c["source"], c["as_printed"] or "—"] for w in res["words"]
                for c in w["candidates"]]
    evidence += [["(whole reading)", m["status"], m["source"], m["as_printed"]]
                 for m in res["published_whole_reading_matches"]]
    if evidence:
        st.markdown("**Evidence for matches**")
        _table(["Form", "Basis", "Source", "Interpretation as printed"], evidence)

    st.subheader("B. Tamil interpretation")
    _tags(res["status"])
    st.write(res["tamil"] or "Not available: no word has a Tamil meaning from the reviewed lexicon or from you.")
    st.subheader("C. English translation")
    _tags(res["status"])
    st.write(res["english"] or "Not available: no word has an English meaning from the reviewed lexicon or from you.")
    st.caption("Word-by-word gloss in reading order, not a grammatical translation.")
    if any(sentence):
        st.markdown("**Proposed sentence-level interpretation**")
        _tags(mp.MACHINE, mp.PROVISIONAL)
        st.write(" · ".join(x for x in sentence if x))
        st.caption("Composed by the recognition model from its own reading. UNVERIFIED; no scholarly evidence.")
    st.markdown("**Unresolved:** " + (", ".join(f"`{w}`" for w in res["unresolved"]) or "none"))

    doc = mp.report(res, mode=mode, signs=signs, user_mappings=vocab,
                    sentence_interpretation={"tamil": sentence[0], "english": sentence[1]}, **extra)
    st.download_button("Download the evidence report (JSON)", json.dumps(doc, ensure_ascii=False, indent=2),
                       "exploratory_evidence_report.json", "application/json", key="xp_report", type="primary")


def _analyse(img: wb.Ingested, xs: dict[str, Any], box: dict[str, float], work: np.ndarray,
             processing: dict[str, Any], provider: rec.Provider) -> None:
    """Two recognition passes on the selected region; the signs replace any earlier ones for it."""
    turned = "perspective_quad_percent" in processing or "rotation_degrees" in processing
    original = Image.fromarray(work) if turned else Image.fromarray(np.ascontiguousarray(
        wb.crop_box(np.asarray(img.rgb), box)))
    result = rec.recognise(rec.Views(original, wb.variant(work, "clahe")[0]), provider, image_sha256=img.sha256)
    signs = []
    for found, end in zip(result["signs"], rec.word_ends(result["signs"]), strict=True):
        s = _sign(found["box_in_region"], mp.MACHINE)
        s.update(value=found["value"], value_origin=mp.MACHINE if found["value"] else mp.UNRESOLVED,
                 word_end=end, candidates=found["candidates"])
        signs.append(s)
    key = _key(processing)
    xs["signs"][key] = signs
    xs["auto"][key] = {**result, "reading": mp.assemble_signs(signs)}


def _recognition_step(img: wb.Ingested, xs: dict[str, Any], box: dict[str, float], work: np.ndarray,
                      processing: dict[str, Any]) -> dict[str, Any] | None:
    st.subheader("4. Automatic recognition")
    reason = rec.unavailable_reason()
    provider = rec.configured_provider()
    if provider is None:
        st.error(f"Automatic recognition cannot run: {reason}. The manual correction tools below still work.")
    else:
        st.caption(f"Sends this photograph (or the selected region) to Anthropic's API, model `{provider.model}`, "
                   "billed to your API key. It is not a validated Tamil-Brahmi recogniser; its accuracy is unmeasured.")
    auto_region = st.session_state.get("xp_region") == AUTO
    clicked = st.button("Analyse inscription automatically", key="xp_auto", type="primary", disabled=provider is None)
    pending = xs.pop("pending", False)
    if provider is not None and (clicked or pending):
        try:
            if clicked and auto_region:          # find the writing first, then rerun to cut it out
                with st.spinner("Finding the inscription…"):
                    found = rec.locate(img.rgb, provider, image_sha256=img.sha256)
                if not found["regions"]:
                    xs.pop("located", None)
                    st.warning("The model found no incised or painted writing. Choose or draw a region to force a "
                               "reading of it.")
                else:
                    b = found["regions"][0]
                    x, y = max(0.0, b["x"] - 0.01), max(0.0, b["y"] - 0.02)
                    xs["located"] = {"x": x, "y": y, "width": min(1.0 - x, b["width"] + 0.02),
                                     "height": min(1.0 - y, b["height"] + 0.04)}
                    xs["location"] = {k: found[k] for k in ("provider", "model", "usage", "raw")}
                    xs["pending"] = True
                    st.rerun()
            else:
                with st.spinner("Reading the signs (two passes; this can take a few minutes)…"):
                    _analyse(img, xs, box, work, processing, provider)
        except (rec.RecognitionError, access.Withheld) as exc:
            st.error(f"No automatic reading: {exc}")
    result = xs["auto"].get(_key(processing))
    if result is None:
        return None
    _tags(mp.MACHINE, mp.PROVISIONAL)
    signs = result["signs"]
    if not signs:
        st.warning("The model reported no sign in this region.")
        return result
    unread = sum(s["status"] == "unreadable" for s in signs)
    st.write(f"**{len(signs)} signs** · {unread} unreadable · script: {result['script']} · model `{result['model']}`")
    st.markdown("**Machine draft**")
    st.code(result["reading"], language=None, wrap_lines=True)
    st.html('<div style="overflow-x:auto"><table class="etp-table"><thead><tr><th>#</th><th>Crop</th><th>Reading</th>'
            "<th>Status</th><th>Candidates</th><th>In context / alone</th><th>Visual evidence</th></tr></thead><tbody>"
            + "".join(
                f"<tr><td>{s['index']}</td><td><img alt='sign {s['index']}' style='height:56px' "
                f"src='data:image/png;base64,{s['crop_png_base64']}'></td>"
                f"<td>{e(s['value'] or '—')} {e(s['brahmi'])}</td><td>{e(s['status'])}</td>"
                f"<td>{e(', '.join(s['candidates']) or 'none')}</td>"
                f"<td>{e(s['reading_in_context'] or '—')} / {e(s['reading_of_crop_alone'] or '—')}</td>"
                f"<td>{e(s['visual_evidence'])}</td></tr>" for s in signs) + "</tbody></table></div>")
    if result["limitations"]:
        st.caption(f"Model's stated limitations: {result['limitations']}")
    return result


def _hypotheses(result: dict[str, Any]) -> dict[str, dict[str, str]]:
    """The model's word meanings keyed by the word AS IT READ IT: a corrected word loses its hypothesis."""
    out = {}
    for w in result["words"]:
        group = [s for s in result["signs"] if s["word_index"] == w["word_index"]]
        if group and all(s["value"] for s in group):
            out[mp.assemble_signs([{"value": s["value"]} for s in group])] = w
    return out


def image_flow(blob: bytes, name: str, record: dict[str, Any] | None, *, lexicon: Any, paths: Any) -> None:
    """The whole exploratory workflow for one photograph."""
    from src.epigraphy.recognition import promoted_recogniser

    st.warning(f"**{mp.MACHINE} / UNVERIFIED.** {mp.BANNER}")
    try:
        img = wb.ingest(blob)
    except wb.ImageRefused as exc:
        st.error(f"Processing stops at ingestion: {exc}.")
        return
    if access.blind_locked(img.sha256):
        st.error(access.LOCKED_REASON)
        return
    xs = _state(img.sha256)
    st.subheader("1. Photograph")
    _fitted(img.rgb, f"Original · {name} · SHA-256 {img.sha256[:16]}…")
    _enhance(img)
    box, origin = _region(img, xs)
    work, processing = _working(img, box)
    st.image([work, wb.variant(work, "clahe")[0], wb.variant(work, "adaptive")[0]],
             caption=["Selected region", "CLAHE", "Adaptive threshold"], width=220)
    result = _recognition_step(img, xs, box, work, processing)

    st.subheader("5. Correct the reading (optional)")
    model = promoted_recogniser(paths)
    if st.toggle("Open the manual sign tools", key="xp_manual"):
        signs = _signs_step(img, work, processing, xs)
        if signs:
            _transcribe(work, signs, model, paths)
    else:
        signs = xs["signs"].get(_key(processing), [])
    if not signs:
        st.info("Run the automatic analysis, or open the manual tools.")
        return
    st.subheader("6. Words, interpretation and report")
    text = mp.assemble_signs(signs)
    sentence = ("", "")
    if result and text == result["reading"] and sum(not s["value"] for s in signs) <= len(signs) / 2:
        sentence = (result["sentence_ta"], result["sentence_en"])
    source = ({k: record.get(k) for k in ("image_id", "artifact_id", "source_reference", "license", "rights_notes")}
              if record else {"registered": False, "note": "temporary upload; not part of the research corpus"})
    mapping_panel(text, lexicon=lexicon, mode="image", hypotheses=_hypotheses(result) if result else None,
                  sentence=sentence, signs=[
                      {"position": i, "box_in_region": s["box"], "box_origin": s["box_origin"], "value": s["value"],
                       "value_origin": s["value_origin"], "word_end": s["word_end"], "candidates": s["candidates"]}
                      for i, s in enumerate(signs, 1)],
                  extra={"image": img.facts(), "source": source, "processing": processing, "region_origin": origin,
                         "region_finding": xs.get("location") if st.session_state.get("xp_region") == AUTO else None,
                         "recognition": result})
