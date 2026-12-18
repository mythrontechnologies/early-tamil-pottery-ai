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
from src.exploratory import costs, imaging
from src.exploratory import mapping as mp
from src.exploratory import recognise as rec
from src.exploratory import regions as rg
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


def _polarity(img: wb.Ingested, xs: dict[str, Any]) -> dict[str, Any]:
    if "polarity" not in xs:
        xs["polarity"] = imaging.stroke_polarity(img.gray(1024))
    return xs["polarity"]


def _region(img: wb.Ingested, xs: dict[str, Any]) -> tuple[dict[str, float], str]:
    st.subheader("3. Inscription region")
    pol = _polarity(img, xs)
    light = st.toggle("The strokes are lighter than the surface (for the OpenCV tools)", key="xp_light",
                      value=pol["choice"] == "light")
    st.caption(f"Measured stroke polarity: **{pol['choice']}** (light {pol['scores']['light']} / dark "
               f"{pol['scores']['dark']}; heuristic, unvalidated). Change the switch if the photograph shows "
               "otherwise.")
    if st.button("Propose inscription regions (OpenCV)", key="xp_propose"):
        cand = rg.candidates(img.rgb, image_sha256=img.sha256, polarity="light" if light else "dark")
        xs["regions"] = [{"box": c["box"], "origin": mp.MACHINE, "quality": c["quality"], "evidence": c["evidence"]}
                         for c in cand["candidates"]]
        st.session_state.pop("xp_region", None)
        if not xs["regions"]:
            st.info("Nothing was proposed. That does not mean there is no inscription: draw the region by hand.")
    if any("quality" in r for r in xs["regions"]):
        with st.expander("Region evidence (heuristic ranking, not a probability; not a detection)"):
            _table(["Region", "Quality", "Stroke-like marks", "Orientation spread", "Along long edges", "Blobs",
                    "Outside object"],
                   [[str(i), f"{r['quality']:.2f}", str(r["evidence"]["stroke_like_marks"]),
                     f"{r['evidence']['orientation_entropy']:.2f}", f"{r['evidence']['edge_aligned_fraction']:.0%}",
                     f"{r['evidence']['blob_fraction']:.0%}", f"{r['evidence']['outside_object_fraction']:.0%}"]
                    for i, r in enumerate(xs["regions"], 1) if "quality" in r])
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
    method = c[0].selectbox("Proposal method", ("refined", *seg.SIGN_METHODS), key="xp_method",
                            format_func={"refined": "Multi-scale, merge / split (default)",
                                         "components": "Connected components", "contours": "Contours"}.__getitem__)
    gap = c[1].slider("Join strokes closer than (%)", 0, 20, 0, key="xp_gap", disabled=method == "refined",
                      help="The multi-scale method tries several values itself.")
    direction = c[2].selectbox("Suggested reading direction", seg.DIRECTIONS, key="xp_dir",
                               format_func=lambda d: d.replace("_", " "))
    b = st.columns(3)
    signs: list[dict[str, Any]] = xs["signs"].setdefault(key, [])
    if b[0].button("Extract sign regions", key="xp_extract", type="primary"):
        if method == "refined":      # the working copy already has dark strokes (inverted when they are light)
            refined = seg.refine_signs(work, polarity="dark", image_sha256=img.sha256, direction=direction)
            found = [p["box"] for p in refined["boxes"]]
        else:
            found = seg.order_boxes(seg.propose_signs(work, _FULL, image_sha256=img.sha256, gap_fraction=gap / 100,
                                                      method=method, min_area_fraction=0.002), direction)
        signs[:] = [_sign(x, mp.MACHINE) for x in found]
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
    _table(["Word", "Status", "Evidence category", "Reviewed Tamil meaning", "Reviewed English gloss", "Why"],
           [[w["word"], w["status"], w.get("evidence_category", mp.CATEGORY_UNRESOLVED),
             (w["meaning_ta"] or "UNRESOLVED") if w["status"] == mp.VERIFIED else "UNRESOLVED",
             (w["meaning_en"] or "UNRESOLVED") if w["status"] == mp.VERIFIED else "UNRESOLVED", w["why"]]
            for w in res["words"]])
    evidence = [[c["form"], c["basis"], c["source"], c["as_printed"] or "—"] for w in res["words"]
                for c in w["candidates"]]
    evidence += [["(whole reading)", m["status"], m["source"], m["as_printed"]]
                 for m in res["published_whole_reading_matches"]]
    if evidence:
        st.markdown("**Evidence for matches**")
        _table(["Form", "Basis", "Source", "Interpretation as printed"], evidence)
    proposals = [c for w in res["words"] for c in w["candidates"]
                 if c.get("category") in (mp.CATEGORY_USER_SUPPLIED, mp.CATEGORY_MACHINE_GENERATED)]
    if proposals:
        with st.expander("Provisional user or machine proposals — not translations"):
            for proposal in proposals:
                st.write(f"{proposal['form']}: {proposal['meaning_ta'] or '—'} · "
                         f"{proposal['meaning_en'] or '—'} ({proposal['category']}; {proposal['basis']})")

    approved = [w for w in res["words"] if w["status"] == mp.VERIFIED]
    ta_line = " ".join(w["meaning_ta"] or "UNRESOLVED" for w in res["words"]) if approved else "UNRESOLVED"
    en_line = " ".join(w["meaning_en"] or "UNRESOLVED" for w in res["words"]) if approved else "UNRESOLVED"
    st.subheader("B. Tamil meaning (reviewed lexical evidence only)")
    _tags(mp.VERIFIED if approved else mp.UNRESOLVED)
    st.write(ta_line)
    st.subheader("C. English gloss / translation (reviewed lexical evidence only)")
    _tags(mp.VERIFIED if approved else mp.UNRESOLVED)
    st.write(en_line)
    st.caption("Word-by-word reviewed glosses only; no sentence is composed. User and machine proposals remain provisional.")
    st.markdown("**Unresolved:** " + (", ".join(f"`{w}`" for w in res["unresolved"]) or "none"))

    reviewed_res = {**res, "words": [
        {**w, "meaning_ta": w["meaning_ta"] if w["status"] == mp.VERIFIED else "",
         "meaning_en": w["meaning_en"] if w["status"] == mp.VERIFIED else ""} for w in res["words"]
    ], "tamil": ta_line, "english": en_line}
    doc = mp.report(reviewed_res, mode=mode, signs=signs, user_mappings=vocab,
                    machine_sentence_hypothesis={"tamil": sentence[0], "english": sentence[1]}, **extra)
    st.download_button("Download the evidence report (JSON)", json.dumps(doc, ensure_ascii=False, indent=2),
                       "exploratory_evidence_report.json", "application/json", key="xp_report", type="primary")


def _region_views(img: wb.Ingested, xs: dict[str, Any], box: dict[str, float], work: np.ndarray,
                  processing: dict[str, Any]) -> dict[str, Any]:
    """Measured processed views and OpenCV sign proposals for the selected region (cached per region)."""
    key = "views_" + _key(processing)
    if key not in xs:
        base = 255 - work if processing.get("inverted") else work            # the region as photographed
        pol = imaging.stroke_polarity(base)
        choice = pol["choice"] if pol["choice"] != "uncertain" else _polarity(img, xs)["choice"]
        assessed = imaging.assess_variants(base, None if choice == "uncertain" else choice)
        refined = seg.refine_signs(work, polarity="dark", image_sha256=img.sha256)
        xs[key] = {"base": base, "polarity": choice, "assessed": assessed, "opencv_signs": refined}
    return xs[key]


def _analyse(img: wb.Ingested, xs: dict[str, Any], box: dict[str, float], work: np.ndarray,
             processing: dict[str, Any], provider: rec.Provider, *, view: str, prompt: str) -> dict[str, Any]:
    """Two recognition passes on the selected region; the signs replace any earlier ones for it."""
    turned = "perspective_quad_percent" in processing or "rotation_degrees" in processing
    original = Image.fromarray(work) if turned else Image.fromarray(np.ascontiguousarray(
        wb.crop_box(np.asarray(img.rgb), box)))
    rv = _region_views(img, xs, box, work, processing)
    enhanced, chain = imaging.render(rv["base"], view, rv["polarity"])
    direction = st.session_state.get("xp_dir")
    result = rec.recognise(rec.Views(original, enhanced, enhanced_name=view, enhanced_chain=chain,
                                     region_in_source=None if turned else box,
                                     opencv_signs=[b["box"] for b in rv["opencv_signs"]["boxes"]],
                                     reading_direction=direction),
                           provider, image_sha256=img.sha256, prompt=prompt)
    signs = []
    for found, end in zip(result["signs"], rec.word_ends(result["signs"]), strict=True):
        s = _sign(found["box_in_region"], mp.MACHINE)
        s.update(value=found["value"], value_origin=mp.MACHINE if found["value"] else mp.UNRESOLVED,
                 word_end=end, candidates=found["candidates"])
        signs.append(s)
    key = _key(processing)
    xs["signs"][key] = signs
    out = {**result, "reading": mp.assemble_signs(signs)}
    xs["auto"][key] = out
    xs.setdefault("history", []).append({
        "provider": result.get("provider", provider.name),
        "prompt": prompt, "view": view, "model": result["model"], "signs": len(signs), "reading": out["reading"],
        "unreadable": result["uncertainty"]["unreadable"],
        "usd": result["cost"]["usd_estimate"] if result["cost"].get("usd_estimate") is not None else "unknown",
        "elapsed_s": result["elapsed_s"]})
    return out


def _estimate(img: wb.Ingested, box: dict[str, float], provider_name: str, model: str, n_signs: int,
              locate: bool) -> dict[str, Any]:
    """Pre-request estimate: sizes as they will be sent, the crop sheets from the OpenCV sign count."""
    h = max(1, round(box["height"] * img.height_px))
    w = max(1, round(box["width"] * img.width_px))
    sent = imaging.resized_size(*((w, h) if max(w, h) >= imaging.MIN_LONG_EDGE else
                                  (round(w * imaging.MIN_LONG_EDGE / max(w, h)),
                                   round(h * imaging.MIN_LONG_EDGE / max(w, h)))),
                                *imaging.TIERS[imaging.vision_tier(model)])
    per = rec.signs_per_sheet(model)
    n = max(1, n_signs)
    rows = min(n, per) // rec.SHEET_COLUMNS + 1
    max_tok = rec.GEMINI_MAX_TOKENS if provider_name == "gemini" else rec.MAX_TOKENS
    parts = [costs.estimate_call(model, [sent, sent], len(rec.SYSTEM) + 900, max_tok, provider=provider_name),
             costs.estimate_call(model, [(rec.SHEET_COLUMNS * rec.SHEET_CELL, rows * rec.SHEET_CELL)]
                                 * (1 + (n - 1) // per), len(rec.SYSTEM) + 300, max_tok, provider=provider_name)]
    if locate:
        whole = imaging.resized_size(img.width_px, img.height_px, *imaging.TIERS[imaging.vision_tier(model)])
        parts.append(costs.estimate_call(model, [whole], len(rec.SYSTEM) + 400, max_tok, provider=provider_name))
    priced = all(p["priced"] for p in parts)
    toks = [p["input_tokens_estimate"] for p in parts]
    return {
        "provider": provider_name,
        "requests": len(parts),
        "typical": sum(p["usd_typical"] or 0 for p in parts) if priced else None,
        "maximum": sum(p["usd_maximum"] or 0 for p in parts) if priced else None,
        "input_tokens": sum(t for t in toks if t is not None) if all(t is not None for t in toks) else None,
    }


def _provider_status_label(provider_name: str, reason: str, last_error: str | None) -> str:
    if last_error:
        return "ERROR"
    if not reason:
        return "READY"
    source, _ = rec.credentials_source(provider_name)
    if source is None and ("key" in reason.lower() or "credentials" in reason.lower()):
        return "KEY MISSING"
    return "UNAVAILABLE"


def _recognition_step(img: wb.Ingested, xs: dict[str, Any], box: dict[str, float], work: np.ndarray,
                      processing: dict[str, Any]) -> dict[str, Any] | None:
    st.subheader("4. Automatic recognition")
    configured = rec.selected_provider_name()
    provider_name = st.selectbox("Recognition provider", ["ollama", "gemini", "anthropic"],
                                 index=["ollama", "gemini", "anthropic"].index(configured)
                                 if configured in ("ollama", "gemini", "anthropic") else 0,
                                 format_func=lambda p: {"ollama": "Ollama — local", "gemini": "Gemini — cloud",
                                                        "anthropic": "Anthropic — cloud"}[p],
                                 key="xp_provider")
    display_name = rec.provider_display_name(provider_name)
    reason = rec.unavailable_reason(provider_name)
    provider = rec.configured_provider(provider_name)
    model = provider.model if provider else rec.configured_model_id(provider_name)
    last_err = xs.get("last_error")
    status_label = _provider_status_label(provider_name, reason, last_err)

    st.markdown(f"**Provider:** {display_name} (`{provider_name}`) · **Model:** `{model}` · **Status:** `{status_label}`")
    for warn in rec.provider_warnings(provider_name):
        st.warning(warn)
    if provider is None:
        st.error(f"Automatic recognition cannot run: {reason}. The manual correction tools below still work.")
    else:
        if provider_name == "gemini":
            st.caption(
                f"Sends only the selected photograph/region (never filenames, research records, secrets or "
                f"blind-review data) to Google's Gemini API (`{provider.model}`). Account eligibility, quotas and "
                "pricing are controlled by Google; on Google's free tier, submitted content may be used to improve "
                "Google products. This is an exploratory hypothesis, not a validated Tamil-Brahmi recogniser."
            )
        elif provider_name == "anthropic":
            st.caption(
                f"Sends this photograph (or the selected region) to Anthropic's API, model `{provider.model}`, "
                "billed to the configured Anthropic account. It is not a validated Tamil-Brahmi recogniser; its "
                "accuracy is unmeasured. A refused request is reported, never re-sent to another model."
            )
        else:
            st.caption(f"Image bytes are sent only to local Ollama at `{getattr(provider, 'base_url', 'localhost')}`. "
                       "No cloud fallback is used. "
                       "This is a provisional machine hypothesis, not scholarly approval.")

    with st.expander("Provider diagnostics (no image sent)"):
        sdk_ver = rec.sdk_version(provider_name) or "not installed"
        cred_kind, _ = rec.credentials_source(provider_name)
        st.caption(f"SDK version: `{sdk_ver}` · credential source: `{cred_kind or 'none'}`")
        dc1, dc2 = st.columns(2)
        if dc1.button("Check model availability", key="xp_diag_model", disabled=provider is None):
            xs["diag"] = rec.diagnose_provider(provider_name, check_model=True, smoke_test=False)
        if dc2.button("Run text smoke test", key="xp_diag_smoke", disabled=provider is None):
            xs["diag"] = rec.diagnose_provider(provider_name, check_model=True, smoke_test=True)
        if "diag" in xs:
            st.json(xs["diag"])

    auto_region = st.session_state.get("xp_region") == AUTO
    rv = _region_views(img, xs, box, work, processing)
    ranked = rv["assessed"]["ranked"]
    kept = [a.name for a in rv["assessed"]["keep"]]
    c = st.columns(2)
    binary = {a.name for a in ranked if not a.model_view}
    view = c[0].selectbox("Processed view sent with the photograph", [a.name for a in ranked], key="xp_view",
                          index=0, format_func=lambda n: n.replace("_", " ") + (" (kept)" if n in kept else "")
                          + (" (binary: loses faint strokes)" if n in binary else ""))
    prompt = c[1].selectbox("Prompt variant", list(rec.PROMPTS), key="xp_prompt",
                            index=list(rec.PROMPTS).index(rec.DEFAULT_PROMPT), format_func=lambda n: n.replace("_", " "))
    with st.expander("Why this view? (label-free measurements; not recognition accuracy)"):
        _table(["View", "Score", "Separation", "Fine strokes kept", "Spurious", "Clipped"],
               [[a.name, f"{a.score:.3f}", f"{a.separation:.2f}", f"{a.retention:.0%}", f"{a.spurious:.0%}",
                 f"{a.clipped:.0%}"] for a in ranked])
        st.caption(f"Stroke polarity: {rv['polarity']} · {rv['assessed']['note']}")

    est = _estimate(img, box, provider_name, model, len(rv["opencv_signs"]["boxes"]),
                    auto_region and not xs.get("located"))
    if provider_name == "gemini":
        cost_text = "cost unknown (Google controls account tier, quotas and pricing; not assumed free)"
        confirm_label = (f"I confirm transmitting this image to Google Gemini (`{model}`), accept "
                         f"{est['requests']} API request(s) ({cost_text}), and understand free-tier terms.")
    elif provider_name == "anthropic":
        cost_text = (f"≈ ${est['typical']:.2f} typical, at most ${est['maximum']:.2f}" if est["typical"] is not None
                     else "no price listed for this model")
        confirm_label = f"I accept {est['requests']} billable request(s), {cost_text} (estimate from list prices)"

    agreed = True if provider_name == "ollama" else st.checkbox(confirm_label, key="xp_confirm", disabled=provider is None)
    again = st.checkbox("Send a new request even if this exact analysis already ran in this session", key="xp_again")
    b1, b2 = st.columns([3, 1])
    clicked = b1.button("Analyse inscription automatically", key="xp_auto", type="primary",
                        disabled=provider is None or not agreed)
    if b2.button("Cancel / reset confirmation", key="xp_cancel"):
        xs.pop("pending", None)
        xs.pop("last_error", None)
        _reset("xp_confirm")
    pending = xs.pop("pending", False)
    cache_key = _key({**processing, "view": view, "prompt": prompt, "provider": provider_name, "model": model})
    if provider is not None and (clicked or pending):
        xs.pop("last_error", None)
        try:
            if clicked and auto_region and not xs.get("located"):   # find the writing first, then cut it out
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
                    xs["location"] = {k: found[k] for k in ("provider", "model", "usage", "raw", "calls")}
                    xs["regions"] += [{"box": r, "origin": mp.MACHINE} for r in found["regions"][1:]]
                    xs["pending"] = True
                    st.rerun()
            elif cache_key in xs.setdefault("cache", {}) and not again:
                xs["auto"][_key(processing)] = xs["cache"][cache_key]
                xs["signs"][_key(processing)] = xs["cache"][cache_key]["_signs"]
                st.info("Shown from this session's earlier identical analysis; no new request was sent.")
            else:
                with st.spinner("Reading the signs (two passes; this can take a few minutes)…"):
                    out = _analyse(img, xs, box, work, processing, provider, view=view, prompt=prompt)
                xs["cache"][cache_key] = {**out, "_signs": list(xs["signs"][_key(processing)])}
        except (rec.RecognitionError, access.Withheld) as exc:
            code = getattr(exc, "code", "ERROR")
            nxt = getattr(exc, "next_action", "")
            xs["last_error"] = code
            st.error(f"No automatic reading [{code}]: {exc}" + (f" Next action: {nxt}" if nxt else ""))
    result = xs["auto"].get(_key(processing))
    if result is None:
        return None
    _tags(mp.MACHINE, mp.PROVISIONAL)
    signs = result["signs"]
    if not signs:
        st.warning("The model reported no sign in this region.")
        return result
    u = result.get("uncertainty") or rec.uncertainty_summary(signs)
    st.write(f"**{len(signs)} signs** · {u['agreed_clear']} agreed clear · {u['passes_disagree']} passes disagree · "
             f"{u['unreadable']} unreadable · script: {result['script']} · provider `{result.get('provider', provider_name)}` "
             f"· model `{result['model']}`")
    st.markdown("**Machine draft**")
    st.code(result["reading"], language=None, wrap_lines=True)
    st.html('<div style="overflow-x:auto"><table class="etp-table"><thead><tr><th>#</th><th>Crop</th><th>Reading</th>'
            "<th>Status</th><th>Uncertainty reason</th><th>Candidates</th><th>In context / alone</th>"
            "<th>Visual evidence</th></tr></thead><tbody>"
            + "".join(
                f"<tr><td>{s['index']}</td><td><img alt='sign {s['index']}' style='height:56px' "
                f"src='data:image/png;base64,{s['crop_png_base64']}'></td>"
                f"<td>{e(s['value'] or '—')} {e(s['brahmi'])}</td><td>{e(s['status'])}</td>"
                f"<td>{e(s.get('uncertainty_reason') or '—')}</td>"
                f"<td>{e(', '.join(s['candidates']) or 'none')}</td>"
                f"<td>{e(s['reading_in_context'] or '—')} / {e(s['reading_of_crop_alone'] or '—')}</td>"
                f"<td>{e(s['visual_evidence'])}</td></tr>" for s in signs) + "</tbody></table></div>")
    for problem in result.get("problems", []):
        st.warning(problem)
    if result["limitations"]:
        st.caption(f"Model's stated limitations: {result['limitations']}")
    cost = result.get("cost") or {}
    usage = cost.get("usage") or {}
    usd_est = cost.get("usd_estimate")
    cost_disp = f"${usd_est}" if usd_est is not None else "unknown"
    think_tok = usage.get("thinking_tokens")
    tok_disp = (
        f"{usage.get('input_tokens', '—')}/{usage.get('output_tokens', '—')}"
        + (f" (thinking {think_tok})" if think_tok else "")
    )
    st.caption(f"Provenance: provider `{result.get('provider', provider_name)}`, requested `{result.get('model_requested', result['model'])}`, "
               f"served `{result['model']}` · prompt `{result.get('prompt_variant', rec.DEFAULT_PROMPT)}` version "
               f"`{result.get('prompt_version', '—')}` · tokens in/out {tok_disp} · "
               f"requests {cost.get('request_count', cost.get('calls', '—'))} · "
               f"cost {cost_disp} · {result.get('elapsed_s', '—')} s · {u['calibration']}")
    if len(xs.get("history", [])) > 1:
        with st.expander(f"This photograph's analyses in this session ({len(xs['history'])})"):
            _table(["Provider", "Prompt", "View", "Model", "Signs", "Unreadable", "Reading", "Cost", "Seconds"],
                   [[h.get("provider", "—"), h["prompt"], h["view"], h["model"], str(h["signs"]),
                     str(h["unreadable"]), h["reading"], str(h["usd"]), str(h["elapsed_s"])]
                    for h in xs["history"]])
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
                         "recognition": result,
                         "machine_original_reading": result.get("reading") if result else None,
                         "user_corrected_transcription": text,
                         "reading_report_note": "Machine output and session corrections are reported separately; "
                                                "corrections are not expert annotations."})
