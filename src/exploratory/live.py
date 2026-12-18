"""Controlled live recognition run on one photograph, with a complete evidence bundle.

    python -m src.exploratory live <photo> [--region auto|x,y,w,h] [--prompt contextual] [--compare a,b,...]
                                           [--locate] [--dry-run] [--yes] [--out outputs/live_recognition]

Writes ONLY under ``outputs/`` (git-ignored), never under ``data/``; reads the photograph without changing it.
Nothing is added to a research record. Every external API request needs ``--yes`` after the printed disclosure
and estimate; ``--dry-run`` does everything except the API calls (image preparation, regions, processed views,
sign proposals, estimate). The blind-review lock is loaded exactly as the application loads it, and the run
refuses (fails closed) when it cannot be read or the photograph is locked.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from src.governance import access
from src.workbench import images as wb
from src.workbench import segmentation as seg

from . import costs, imaging, regions
from . import recognise as rec

ROOT = Path(__file__).resolve().parents[2]
OUT_ROOT = ROOT / "outputs" / "live_recognition"
WORK_SIDE = 1600


class LiveRunError(RuntimeError):
    """The run cannot go ahead (with the reason)."""


def _safe_out(path: Path) -> Path:
    path = path.resolve()
    data = (ROOT / "data").resolve()
    if path == data or data in path.parents:
        raise LiveRunError(f"refusing to write under data/: {path}")
    return path


def _declare_lock() -> None:
    """Load the blind-review lock as the application does (src.exploratory.mode.declare). Fail closed."""
    from src.epigraphy.lexicon import EpigraphyPaths
    from src.governance.blind_review import BlindReview
    from src.learning import LearningPaths

    try:
        locked = BlindReview(EpigraphyPaths(LearningPaths.for_domain("research"))).locked_images()
    except Exception as exc:
        raise LiveRunError(f"the blind-review lock could not be read ({type(exc).__name__}); refusing to run") \
            from exc
    access.set_exploratory(locked)


def _record_for(sha: str) -> dict[str, Any] | None:
    from src.dataset.convert import read_jsonl
    from src.dataset.schema import RESEARCH_RECORDS_PATH

    if not RESEARCH_RECORDS_PATH.exists():
        return None
    return next((r for r in read_jsonl(RESEARCH_RECORDS_PATH) if r.get("image_sha256") == sha), None)


def _parse_box(text: str) -> dict[str, float]:
    x, y, w, h = (float(v) for v in text.split(","))
    if not (0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x + 1e-9 and 0 < h <= 1 - y + 1e-9):
        raise LiveRunError("--region x,y,w,h must be fractions of the photograph inside it")
    return {"x": x, "y": y, "width": w, "height": h}


def prepare(
    photo: Path,
    *,
    region: str = "auto",
    model: str | None = None,
    provider_name: str | None = None,
) -> dict[str, Any]:
    """Everything up to (not including) the API calls. Returns the in-memory state for :func:`run`."""
    _declare_lock()
    prov_name = (provider_name or rec.selected_provider_name()).lower()
    resolved_model = model or rec.configured_model_id(prov_name) or rec.DEFAULT_GEMINI_MODEL
    blob = photo.read_bytes()
    img = wb.ingest(blob)
    access.require_machine_output(img.sha256)            # raises Withheld for a locked photograph
    record = _record_for(img.sha256)
    cand = regions.candidates(img.rgb, image_sha256=img.sha256)
    if region == "auto":
        if not cand["candidates"]:
            raise LiveRunError("no region candidate was found; pass --region x,y,w,h")
        chosen = cand["candidates"][0]
        box, origin = chosen["box"], "machine_proposed (top candidate)"
    else:
        box, origin = _parse_box(region), "operator"
    full_gray = np.asarray(img.rgb.convert("L"))
    original = img.rgb.crop((round(box["x"] * img.width_px), round(box["y"] * img.height_px),
                             round((box["x"] + box["width"]) * img.width_px),
                             round((box["y"] + box["height"]) * img.height_px)))
    gray = np.asarray(original.convert("L"))
    region_pol = imaging.stroke_polarity(gray)
    photo_pol = cand["polarity"]
    polarity = region_pol["choice"] if region_pol["choice"] != "uncertain" else photo_pol["choice"]
    views = imaging.assess_variants(gray, None if polarity == "uncertain" else polarity)
    best = views["keep"][0]
    k = min(1.0, WORK_SIDE / max(gray.shape))
    work = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else gray
    signs = seg.refine_signs(work, polarity="dark" if polarity == "dark" else "light", image_sha256=img.sha256)
    sent = imaging.for_model(original, resolved_model, min_long_edge=imaging.MIN_LONG_EDGE)
    n_cells = max(1, len(signs["boxes"]))
    per_sheet = rec.signs_per_sheet(resolved_model)
    sheet_rows = min(n_cells, per_sheet) // rec.SHEET_COLUMNS + 1
    max_tok = rec.GEMINI_MAX_TOKENS if prov_name == "gemini" else rec.MAX_TOKENS
    estimate = [
        costs.estimate_call(
            resolved_model,
            [(sent.width, sent.height)] * 2,
            len(rec.SYSTEM) + len(rec.PROMPTS[rec.DEFAULT_PROMPT]),
            max_tok,
            provider=prov_name,
        ),
        costs.estimate_call(
            resolved_model,
            [(rec.SHEET_COLUMNS * rec.SHEET_CELL, sheet_rows * rec.SHEET_CELL)] * (1 + (n_cells - 1) // per_sheet),
            len(rec.SYSTEM) + len(rec.VERIFY_PROMPT),
            max_tok,
            provider=prov_name,
        ),
    ]
    return {
        "photo": photo,
        "img": img,
        "record": record,
        "full_gray_shape": list(full_gray.shape),
        "candidates": cand,
        "box": box,
        "region_origin": origin,
        "original": original,
        "gray": gray,
        "polarity": {"used": polarity, "region": region_pol, "photo": photo_pol},
        "views": views,
        "best_view": best,
        "signs": signs,
        "work_shape": list(work.shape),
        "provider": prov_name,
        "model": resolved_model,
        "sent": sent,
        "estimate": estimate,
    }


def estimate_text(state: dict[str, Any], *, prompts: list[str], locate: bool) -> tuple[str, float | None]:
    per = state["estimate"]
    prov = state.get("provider") or rec.selected_provider_name()
    n = len(prompts)
    requests_count = 2 * n + (1 if locate else 0)
    if prov == "gemini":
        lines = [
            f"provider Google Gemini ({prov}) · model {state['model']} · {requests_count} API request(s) "
            f"({n} prompt variant(s) × 2 passes" + (" + 1 locate request" if locate else "") + ")",
            "data transmission: the selected region/photograph (no filenames, records or secrets) will be sent to "
            "Google's Gemini API; on the free tier, Google may use submitted content to improve products.",
            "estimated cost: unknown (account eligibility, quotas and pricing are controlled by Google; not assumed free).",
        ]
        return "\n".join(lines), None

    one = sum(e["usd_maximum"] or 0 for e in per)
    typical = sum(e["usd_typical"] or 0 for e in per)
    extra = 0.0
    if locate:
        whole = imaging.for_model(state["img"].rgb, state["model"])
        loc = costs.estimate_call(
            state["model"],
            [(whole.width, whole.height)],
            len(rec.SYSTEM) + len(rec.LOCATE_PROMPT),
            rec.MAX_TOKENS,
            provider=prov,
        )
        extra = loc["usd_maximum"] or 0
        typical += (loc["usd_typical"] or 0) / max(1, n)
    total_max = one * n + extra
    lines = [
        f"provider {prov} · model {state['model']} · {n} prompt variant(s) × 2 requests"
        + (" + 1 locate request" if locate else ""),
        f"input per context request ≈ {per[0]['input_tokens_estimate']} tokens "
        f"(images {per[0]['image_tokens']}); crop pass ≈ {per[1]['input_tokens_estimate']} tokens",
        f"estimated cost: typical ≈ ${typical * n:.2f}, maximum ≈ ${total_max:.2f} (list prices; output "
        f"capped at {rec.MAX_TOKENS} tokens per request)",
    ]
    return "\n".join(lines), total_max


def _png_file(path: Path, image: Image.Image | np.ndarray) -> str:
    im = image if isinstance(image, Image.Image) else Image.fromarray(image)
    im.save(path, "PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bundle_dir(state: dict[str, Any], out_root: Path) -> Path:
    rid = (state["record"] or {}).get("image_id") or state["img"].sha256[:12]
    out = _safe_out(out_root) / rid / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True, exist_ok=False)
    (out / "views").mkdir()
    (out / "crops").mkdir()
    return out


def write_preparation(state: dict[str, Any], out: Path) -> dict[str, Any]:
    img = state["img"]
    cand = state["candidates"]
    wb.overlay(img.rgb, [(c["box"], "machine_proposed", f"{i} q={c['quality']}")
                         for i, c in enumerate(cand["candidates"], 1)] + [(state["box"], "new", "selected")],
               max_side=1600).save(out / "regions_overlay.jpg", quality=90)
    (out / "regions.json").write_text(json.dumps({**cand, "selected": state["box"],
                                                  "selected_origin": state["region_origin"]}, indent=1))
    region_sha = _png_file(out / "region.png", state["original"])
    view_records = []
    for v in state["views"]["ranked"]:
        rec_v = v.record()
        if v.image is not None:
            rec_v["file"] = f"views/{v.name}.png"
            rec_v["sha256"] = _png_file(out / "views" / f"{v.name}.png", v.image)
        view_records.append(rec_v)
    (out / "views" / "views.json").write_text(json.dumps(
        {"polarity": state["polarity"], "characteristics": state["views"]["characteristics"],
         "consensus_stroke_fraction": state["views"]["consensus_stroke_fraction"],
         "kept": [k.name for k in state["views"]["keep"]], "uncertain_choice": state["views"]["uncertain_choice"],
         "ranked": view_records, "note": state["views"]["note"]}, indent=1, ensure_ascii=False))
    signs = state["signs"]
    (out / "sign_proposals.json").write_text(json.dumps(
        {**{k: v for k, v in signs.items() if k != "by_scale"},
         "by_scale": {s: [b["box"] for b in bx] for s, bx in signs["by_scale"].items()},
         "frame": "normalised to region.png"}, indent=1))
    wb.overlay(state["original"], [(b["box"], "machine_proposed", str(i)) for i, b in enumerate(signs["boxes"], 1)],
               max_side=1600).save(out / "sign_proposals_overlay.jpg", quality=90)
    return {"region_png_sha256": region_sha}


def _report_md(state: dict[str, Any], result: dict[str, Any] | None, run: dict[str, Any]) -> str:
    img = state["img"]
    lines = ["# Exploratory recognition: uncertainty report", "",
             "**MACHINE-GENERATED / PROVISIONAL / UNVERIFIED.** Not a validated Tamil-Brahmi reading. No verified "
             "labels exist for this photograph, so no accuracy can be stated.", "",
             f"* Photograph SHA-256: `{img.sha256}`" + (f" · record `{state['record']['image_id']}`"
                                                        if state["record"] else " · not a registered record"),
             f"* Region (fraction of photograph): `{state['box']}` ({state['region_origin']})",
             f"* Stroke polarity used: **{state['polarity']['used']}** (region: {state['polarity']['region']['choice']}, "
             f"photograph: {state['polarity']['photo']['choice']})",
             f"* Processed view sent with the photograph: **{state['best_view'].name}** "
             f"(kept: {', '.join(k.name for k in state['views']['keep'])})",
             f"* OpenCV sign proposals: {len(state['signs']['boxes'])} at joining scale "
             f"{state['signs']['chosen_scale']}", ""]
    if result is None:
        lines += ["No recognition was run (dry run).", ""]
        return "\n".join(lines)
    u = result["uncertainty"]
    cost_usd = run.get("cost", {}).get("usd_estimate")
    cost_label = f"${cost_usd}" if cost_usd is not None else "unknown"
    lines += [f"* Provider: `{result.get('provider', 'unknown')}` · model requested `{result['model_requested']}`, "
              f"served `{result['model']}` · prompt `{result['prompt_variant']}` · prompt version `{result['prompt_version']}`",
              f"* Script (model's judgement): {result['script']} · reading direction: {result['reading_direction']}",
              f"* Cost estimate: {cost_label} · elapsed {result['elapsed_s']} s", "",
              "## Counts", "",
              f"{u['signs']} signs: {u['agreed_clear']} both passes agree and call clear · {u['agreed_uncertain']} "
              f"agree but uncertain · {u['passes_disagree']} passes disagree · {u['unreadable']} unreadable "
              f"({u['unreadable_no_strokes']} with no stroke pixels) · {u['with_alternatives']} with alternatives.",
              "", f"Calibration: {u['calibration']}.", "", "## Signs", "",
              "| # | value | status | in context | crop alone | candidates | strokes | OpenCV IoU |",
              "|---|---|---|---|---|---|---|---|"]
    for s in result["signs"]:
        lines.append(f"| {s['index']} | {s['value'] or '—'} | {s['status']} | {s['reading_in_context'] or '—'} "
                     f"({s['certainty_in_context']}) | {s['reading_of_crop_alone'] or '—'} "
                     f"({s['certainty_of_crop_alone']}) | {', '.join(s['candidates']) or '—'} | "
                     f"{s['stroke_fraction']} | {s['opencv_box_agreement_iou']} |")
    lines += ["", "## Words and interpretation (model hypotheses, unverified)", ""]
    for w in result["words"]:
        lines.append(f"* word {w['word_index']}: ta `{w['meaning_ta'] or '—'}` · en `{w['meaning_en'] or '—'}` — "
                     f"{w['reason'] or 'no reason given'}")
    lines += ["", f"Sentence (ta): {result['sentence_ta'] or '—'}", f"Sentence (en): {result['sentence_en'] or '—'}",
              "", "## Problems found in the model's answers", ""]
    lines += [f"* {p}" for p in result["problems"]] or ["* none"]
    lines += ["", f"Model's stated limitations: {result['limitations'] or '—'}", ""]
    return "\n".join(lines)


def run(state: dict[str, Any], *, out_root: Path = OUT_ROOT, prompts: list[str] | None = None, locate: bool = False,
        provider: rec.Provider | None = None, dry_run: bool = False) -> Path:
    """Write the bundle; when not a dry run, perform the recognition request(s) and save every answer."""
    prompts = prompts or [rec.DEFAULT_PROMPT]
    out = _bundle_dir(state, out_root)
    started = time.monotonic()
    prep = write_preparation(state, out)
    img = state["img"]
    best = state["best_view"]
    run_doc: dict[str, Any] = {
        "status": "MACHINE-GENERATED / PROVISIONAL / UNVERIFIED", "created_utc": datetime.now(UTC).isoformat(),
        "photograph": {**img.facts(), "file_name": state["photo"].name},
        "record": {k: (state["record"] or {}).get(k) for k in ("image_id", "artifact_id", "source_reference",
                                                               "license", "rights_notes")} if state["record"]
        else None,
        "region": {"box": state["box"], "origin": state["region_origin"], **prep},
        "processing": {"polarity": state["polarity"]["used"], "view_sent": best.name, "view_chain": best.chain,
                       "sign_proposals_scale": state["signs"]["chosen_scale"], "work_shape": state["work_shape"],
                       "model_image": state["sent"].record()},
        "provider": state.get("provider"),
        "model": state["model"], "prompt_version": rec.PROMPT_VERSION, "prompts": prompts,
        "estimate": state["estimate"], "dry_run": dry_run}
    result = None
    if not dry_run:
        if provider is None:
            raise LiveRunError("no provider: " + (rec.unavailable_reason() or "not configured"))
        views = rec.Views(state["original"], best.image if best.image is not None else state["gray"],
                          enhanced_name=best.name, enhanced_chain=best.chain, region_in_source=state["box"],
                          opencv_signs=[b["box"] for b in state["signs"]["boxes"]])
        calls: list[dict[str, Any]] = []
        if locate:
            found = rec.locate(img.rgb, provider, image_sha256=img.sha256)
            calls += found["calls"]
            (out / "locate.json").write_text(json.dumps(found, indent=1, ensure_ascii=False, default=str))
        if len(prompts) > 1:
            comparison = rec.compare_prompts(views, provider, image_sha256=img.sha256, variants=prompts)
            runs = comparison.pop("runs")
            (out / "prompt_comparison.json").write_text(json.dumps(comparison, indent=1, ensure_ascii=False))
            result = runs[prompts[0]]
            for v, r in runs.items():
                calls += r["calls"]
                (out / f"result_{v}.json").write_text(json.dumps(_strip(r, out, v), indent=1, ensure_ascii=False))
        else:
            result = rec.recognise(views, provider, image_sha256=img.sha256, prompt=prompts[0])
            calls += result["calls"]
        (out / "raw_responses.json").write_text(json.dumps(result["model_answers"], indent=1, ensure_ascii=False))
        (out / "result.json").write_text(json.dumps(_strip(result, out, "main"), indent=1, ensure_ascii=False))
        crops_frame = state["original"]
        wb.overlay(crops_frame, [(s["box_in_region"], "machine_proposed", f"{s['index']} {s['value'] or '?'}")
                                 for s in result["signs"]], max_side=1600).save(out / "model_boxes.png")
        run_doc |= {"calls": calls, "cost": costs.total(calls), "model_served": result["model"],
                    "uncertainty": result["uncertainty"]}
    run_doc["elapsed_s"] = round(time.monotonic() - started, 2)
    (out / "run.json").write_text(json.dumps(run_doc, indent=1, ensure_ascii=False, default=str))
    (out / "uncertainty_report.md").write_text(_report_md(state, result, run_doc))
    return out


def _strip(result: dict[str, Any], out: Path, tag: str) -> dict[str, Any]:
    """The result with crop images written to files instead of inline base64."""
    doc = json.loads(json.dumps(result, default=str))
    for s in doc["signs"]:
        b64 = s.pop("crop_png_base64", None)
        if b64:
            name = f"crops/{tag}_{s['index']:03d}.png"
            (out / name).write_bytes(base64.standard_b64decode(b64))
            s["crop_file"] = name
    return doc


__all__ = ["OUT_ROOT", "LiveRunError", "estimate_text", "prepare", "run", "write_preparation"]
