"""The learning workflow as plain functions, shared by the CLI and the Streamlit pages.

Every function reads the domain's ledgers and returns what it found or did; nothing here invents a
number. Writes go through the validated ledger APIs (reviews L1-L12, predictions, registry, gold).
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from . import AWAITING_DATA, LearningError, LearningPaths, check_task, domain_marker
from .active import ALConfig, build_queue, latest_queue, save_queue
from .catalog import Catalog, load_catalog
from .datasets import build_snapshot, current_gold, gold_artifacts, latest_snapshot, list_snapshots, save_snapshot
from .labels import state_counts
from .ledger import PredictionLedger, ReviewLedger, make_prediction, make_review, validate_ledgers
from .registry import Registry

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Status (the Learning dashboard)
# --------------------------------------------------------------------------- #


def latest_ssl_run(paths: LearningPaths) -> dict[str, Any] | None:
    import json

    if not paths.ssl.exists():
        return None
    runs = sorted(paths.ssl.glob("ssl_*/run.json"))
    if not runs:
        return None
    doc = json.loads(runs[-1].read_text(encoding="utf-8"))
    doc["path"] = runs[-1].parent.as_posix()
    return doc


def status(paths: LearningPaths, *, catalog: Catalog | None = None) -> dict[str, Any]:
    """Everything the dashboard shows, from the records only."""
    cat = catalog or load_catalog(paths)
    reg = Registry(paths)
    out: dict[str, Any] = {**domain_marker(paths.domain), "integrity_problems": validate_ledgers(paths), "tasks": {}}
    preds = PredictionLedger(paths).all()
    reviews = ReviewLedger(paths).all()
    out["predictions"] = len(preds)
    out["reviews"] = len(reviews)
    out["reviewers"] = sorted({r["reviewer"]["reviewer_id"] for r in reviews})
    secs = [r["seconds_spent"] for r in reviews if r.get("seconds_spent") is not None]
    out["review_hours_recorded"] = round(sum(secs) / 3600, 3) if secs else None
    for task in ("glyph", "region"):
        items = cat.of_task(task)
        st = {i: cat.status[i] for i in items}
        snaps = list_snapshots(paths, task)
        cur = reg.current(task)
        versions = reg.versions(task, "recognizer")
        out["tasks"][task] = {
            "items": len(items),
            "states": state_counts(st),
            "verified": sum(s.verified for s in st.values()),
            "verified_by_label": dict(Counter(s.label for s in st.values() if s.verified and s.label)),
            "dataset_versions": [{"version": s["version"], "items": len(s["items"]), "classes": len(s["classes"]),
                                  "counts": {p: sum(c.values()) for p, c in s["counts"].items()},
                                  "artifacts": s["artifacts"], "excluded": s["excluded"], "created_utc": s["created_utc"],
                                  "fingerprint": s["fingerprint"][:12]} for s in snaps],
            "gold_test": current_gold(paths, task),
            "current_model": cur,
            "models": versions,
            "history": reg.history(task),
            "latest_queue": latest_queue(paths, task),
            "ssl_encoders": reg.versions(task, "ssl_encoder"),
        }
        if not snaps or len((snaps[-1] if snaps else {"classes": []})["classes"]) < 2:
            out["tasks"][task]["training"] = AWAITING_DATA
        else:
            out["tasks"][task]["training"] = "ready" if not cur else "model_in_use"
    out["ssl_latest_run"] = latest_ssl_run(paths)
    return out


# --------------------------------------------------------------------------- #
# Region proposals (research) -> predictions ledger
# --------------------------------------------------------------------------- #


def propose_research(paths: LearningPaths, *, cfg: Any = None, limit: int | None = None,
                     operator: str | None = None) -> dict[str, Any]:
    """Classical proposals for every eligible research photograph not in a gold-test artifact.
    Proposals already recorded by the same method version are not recorded twice."""
    from src.dataset.schema import RESEARCH_DATA_ROOT
    from src.detection.proposals import METHOD, METHOD_VERSION, ProposalConfig, propose

    from .items import make_item, research_records

    if paths.domain != "research":
        raise LearningError("research proposals run on the research domain only")
    cfg = cfg or ProposalConfig()
    gold = gold_artifacts(paths, "region")
    existing = {p["item_id"] for p in PredictionLedger(paths).all()
                if p["model"].get("kind") == METHOD and p["model"].get("version_id") == f"{METHOD}-{METHOD_VERSION}"}
    model = {"version_id": f"{METHOD}-{METHOD_VERSION}", "kind": METHOD, "config": cfg.to_dict(),
             "operators": [operator.strip()] if operator and operator.strip() else []}
    new, skipped, images = [], {"gold_test": 0, "already_recorded": 0, "unusable": 0}, 0
    for rec in sorted(research_records().values(), key=lambda r: r["image_id"])[:limit]:
        if rec.get("research_usable") != "yes":
            skipped["unusable"] += 1
            continue
        if rec["artifact_id"] in gold:
            skipped["gold_test"] += 1
            continue
        path = RESEARCH_DATA_ROOT / rec["image_path"]
        images += 1
        for pr in propose(path, cfg):
            it = make_item("research", "region", artifact_id=rec["artifact_id"], image_id=rec["image_id"],
                           image_sha256=rec["image_sha256"], image_path=str(path), region=pr.region(),
                           source="classical_proposal", site=str(rec.get("site", "unknown")))
            if it.item_id in existing:
                skipped["already_recorded"] += 1
                continue
            existing.add(it.item_id)
            new.append(make_prediction(it, model=model, top_k=[{"label": "inscription", "score": pr.score}],
                                       score_kind="heuristic_score",
                                       uncertainty={"heuristic_score": pr.score, "strokes": pr.strokes,
                                                    "density": pr.density, "contrast": pr.contrast}))
    PredictionLedger(paths).append_many(new)
    return {"images": images, "recorded": len(new), "skipped": skipped, "model": model}


# --------------------------------------------------------------------------- #
# Embeddings and queues
# --------------------------------------------------------------------------- #


def current_ssl_encoder(paths: LearningPaths, task: str) -> dict[str, Any] | None:
    """The latest registered encoder of this domain's own data (research: real_archaeological only;
    an encoder whose domain is unknown, synthetic or mixed is never used for research queues)."""
    reg = Registry(paths)
    want = "real_archaeological" if paths.domain == "research" else "synthetic"
    v = [x for x in (reg.versions(task, "ssl_encoder") or (reg.versions("glyph", "ssl_encoder") if task == "region" else []))
         if reg.data_domain(x["version_id"]) == want]
    return v[-1] if v else None


def item_embeddings(paths: LearningPaths, cat: Catalog, item_ids: list[str], task: str) -> tuple[dict[str, np.ndarray] | None, str | None]:
    enc_v = current_ssl_encoder(paths, task)
    if not enc_v or not item_ids:
        return None, None
    from .encoder import load_encoder
    from .incremental import CropCache
    from .ssl import embed

    w = Path(enc_v["weights"])
    enc, meta = load_encoder(w if w.is_absolute() else paths.models.parent / w, enc_v["fingerprint"])
    cache = CropCache(cat.items, int(meta["input_px"]))
    E = embed(enc, cache.batch([{"item_id": i} for i in item_ids]))
    return {i: E[k] for k, i in enumerate(item_ids)}, enc_v["version_id"]


def refresh_queue(paths: LearningPaths, task: str, *, strategy: str = "active", batch: int = 20,
                  predict_with_current: bool = True) -> tuple[dict[str, Any], Path]:
    """Build and save a review queue. Glyph items are predicted with the current recogniser (when one
    is promoted) and those predictions are recorded before they are shown."""
    check_task(task)
    cat = load_catalog(paths)
    ledger = PredictionLedger(paths)
    latest = ledger.latest_for_items()
    model_info = None
    cur = Registry(paths).current(task)
    if cur and predict_with_current:
        from .incremental import CropCache
        from .recognition import load_recognizer, predict

        w = Path(cur["weights"])
        bundle = load_recognizer(w if w.is_absolute() else paths.models.parent / w, cur["fingerprint"])
        pool = [i for i, it in cat.of_task(task).items() if cat.status[i].state == "unreviewed"
                and latest.get(i, {}).get("model", {}).get("version_id") != cur["version_id"]]
        if pool:
            cache = CropCache(cat.items, int(bundle.meta.get("input_px", 64)))
            res = predict(bundle, cache.batch([{"item_id": i} for i in pool]))
            model = {"version_id": cur["version_id"], "kind": "recognizer",
                     "operators": Registry(paths).operators(cur["version_id"])}
            recs = [make_prediction(cat.items[i], model=model, top_k=r["top_k"], score_kind=r["score_kind"],
                                    uncertainty={"entropy": r["entropy"], "margin": r["margin"], "bald": r["bald"]},
                                    abstained=r["abstained"]) for i, r in zip(pool, res)]
            ledger.append_many(recs)
            latest.update({p["item_id"]: p for p in recs})
        model_info = {"version_id": cur["version_id"], "kind": "recognizer"}
    from .active import gold_closure

    gold = gold_closure(cat, task)
    pool_ids = [i for i in cat.of_task(task) if cat.status[i].state == "unreviewed"
                and cat.items[i].artifact_id not in gold]
    verified_ids = [s.item_id for s in cat.status.values() if s.verified and cat.items[s.item_id].task == task
                    and cat.items[s.item_id].artifact_id not in gold]
    emb, enc_id = item_embeddings(paths, cat, pool_ids + verified_ids, task)
    preds = {i: latest[i] for i in pool_ids if i in latest}
    if model_info is None and preds:
        kinds = Counter(p["model"]["version_id"] for p in preds.values())
        model_info = {"version_id": kinds.most_common(1)[0][0], "kind": next(iter(preds.values()))["model"]["kind"]}
    q = build_queue(cat, task, predictions=preds, model=model_info, embeddings=emb, strategy=strategy,
                    cfg=ALConfig(batch_size=batch))
    q["embedding_encoder"] = enc_id
    return q, save_queue(paths, q)


# --------------------------------------------------------------------------- #
# Reviews, gold test, datasets
# --------------------------------------------------------------------------- #


def record_review(paths: LearningPaths, item_id: str, decision: str, *, reviewer_id: str, role: str | None = None,
                  qualification: str | None = None, prediction_id: str | None = None, label: str | None = None,
                  region: dict[str, float] | None = None, readings: list[dict[str, Any]] | None = None,
                  evidence: list[dict[str, Any]] | None = None, notes: str = "", seconds_spent: float | None = None,
                  supersedes: str | None = None, commit: bool = True, catalog: Catalog | None = None) -> dict[str, Any]:
    """Build and (when ``commit``) append one review. Raises ReviewRejected with the rule numbers.

    Research: the author's role, qualification and label-verification permission come from the
    reviewer registry; a ``role`` given here must match it. Synthetic: ``role`` is the oracle's."""
    from .ledger import check_review, review_from_registry
    from .reviewers import ReviewerRegistry

    cat = catalog or load_catalog(paths)
    if item_id not in cat.items:
        raise LearningError(f"unknown item {item_id}")
    pred = cat.predictions.get(prediction_id) if prediction_id else None
    if prediction_id and pred is None:
        raise LearningError(f"unknown prediction {prediction_id}")
    kw: dict[str, Any] = {"prediction": pred, "label": label, "region": region, "readings": readings,
                          "evidence": evidence, "notes": notes, "seconds_spent": seconds_spent, "supersedes": supersedes}
    if paths.domain == "research":
        reg_r = ReviewerRegistry(paths).get(reviewer_id)
        if reg_r is not None and role is not None and role != reg_r.role:
            raise LearningError(f"{reviewer_id} is registered as {reg_r.role}, not {role}")
        rec = review_from_registry(paths, cat.items[item_id], decision, reviewer_id=reviewer_id, **kw)
    else:
        rec = make_review(cat.items[item_id], decision, reviewer_id=reviewer_id, role=role or "", qualification=qualification,
                          **kw)
    if not commit:
        problems = check_review(rec, domain=paths.domain, items=cat.items, predictions=cat.predictions,
                                existing=ReviewLedger(paths).all(),
                                reviewers=ReviewerRegistry(paths).state() if paths.domain == "research" else None)
        return {"dry_run": True, "record": rec, "problems": problems}
    return ReviewLedger(paths).append(rec, items=cat.items, predictions=cat.predictions, actor=reviewer_id)


def build_dataset(paths: LearningPaths, task: str, *, commit: bool = False, group_by: str = "artifact",
                  note: str = "") -> dict[str, Any]:
    from .exposure import effective_graph, graph_with, refresh_graph

    cat = load_catalog(paths)
    # the shared near-duplicate graph (+ the catalogue's own links + every link already recorded)
    graph = effective_graph(paths, graph_with(paths, cat.links))
    if commit:
        graph = refresh_graph(paths, graph, task=task)
    links = list(graph.links)
    snap = build_snapshot(paths, task, cat.items, cat.status, override=cat.override, links=links, group_by=group_by,
                          note=note)
    out = {"version": snap["version"], "items": len(snap["items"]), "classes": snap["classes"], "counts": snap["counts"],
           "artifacts": snap["artifacts"], "excluded": snap["excluded"], "fingerprint": snap["fingerprint"],
           "near_duplicate_links": len(links), "written": False}
    prev = latest_snapshot(paths, task)
    if prev and prev["fingerprint"] == snap["fingerprint"]:
        out |= {"version": prev["version"], "unchanged": True}
        return out
    if commit:
        p, created = save_snapshot(paths, snap)
        out |= {"written": created, "path": p.as_posix()}
    return out


def ssl_train(paths: LearningPaths, cfg: Any, *, task: str = "glyph", tag: str = "",
              resume_dir: Path | str | None = None) -> dict[str, Any]:
    """Self-supervised training for a domain; registers the encoder (kind ssl_encoder) with its data
    domain and exposure. ``resume_dir`` continues an interrupted run (same configuration)."""
    from .exposure import refresh_graph
    from .ssl import CropPool, manifest_exposure, research_photo_pool, resume_run_dir, ssl_run_dir, train_ssl

    if paths.domain == "research":
        refresh_graph(paths)                        # eligibility below excludes gold near-duplicates under this graph
    out_dir = resume_run_dir(paths, resume_dir, cfg) if resume_dir else ssl_run_dir(paths, tag)
    pool: Any
    if paths.domain == "research":
        pool, manifest = research_photo_pool(paths, cfg)
        info = {**domain_marker(paths.domain), "pool": "research photo patches", "images": len(pool),
                "eligibility_manifest": manifest, "data_domain": "real_archaeological",
                "exposure": manifest_exposure(manifest)}
    else:
        from .catalog import synthetic_source
        from .items import crops

        src = synthetic_source()
        items = [i for i in src.items if src.partitions[i.artifact_id] != "test"]
        pool = CropPool(crops(items, cfg.input_px))
        info = {**domain_marker(paths.domain), "pool": "synthetic train+val glyph crops (labels not read)",
                "items": len(items), "data_domain": "synthetic",
                "exposure": {"image_ids": sorted({i.image_id for i in items}),
                             "artifact_ids": sorted({i.artifact_id for i in items}), "dataset_version": None,
                             "dataset_fingerprint": None, "partitions_seen": ["train", "val"]}}
    res = train_ssl(pool, cfg, out_dir, run_info=info, resume=bool(resume_dir))
    ev = Registry(paths).register(task=task, kind="ssl_encoder", weights=res.encoder_path.relative_to(paths.models.parent),
                                  fingerprint=res.meta["fingerprint"], dataset_version=None,
                                  dataset_fingerprint=None, parent_version=None, strategy="simclr",
                                  metrics={"final_loss": res.history[-1]["loss"] if res.history else None,
                                           "epochs": len(res.history),
                                           "peak_gpu_mib": max((h.get("peak_gpu_mib") or 0) for h in res.history) if res.history else None},
                                  config=res.meta["config"], data_domain=info["data_domain"], exposure=info["exposure"])
    return {"version_id": ev["version_id"], "encoder": res.encoder_path.as_posix(), "run": res.run_path.as_posix(),
            "history": res.history, "meta": res.meta, "pool_info": {k: v for k, v in info.items() if k != "eligibility_manifest"}}


def record_encoder_provenance(paths: LearningPaths, version_id: str, *, by: str, reason: str) -> dict[str, Any]:
    """Migration for an encoder registered before data domain / exposure were recorded: derive both
    from the run's own ``run.json`` (its eligibility manifest), record that file's SHA-256, and append
    a ``provenance_recorded`` event. Nothing is declared unseen that the run saw."""
    import hashlib
    import json

    reg = Registry(paths)
    v = reg.get(version_id)
    if v["kind"] != "ssl_encoder":
        raise LearningError(f"{version_id} is a {v['kind']}; provenance migration is for SSL encoders")
    w = Path(v["weights"])
    run = (w if w.is_absolute() else paths.models.parent / w).parent / "run.json"
    if not run.exists():
        raise LearningError(f"{run} is missing: the exposure cannot be derived, so it stays unknown (which blocks "
                            "every gold freeze until it is recorded)")
    raw = run.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    from .ssl import manifest_exposure

    if doc.get("domain") == "research" and "eligibility_manifest" in doc:
        dd, exposure = "real_archaeological", manifest_exposure(doc["eligibility_manifest"])
    elif doc.get("dataset_type") == "synthetic":
        raise LearningError("synthetic encoders record their exposure when trained")
    else:
        raise LearningError(f"{run.name} does not say what the encoder saw; its exposure stays unknown")
    rel = run.relative_to(paths.models.parent).as_posix() if run.is_relative_to(paths.models.parent) else run.as_posix()
    return reg.record_provenance(version_id, data_domain=dd, exposure=exposure, source=rel,
                                 source_sha256=hashlib.sha256(raw).hexdigest(), by=by, reason=reason)


__all__ = [
    "build_dataset",
    "current_ssl_encoder",
    "item_embeddings",
    "latest_ssl_run",
    "propose_research",
    "record_encoder_provenance",
    "record_review",
    "refresh_queue",
    "ssl_train",
    "status",
]
