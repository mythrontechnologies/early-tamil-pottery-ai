"""Phase 10: research-integrity and model-safety guarantees, each tested by trying to break it.

Reviewer authorisation, the cumulative gold set, data exposure, active-learning gold isolation,
partition stability, stale promotion, encoder domains, region validation, supersession, concurrent
and interrupted ledger writes, SSL resume, and the closed-set limits of abstention.

Everything runs in temporary roots; no project ledger is touched."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from src.integrity import IntegrityError, append_line, journal_path, verify
from src.learning import LearningError, LearningPaths
from src.learning.active import ALConfig, build_queue
from src.learning.catalog import Catalog
from src.learning.datasets import (
    PartitionConflict,
    build_snapshot,
    current_gold,
    freeze_gold_test,
    gold_artifacts,
    list_snapshots,
    load_snapshot,
    record_partition_migration,
    save_snapshot,
    verify_snapshot,
)
from src.learning.encoder import build_encoder, save_weights
from src.learning.incremental import CropCache, _encoder_provenance, check_encoder_domain, evaluate_gold
from src.learning.items import make_item, parse_region_text, region_problems
from src.learning.labels import statuses
from src.learning.ledger import (
    PredictionLedger,
    ReviewLedger,
    ReviewRejected,
    make_prediction,
    make_review,
    review_from_registry,
)
from src.learning.recognition import ABSTAINED, REJECTION_METHOD, RecognizerConfig, predict, train_recognizer
from src.learning.registry import Registry
from src.learning.reviewers import ReviewerError, ReviewerRegistry

ROOT = Path(__file__).resolve().parents[1]
QUAL = "PhD epigraphy"
CPU = "cpu"


# --------------------------------------------------------------------------- fixtures / helpers


def _glyph(kind: str, rng: np.random.Generator, px: int = 64) -> np.ndarray:
    g = np.clip(rng.normal(170, 12, (px, px)), 0, 255).astype(np.uint8)
    c = px // 2 + int(rng.integers(-3, 4))
    if kind == "bar":
        cv2.line(g, (c, 12), (c, px - 12), 40, 4)
    elif kind == "dash":
        cv2.line(g, (12, c), (px - 12, c), 40, 4)
    elif kind == "ring":
        cv2.circle(g, (c, c), 16, 40, 4)
    else:
        cv2.line(g, (14, 14), (px - 14, px - 14), 40, 4)
        cv2.line(g, (px - 14, 14), (14, px - 14), 40, 4)
    return g


def _corpus(tmp: Path, kinds: list[str], n_art: int, per: int = 3, seed: int = 0) -> tuple[dict, dict, dict]:
    """items, truth, artifact index (one photograph per artifact, ``per`` glyphs in a row)."""
    rng = np.random.default_rng(seed)
    items, truth, index = {}, {}, {}
    for a in range(n_art):
        labs = [kinds[(a + k) % len(kinds)] for k in range(per)]
        img = np.concatenate([_glyph(lab, rng) for lab in labs], axis=1)
        p = tmp / f"c{seed}_{a}.png"
        Image.fromarray(img).save(p)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        art = f"A{seed}_{a:03d}"
        index[art] = [{"image_id": f"i{seed}_{a}", "path": str(p), "sha256": sha}]
        for k, lab in enumerate(labs):
            reg = {"x": k / per + 0.01, "y": 0.02, "width": 1 / per - 0.02, "height": 0.96}
            it = make_item("research", "glyph", artifact_id=art, image_id=f"i{seed}_{a}", image_sha256=sha,
                           image_path=str(p), region=reg, source="human_annotation", site=f"S{a % 2}")
            items[it.item_id] = it
            truth[it.item_id] = lab
    return items, truth, index


def _registry(paths: LearningPaths) -> ReviewerRegistry:
    reg = ReviewerRegistry(paths)
    reg.bootstrap("pi", qualification="PI, epigraphy", reference="charter", reason="project lead",
                  acknowledge_unauthenticated=True)
    for rid in ("e1", "e2"):
        reg.register(rid, role="expert", qualification=QUAL, granted_by="pi", reference="letter", by="pi", reason="t")
    reg.register("ann", role="project_annotator", granted_by="pi", reference="contract", by="pi", reason="t")
    return reg


@pytest.fixture
def paths(tmp_path: Path) -> LearningPaths:
    p = LearningPaths.for_domain("research", tmp_path / "learn")
    _registry(p)
    return p


def _label(paths: LearningPaths, items: dict, truth: dict, ids: list[str], who: str = "e1") -> None:
    recs = [review_from_registry(paths, items[i], "corrected", reviewer_id=who, label=truth[i]) for i in ids]
    ReviewLedger(paths).append_many(recs, items=items, predictions={})


def _catalog(paths: LearningPaths, items: dict, links: list | None = None) -> Catalog:
    heads = ReviewLedger(paths).heads()
    preds = PredictionLedger(paths).by_id()
    return Catalog(paths, items, preds, heads, statuses(items, heads, preds), links or [])


def _snapshot(paths: LearningPaths, items: dict, **kw) -> dict:
    cat = _catalog(paths, items, kw.pop("links", None))
    snap = build_snapshot(paths, "glyph", items, cat.status, links=cat.links, **kw)
    save_snapshot(paths, snap)
    return snap


def _fixture_snapshot(paths: LearningPaths) -> dict:
    """A real (empty, verifying) dataset snapshot that fixture candidates can name as their dataset."""
    snaps = list_snapshots(paths, "glyph")
    if snaps:
        return snaps[0]
    snap = build_snapshot(paths, "glyph", {}, {}, seed=1)
    save_snapshot(paths, snap)
    return snap


def _fixture_candidate(paths: LearningPaths, parent: str | None, *, metrics: dict, gate: dict, **kw) -> str:
    """Register a candidate the way the pipeline would name its references (weights file, snapshot)."""
    snap = _fixture_snapshot(paths)
    w = paths.models.parent / "w.pt"
    if not w.exists():
        w.parent.mkdir(parents=True, exist_ok=True)
        w.write_bytes(b"fixture weights")
    return Registry(paths).register(task="glyph", kind="recognizer", weights="w.pt", fingerprint="f" * 64,
                                    dataset_version=snap["version"], dataset_fingerprint=snap["fingerprint"],
                                    parent_version=parent, strategy="replay", metrics=metrics, gate=gate,
                                    **{"exposure": {"image_ids": [], "artifact_ids": []}, "operators": ["op"],
                                       "data_domain": "real_archaeological", **kw})["version_id"]


def _certify(paths: LearningPaths, vid: str) -> dict:
    """TEST FIXTURE standing in for the evaluation pipeline: record evaluation evidence for a fixture
    candidate (against the model it was gated against) and a verification of it. Fixture weights cannot
    be run, so the verification here is a stand-in, labelled as such; the real pipeline re-computes
    the metrics from the weights (incremental.verify_evaluation, tested end-to-end in the 10.2 tests)."""
    from src.learning.evaluation import build_evidence, record_evaluation, record_verification
    from src.learning.exposure import latest_graph
    from src.learning.gating import POLICY, gate

    reg = Registry(paths)
    v = reg.get(vid)
    parent = reg.get(v["gate_against"]) if v.get("gate_against") else None
    m = {"val": (v.get("metrics") or {}).get("val") or {}, "parent_val": (v.get("metrics") or {}).get("parent_val"),
         "regression": v.get("regression"), "majority_baseline": None}
    snap = load_snapshot(paths, "glyph", v["dataset_version"])
    rec = build_evidence(paths, v, parent=parent, snap=snap, metrics=m, gate_config=POLICY.to_dict(),
                         evaluation_config={"partition": "val", "device": "cpu", "input_px": 64},
                         gate_verdict=gate(m["val"], m["parent_val"], m["regression"], None, POLICY), gold=None,
                         graph_fingerprint=latest_graph(paths).fingerprint, pipeline="test_fixture")
    ev = record_evaluation(paths, rec)
    record_verification(paths, ev, m, by="test_fixture", method="test_fixture_stand_in")
    return ev


def _pred(item, label: str = "bar", model: dict | None = None) -> dict:
    return make_prediction(item, model=model or {"version_id": "recognizer-glyph-v001", "kind": "recognizer"},
                           top_k=[{"label": label, "score": 0.7}, {"label": "dash", "score": 0.2}],
                           score_kind="calibrated_probability", uncertainty={"margin": 0.5, "entropy": 0.6, "bald": 0.01})


# --------------------------------------------------------------------------- 1. reviewer authorisation


class TestReviewerRegistry:
    def test_bootstrap_and_admin_rules(self, tmp_path: Path) -> None:
        paths = LearningPaths.for_domain("research", tmp_path / "l")
        reg = ReviewerRegistry(paths)
        # an empty registry cannot be started by an ordinary (self-)registration, at any role
        for role in ("senior_expert", "expert"):
            with pytest.raises(ReviewerError, match="bootstrap"):
                reg.register("pi", role=role, qualification="PI", granted_by="pi", reference="r", by="pi", reason="r")
        with pytest.raises(ReviewerError, match="acknowledge_unauthenticated"):
            reg.bootstrap("pi", qualification="PI", reference="r", reason="r")
        ev = reg.bootstrap("pi", qualification="PI", reference="charter", reason="lead", acknowledge_unauthenticated=True)
        assert ev["source"] == "bootstrap" and ev["trust"] == "trust_on_first_use_unauthenticated"
        assert ev["qualification_status"] == "self_declared_unverified" and "cannot verify" in ev["statement"]
        reg.register("e1", role="expert", qualification=QUAL, granted_by="pi", reference="r", by="pi", reason="r")
        with pytest.raises(ReviewerError, match="manage_registry"):      # an expert cannot administer the registry
            reg.register("e9", role="expert", qualification=QUAL, granted_by="e1", reference="r", by="e1", reason="r")
        with pytest.raises(ReviewerError, match="software"):
            reg.register("model_v2", role="project_annotator", granted_by="pi", reference="r", by="pi", reason="r")
        with pytest.raises(ReviewerError, match="qualification"):
            reg.register("e3", role="expert", granted_by="pi", reference="r", by="pi", reason="r")
        with pytest.raises(ReviewerError, match="cannot be granted"):
            reg.register("a1", role="project_annotator", granted_by="pi", reference="r", by="pi", reason="r",
                         permissions=["verify_training_label"])
        with pytest.raises(ReviewerError, match="last active registry administrator"):
            reg.deactivate("pi", by="pi", reason="leaving")


class TestBootstrapAndEscalation:
    """Phase 10.1, finding 4: the trust boundary of the first administrator, and privilege escalation."""

    def test_bootstrap_happens_once(self, paths: LearningPaths) -> None:
        with pytest.raises(ReviewerError, match="already exists"):
            ReviewerRegistry(paths).bootstrap("x9", qualification="q", reference="r", reason="r",
                                              acknowledge_unauthenticated=True)

    @pytest.mark.parametrize("ledger", ["reviews.jsonl", "gold_test.jsonl", "partition_migrations.jsonl", "promotion"])
    def test_deleting_the_registry_does_not_reopen_bootstrap(self, tmp_path: Path, ledger: str) -> None:
        paths = LearningPaths.for_domain("research", tmp_path / "l")
        paths.ledgers.mkdir(parents=True)
        if ledger == "promotion":
            append_line(paths.registry, json.dumps({"event": "promoted", "version_id": "recognizer-glyph-v001"}))
        else:
            append_line(paths.ledgers / ledger, json.dumps({"some": "decision"}))
        with pytest.raises(ReviewerError, match="already has research activity"):     # (10.2: any activity)
            ReviewerRegistry(paths).bootstrap("intruder", qualification="q", reference="r", reason="r",
                                              acknowledge_unauthenticated=True)

    def test_no_self_registration_or_escalation(self, paths: LearningPaths) -> None:
        reg = ReviewerRegistry(paths)
        with pytest.raises(ReviewerError):                               # unregistered person registers themself
            reg.register("eve", role="senior_expert", qualification="q", granted_by="eve", reference="r", by="eve",
                         reason="r")
        with pytest.raises(ReviewerError, match="registers themself"):   # even an administrator
            reg.register("pi", role="expert", qualification="q", granted_by="pi", reference="r", by="pi", reason="r")
        for actor in ("e1", "ann"):                                      # non-administrators cannot create seniors
            with pytest.raises(ReviewerError, match="manage_registry"):
                reg.register(f"new_{actor}", role="senior_expert", qualification="q", granted_by=actor,
                             reference="r", by=actor, reason="r")
        with pytest.raises(ReviewerError, match="own role"):             # self-promotion
            reg.change_role("e1", role="senior_expert", qualification="q", by="e1", reason="r")
        with pytest.raises(ReviewerError, match="manage_registry"):      # an expert promoting an annotator
            reg.change_role("ann", role="senior_expert", qualification="q", by="e1", reason="r")
        with pytest.raises(ReviewerError, match="manage_registry"):      # an annotator promoting an expert
            reg.change_role("e1", role="senior_expert", qualification="q", by="ann", reason="r")
        with pytest.raises(ReviewerError, match="cannot be granted"):    # permissions beyond the role
            reg.change_role("ann", role="project_annotator", by="pi", reason="r", permissions=["manage_registry"])
        reg.register("pi2", role="senior_expert", qualification="q", granted_by="pi", reference="r", by="pi", reason="r")
        reg.deactivate("pi2", by="pi", reason="left")
        with pytest.raises(ReviewerError, match="inactive"):             # a deactivated administrator cannot act
            reg.register("x2", role="expert", qualification="q", granted_by="pi2", reference="r", by="pi2", reason="r")
        with pytest.raises(ReviewerError, match="reactivate themself"):
            reg.reactivate("pi2", by="pi2", reason="r")
        st = reg.state()
        assert st["e1"].role == "expert" and st["ann"].role == "project_annotator"
        assert not st["e1"].can("manage_registry") and not st["ann"].can("verify_training_label")

    def test_registry_records_say_qualifications_are_unverified(self, paths: LearningPaths) -> None:
        ev = ReviewerRegistry(paths).events()
        assert all(e.get("qualification_status") == "self_declared_unverified" for e in ev if e["event"] == "registered")


    def test_registry_history_is_the_audit_trail(self, paths: LearningPaths) -> None:
        reg = ReviewerRegistry(paths)
        reg.change_role("ann", role="expert", qualification="MA epigraphy", by="pi", reason="promoted after training")
        reg.deactivate("e2", by="pi", reason="left the project")
        st = reg.state()
        assert st["ann"].role == "expert" and [h["event"] for h in st["ann"].history] == ["registered", "role_changed"]
        assert not st["e2"].active
        with pytest.raises(ReviewerError, match="own role"):
            reg.change_role("pi", role="expert", qualification="x", by="pi", reason="x")
        paths.ledgers.joinpath("reviewers.jsonl").write_text(
            paths.ledgers.joinpath("reviewers.jsonl").read_text(encoding="utf-8").replace("left the project", "x"),
            encoding="utf-8")
        with pytest.raises(ReviewerError, match="integrity"):
            reg.state()

    def test_unregistered_inactive_and_role_mismatch_refused(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, _, _ = _corpus(tmp_path, ["bar", "dash"], 1)
        it = next(iter(items.values()))
        led = ReviewLedger(paths)
        stranger = make_review(it, "unreadable", reviewer_id="zz", role="expert", qualification=QUAL,
                               verifies_training_labels=True)
        with pytest.raises(ReviewRejected, match=r"L15.*not in the reviewer registry"):
            led.append(stranger, items=items, predictions={})
        claims = make_review(it, "unreadable", reviewer_id="ann", role="expert", qualification=QUAL,
                             verifies_training_labels=True)
        with pytest.raises(ReviewRejected, match="registry says 'project_annotator'"):
            led.append(claims, items=items, predictions={})
        ReviewerRegistry(paths).deactivate("e2", by="pi", reason="left")
        with pytest.raises(ReviewRejected, match="inactive"):
            led.append(review_from_registry(paths, it, "unreadable", reviewer_id="e2") | {"reviewer": {
                "reviewer_id": "e2", "role": "expert", "qualification": QUAL, "verifies_training_labels": True}},
                items=items, predictions={})

    def test_only_permitted_experts_make_training_labels(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, _ = _corpus(tmp_path, ["bar", "dash"], 3)
        ids = sorted(items)
        _label(paths, items, truth, [ids[0]], who="ann")           # an annotator: an observation only
        _label(paths, items, truth, [ids[1]], who="e1")            # an expert: a training label
        ReviewerRegistry(paths).register("e4", role="expert", qualification=QUAL, granted_by="pi", reference="r",
                                         by="pi", reason="reviews, no label authority",
                                         permissions=["accept", "correct", "reject", "dispute", "mark_unreadable",
                                                      "supersede_own"])
        _label(paths, items, truth, [ids[2]], who="e4")
        st = _catalog(paths, items).status
        assert not st[ids[0]].verified and "awaiting expert" in st[ids[0]].reason
        assert st[ids[1]].verified
        assert not st[ids[2]].verified                               # expert role without verify_training_label
        forged = make_review(items[ids[3]], "corrected", reviewer_id="e4", role="expert", qualification=QUAL,
                             label="bar", verifies_training_labels=True)
        with pytest.raises(ReviewRejected, match="verifies_training_labels"):
            ReviewLedger(paths).append(forged, items=items, predictions={})

    def test_no_self_approval_of_own_model_predictions(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, _, _ = _corpus(tmp_path, ["bar", "dash"], 1)
        it = next(iter(items.values()))
        p = _pred(it, model={"version_id": "recognizer-glyph-v001", "kind": "recognizer", "operators": ["e1"]})
        PredictionLedger(paths).append_many([p])
        preds = {p["prediction_id"]: p}
        with pytest.raises(ReviewRejected, match="L13"):
            ReviewLedger(paths).append(review_from_registry(paths, it, "accepted", reviewer_id="e1", prediction=p),
                                       items=items, predictions=preds)
        ReviewLedger(paths).append(review_from_registry(paths, it, "accepted", reviewer_id="e2", prediction=p),
                                   items=items, predictions=preds)


# --------------------------------------------------------------------------- 8. supersession


class TestSupersession:
    def _two(self, paths: LearningPaths, tmp_path: Path) -> tuple:
        items, _, _ = _corpus(tmp_path, ["bar", "dash"], 1)
        it = next(iter(items.values()))
        p = _pred(it)
        PredictionLedger(paths).append_many([p])
        return items, it, p, {p["prediction_id"]: p}

    def test_same_reviewer_corrects_through_supersession(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, it, p, preds = self._two(paths, tmp_path)
        led = ReviewLedger(paths)
        first = led.append(review_from_registry(paths, it, "accepted", reviewer_id="e1", prediction=p),
                           items=items, predictions=preds)
        with pytest.raises(ReviewRejected, match="L14"):          # a second, contradictory decision
            led.append(review_from_registry(paths, it, "corrected", reviewer_id="e1", prediction=p, label="ring"),
                       items=items, predictions=preds)
        fix = led.append(review_from_registry(paths, it, "corrected", reviewer_id="e1", prediction=p, label="ring",
                                              supersedes=first["review_id"]), items=items, predictions=preds)
        st = _catalog(paths, items).status[it.item_id]
        assert st.state == "corrected" and st.label == "ring" and st.verified      # not an artificial dispute
        assert [r["review_id"] for r in led.history(it.item_id)] == [first["review_id"], fix["review_id"]]
        with pytest.raises(ReviewRejected, match="already superseded"):
            led.append(review_from_registry(paths, it, "unreadable", reviewer_id="e1", supersedes=first["review_id"]),
                       items=items, predictions=preds)

    def test_lower_or_equal_authority_cannot_override(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, it, p, preds = self._two(paths, tmp_path)
        led = ReviewLedger(paths)
        exp = led.append(review_from_registry(paths, it, "accepted", reviewer_id="e1", prediction=p),
                         items=items, predictions=preds)
        with pytest.raises(ReviewRejected, match="cannot supersede"):
            led.append(review_from_registry(paths, it, "unreadable", reviewer_id="ann", supersedes=exp["review_id"]),
                       items=items, predictions=preds)
        with pytest.raises(ReviewRejected, match="cannot supersede"):              # equal authority
            led.append(review_from_registry(paths, it, "unreadable", reviewer_id="e2", supersedes=exp["review_id"]),
                       items=items, predictions=preds)
        # the annotator's own decision is recorded beside it (the item is then disputed, not overwritten)
        led.append(review_from_registry(paths, it, "unreadable", reviewer_id="ann"), items=items, predictions=preds)
        assert _catalog(paths, items).status[it.item_id].state == "disputed"

    def test_higher_authority_may_supersede_lower(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, it, p, preds = self._two(paths, tmp_path)
        led = ReviewLedger(paths)
        low = led.append(review_from_registry(paths, it, "accepted", reviewer_id="ann", prediction=p),
                         items=items, predictions=preds)
        led.append(review_from_registry(paths, it, "corrected", reviewer_id="e1", prediction=p, label="ring",
                                        supersedes=low["review_id"]), items=items, predictions=preds)
        st = _catalog(paths, items).status[it.item_id]
        assert st.label == "ring" and st.verified and len(led.history(it.item_id)) == 2


# --------------------------------------------------------------------------- 7. regions


class TestRegions:
    @pytest.mark.parametrize("region,match", [
        ({"x": 0.1, "y": 0.2}, "missing"),
        ({"x": 0.1, "y": 0.2, "width": 0.1, "height": 0.1, "z": 1}, "unexpected"),
        ({"x": "0.1", "y": 0.2, "width": 0.1, "height": 0.1}, "number"),
        ({"x": True, "y": 0.2, "width": 0.1, "height": 0.1}, "number"),
        ({"x": float("nan"), "y": 0.2, "width": 0.1, "height": 0.1}, "finite"),
        ({"x": 0.1, "y": 0.2, "width": 0.0, "height": 0.1}, "positive"),
        ({"x": -0.1, "y": 0.2, "width": 0.1, "height": 0.1}, ">= 0"),
        ({"x": 0.8, "y": 0.2, "width": 0.5, "height": 0.1}, "image edge"),
        ({"x": 1.5, "y": 0.2, "width": 0.1, "height": 0.1}, "<= 1"),
    ])
    def test_invalid_regions(self, region: dict, match: str) -> None:
        assert any(match in x for x in region_problems(region))

    def test_parse_never_returns_a_partial_region(self) -> None:
        assert parse_region_text("0.1,0.2")[0] is None
        assert parse_region_text("0.1,0.2,a,0.3")[1][0].startswith("width is not a number")
        assert parse_region_text("0.1, 0.2, 0.3, 0.4") == ({"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}, [])
        assert region_problems({"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}) == []

    def test_ledger_refuses_bad_corrected_regions_without_crashing(self, paths: LearningPaths, tmp_path: Path) -> None:
        arr = (np.random.default_rng(0).random((80, 100)) * 80 + 100).astype(np.uint8)
        ph = tmp_path / "r.png"
        Image.fromarray(arr).save(ph)
        it = make_item("research", "region", artifact_id="R1", image_id="r1", image_sha256="s" * 64, image_path=str(ph),
                       region={"x": 0.2, "y": 0.2, "width": 0.3, "height": 0.3}, source="classical_proposal")
        p = make_prediction(it, model={"version_id": "classical_proposals-1.0.0", "kind": "classical_proposals"},
                            top_k=[{"label": "inscription", "score": 0.5}], score_kind="heuristic_score")
        PredictionLedger(paths).append_many([p])
        for bad in ({"x": 0.1, "y": 0.2}, {"x": 0.9, "y": 0.1, "width": 0.4, "height": 0.1}):
            rec = review_from_registry(paths, it, "corrected", reviewer_id="e1", prediction=p, region=bad)
            with pytest.raises(ReviewRejected, match="L5 corrected region"):
                ReviewLedger(paths).append(rec, items={it.item_id: it}, predictions={p["prediction_id"]: p})


# --------------------------------------------------------------------------- 2. cumulative gold + exposure


class TestGold:
    def test_refreeze_never_shrinks_and_keeps_records(self, paths: LearningPaths, tmp_path: Path) -> None:
        _, _, idx = _corpus(tmp_path, ["bar"], 4)
        a = sorted(idx)
        e1 = freeze_gold_test(paths, "glyph", a[:2], frozen_by="pi", reason="first", index=idx, links=[])
        e2 = freeze_gold_test(paths, "glyph", [a[2]], frozen_by="e1", reason="second", index=idx, links=[])
        assert gold_artifacts(paths, "glyph") == set(a[:3])
        assert e2["artifact_ids"] == a[:3] and e2["previous_fingerprint"] == e1["fingerprint"]
        assert current_gold(paths, "glyph")["freezes"] == 2
        with pytest.raises(LearningError, match="already gold"):
            freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="again", index=idx, links=[])
        rows = paths.gold_test.read_text(encoding="utf-8").splitlines()
        assert json.loads(rows[0])["artifact_ids"] == a[:2]          # the original freeze record is unchanged

    def test_unknown_missing_and_altered_artifacts_refused(self, paths: LearningPaths, tmp_path: Path) -> None:
        _, _, idx = _corpus(tmp_path, ["bar"], 3)
        a = sorted(idx)
        with pytest.raises(LearningError, match="unknown artifact id"):
            freeze_gold_test(paths, "glyph", ["TYPO"], frozen_by="pi", reason="x", index=idx, links=[])
        Path(idx[a[0]][0]["path"]).unlink()
        with pytest.raises(LearningError, match="missing"):
            freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="x", index=idx, links=[])
        Path(idx[a[1]][0]["path"]).write_bytes(b"changed")
        with pytest.raises(LearningError, match="SHA-256"):
            freeze_gold_test(paths, "glyph", [a[1]], frozen_by="pi", reason="x", index=idx, links=[])
        with pytest.raises(ReviewerError, match="freeze_gold"):
            freeze_gold_test(paths, "glyph", [a[2]], frozen_by="ann", reason="x", index=idx, links=[])

    def test_validation_and_linked_artifacts_cannot_enter_gold(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 20)
        _label(paths, items, truth, sorted(items))
        snap = _snapshot(paths, items, val_fraction=0.3, seed=2)
        val = sorted({e["artifact_id"] for e in snap["items"] if e["partition"] == "val"})
        train = sorted({e["artifact_id"] for e in snap["items"] if e["partition"] == "train"})
        assert val and train
        with pytest.raises(LearningError, match="training or validation"):
            freeze_gold_test(paths, "glyph", [val[0]], frozen_by="pi", reason="x", index=idx, links=[])
        _, _, idx2 = _corpus(tmp_path, ["bar"], 3, seed=9)
        idx |= idx2
        new = sorted(idx2)
        with pytest.raises(LearningError, match=r"linked by near-duplicate photographs to .*used"):
            freeze_gold_test(paths, "glyph", [new[0]], frozen_by="pi", reason="x", index=idx, links=[(new[0], train[0])])
        freeze_gold_test(paths, "glyph", [new[1]], frozen_by="pi", reason="x", index=idx, links=[])
        with pytest.raises(LearningError, match="linked by near-duplicate photographs to gold"):
            freeze_gold_test(paths, "glyph", [new[2]], frozen_by="pi", reason="x", index=idx, links=[(new[2], new[1])])

    def test_exposed_artifacts_cannot_be_declared_unseen(self, paths: LearningPaths, tmp_path: Path) -> None:
        _, _, idx = _corpus(tmp_path, ["bar"], 4)
        a = sorted(idx)
        reg = Registry(paths)
        enc = reg.register(task="glyph", kind="ssl_encoder", weights="learning/ssl/x/encoder.pt", fingerprint="f" * 64,
                           dataset_version=None, dataset_fingerprint=None, parent_version=None, strategy="simclr",
                           metrics={})                                   # exposure not recorded
        with pytest.raises(LearningError, match=r"exposure of .* is not recorded"):
            freeze_gold_test(paths, "glyph", [a[3]], frozen_by="pi", reason="x", index=idx, links=[])
        reg.record_provenance(enc["version_id"], data_domain="real_archaeological",
                              exposure={"image_ids": [idx[a[0]][0]["image_id"]], "artifact_ids": [a[0]]},
                              source="learning/ssl/x/run.json", source_sha256="0" * 64, by="migration", reason="r")
        with pytest.raises(LearningError, match=r"encoder.*already seen it"):
            freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="x", index=idx, links=[])
        ack = freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="x", index=idx, links=[],
                               acknowledge_encoder_exposure=True, commit=False)
        assert ack["encoder_exposed_acknowledged"] == {a[0]: [enc["version_id"]]}
        rec = reg.register(task="glyph", kind="recognizer", weights="w.pt", fingerprint="f" * 64, dataset_version=1,
                           dataset_fingerprint="d", parent_version=None, strategy="from_scratch", metrics={},
                           exposure={"image_ids": [], "artifact_ids": [a[2]]}, data_domain="real_archaeological")
        assert rec["version_id"]
        with pytest.raises(LearningError, match="supervised model"):   # supervised exposure: never acknowledgeable
            freeze_gold_test(paths, "glyph", [a[2]], frozen_by="pi", reason="x", index=idx, links=[],
                             acknowledge_encoder_exposure=True)
        with pytest.raises(LearningError, match="already records"):    # exposure is never rewritten
            reg.record_provenance(enc["version_id"], data_domain="real_archaeological",
                                  exposure={"image_ids": [], "artifact_ids": []}, source="s", source_sha256="0",
                                  by="m", reason="r")
        freeze_gold_test(paths, "glyph", [a[1]], frozen_by="pi", reason="unseen", index=idx, links=[])

    def test_gold_report_excludes_what_the_model_saw(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 10)
        arts = sorted(idx)
        freeze_gold_test(paths, "glyph", arts[:3], frozen_by="pi", reason="held out", index=idx, links=[])
        _label(paths, items, truth, sorted(items))
        snap = _snapshot(paths, items, val_fraction=0.3, seed=1)
        x, y = [], []
        for e in snap["items"]:
            if e["partition"] == "train":
                x.append(CropCache(items, 64).get(e))
                y.append(["bar", "dash"].index(e["label"]))
        b, _ = train_recognizer(np.stack(x), np.asarray(y), np.zeros((0, 64, 64), np.uint8), np.zeros(0, np.int64),
                                ["bar", "dash"], RecognizerConfig(epochs=1, steps_per_epoch=2, device=CPU, amp=False))
        cache = CropCache(items, 64)
        clean = evaluate_gold(b, snap, {"image_ids": [], "artifact_ids": []}, cache, ["bar", "dash"])
        dirty = evaluate_gold(b, snap, {"image_ids": [], "artifact_ids": [arts[0]]}, cache, ["bar", "dash"])
        unknown = evaluate_gold(b, snap, None, cache, ["bar", "dash"])
        assert clean["clean_unseen_artifacts"] and clean["excluded_exposed_items"] == 0 and clean["n"] == 9
        assert dirty["excluded_exposed_artifacts"] == [arts[0]] and dirty["n"] == 6
        assert unknown["clean_unseen_artifacts"] is False and "NOT a clean" in unknown["exposure"]


# --------------------------------------------------------------------------- 3. active-learning isolation


class TestActiveLearningIsolation:
    def _queue(self, paths: LearningPaths, items: dict, preds: dict, emb: dict | None) -> dict:
        return build_queue(_catalog(paths, items), "glyph", predictions=preds, model={"version_id": "m"},
                           embeddings=emb, cfg=ALConfig(batch_size=10))

    def test_gold_labels_change_nothing(self, tmp_path: Path) -> None:
        """Two stores identical except that one has every gold item expert-labelled: the queues (pool,
        rarity counts, novelty, scores, order) must be identical."""
        out = []
        for arm in ("without_gold_labels", "with_gold_labels"):
            paths = LearningPaths.for_domain("research", tmp_path / arm)
            _registry(paths)
            items, truth, idx = _corpus(tmp_path / ".", ["bar", "dash", "ring"], 10)
            gold = sorted(idx)[:3]
            freeze_gold_test(paths, "glyph", gold, frozen_by="pi", reason="held out", index=idx, links=[])
            ids = sorted(items)
            ordinary = [i for i in ids if items[i].artifact_id not in gold][:4]
            gold_items = [i for i in ids if items[i].artifact_id in gold]
            _label(paths, items, truth, ordinary)
            if arm == "with_gold_labels":
                # gold is labelled with ONE class only, which would distort rarity if it leaked
                recs = [review_from_registry(paths, items[i], "corrected", reviewer_id="e1", label="ring")
                        for i in gold_items]
                ReviewLedger(paths).append_many(recs, items=items, predictions={})
            rng = np.random.default_rng(1)
            emb = {i: rng.normal(size=8).astype(np.float32) for i in ids}
            emb = {i: v / np.linalg.norm(v) for i, v in emb.items()}
            preds = {i: _pred(items[i], label=["bar", "dash", "ring"][k % 3]) for k, i in enumerate(ids)}
            q = self._queue(paths, items, preds, emb)
            assert not any(items[e["item_id"]].artifact_id in gold for e in q["entries"])
            out.append(q)
        a, b = out
        assert a["verified_counts"] == b["verified_counts"]
        assert [(e["item_id"], e["score"], e["signals"], e["measured"]) for e in a["entries"]] == \
               [(e["item_id"], e["score"], e["signals"], e["measured"]) for e in b["entries"]]
        assert a["pool_size"] == b["pool_size"]

    def test_gold_embeddings_never_reach_novelty(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 8)
        gold = sorted(idx)[:2]
        freeze_gold_test(paths, "glyph", gold, frozen_by="pi", reason="held out", index=idx, links=[])
        ids = sorted(items)
        gold_items = [i for i in ids if items[i].artifact_id in gold]
        _label(paths, items, truth, gold_items + [i for i in ids if items[i].artifact_id not in gold][:2])
        rng = np.random.default_rng(3)
        emb = {i: rng.normal(size=8).astype(np.float32) for i in ids}
        emb = {i: v / np.linalg.norm(v) for i, v in emb.items()}
        poisoned = dict(emb)
        target = next(i for i in ids if items[i].artifact_id not in gold and i not in gold_items)
        for g in gold_items:                     # make every gold item sit exactly on one pool item
            poisoned[g] = emb[target]
        q1 = self._queue(paths, items, {}, emb)
        q2 = self._queue(paths, items, {}, poisoned)
        assert [(e["item_id"], e["measured"].get("novelty_distance")) for e in q1["entries"]] == \
               [(e["item_id"], e["measured"].get("novelty_distance")) for e in q2["entries"]]

    def test_gold_closure_follows_near_duplicate_links(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, _, idx = _corpus(tmp_path, ["bar", "dash"], 4)
        a = sorted(idx)
        freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="held out", index=idx, links=[])
        cat = _catalog(paths, items, links=[(a[0], a[1])])
        q = build_queue(cat, "glyph", predictions={}, model=None, cfg=ALConfig(batch_size=50))
        assert not any(items[e["item_id"]].artifact_id in (a[0], a[1]) for e in q["entries"])


# --------------------------------------------------------------------------- 4. partition stability


class TestPartitions:
    def test_existing_assignments_are_inherited(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, _ = _corpus(tmp_path, ["bar", "dash"], 20)
        _label(paths, items, truth, sorted(items))
        s1 = _snapshot(paths, items, seed=1)
        more, mtruth, _ = _corpus(tmp_path, ["bar", "dash"], 10, seed=4)
        items |= more
        _label(paths, items, mtruth, sorted(more))
        s2 = _snapshot(paths, items, seed=999, val_fraction=0.9)        # other settings: existing artifacts stay
        assert all(s2["assignments"][a] == p for a, p in s1["assignments"].items())
        assert s2["parent_version"] == 1 and s2["parent_fingerprint"] == s1["fingerprint"]
        assert s2["settings"]["seed"] == 999 and s2["partition_changes"] == []
        assert verify_snapshot(s2) == []

    def test_new_link_across_partitions_is_a_conflict_until_migrated(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, _ = _corpus(tmp_path, ["bar", "dash"], 20)
        _label(paths, items, truth, sorted(items))
        s1 = _snapshot(paths, items, val_fraction=0.3, seed=5)
        tr = next(a for a, p in sorted(s1["assignments"].items()) if p == "train")
        va = next(a for a, p in sorted(s1["assignments"].items()) if p == "val")
        cat = _catalog(paths, items, links=[(tr, va)])
        with pytest.raises(PartitionConflict, match="spans partitions"):
            build_snapshot(paths, "glyph", items, cat.status, links=cat.links)
        with pytest.raises(ReviewerError):
            record_partition_migration(paths, "glyph", [va], "train", by="ann", reason="x")
        m = record_partition_migration(paths, "glyph", [va], "train", by="pi", reason="near-duplicate of a train artifact")
        s2 = build_snapshot(paths, "glyph", items, cat.status, links=cat.links)
        assert s2["assignments"][va] == "train" and s2["applied_migrations"] == [m["migration_id"]]
        assert s2["partition_changes"] == [{"artifact_id": va, "from": "val", "to": "train",
                                            "migration_ids": [m["migration_id"]], "unused": False}]
        save_snapshot(paths, s2)
        assert len(list_snapshots(paths, "glyph")) == 2

    def test_link_into_gold_is_refused_and_gold_never_leaves(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 12)
        freeze_gold_test(paths, "glyph", [sorted(idx)[-1]], frozen_by="pi", reason="held out", index=idx, links=[])
        _label(paths, items, truth, sorted(items))
        s1 = _snapshot(paths, items, seed=3)
        g = sorted(idx)[-1]
        tr = next(a for a, p in sorted(s1["assignments"].items()) if p == "train")
        cat = _catalog(paths, items, links=[(tr, g)])
        with pytest.raises(PartitionConflict, match="linked to gold"):
            build_snapshot(paths, "glyph", items, cat.status, links=cat.links)
        with pytest.raises(LearningError, match="never leave gold_test"):
            record_partition_migration(paths, "glyph", [g], "train", by="pi", reason="x")

    def test_edited_assignment_is_detected(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, _ = _corpus(tmp_path, ["bar", "dash"], 10)
        _label(paths, items, truth, sorted(items))
        _snapshot(paths, items, seed=1)
        f = sorted(paths.datasets.glob("glyph_v*.json"))[0]
        doc = json.loads(f.read_text(encoding="utf-8"))
        a = next(iter(doc["assignments"]))
        doc["assignments"][a] = "val" if doc["assignments"][a] == "train" else "train"
        f.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(LearningError, match="does not verify"):
            list_snapshots(paths, "glyph")


# --------------------------------------------------------------------------- 5. promotion


class TestPromotion:
    def _cand(self, reg: Registry, parent: str | None, *, passed: bool = True, domain: str = "real_archaeological",
              n: int = 30, experiment: dict | None = None, operators: list | None = None) -> str:
        vid = _fixture_candidate(reg.paths, parent,
                                 metrics={"val": {"top1": 0.8, "n": n},
                                          "parent_val": {"top1": 0.8, "n": n} if parent else None},
                                 gate={"passed": passed, "reasons": [] if passed else ["x"], "checks": {}},
                                 data_domain=domain, operators=operators or ["op"], experiment=experiment)
        _certify(reg.paths, vid)
        return vid

    def test_stale_candidates_are_refused_until_regated(self, paths: LearningPaths) -> None:
        reg = Registry(paths)
        v1 = self._cand(reg, None)
        reg.promote(v1, approver="pi")
        v2, v3 = self._cand(reg, v1), self._cand(reg, v1)          # both evaluated against v1
        reg.promote(v2, approver="pi")
        with pytest.raises(LearningError, match="stale evaluation"):
            reg.promote(v3, approver="pi")
        reg.record_regate(v3, against=v2, gate={"passed": True, "reasons": []}, val={"top1": 0.9, "n": 30},
                          parent_val={"top1": 0.8, "n": 30}, regression={})
        _certify(paths, v3)                                          # fresh evidence against v2
        reg.promote(v3, approver="pi")
        assert reg.current("glyph")["version_id"] == v3
        v4 = self._cand(reg, v3)
        reg.rollback("glyph", to_version=v2, by="pi", reason="field report of a regression")
        with pytest.raises(LearningError, match="stale evaluation"):        # a rollback changed the current model
            reg.promote(v4, approver="pi")

    def test_missing_evidence_experiments_and_authority(self, paths: LearningPaths) -> None:
        reg = Registry(paths)
        no_val = self._cand(reg, None, n=0)
        with pytest.raises(LearningError, match="no validation evaluation"):
            reg.promote(no_val, approver="pi")
        mixed = self._cand(reg, None, domain="mixed", experiment={"approved_by": "pi", "reason": "x", "mode": "mixed_domain"})
        with pytest.raises(LearningError, match="reported separately"):
            reg.promote(mixed, approver="pi")
        ok = self._cand(reg, None, operators=["e1"])
        with pytest.raises(ReviewerError, match="approve_model"):
            reg.promote(ok, approver="ann")
        with pytest.raises(LearningError, match="another person approves"):
            reg.promote(ok, approver="e1")
        with pytest.raises(ReviewerError):
            reg.promote(ok, approver="stranger")
        reg.promote(ok, approver="e2")


# --------------------------------------------------------------------------- 6. encoder domains


class TestEncoderDomain:
    def _enc(self, path: Path, domain: str | None, exposure: dict | None = None) -> Path:
        meta: dict = {"kind": "ssl_encoder", "arch": "small_cnn", "input_px": 64}
        if domain:
            meta["data_domain"] = domain
        if exposure is not None:
            meta["exposure"] = exposure
        save_weights(build_encoder(), path, meta)
        return path

    def test_research_refuses_synthetic_unknown_and_unregistered(self, paths: LearningPaths) -> None:
        for name, dom in (("syn.pt", "synthetic"), ("unk.pt", None), ("real_unregistered.pt", "real_archaeological")):
            prov = _encoder_provenance(paths, self._enc(paths.models / name, dom))
            with pytest.raises(LearningError, match="refuses this SSL encoder"):
                check_encoder_domain(paths, prov, None)
            check_encoder_domain(paths, prov, {"approved_by": "pi", "reason": "mixed-domain experiment"})

    def test_registered_real_encoder_is_accepted_and_synthetic_domain_is_strict(self, paths: LearningPaths,
                                                                              tmp_path: Path) -> None:
        w = self._enc(paths.ssl / "r" / "encoder.pt", "real_archaeological", {"image_ids": [], "artifact_ids": []})
        import torch

        from src.training.checkpoint import model_fingerprint

        fp = model_fingerprint(torch.load(w, weights_only=True)["state_dict"])
        Registry(paths).register(task="glyph", kind="ssl_encoder", weights=w.relative_to(paths.models.parent),
                                 fingerprint=fp, dataset_version=None, dataset_fingerprint=None, parent_version=None,
                                 strategy="simclr", metrics={}, data_domain="real_archaeological",
                                 exposure={"image_ids": [], "artifact_ids": []})
        prov = _encoder_provenance(paths, w)
        assert prov["registered"] and prov["data_domain"] == "real_archaeological"
        check_encoder_domain(paths, prov, None)
        syn = LearningPaths.for_domain("synthetic", tmp_path / "syn")
        with pytest.raises(LearningError, match="synthetic training refuses"):
            check_encoder_domain(syn, _encoder_provenance(syn, w), None)


# --------------------------------------------------------------------------- 9. concurrent / interrupted writes


_WRITER = """
import json, sys
sys.path.insert(0, {root!r})
from src.integrity import append_line
for i in range({n}):
    append_line({path!r}, json.dumps({{"writer": {w}, "i": i}}))
"""


class TestLedgerWrites:
    def test_concurrent_appends_from_several_processes(self, tmp_path: Path) -> None:
        path = tmp_path / "shared.jsonl"
        n, writers = 25, 4
        procs = [subprocess.Popen([sys.executable, "-c", _WRITER.format(root=str(ROOT), n=n, path=str(path), w=w)])
                 for w in range(writers)]
        assert all(p.wait(timeout=180) == 0 for p in procs)
        rep = verify(path)
        assert rep.ok, rep.problems
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == n * writers and len({(r["writer"], r["i"]) for r in rows}) == n * writers
        assert not journal_path(path).exists()

    def test_interrupted_append_is_rolled_back(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.integrity as integ

        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        real = integ._fsync_append
        calls = {"n": 0}

        def crash_on_ledger(p: Path, data: bytes) -> None:
            calls["n"] += 1
            if calls["n"] == 2:                      # the record was written, the ledger entry was not
                raise OSError("power cut")
            real(p, data)

        monkeypatch.setattr(integ, "_fsync_append", crash_on_ledger)
        with pytest.raises(OSError):
            append_line(path, json.dumps({"k": 2}))
        monkeypatch.setattr(integ, "_fsync_append", real)
        assert journal_path(path).exists()
        assert not verify(path).ok and "interrupted" in " ".join(verify(path).problems)
        append_line(path, json.dumps({"k": 3}))      # rolls the interrupted append back, then appends
        assert verify(path).ok and not journal_path(path).exists()
        assert [json.loads(x)["k"] for x in path.read_text(encoding="utf-8").splitlines()] == [1, 3]

    def test_partial_record_write_is_rolled_back(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.integrity as integ

        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))

        def half(p: Path, data: bytes) -> None:
            with p.open("ab") as fh:
                fh.write(data[: len(data) // 2])
            raise OSError("disk full")

        monkeypatch.setattr(integ, "_fsync_append", half)
        with pytest.raises(OSError):
            append_line(path, json.dumps({"k": 2, "padding": "x" * 50}))
        monkeypatch.undo()
        from src.integrity import recover_interrupted

        assert "rolled back" in (recover_interrupted(path) or "")
        assert verify(path).ok and len(path.read_text(encoding="utf-8").splitlines()) == 1

    def test_hand_appended_line_is_still_tampering(self, tmp_path: Path) -> None:
        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"k": "forged"}) + "\n")
        with pytest.raises(IntegrityError, match="integrity check"):
            append_line(path, json.dumps({"k": 2}))


# --------------------------------------------------------------------------- 12. SSL resume


class TestSSLResume:
    def test_interrupted_run_resumes_to_the_same_result(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.learning.ssl as ssl_mod
        from src.learning.ssl import CropPool, SSLConfig, resume_run_dir, train_ssl

        rng = np.random.default_rng(0)
        x = np.stack([_glyph(k, rng) for k in ["bar", "dash", "ring"] * 8])
        cfg = SSLConfig(epochs=2, steps_per_epoch=2, batch_size=8, device=CPU, amp=False)
        ref = train_ssl(CropPool(x), cfg, tmp_path / "ref", resume=False)

        paths = LearningPaths.for_domain("research", tmp_path / "learn")
        run = paths.ssl / "ssl_20260101T000000Z"
        real, calls = ssl_mod._batch, {"n": 0}

        def crash(*a, **k):
            calls["n"] += 1
            if calls["n"] == 3:                      # the first step of epoch 2
                raise KeyboardInterrupt
            return real(*a, **k)

        monkeypatch.setattr(ssl_mod, "_batch", crash)
        with pytest.raises(KeyboardInterrupt):
            train_ssl(CropPool(x), cfg, run)
        monkeypatch.setattr(ssl_mod, "_batch", real)
        assert (run / "last.pt").exists() and not (run / "encoder.pt").exists()
        with pytest.raises(LearningError, match="another configuration"):
            resume_run_dir(paths, run, SSLConfig(epochs=3, steps_per_epoch=2, batch_size=8, device=CPU, amp=False))
        with pytest.raises(LearningError, match="not an SSL run"):
            resume_run_dir(paths, tmp_path / "ref", cfg)
        d = resume_run_dir(paths, run, cfg)
        res = train_ssl(CropPool(x), cfg, d, resume=True)
        assert res.meta["resumed_from_epoch"] == 1 and len(res.history) == 2
        assert [h["loss"] for h in res.history] == pytest.approx([h["loss"] for h in ref.history], rel=1e-4)
        with pytest.raises(LearningError, match="already finished"):
            resume_run_dir(paths, run, cfg)


# --------------------------------------------------------------------------- 11. abstention is not open-set


class TestAbstentionIsClosedSet:
    def test_novel_classes_get_known_labels_or_abstention_never_unknown_class(self) -> None:
        rng = np.random.default_rng(0)
        kinds = ["bar", "dash", "ring"]
        tx = np.stack([_glyph(kinds[i % 3], rng) for i in range(96)])
        ty = np.asarray([i % 3 for i in range(96)])
        vx = np.stack([_glyph(kinds[i % 3], rng) for i in range(36)])
        vy = np.asarray([i % 3 for i in range(36)])
        b, _ = train_recognizer(tx, ty, vx, vy, kinds, RecognizerConfig(epochs=4, steps_per_epoch=8, batch_size=32,
                                                                         device=CPU, amp=False, min_val_for_calibration=20))
        novel = np.stack([_glyph("cross", rng) for _ in range(20)])          # a class the model never saw
        out = predict(b, novel, mc_samples=0, device=CPU)
        assert all(o["rejection_method"] == REJECTION_METHOD and o["open_set_rejection"] is False for o in out)
        assert all(o["label"] in (*kinds, ABSTAINED) for o in out)            # never an 'unknown class' verdict
        assert all(o["abstained"] == (o["top_k"][0]["score"] < b.threshold) for o in out)   # purely a threshold
