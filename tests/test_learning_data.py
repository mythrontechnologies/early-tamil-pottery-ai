"""Phase 2 of the hybrid learning upgrade: items, review / prediction ledgers, the verified-label
view, versioned datasets, the gold test set, replay buffers and the model registry.

Everything runs in a temporary learning root; no project ledger is touched."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.integrity import IntegrityError
from src.learning import DomainError, LearningError, LearningPaths
from src.learning.datasets import (
    assign_partitions,
    build_snapshot,
    freeze_gold_test,
    latest_snapshot,
    list_snapshots,
    new_entries,
    replay_buffer,
    save_snapshot,
    verify_snapshot,
)
from src.learning.items import Item, crop_item, item_id_for, items_from_annotations, make_item
from src.learning.labels import item_status, statuses
from src.learning.ledger import PredictionLedger, ReviewLedger, ReviewRejected, make_prediction, make_review
from src.learning.registry import Registry
from src.learning.reviewers import ReviewerRegistry

QUAL = "PhD epigraphy"


# --------------------------------------------------------------------------- fixtures


@pytest.fixture
def photo(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    arr = (rng.random((120, 160)) * 60 + 120).astype(np.uint8)
    arr[40:80, 50:54] = 20     # a dark "stroke"
    p = tmp_path / "photo.png"
    Image.fromarray(arr).save(p)
    return p


def _item(photo: Path, *, artifact: str = "A1", task: str = "glyph", x: float = 0.3, site: str = "S1",
          domain: str = "research", **kw) -> Item:
    return make_item(domain, task, artifact_id=artifact, image_id=f"img_{artifact}",
                     image_sha256=hashlib.sha256(artifact.encode()).hexdigest(),
                     image_path=str(photo), region={"x": x, "y": 0.3, "width": 0.1, "height": 0.2},
                     source="human_annotation", site=site, **kw)


#: Reviewers registered in every test learning root (the research domain refuses unregistered reviewers).
EXPERTS = ("ann1", "e1", "e2")
ANNOTATORS = ("proj", "proj2")


def register_reviewers(paths: LearningPaths) -> ReviewerRegistry:
    reg = ReviewerRegistry(paths)
    reg.bootstrap("pi", qualification="PI, epigraphy", reference="project charter", reason="project lead",
                  acknowledge_unauthenticated=True)
    for rid in EXPERTS:
        reg.register(rid, role="expert", qualification=QUAL, granted_by="pi", reference="letter", by="pi", reason="t")
    for rid in ANNOTATORS:
        reg.register(rid, role="project_annotator", granted_by="pi", reference="contract", by="pi", reason="t")
    return reg


@pytest.fixture
def paths(tmp_path: Path) -> LearningPaths:
    p = LearningPaths.for_domain("research", tmp_path / "learn")
    register_reviewers(p)
    return p


def _index(photo: Path, ids: list[str]) -> dict:
    """An artifact index whose photographs exist and match their SHA-256 (for gold freezes)."""
    sha = hashlib.sha256(photo.read_bytes()).hexdigest()
    return {a: [{"image_id": f"img_{a}", "path": str(photo), "sha256": sha}] for a in ids}


def _pred(item: Item, label: str = "ka", score: float = 0.6) -> dict:
    return make_prediction(item, model={"version_id": "recognizer-glyph-v001", "kind": "recognizer"},
                           top_k=[{"label": label, "score": score}, {"label": "ga", "score": 0.3}],
                           score_kind="calibrated_probability", uncertainty={"margin": 0.3})


def _rev(item: Item, decision: str, pred: dict | None = None, *, who: str = "ann1", role: str = "expert", **kw) -> dict:
    expert = role in ("expert", "senior_expert")
    return make_review(item, decision, reviewer_id=who, role=role, qualification=QUAL if expert else None,
                       prediction=pred, verifies_training_labels=expert, **kw)


def _setup(paths: LearningPaths, item: Item, pred: dict | None = None) -> tuple[ReviewLedger, dict, dict]:
    preds = {}
    if pred:
        PredictionLedger(paths).append_many([pred])
        preds = {pred["prediction_id"]: pred}
    return ReviewLedger(paths), {item.item_id: item}, preds


# --------------------------------------------------------------------------- paths / items


class TestDomains:
    def test_synthetic_learning_material_may_not_go_under_data(self, tmp_path: Path) -> None:
        from src.dataset.schema import ROOT

        with pytest.raises(DomainError):
            LearningPaths("synthetic", ROOT / "data" / "metadata" / "x", ROOT / "models" / "synthetic" / "y")

    def test_research_learning_material_may_not_go_into_synthetic_models(self) -> None:
        from src.dataset.schema import ROOT

        with pytest.raises(DomainError):
            LearningPaths("research", ROOT / "models" / "synthetic" / "x", ROOT / "models" / "learning")

    def test_default_locations(self) -> None:
        r, s = LearningPaths.for_domain("research"), LearningPaths.for_domain("synthetic")
        assert "data/metadata/learning" in r.ledgers.as_posix()
        assert "models/synthetic/learning" in s.ledgers.as_posix()

    def test_unknown_domain(self) -> None:
        with pytest.raises(DomainError):
            LearningPaths.for_domain("mixed")


class TestItems:
    def test_id_is_deterministic_and_region_sensitive(self) -> None:
        r = {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}
        assert item_id_for("research", "glyph", "s", r) == item_id_for("research", "glyph", "s", dict(r))
        assert item_id_for("research", "glyph", "s", r) != item_id_for("research", "region", "s", r)
        assert item_id_for("research", "glyph", "s", r) != item_id_for("synthetic", "glyph", "s", r)
        assert item_id_for("research", "glyph", "s", r) != item_id_for("research", "glyph", "s", r | {"x": 0.11})

    def test_region_outside_image_refused(self, photo: Path) -> None:
        with pytest.raises(LearningError):
            make_item("research", "glyph", artifact_id="A", image_id="i", image_sha256="s", image_path=str(photo),
                      region={"x": 0.95, "y": 0.1, "width": 0.2, "height": 0.1}, source="human_annotation")

    def test_oracle_label_only_in_synthetic(self, photo: Path) -> None:
        with pytest.raises(LearningError):
            _item(photo, oracle_label="SG01")
        assert _item(photo, domain="synthetic", oracle_label="SG01").oracle_label == "SG01"

    def test_crop_is_a_copy_and_square(self, photo: Path) -> None:
        before = photo.read_bytes()
        c = crop_item(_item(photo), px=48)
        assert c.shape == (48, 48) and c.dtype == np.uint8
        assert photo.read_bytes() == before

    def test_items_from_annotations(self, photo: Path) -> None:
        rec = {"image_id": "img1", "artifact_id": "A1", "image_sha256": "cd" * 32, "image_path": str(photo), "site": "K"}
        reg = {"image_id": "img1", "x": 0.1, "y": 0.1, "width": 0.1, "height": 0.1}

        def ann(aid: str, prov: str, state: str, regions: list) -> dict:
            return {"annotation_id": aid, "provenance_type": prov, "review_state": state,
                    "inscription": {"regions": regions}}

        anns = [
            ann("a1", "expert_annotation", "expert_reviewed", [reg | {"label": "character", "sign_reading": "ka"}]),
            ann("a2", "project_annotation", "unreviewed", [reg | {"x": 0.3, "label": "character", "sign_reading": "ma"}]),
            ann("a3", "expert_annotation", "expert_reviewed", [reg | {"x": 0.5, "label": "character", "sign_reading": "?"}]),
            ann("a4", "ai_prediction", "unreviewed", [reg | {"x": 0.7, "label": "character", "sign_reading": "pa"}]),
            ann("a5", "project_annotation", "unreviewed", [reg | {"y": 0.5, "label": "inscription"}]),
            ann("a6", "project_annotation", "unreviewed", [reg | {"image_id": "missing", "label": "inscription"}]),
        ]
        items = {i.source_ref: i for i in items_from_annotations(anns, {"img1": rec})}
        assert set(items) == {"a1", "a2", "a3", "a5"}
        assert items["a1"].annotation_label == "ka"
        assert items["a2"].annotation_label is None      # project annotation: never a label
        assert items["a3"].annotation_label is None      # '?' is not a reading
        assert items["a5"].task == "region"


# --------------------------------------------------------------------------- review rules


class TestReviewRules:
    def test_expert_accept_takes_the_top1(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        rec = led.append(_rev(it, "accepted", p), items=items, predictions=preds)
        assert rec["label"] == "ka"

    @pytest.mark.parametrize("who", ["model", "model:v3", "ai_agent", "auto-labeler", "system"])
    def test_a_model_can_never_review(self, paths: LearningPaths, photo: Path, who: str) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        with pytest.raises(ReviewRejected, match="L2"):
            led.append(_rev(it, "accepted", p, who=who), items=items, predictions=preds)

    def test_ai_role_refused(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        with pytest.raises(ReviewRejected, match="L2"):
            led.append(_rev(it, "accepted", p, role="ai_model"), items=items, predictions=preds)

    def test_expert_needs_qualification(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        rec = make_review(it, "accepted", reviewer_id="e1", role="expert", prediction=p)
        with pytest.raises(ReviewRejected, match="L3"):
            led.append(rec, items=items, predictions=preds)

    def test_accept_needs_a_prediction_and_its_label(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        with pytest.raises(ReviewRejected, match="L4"):
            led.append(_rev(it, "accepted", label="ka"), items=items, predictions=preds)
        with pytest.raises(ReviewRejected, match="use corrected"):
            led.append(_rev(it, "accepted", p, label="ga"), items=items, predictions=preds)

    def test_correction_must_differ(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        with pytest.raises(ReviewRejected, match="use accepted"):
            led.append(_rev(it, "corrected", p, label="ka"), items=items, predictions=preds)
        with pytest.raises(ReviewRejected, match="L5"):
            led.append(_rev(it, "corrected", p), items=items, predictions=preds)
        assert led.append(_rev(it, "corrected", p, label="ga"), items=items, predictions=preds)["label"] == "ga"

    def test_disputed_needs_two_readings_and_no_label(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        led, items, preds = _setup(paths, it)
        one = [{"reading": "ka", "confidence": "low", "source": "this_reviewer"}]
        with pytest.raises(ReviewRejected, match="L6"):
            led.append(_rev(it, "disputed", readings=one), items=items, predictions=preds)
        two = one + [{"reading": "ga", "confidence": "low", "source": "R1"}]
        with pytest.raises(ReviewRejected, match="no single label"):
            led.append(_rev(it, "disputed", readings=two, label="ka"), items=items, predictions=preds)
        led.append(_rev(it, "disputed", readings=two), items=items, predictions=preds)

    def test_unreadable_and_rejected_carry_no_label(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        led, items, preds = _setup(paths, it)
        for d in ("unreadable", "rejected"):
            with pytest.raises(ReviewRejected, match="L7"):
                led.append(_rev(it, d, label="ka"), items=items, predictions=preds)

    def test_question_mark_is_not_a_label(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        with pytest.raises(ReviewRejected, match="unreadable"):
            led.append(_rev(it, "corrected", p, label="?"), items=items, predictions=preds)

    def test_unknown_item_and_domain_mismatch(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        led, _, _ = _setup(paths, it)
        with pytest.raises(ReviewRejected, match="unknown item"):
            led.append(_rev(it, "unreadable"), items={}, predictions={})
        syn = _item(photo, domain="synthetic")
        rec = make_review(syn, "unreadable", reviewer_id="oracle", role="synthetic_oracle")
        with pytest.raises(ReviewRejected, match="L10"):
            led.append(rec, items={syn.item_id: syn}, predictions={})

    def test_supersedes_must_be_same_item(self, paths: LearningPaths, photo: Path) -> None:
        a, b = _item(photo), _item(photo, x=0.6)
        led, _, _ = _setup(paths, a)
        items = {a.item_id: a, b.item_id: b}
        first = led.append(_rev(a, "unreadable"), items=items, predictions={})
        with pytest.raises(ReviewRejected, match="L11"):
            led.append(_rev(b, "unreadable", supersedes=first["review_id"]), items=items, predictions={})

    def test_tampered_ledger_blocks_appends(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        led, items, _ = _setup(paths, it)
        led.append(_rev(it, "unreadable"), items=items, predictions={})
        txt = paths.reviews.read_text(encoding="utf-8").replace("unreadable", "rejected")
        paths.reviews.write_text(txt, encoding="utf-8")
        with pytest.raises(LearningError, match="integrity"):
            led.append(_rev(it, "unreadable"), items=items, predictions={})

    def test_predictions_are_never_evidence(self, paths: LearningPaths, photo: Path) -> None:
        p = _pred(_item(photo))
        p["is_evidence"] = True
        with pytest.raises(LearningError, match="never evidence"):
            PredictionLedger(paths).append_many([p])

    def test_hand_appended_prediction_detected(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        PredictionLedger(paths).append_many([_pred(it)])
        with paths.predictions.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(_pred(it)) + "\n")
        with pytest.raises((LearningError, IntegrityError)):
            PredictionLedger(paths).append_many([_pred(it)])


# --------------------------------------------------------------------------- states


class TestStates:
    def test_unreviewed_prediction_is_not_a_label(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        st = item_status(it, [])
        assert st.state == "unreviewed" and not st.verified and st.label is None

    def test_project_acceptance_waits_for_an_expert(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        led.append(_rev(it, "accepted", p, who="proj", role="project_annotator"), items=items, predictions=preds)
        st = item_status(it, led.heads()[it.item_id], preds)
        assert st.state == "accepted" and not st.verified and "awaiting expert" in st.reason

    def test_expert_decision_verifies(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        led.append(_rev(it, "corrected", p, label="ga"), items=items, predictions=preds)
        st = item_status(it, led.heads()[it.item_id], preds)
        assert st.verified and st.label == "ga" and st.state == "corrected"

    def test_disagreeing_reviewers_make_it_disputed(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        led.append(_rev(it, "accepted", p, who="e1"), items=items, predictions=preds)
        led.append(_rev(it, "corrected", p, who="e2", label="ga"), items=items, predictions=preds)
        st = item_status(it, led.heads()[it.item_id], preds)
        assert st.state == "disputed" and not st.verified and st.label is None

    def test_supersession_replaces_a_reviewers_decision(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo)
        p = _pred(it)
        led, items, preds = _setup(paths, it, p)
        first = led.append(_rev(it, "accepted", p), items=items, predictions=preds)
        led.append(_rev(it, "unreadable", supersedes=first["review_id"]), items=items, predictions=preds)
        st = item_status(it, led.heads()[it.item_id], preds)
        assert st.state == "unreadable" and not st.verified

    def test_region_rejection_by_expert_is_a_verified_negative(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo, task="region")
        p = make_prediction(it, model={"version_id": "classical", "kind": "classical_proposals"},
                            top_k=[{"label": "inscription", "score": 0.4}], score_kind="heuristic_score")
        led, items, preds = _setup(paths, it, p)
        led.append(_rev(it, "rejected", p), items=items, predictions=preds)
        st = item_status(it, led.heads()[it.item_id], preds)
        assert st.verified and st.label == "no_inscription"

    def test_region_correction_uses_the_corrected_box(self, paths: LearningPaths, photo: Path) -> None:
        it = _item(photo, task="region")
        p = make_prediction(it, model={"version_id": "classical", "kind": "classical_proposals"},
                            top_k=[{"label": "inscription", "score": 0.4}], score_kind="heuristic_score")
        led, items, preds = _setup(paths, it, p)
        box = {"x": 0.2, "y": 0.2, "width": 0.3, "height": 0.3}
        led.append(_rev(it, "corrected", p, region=box), items=items, predictions=preds)
        st = item_status(it, led.heads()[it.item_id], preds)
        assert st.verified and st.label == "inscription" and st.region == pytest.approx(box)

    def test_expert_annotation_verifies_without_review(self, photo: Path) -> None:
        it = _item(photo, annotation_label="ka")
        st = item_status(it, [])
        assert st.state == "expert_annotated" and st.verified and st.label == "ka"


# --------------------------------------------------------------------------- datasets


def _verified_items(paths: LearningPaths, photo: Path, spec: list[tuple[str, str, str]]) -> tuple[dict, dict]:
    """spec = [(artifact, site, label)]: one expert-corrected glyph item each."""
    items, preds = {}, {}
    led = ReviewLedger(paths)
    for k, (art, site, label) in enumerate(spec):
        it = _item(photo, artifact=art, site=site, x=round(0.01 * k, 4))
        items[it.item_id] = it
        p = _pred(it, label="zz")
        PredictionLedger(paths).append_many([p])
        preds[p["prediction_id"]] = p
        led.append(_rev(it, "corrected", p, label=label), items=items, predictions=preds)
    return items, statuses(items, led.heads(), preds)


class TestDatasets:
    def test_partitions_are_artifact_level_stable_and_respect_gold(self, photo: Path) -> None:
        items = [_item(photo, artifact=f"A{i}", x=0.01 * (i % 50)) for i in range(60)]
        a = assign_partitions(items, gold={"A0", "A1"}, seed=7)
        b = assign_partitions(items + [_item(photo, artifact="NEW", x=0.5)], gold={"A0", "A1"}, seed=7)
        assert a["A0"] == a["A1"] == "gold_test"
        assert all(b[k] == v for k, v in a.items())          # adding data moves nothing
        assert {"train", "val"} <= set(a.values())

    def test_near_duplicate_links_and_sites_keep_groups_together(self, photo: Path) -> None:
        items = [_item(photo, artifact=f"A{i}", site=f"S{i % 3}", x=0.01 * i) for i in range(30)]
        linked = assign_partitions(items, gold=set(), links=[("A3", "A17")], seed=1)
        assert linked["A3"] == linked["A17"]
        by_site = assign_partitions(items, gold=set(), group_by="site", seed=1)
        for s in range(3):
            assert len({by_site[f"A{i}"] for i in range(30) if i % 3 == s}) == 1
        gold_by_link = assign_partitions(items, gold={"A3"}, links=[("A3", "A17")], seed=1)
        assert gold_by_link["A17"] == "gold_test"

    def test_snapshot_contains_only_verified_items(self, paths: LearningPaths, photo: Path) -> None:
        items, st = _verified_items(paths, photo, [("A1", "S", "ka"), ("A2", "S", "ga")])
        extra = _item(photo, artifact="A3", x=0.9)
        items[extra.item_id] = extra
        st[extra.item_id] = item_status(extra, [])
        snap = build_snapshot(paths, "glyph", items, st)
        assert {e["label"] for e in snap["items"]} == {"ka", "ga"}
        assert snap["excluded"] == {"unreviewed": 1}
        assert verify_snapshot(snap) == []

    def test_versions_chain_and_identical_is_not_rewritten(self, paths: LearningPaths, photo: Path) -> None:
        items, st = _verified_items(paths, photo, [("A1", "S", "ka")])
        p1, created = save_snapshot(paths, build_snapshot(paths, "glyph", items, st))
        assert created and p1.name == "glyph_v0001.json"
        _, again = save_snapshot(paths, build_snapshot(paths, "glyph", items, st))
        assert not again
        items2, st2 = _verified_items(paths, photo, [("A2", "S", "ga")])
        items |= items2
        st |= st2
        snap2 = build_snapshot(paths, "glyph", items, st)
        _p2, created2 = save_snapshot(paths, snap2)
        assert created2 and snap2["version"] == 2 and snap2["parent_version"] == 1
        v1, v2 = list_snapshots(paths, "glyph")
        assert [e["label"] for e in new_entries(v1, v2, "train") + new_entries(v1, v2, "val")] == ["ga"]

    def test_edited_snapshot_is_detected(self, paths: LearningPaths, photo: Path) -> None:
        items, st = _verified_items(paths, photo, [("A1", "S", "ka")])
        path, _ = save_snapshot(paths, build_snapshot(paths, "glyph", items, st))
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc["items"][0]["label"] = "ga"
        doc["classes"] = ["ga"]
        path.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(LearningError, match="does not verify"):
            latest_snapshot(paths, "glyph")

    def test_gold_set_cannot_take_trained_artifacts(self, paths: LearningPaths, photo: Path) -> None:
        spec = [(f"A{i}", "S", "ka") for i in range(12)]
        items, st = _verified_items(paths, photo, spec)
        snap = build_snapshot(paths, "glyph", items, st)
        save_snapshot(paths, snap)
        trained = next(e["artifact_id"] for e in snap["items"] if e["partition"] == "train")
        idx = _index(photo, [a for a, _, _ in spec] + ["NEW"])
        with pytest.raises(LearningError, match="used it for training or validation"):
            freeze_gold_test(paths, "glyph", [trained], frozen_by="pi", reason="test", index=idx, links=[])
        with pytest.raises(LearningError):
            freeze_gold_test(paths, "glyph", ["NEW"], frozen_by="", reason="x", index=idx, links=[])
        g = freeze_gold_test(paths, "glyph", ["NEW"], frozen_by="pi", reason="held out", index=idx, links=[])
        assert g["artifact_ids"] == ["NEW"]

    def test_gold_items_only_in_gold_partition(self, paths: LearningPaths, photo: Path) -> None:
        freeze_gold_test(paths, "glyph", ["A1"], frozen_by="pi", reason="held out", index=_index(photo, ["A1"]), links=[])
        items, st = _verified_items(paths, photo, [("A1", "S", "ka"), ("A2", "S", "ka"), ("A3", "S", "ga")])
        snap = build_snapshot(paths, "glyph", items, st)
        assert {e["partition"] for e in snap["items"] if e["artifact_id"] == "A1"} == {"gold_test"}
        assert snap["gold_test"]["entry_id"] == "gold_glyph_001"


class TestReplay:
    def _pool(self) -> list[dict]:
        pool = []
        for k in range(60):
            pool.append({"item_id": f"i{k:03d}", "label": "common", "artifact_id": "BIG" if k < 50 else f"A{k}"})
        for k in range(4):
            pool.append({"item_id": f"r{k}", "label": "rare", "artifact_id": f"R{k}"})
        return pool

    def test_class_balanced_and_capped(self) -> None:
        buf = replay_buffer(self._pool(), 10, seed=3, per_artifact_cap=3)
        labels = [e["label"] for e in buf]
        assert labels.count("rare") == 4                       # rare class not crowded out
        assert sum(e["artifact_id"] == "BIG" for e in buf) <= 3
        assert len(buf) == 10

    def test_deterministic(self) -> None:
        assert replay_buffer(self._pool(), 12, seed=5) == replay_buffer(self._pool(), 12, seed=5)
        assert replay_buffer([], 5) == [] and replay_buffer(self._pool(), 0) == []


# --------------------------------------------------------------------------- registry


class TestRegistry:
    def _reg(self, reg: Registry, passed: bool = True, parent: str | None = None) -> dict:
        from test_learning_integrity import _certify, _fixture_candidate

        vid = _fixture_candidate(reg.paths, parent,
                                 metrics={"val": {"top1": 0.5, "n": 30},
                                          "parent_val": {"top1": 0.5, "n": 30} if parent else None},
                                 gate={"passed": passed, "reasons": [] if passed else ["x"]}, operators=[])
        _certify(reg.paths, vid)            # evaluation evidence (Phase 10.2: a registered gate verdict is not evidence)
        return reg.get(vid)

    def test_promote_reject_rollback(self, paths: LearningPaths) -> None:
        reg = Registry(paths)
        v1 = self._reg(reg)["version_id"]
        reg.promote(v1, approver="pi")
        v2 = self._reg(reg, parent=v1)["version_id"]
        reg.promote(v2, approver="pi")
        assert reg.current("glyph")["version_id"] == v2
        reg.rollback("glyph", to_version=v1, by="pi", reason="regression found in review")
        assert reg.current("glyph")["version_id"] == v1
        v3 = self._reg(reg, passed=False, parent=v1)["version_id"]
        with pytest.raises(LearningError, match="gate"):
            reg.promote(v3, approver="pi")
        reg.reject(v3, by="gate", reasons=["old-class regression"])
        assert reg.get(v3)["status"] == "rejected"
        assert reg.current("glyph")["version_id"] == v1

    def test_rollback_only_to_promoted(self, paths: LearningPaths) -> None:
        reg = Registry(paths)
        v1 = self._reg(reg)["version_id"]
        with pytest.raises(LearningError, match="promoted"):
            reg.rollback("glyph", to_version=v1, by="pi", reason="x")
        with pytest.raises(LearningError):
            reg.promote(v1, approver=" ")

    def test_registry_is_tamper_evident(self, paths: LearningPaths) -> None:
        reg = Registry(paths)
        self._reg(reg)
        paths.registry.write_text(paths.registry.read_text(encoding="utf-8").replace("replay", "naive"), encoding="utf-8")
        with pytest.raises(LearningError, match="integrity"):
            reg.versions()
