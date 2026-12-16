"""Phases 4-7 of the hybrid learning upgrade: augmentation, encoders, SSL, recognition with
abstention, metrics, active learning, incremental training with the regression gate, the CLI and
the synthetic experiment harness.

Models train on CPU on a tiny generated toy corpus (lines and rings drawn on noise) in a temporary
learning root; nothing touches the project's ledgers or models."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from src.learning import AWAITING_DATA, LearningError, LearningPaths
from src.learning.active import ALConfig, build_queue
from src.learning.augment import AugmentConfig, augment, to_tensor_batch
from src.learning.catalog import Catalog
from src.learning.datasets import build_snapshot, freeze_gold_test, save_snapshot
from src.learning.encoder import build_encoder, load_encoder, load_weights, save_weights
from src.learning.incremental import CropCache, GateConfig, gate, train_version, verify_evaluation
from src.learning.items import make_item
from src.learning.labels import statuses
from src.learning.ledger import PredictionLedger, ReviewLedger, make_prediction, make_review
from src.learning.metrics import (
    choose_abstention_threshold,
    ranking_report,
    recognition_report,
    regression_report,
    selective,
    sequence_report,
)
from src.learning.recognition import (
    ABSTAINED,
    RecognizerConfig,
    expand_head,
    load_recognizer,
    predict,
    save_recognizer,
    train_recognizer,
)
from src.learning.registry import Registry
from src.learning.reviewers import ReviewerRegistry
from src.learning.ssl import CropPool, SSLConfig, embed, load_embeddings, nt_xent, save_embeddings, train_ssl

CPU = "cpu"
QUAL = "PhD epigraphy"


# --------------------------------------------------------------------------- toy corpus


def _glyph(kind: str, rng: np.random.Generator, px: int = 64) -> np.ndarray:
    g = np.clip(rng.normal(170, 12, (px, px)), 0, 255).astype(np.uint8)
    j = rng.integers(-4, 5, 2)
    c = (px // 2 + int(j[0]), px // 2 + int(j[1]))
    if kind == "bar":
        cv2.line(g, (c[0], 12), (c[0], px - 12), 40, 4)
    elif kind == "dash":
        cv2.line(g, (12, c[1]), (px - 12, c[1]), 40, 4)
    elif kind == "ring":
        cv2.circle(g, c, 16, 40, 4)
    else:  # cross
        cv2.line(g, (14, 14), (px - 14, px - 14), 40, 4)
        cv2.line(g, (px - 14, 14), (14, px - 14), 40, 4)
    return g


def _arrays(kinds: list[str], n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.stack([_glyph(kinds[i % len(kinds)], rng) for i in range(n)])
    y = np.asarray([i % len(kinds) for i in range(n)], np.int64)
    return x, y


def _corpus(tmp: Path, kinds: list[str], n_artifacts: int, per_artifact: int = 4, seed: int = 0,
            domain: str = "research") -> tuple[dict, dict]:
    """One image per artifact with ``per_artifact`` glyphs in a row; items + truth labels."""
    rng = np.random.default_rng(seed)
    items, truth = {}, {}
    for a in range(n_artifacts):
        tiles, labs = [], []
        for k in range(per_artifact):
            kind = kinds[(a + k) % len(kinds)]
            tiles.append(_glyph(kind, rng))
            labs.append(kind)
        img = np.concatenate(tiles, axis=1)
        p = tmp / f"art{seed}_{a}.png"
        Image.fromarray(img).save(p)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        for k, lab in enumerate(labs):
            reg = {"x": k / per_artifact + 0.02 / per_artifact, "y": 0.02, "width": 0.96 / per_artifact, "height": 0.96}
            it = make_item(domain, "glyph", artifact_id=f"A{seed}_{a:03d}", image_id=f"img{seed}_{a}", image_sha256=sha,
                           image_path=str(p), region=reg, source="human_annotation", site=f"S{a % 3}")
            items[it.item_id] = it
            truth[it.item_id] = lab
    return items, truth


def _registered(paths: LearningPaths) -> LearningPaths:
    """Register the test reviewers (research refuses unregistered reviewers): pi (senior), exp1 / e1 (experts)."""
    reg = ReviewerRegistry(paths)
    if not reg.state():
        reg.bootstrap("pi", qualification="PI", reference="charter", reason="lead", acknowledge_unauthenticated=True)
        for rid in ("exp1", "e1"):
            reg.register(rid, role="expert", qualification=QUAL, granted_by="pi", reference="letter", by="pi", reason="t")
    return paths


def _research(root: Path) -> LearningPaths:
    return _registered(LearningPaths.for_domain("research", root))


def _index_of(items: dict) -> dict:
    out: dict = {}
    for it in items.values():
        imgs = out.setdefault(it.artifact_id, [])
        if not any(i["image_id"] == it.image_id for i in imgs):
            imgs.append({"image_id": it.image_id, "path": it.image_path, "sha256": it.image_sha256})
    return out


def _expert_label(paths: LearningPaths, items: dict, truth: dict, ids: list[str]) -> None:
    recs = [make_review(items[i], "corrected", reviewer_id="exp1", role="expert", qualification=QUAL, label=truth[i],
                        verifies_training_labels=True) for i in ids]
    ReviewLedger(paths).append_many(recs, items=items, predictions={})


def _catalog(paths: LearningPaths, items: dict) -> Catalog:
    heads = ReviewLedger(paths).heads()
    preds = PredictionLedger(paths).by_id()
    return Catalog(paths, items, preds, heads, statuses(items, heads, preds))


FAST = RecognizerConfig(epochs=6, steps_per_epoch=12, batch_size=32, device=CPU, amp=False, min_val_for_calibration=20,
                        patience=10)


# --------------------------------------------------------------------------- augmentation / encoder


class TestAugmentAndEncoder:
    def test_flips_and_erasing_are_refused(self) -> None:
        with pytest.raises(ValueError):
            AugmentConfig(flips=True)
        with pytest.raises(ValueError):
            AugmentConfig(erasing=True)

    def test_augment_is_seeded_and_keeps_the_stroke(self) -> None:
        g = _glyph("bar", np.random.default_rng(0))
        a = augment(g, 48, np.random.default_rng(1))
        b = augment(g, 48, np.random.default_rng(1))
        assert a.shape == (48, 48) and a.dtype == np.uint8 and np.array_equal(a, b)
        # a vertical bar stays vertical: more dark pixels in its column band than in a row band
        dark = a < a.mean() - 30
        assert dark[:, 16:32].sum() > dark[16:32, :].sum() * 0.8

    def test_tensor_batch_is_standardised(self) -> None:
        x = to_tensor_batch(np.stack([_glyph("ring", np.random.default_rng(i)) for i in range(3)]))
        assert x.shape == (3, 1, 64, 64)
        assert torch.allclose(x.mean(dim=(1, 2, 3)), torch.zeros(3), atol=1e-4)

    @pytest.mark.parametrize("arch,dim", [("small_cnn", 256), ("resnet18", 512)])
    def test_encoders(self, arch: str, dim: int) -> None:
        enc = build_encoder(arch, "random")
        assert enc(torch.zeros(2, 1, 64, 64)).shape == (2, dim)

    def test_small_cnn_has_no_imagenet(self) -> None:
        with pytest.raises(LearningError):
            build_encoder("small_cnn", "imagenet")

    def test_weights_round_trip_and_tamper_detection(self, tmp_path: Path) -> None:
        enc = build_encoder()
        meta = save_weights(enc, tmp_path / "e.pt", {"kind": "ssl_encoder", "arch": "small_cnn", "input_px": 64})
        _enc2, m2 = load_encoder(tmp_path / "e.pt", meta["fingerprint"])
        assert m2["fingerprint"] == meta["fingerprint"]
        with pytest.raises(LearningError, match="registered"):
            load_weights(tmp_path / "e.pt", "0" * 64)
        blob = torch.load(tmp_path / "e.pt", weights_only=True)
        k = next(iter(blob["state_dict"]))
        blob["state_dict"][k] = blob["state_dict"][k] + 1
        torch.save(blob, tmp_path / "bad.pt")
        with pytest.raises(LearningError, match="fingerprint"):
            load_weights(tmp_path / "bad.pt")

    def test_wrong_kind_refused(self, tmp_path: Path) -> None:
        save_weights(build_encoder(), tmp_path / "r.pt", {"kind": "recognizer", "arch": "small_cnn"})
        with pytest.raises(LearningError, match="not an ssl_encoder"):
            load_encoder(tmp_path / "r.pt")


# --------------------------------------------------------------------------- SSL


class TestSSL:
    def test_nt_xent_prefers_matching_pairs(self) -> None:
        z = torch.randn(8, 16)
        assert nt_xent(z, z + 0.01 * torch.randn(8, 16), 0.2) < nt_xent(z, torch.randn(8, 16), 0.2)

    def test_train_resume_and_embeddings(self, tmp_path: Path) -> None:
        x, _ = _arrays(["bar", "dash", "ring"], 30, 0)
        cfg = SSLConfig(epochs=2, steps_per_epoch=2, batch_size=8, device=CPU, amp=False)
        r = train_ssl(CropPool(x), cfg, tmp_path / "ssl")
        assert r.encoder_path.exists() and r.run_path.exists() and len(r.history) == 2
        assert r.meta["kind"] == "ssl_encoder" and "fingerprint" in r.meta
        again = train_ssl(CropPool(x), cfg, tmp_path / "ssl")          # resumes: nothing left to do
        assert [h["loss"] for h in again.history] == [h["loss"] for h in r.history]
        enc, _ = load_encoder(r.encoder_path)
        e = embed(enc, x[:5], device=CPU)
        assert e.shape == (5, 256) and np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-4)
        paths = LearningPaths.for_domain("research", tmp_path / "learn")
        p = save_embeddings(paths, "t", [f"i{k}" for k in range(5)], e, {"encoder": "x"})
        ids, e2, meta = load_embeddings(p)
        assert ids == [f"i{k}" for k in range(5)] and np.allclose(e, e2, atol=1e-2) and meta["domain"] == "research"

    def test_research_eligibility_manifest(self, tmp_path: Path) -> None:
        from src.dataset.convert import read_jsonl
        from src.dataset.schema import RESEARCH_RECORDS_PATH
        from src.learning.ssl import eligibility_manifest

        if not RESEARCH_RECORDS_PATH.exists():
            pytest.skip("no research records")
        recs = read_jsonl(RESEARCH_RECORDS_PATH)
        paths = _research(tmp_path / "learn")
        freeze_gold_test(paths, "glyph", [recs[0]["artifact_id"]], frozen_by="pi", reason="held out")
        m = eligibility_manifest(paths)
        research = [r for r in m if r["scope"] == "research"]
        assert len(research) == len(recs)
        gold_rows = [r for r in research if r["artifact_id"] == recs[0]["artifact_id"]]
        assert gold_rows and all(not r["included"] and "gold" in r["reason"] for r in gold_rows)
        assert all(not r["included"] for r in m if r["scope"] == "supporting")   # off by default
        if (Path(research[1]["path"]).exists() or True):
            assert sum(r["included"] for r in research) >= 1


# --------------------------------------------------------------------------- recognition / metrics


@pytest.fixture(scope="module")
def trained() -> tuple:
    kinds = ["bar", "dash", "ring", "cross"]
    tx, ty = _arrays(kinds, 160, 1)
    vx, vy = _arrays(kinds, 40, 2)
    b, info = train_recognizer(tx, ty, vx, vy, kinds, FAST)
    return b, info, kinds, vx, vy


class TestRecognition:
    def _unused(self) -> tuple:
        kinds = ["bar", "dash", "ring", "cross"]
        tx, ty = _arrays(kinds, 160, 1)
        vx, vy = _arrays(kinds, 40, 2)
        b, info = train_recognizer(tx, ty, vx, vy, kinds, FAST)
        return b, info, kinds, vx, vy

    def test_learns_and_calibrates_on_validation(self, trained: tuple) -> None:
        b, info, *_ = trained
        assert info["val"]["top1"] >= 0.9
        assert b.calibrated and info["calibration"]["calibrated"] and b.score_kind == "calibrated_probability"
        assert 0 < b.threshold <= 1

    def test_predict_topk_uncertainty_and_abstention(self, trained: tuple) -> None:
        b, _, _kinds, vx, _ = trained
        out = predict(b, vx[:4], k=3, mc_samples=3, device=CPU)
        for o in out:
            scores = [t["score"] for t in o["top_k"]]
            assert len(scores) == 3 and scores == sorted(scores, reverse=True)
            assert o["entropy"] >= 0 and 0 <= o["margin"] <= 1 and o["bald"] is not None
        b.threshold = 1.01      # nothing reaches it: every answer abstains
        out = predict(b, vx[:3], mc_samples=0, device=CPU)
        assert all(o["abstained"] and o["label"] == ABSTAINED for o in out)

    def test_uncalibrated_when_validation_is_small(self) -> None:
        kinds = ["bar", "dash"]
        tx, ty = _arrays(kinds, 40, 3)
        vx, vy = _arrays(kinds, 6, 4)
        b, info = train_recognizer(tx, ty, vx, vy, kinds, RecognizerConfig(epochs=2, steps_per_epoch=3, device=CPU, amp=False))
        assert not b.calibrated and b.score_kind == "uncalibrated_softmax"
        assert "not calibrated" in info["calibration"]["basis"]

    def test_needs_two_classes(self) -> None:
        tx, _ = _arrays(["bar"], 10, 0)
        with pytest.raises(LearningError):
            train_recognizer(tx, np.zeros(10, np.int64), tx[:0], np.zeros(0, np.int64), ["bar", "dash"], FAST)

    def test_save_load_round_trip(self, trained: tuple, tmp_path: Path) -> None:
        b, _, _, vx, _ = trained
        b.threshold = 0.5
        meta = save_recognizer(b, tmp_path / "r.pt", {"version_id": "x"})
        b2 = load_recognizer(tmp_path / "r.pt", meta["fingerprint"])
        p1 = [o["top_k"] for o in predict(b, vx[:5], mc_samples=0, device=CPU)]
        p2 = [o["top_k"] for o in predict(b2, vx[:5], mc_samples=0, device=CPU)]
        assert p1 == p2 and b2.classes == b.classes

    def test_expand_head_keeps_old_rows(self, trained: tuple) -> None:
        from src.learning.recognition import bundle_copy

        b = bundle_copy(trained[0])
        old_w = b.model.head.weight.detach().clone()
        m = expand_head(b.model, b.classes, b.classes + ["new"])
        assert m.head.out_features == 5 and torch.equal(m.head.weight[:4], old_w)


class TestMetrics:
    def test_selective_and_threshold(self) -> None:
        p = np.array([[0.9, 0.1], [0.55, 0.45], [0.2, 0.8], [0.6, 0.4]])
        y = [0, 1, 1, 0]
        s = selective(p, y, 0.7)
        assert s["coverage"] == 0.5 and s["selective_risk"] == 0.0 and s["risk_without_abstention"] == 0.25
        t = choose_abstention_threshold(p, y, target_risk=0.0, min_coverage=0.25)
        assert t["target_met"] and t["threshold"] > 0.55
        assert choose_abstention_threshold(np.zeros((0, 2)), [])["target_met"] is False

    def test_reports(self) -> None:
        p = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]])
        r = recognition_report([0, 1, 0], p, ["a", "b", "c"])
        assert r["top1"] == pytest.approx(2 / 3, abs=1e-3) and r["top3"] == 1.0
        assert recognition_report([], np.zeros((0, 3)), ["a", "b", "c"])["n"] == 0
        old = {"per_class": {"a": {"recall": 1.0}}, "confusion_matrix": [[2, 0], [0, 1]], "classes": ["a", "b"]}
        new = {"per_class": {"a": {"recall": 0.5}}, "confusion_matrix": [[1, 1], [0, 1]], "classes": ["a", "b"]}
        reg = regression_report(old, new, ["a"])
        assert reg["worst_class"] == "a" and reg["worst_drop"] == -0.5 and reg["old_class_accuracy_delta"] == -0.5
        rk = ranking_report([1, 2, None, 4])
        assert rk["top1"] == 0.25 and rk["top3"] == 0.5 and rk["mrr"] == pytest.approx((1 + 0.5 + 0 + 0.25) / 4, abs=1e-4)
        assert sequence_report([("abc", "abd")])["mean_cer"] == pytest.approx(1 / 3, abs=1e-3)


# --------------------------------------------------------------------------- active learning


class TestActive:
    def _setup(self, tmp_path: Path) -> tuple[LearningPaths, dict, dict]:
        paths = _research(tmp_path / "learn")
        items, truth = _corpus(tmp_path, ["bar", "dash", "ring"], 12)
        return paths, items, truth

    def _preds(self, items: dict, margins: dict[str, float]) -> dict:
        out = {}
        for i, it in items.items():
            m = margins.get(i, 0.9)
            out[i] = make_prediction(it, model={"version_id": "m1", "kind": "recognizer"},
                                     top_k=[{"label": "bar", "score": 0.5 + m / 2}, {"label": "dash", "score": 0.5 - m / 2}],
                                     score_kind="calibrated_probability",
                                     uncertainty={"margin": m, "entropy": 0.1 + (1 - m), "bald": (1 - m) / 10})
        return out

    def test_ambiguous_items_first_with_reasons(self, tmp_path: Path) -> None:
        paths, items, _ = self._setup(tmp_path)
        ids = sorted(items)
        preds = self._preds(items, {ids[3]: 0.02, ids[7]: 0.05})
        q = build_queue(_catalog(paths, items), "glyph", predictions=preds, model={"version_id": "m1"},
                        cfg=ALConfig(batch_size=4, diversity=False))
        top = [e["item_id"] for e in q["entries"][:2]]
        assert set(top) == {ids[3], ids[7]}
        assert any("ambiguous" in r for r in q["entries"][0]["reasons"])
        assert q["signals_available"]["uncertainty"] and not q["signals_available"]["novelty"]

    def test_gold_and_reviewed_items_are_never_queued(self, tmp_path: Path) -> None:
        paths, items, truth = self._setup(tmp_path)
        gold_art = next(iter(items.values())).artifact_id
        freeze_gold_test(paths, "glyph", [gold_art], frozen_by="pi", reason="held out", index=_index_of(items), links=[])
        reviewed = [i for i, it in items.items() if it.artifact_id != gold_art][:3]
        _expert_label(paths, items, truth, reviewed)
        q = build_queue(_catalog(paths, items), "glyph", predictions=self._preds(items, {}), model=None,
                        cfg=ALConfig(batch_size=100))
        chosen = {e["item_id"] for e in q["entries"]}
        assert not any(items[i].artifact_id == gold_art for i in chosen)
        assert not chosen & set(reviewed)
        assert q["excluded"]["gold_test"] == 4 and q["excluded"]["reviewed"] == 3

    def test_novelty_rarity_and_diversity(self, tmp_path: Path) -> None:
        paths, items, truth = self._setup(tmp_path)
        ids = sorted(items)
        _expert_label(paths, items, truth, ids[:6])
        rng = np.random.default_rng(0)
        base = rng.normal(size=8)
        emb = {i: (base + 0.01 * rng.normal(size=8)) for i in ids}
        odd = ids[10]
        emb[odd] = rng.normal(size=8) * 5
        emb = {i: (v / np.linalg.norm(v)).astype(np.float32) for i, v in emb.items()}
        q = build_queue(_catalog(paths, items), "glyph", predictions=self._preds(items, {}), model=None, embeddings=emb,
                        cfg=ALConfig(batch_size=3))
        assert q["signals_available"]["novelty"] and q["signals_available"]["rarity"]
        first = q["entries"][0]
        assert first["item_id"] == odd and any("novel" in r for r in first["reasons"])

    def test_random_baseline_and_no_invented_signals(self, tmp_path: Path) -> None:
        paths, items, _ = self._setup(tmp_path)
        q = build_queue(_catalog(paths, items), "glyph", predictions={}, model=None, strategy="random",
                        cfg=ALConfig(batch_size=5, seed=3))
        assert len(q["entries"]) == 5 and all(e["reasons"] == ["random baseline selection (comparison strategy)"]
                                              for e in q["entries"])
        q2 = build_queue(_catalog(paths, items), "glyph", predictions={}, model=None, cfg=ALConfig(batch_size=2))
        assert not any(q2["signals_available"].values())
        assert "no model or embedding yet" in q2["entries"][0]["reasons"][0]


# --------------------------------------------------------------------------- incremental


class TestIncremental:
    def test_awaiting_data_without_a_dataset(self, tmp_path: Path) -> None:
        paths = LearningPaths.for_domain("research", tmp_path / "learn")
        r = train_version(paths, {}, "glyph")
        assert r["status"] == AWAITING_DATA and "no dataset version" in r["reason"]
        assert not paths.registry.exists()

    def test_first_model_replay_naive_and_gate(self, tmp_path: Path) -> None:
        paths = _research(tmp_path / "learn")
        old_kinds, new_kinds = ["bar", "dash", "ring"], ["cross"]
        items, truth = _corpus(tmp_path, old_kinds, 40, seed=5)
        _expert_label(paths, items, truth, sorted(items))
        cat = _catalog(paths, items)
        save_snapshot(paths, build_snapshot(paths, "glyph", items, cat.status, val_fraction=0.25, seed=3))
        cache = CropCache(items, 64)
        gcfg = GateConfig()                       # the research policy (a looser gate cannot be promoted)
        v1 = train_version(paths, items, "glyph", rcfg=FAST, gcfg=gcfg, cache=cache, operator="op1")
        assert v1["status"] == "registered" and v1["gate"]["passed"], v1["gate"]
        reg = Registry(paths)
        ev = reg.get(v1["version_id"])
        assert ev["metrics"]["gold_test"]["used_for_selection"] is False
        assert ev["dataset_version"] == 1 and ev["fingerprint"]
        with pytest.raises(LearningError, match="not independently re-computed"):
            reg.promote(v1["version_id"], approver="pi")          # evidence exists but was never re-computed
        assert verify_evaluation(paths, items, v1["version_id"], by="pi", cache=cache)["match"]
        reg.promote(v1["version_id"], approver="pi")

        items2, truth2 = _corpus(tmp_path, new_kinds, 30, seed=6)
        items |= items2
        truth |= truth2
        _expert_label(paths, items, truth, sorted(items2))
        cat = _catalog(paths, items)
        save_snapshot(paths, build_snapshot(paths, "glyph", items, cat.status, val_fraction=0.25, seed=3))
        cache = CropCache(items, 64)
        naive = train_version(paths, items, "glyph", strategy="naive", rcfg=FAST, gcfg=gcfg, cache=cache, operator="op1")
        replay = train_version(paths, items, "glyph", strategy="replay", rcfg=FAST, gcfg=gcfg, cache=cache,
                               replay_ratio=1.0, per_artifact_cap=4, operator="op1")
        rn, rr = reg.get(naive["version_id"]), reg.get(replay["version_id"])
        assert rn["metrics"]["composition"]["replay"] == 0 and rr["metrics"]["composition"]["replay"] > 0
        assert rn["regression"] and "per_class_recall_delta" in rn["regression"]
        # naive fine-tuning on one new class forgets the old ones: the gate must catch it
        assert not naive["gate"]["passed"] and any("forgetting" in r or "dropped" in r for r in naive["gate"]["reasons"])
        assert (rr["regression"]["old_class_accuracy"]["candidate"] or 0) > (rn["regression"]["old_class_accuracy"]["candidate"] or 0)
        verify_evaluation(paths, items, naive["version_id"], by="pi", cache=cache)
        with pytest.raises(LearningError, match="gate"):
            reg.promote(naive["version_id"], approver="pi")

    def test_gate_logic(self) -> None:
        g = GateConfig(min_val_items=5)
        assert not gate({"n": 3, "top1": 1.0}, None, None, 0.5, g)["passed"]
        assert not gate({"n": 10, "top1": 0.4}, None, None, 0.5, g)["passed"]
        assert gate({"n": 10, "top1": 0.8}, None, None, 0.5, g)["passed"]
        par = {"top1": 0.9, "ece": 0.02}
        bad = gate({"n": 10, "top1": 0.95, "ece": 0.2}, par, {"worst_drop": -0.3, "worst_class": "a",
                                                               "old_class_accuracy_delta": -0.1}, None, g)
        assert not bad["passed"] and len(bad["reasons"]) == 3


# --------------------------------------------------------------------------- CLI


class TestCLI:
    def test_research_train_waits_for_data(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
        from src import learning
        from src.learning.__main__ import main

        monkeypatch.setattr(learning.LearningPaths, "for_domain",
                            classmethod(lambda cls, d, root=None: LearningPaths(d, tmp_path / d / "l", tmp_path / d / "m")))
        monkeypatch.setattr("src.learning.service.load_catalog",
                            lambda paths, **kw: Catalog(paths, {}, {}, {}, {}), raising=False)
        assert main(["train", "--domain", "research"]) == 3
        assert "AWAITING DATA" in capsys.readouterr().out
        assert main(["validate", "--domain", "research"]) == 0

    def test_review_is_a_dry_run_by_default(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
        from src import learning
        from src.learning.__main__ import main

        paths = _registered(LearningPaths("research", tmp_path / "l", tmp_path / "m"))
        items, _ = _corpus(tmp_path, ["bar"], 1)
        iid = next(iter(items))
        monkeypatch.setattr(learning.LearningPaths, "for_domain", classmethod(lambda cls, d, root=None: paths))
        monkeypatch.setattr("src.learning.service.load_catalog", lambda p, **kw: _catalog(p, items))
        args = ["review", "--item", iid, "--decision", "unreadable", "--reviewer", "e1", "--role", "expert",
                "--qualification", QUAL]
        assert main(args) == 0 and "DRY RUN" in capsys.readouterr().out
        assert not paths.reviews.exists()
        assert main([*args, "--commit"]) == 0 and len(ReviewLedger(paths).all()) == 1
        assert main(["review", "--item", iid, "--decision", "unreadable", "--reviewer", "model:v1", "--role", "expert",
                     "--qualification", QUAL, "--commit"]) == 2


# --------------------------------------------------------------------------- synthetic harness


def test_quick_synthetic_experiments(tmp_path: Path) -> None:
    from src.synthetic import LOCK_PATH

    if not LOCK_PATH.exists() or not any((LOCK_PATH.parent.parent / "images").glob("*")):
        pytest.skip("synthetic dataset not generated")
    import json

    from src.learning.simulate import run_all

    out = run_all(tmp_path / "exp", quick=True)
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["marker"].startswith("SYNTHETIC") and rep["quick"] is True
    assert {s["arm"] for s in rep["A"]["summary"]} == {"random_init", "ssl_init"}
    assert [c["round"] for c in rep["B"]["comparison"]] == [0, 1]
    assert rep["B"]["comparison"][0]["verified_labels"] == 16          # gold labels never count
    assert set(rep["C"]["arms"]) == {"naive", "replay", "from_scratch"}
    # the gold set is labelled once by the oracle and frozen in every arm
    gold = json.loads((out / "B_active" / "synthetic" / "ledgers" / "gold_test.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert gold["source"] == "synthetic_split_manifest" and gold["dataset_type"] == "synthetic"
