"""Phase 10.1 regression tests for the four findings of the independent preliminary review.

1. SSL exposure through (direct and transitive) near-duplicate links; missing / incomplete manifests;
   acknowledged exposure is never part of a clean gold result.
2. Atomic model promotion across PROCESSES (two candidates against one parent; after another
   promotion; after a rollback).
3. Encoder provenance for research training: registered, research domain, complete, consistent and
   verifiable exposure; the experiment override is preserved and never clean.
4. (Bootstrap / escalation tests live in test_learning_integrity.py::TestBootstrapAndEscalation.)

Everything runs in temporary roots; no project ledger is touched."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from test_learning_integrity import QUAL, _catalog, _certify, _corpus, _fixture_candidate, _label, _registry

from src.integrity import verify
from src.learning import LearningError, LearningPaths
from src.learning.datasets import acknowledged_exposure, build_snapshot, freeze_gold_test
from src.learning.encoder import build_encoder, save_weights
from src.learning.incremental import (
    CropCache,
    _encoder_provenance,
    check_encoder_domain,
    evaluate_gold,
    train_version,
)
from src.learning.recognition import RecognizerConfig, train_recognizer
from src.learning.registry import Registry, exposure_problems
from src.training.checkpoint import model_fingerprint

ROOT = Path(__file__).resolve().parents[1]
CPU = "cpu"
assert QUAL


@pytest.fixture
def paths(tmp_path: Path) -> LearningPaths:
    p = LearningPaths.for_domain("research", tmp_path / "learn")
    _registry(p)
    return p


def _register_exposure(paths: LearningPaths, kind: str, exposure: dict | None, weights: str = "learning/x.pt") -> str:
    return Registry(paths).register(task="glyph", kind=kind, weights=weights, fingerprint="f" * 64, dataset_version=None,
                                    dataset_fingerprint=None, parent_version=None, strategy="s", metrics={},
                                    data_domain="real_archaeological", exposure=exposure)["version_id"]


def _quick_model(items: dict, snap: dict) -> object:
    x = np.stack([CropCache(items, 64).get(e) for e in snap["items"] if e["partition"] == "train"])
    y = np.asarray([["bar", "dash"].index(e["label"]) for e in snap["items"] if e["partition"] == "train"])
    b, _ = train_recognizer(x, y, np.zeros((0, 64, 64), np.uint8), np.zeros(0, np.int64), ["bar", "dash"],
                            RecognizerConfig(epochs=1, steps_per_epoch=2, device=CPU, amp=False))
    return b


# --------------------------------------------------------------------------- finding 1


class TestLinkedExposure:
    @pytest.mark.parametrize("hops", [1, 2, 3])
    def test_links_to_an_ssl_exposed_artifact_need_acknowledgement(self, paths: LearningPaths, tmp_path: Path,
                                                                   hops: int) -> None:
        _, _, idx = _corpus(tmp_path, ["bar"], 5)
        a = sorted(idx)
        exposed = a[hops]                                    # chain a[0] - a[1] - ... - a[hops]; only a[hops] was seen
        vid = _register_exposure(paths, "ssl_encoder", {"image_ids": [idx[exposed][0]["image_id"]],
                                                        "artifact_ids": [exposed]})
        chain = [(a[k], a[k + 1]) for k in range(hops)]
        with pytest.raises(LearningError, match=r"through near-duplicate\(s\)"):
            freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="x", index=idx, links=chain)
        e = freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="x", index=idx, links=chain,
                             acknowledge_encoder_exposure=True)
        assert e["encoder_exposed_acknowledged"] == {a[0]: [vid]}
        assert e["encoder_exposure_via"] == {a[0]: {vid: [exposed]}}
        assert acknowledged_exposure(paths, "glyph") == {a[0]: [vid]}

    def test_unlinked_artifacts_are_still_clean(self, paths: LearningPaths, tmp_path: Path) -> None:
        _, _, idx = _corpus(tmp_path, ["bar"], 3)
        a = sorted(idx)
        _register_exposure(paths, "ssl_encoder", {"image_ids": [idx[a[2]][0]["image_id"]], "artifact_ids": [a[2]]})
        e = freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="x", index=idx, links=[(a[0], a[1])])
        assert e["encoder_exposed_acknowledged"] == {}

    @pytest.mark.parametrize("hops", [0, 1, 2])
    def test_supervised_exposure_is_refused_even_when_acknowledged(self, paths: LearningPaths, tmp_path: Path,
                                                                   hops: int) -> None:
        _, _, idx = _corpus(tmp_path, ["bar"], 4)
        a = sorted(idx)
        _register_exposure(paths, "recognizer", {"image_ids": [idx[a[hops]][0]["image_id"]], "artifact_ids": [a[hops]]})
        chain = [(a[k], a[k + 1]) for k in range(hops)]
        with pytest.raises(LearningError, match="supervised model"):
            freeze_gold_test(paths, "glyph", [a[0]], frozen_by="pi", reason="x", index=idx, links=chain,
                             acknowledge_encoder_exposure=True)

    def test_transitive_link_to_a_training_artifact_is_refused(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 10)
        _label(paths, items, truth, sorted(items))
        cat = _catalog(paths, items)
        from src.learning.datasets import save_snapshot

        snap = build_snapshot(paths, "glyph", items, cat.status, val_fraction=0.3, seed=2)
        save_snapshot(paths, snap)
        tr = next(e["artifact_id"] for e in snap["items"] if e["partition"] == "train")
        (tmp_path / "x").mkdir()
        _, _, extra = _corpus(tmp_path / "x", ["bar"], 2, seed=7)
        idx |= extra
        x0, x1 = sorted(extra)
        with pytest.raises(LearningError, match="used for training or validation"):
            freeze_gold_test(paths, "glyph", [x0], frozen_by="pi", reason="x", index=idx, links=[(x0, x1), (x1, tr)])

    @pytest.mark.parametrize("exposure", [None, {"image_ids": ["i"], "artifact_ids": []},
                                          {"image_ids": [], "artifact_ids": [], "incomplete": True},
                                          {"image_ids": "i", "artifact_ids": ["A"]}, {"artifact_ids": ["A"]},
                                          {"image_ids": [], "artifact_ids": [""]}])
    def test_missing_or_incomplete_manifests_block_every_freeze(self, paths: LearningPaths, tmp_path: Path,
                                                                exposure: dict | None) -> None:
        assert exposure_problems(exposure)
        _, _, idx = _corpus(tmp_path, ["bar"], 2)
        _register_exposure(paths, "ssl_encoder", exposure)
        with pytest.raises(LearningError, match="is not recorded, so no artifact can be certified"):
            freeze_gold_test(paths, "glyph", [sorted(idx)[0]], frozen_by="pi", reason="x", index=idx, links=[],
                             acknowledge_encoder_exposure=True)

    def test_acknowledged_artifacts_are_never_in_the_clean_result(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 10)
        arts = sorted(idx)
        _register_exposure(paths, "ssl_encoder", {"image_ids": [idx[arts[1]][0]["image_id"]], "artifact_ids": [arts[1]]})
        freeze_gold_test(paths, "glyph", [arts[0]], frozen_by="pi", reason="x", index=idx, links=[(arts[0], arts[1])],
                         acknowledge_encoder_exposure=True)
        freeze_gold_test(paths, "glyph", [arts[2]], frozen_by="pi", reason="clean", index=idx, links=[])
        ack = acknowledged_exposure(paths, "glyph")
        assert set(ack) == {arts[0]}
        _label(paths, items, truth, sorted(items))
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status)
        b = _quick_model(items, snap)
        # even a model that saw NOTHING gets no clean result on the acknowledged artifact
        rep = evaluate_gold(b, snap, {"image_ids": [], "artifact_ids": []}, CropCache(items, 64), ["bar", "dash"],
                            acknowledged=ack)
        gold_items = [e for e in snap["items"] if e["partition"] == "gold_test"]
        n_ack = sum(e["artifact_id"] == arts[0] for e in gold_items)
        assert rep["excluded_acknowledged_exposure_items"] == n_ack > 0
        assert rep["n"] == len(gold_items) - n_ack
        assert rep["acknowledged_exposure_subset"]["clean"] is False


# --------------------------------------------------------------------------- finding 2


_PROMOTER = """
import os, sys, time
sys.path.insert(0, {root!r})
import src.learning.registry as R
from src.learning import LearningPaths
orig = R.Registry.promotion_problems
def slow(self, vid):
    p = orig(self, vid)
    time.sleep({delay})            # widen the window between the stale-parent check and the append
    return p
R.Registry.promotion_problems = slow
while not os.path.exists({go!r}):
    time.sleep(0.005)
try:
    R.Registry(LearningPaths.for_domain("research", {root_l!r})).promote({vid!r}, approver={who!r})
    print("PROMOTED")
except Exception as exc:
    print("REFUSED", type(exc).__name__, str(exc).replace(chr(10), " "))
"""


def _cand(reg: Registry, parent: str | None) -> str:
    vid = _fixture_candidate(reg.paths, parent,
                             metrics={"val": {"top1": 0.8, "n": 30}, "parent_val": {"top1": 0.8, "n": 30} if parent else None},
                             gate={"passed": True, "reasons": [], "checks": {}})
    _certify(reg.paths, vid)            # evaluation evidence (Phase 10.2: a registered gate verdict is not evidence)
    return vid


class TestAtomicPromotion:
    def _race(self, paths: LearningPaths, tmp_path: Path, cands: list[str], delay: float = 1.5) -> list[str]:
        tmp_path.mkdir(parents=True, exist_ok=True)
        go = tmp_path / "go"
        root_l = str(paths.ledgers.parent.parent)
        procs = [subprocess.Popen([sys.executable, "-c", _PROMOTER.format(root=str(ROOT), delay=delay, go=str(go),
                                                                          root_l=root_l, vid=v, who=w)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for v, w in zip(cands, ["e1", "e2", "pi"])]
        time.sleep(3.0)                                   # every child imports and waits at the barrier
        go.write_text("go", encoding="utf-8")
        outs = [p.communicate(timeout=240) for p in procs]
        assert all(p.returncode == 0 for p in procs), [o[1][-2000:] for o in outs]
        return [o[0].strip() for o in outs]

    def test_two_candidates_against_one_parent_cannot_both_promote(self, paths: LearningPaths, tmp_path: Path) -> None:
        reg = Registry(paths)
        v1 = _cand(reg, None)
        reg.promote(v1, approver="pi")
        v2, v3 = _cand(reg, v1), _cand(reg, v1)          # both gated against v1
        out = self._race(paths, tmp_path / "race", [v2, v3])
        assert sorted(o.split()[0] for o in out) == ["PROMOTED", "REFUSED"], out
        assert any("stale evaluation" in o for o in out), out
        promoted = [e for e in Registry(paths).events() if e["event"] == "promoted"]
        assert len(promoted) == 2 and promoted[0]["version_id"] == v1
        assert Registry(paths).current("glyph")["version_id"] == promoted[1]["version_id"]
        assert verify(paths.registry).ok

    def test_after_another_promotion_or_a_rollback_in_another_process(self, paths: LearningPaths,
                                                                      tmp_path: Path) -> None:
        reg = Registry(paths)
        v1 = _cand(reg, None)
        reg.promote(v1, approver="pi")
        v2, v3 = _cand(reg, v1), _cand(reg, v1)
        assert self._race(paths, tmp_path / "a", [v2], delay=0) == ["PROMOTED"]
        out = self._race(paths, tmp_path / "b", [v3], delay=0)         # v2 was promoted by another process
        assert out[0].startswith("REFUSED") and "stale evaluation" in out[0], out
        v4 = _cand(reg, v2)
        reg.rollback("glyph", to_version=v1, by="pi", reason="regression found in the field")
        out = self._race(paths, tmp_path / "c", [v4], delay=0)         # its parent v2 is no longer current
        assert out[0].startswith("REFUSED") and "stale evaluation" in out[0], out
        assert Registry(paths).current("glyph")["version_id"] == v1    # rollback behaviour preserved
        reg.record_regate(v4, against=v1, gate={"passed": True, "reasons": []}, val={"top1": 0.9, "n": 30},
                          parent_val={"top1": 0.8, "n": 30}, regression={})
        _certify(paths, v4)                                             # fresh evidence against v1
        assert self._race(paths, tmp_path / "d", [v4], delay=0) == ["PROMOTED"]


# --------------------------------------------------------------------------- finding 3


class TestEncoderProvenance:
    EXP: ClassVar[dict] = {"image_ids": ["i1"], "artifact_ids": ["A1"]}

    @staticmethod
    def _weights(path: Path, domain: str | None, exposure: dict | None) -> Path:
        meta: dict = {"kind": "ssl_encoder", "arch": "small_cnn", "input_px": 64}
        if domain:
            meta["data_domain"] = domain
        if exposure is not None:
            meta["exposure"] = exposure
        save_weights(build_encoder(), path, meta)
        return path

    def _registered(self, paths: LearningPaths, name: str, *, meta_domain: str | None = "real_archaeological",
                    meta_exposure: dict | None = None, reg_domain: str = "real_archaeological",
                    reg_exposure: dict | None = None) -> Path:
        w = self._weights(paths.ssl / name / "encoder.pt", meta_domain, meta_exposure)
        fp = model_fingerprint(torch.load(w, weights_only=True)["state_dict"])
        Registry(paths).register(task="glyph", kind="ssl_encoder", weights=w.relative_to(paths.models.parent),
                                 fingerprint=fp, dataset_version=None, dataset_fingerprint=None, parent_version=None,
                                 strategy="simclr", metrics={}, data_domain=reg_domain, exposure=reg_exposure)
        return w

    @staticmethod
    def _refused(paths: LearningPaths, w: Path, match: str) -> None:
        prov = _encoder_provenance(paths, w)
        with pytest.raises(LearningError, match=match):
            check_encoder_domain(paths, prov, None)
        check_encoder_domain(paths, prov, {"approved_by": "pi", "reason": "experiment"})    # override preserved

    def test_complete_corroborated_encoder_is_accepted(self, paths: LearningPaths) -> None:
        w = self._registered(paths, "ok", meta_exposure=self.EXP, reg_exposure=self.EXP)
        prov = _encoder_provenance(paths, w)
        assert prov["verification_problems"] == []
        check_encoder_domain(paths, prov, None)

    def test_unregistered(self, paths: LearningPaths) -> None:
        self._refused(paths, self._weights(paths.models / "loose.pt", "real_archaeological", self.EXP), "not registered")

    @pytest.mark.parametrize("domain", ["synthetic", "mixed", "unknown"])
    def test_non_research_domains(self, paths: LearningPaths, domain: str) -> None:
        w = self._registered(paths, domain, meta_domain=domain, meta_exposure=self.EXP, reg_domain=domain,
                             reg_exposure=self.EXP)
        self._refused(paths, w, f"data domain is {domain}")

    def test_missing_exposure(self, paths: LearningPaths) -> None:
        self._refused(paths, self._registered(paths, "noexp"), "no exposure manifest")

    @pytest.mark.parametrize("bad", [{"image_ids": ["i1"], "artifact_ids": []}, {"image_ids": [], "artifact_ids": "A1"},
                                     {"image_ids": [], "artifact_ids": [], "incomplete": True}, {"artifact_ids": ["A1"]}])
    def test_incomplete_exposure(self, paths: LearningPaths, bad: dict) -> None:
        self._refused(paths, self._registered(paths, "inc", meta_exposure=bad, reg_exposure=bad), "exposure")

    def test_inconsistent_domain(self, paths: LearningPaths) -> None:
        w = self._registered(paths, "dom", meta_domain="synthetic", meta_exposure=self.EXP, reg_exposure=self.EXP)
        self._refused(paths, w, "inconsistent domain")

    def test_inconsistent_exposure(self, paths: LearningPaths) -> None:
        w = self._registered(paths, "exp", meta_exposure={"image_ids": [], "artifact_ids": []}, reg_exposure=self.EXP)
        self._refused(paths, w, "inconsistent exposure")

    def test_unverifiable_exposure(self, paths: LearningPaths) -> None:
        w = self._registered(paths, "unv", meta_domain=None, meta_exposure=None, reg_exposure=self.EXP)
        self._refused(paths, w, "unverifiable")

    def test_migrated_provenance_is_verified_against_its_source(self, paths: LearningPaths) -> None:
        w = self._registered(paths, "mig", meta_domain=None)
        run = w.parent / "run.json"
        manifest = [{"image_id": "i1", "artifact_id": "A1", "included": True, "scope": "research"},
                    {"image_id": "i2", "artifact_id": "A2", "included": False, "scope": "research"}]
        run.write_text(json.dumps({"domain": "research", "eligibility_manifest": manifest}), encoding="utf-8")
        reg = Registry(paths)
        vid = reg.find_by_weights(w)["version_id"]
        reg.record_provenance(vid, data_domain="real_archaeological",
                              exposure={"image_ids": ["i1"], "artifact_ids": ["A1"], "dataset_version": None},
                              source=run.relative_to(paths.models.parent).as_posix(),
                              source_sha256=hashlib.sha256(run.read_bytes()).hexdigest(), by="migration", reason="r")
        assert _encoder_provenance(paths, w)["verification_problems"] == []
        check_encoder_domain(paths, _encoder_provenance(paths, w), None)
        run.write_text(json.dumps({"domain": "research", "eligibility_manifest": manifest + [
            {"image_id": "i3", "artifact_id": "A3", "included": True, "scope": "research"}]}), encoding="utf-8")
        self._refused(paths, w, "SHA-256")                                # the source changed after recording
        run.unlink()
        self._refused(paths, w, "missing")                                # the source is gone

    def test_provenance_that_misstates_its_source_is_refused(self, paths: LearningPaths) -> None:
        w = self._registered(paths, "lie", meta_domain=None)
        run = w.parent / "run.json"
        run.write_text(json.dumps({"domain": "research", "eligibility_manifest": [
            {"image_id": "i1", "artifact_id": "A1", "included": True, "scope": "research"},
            {"image_id": "i2", "artifact_id": "A2", "included": True, "scope": "research"}]}), encoding="utf-8")
        reg = Registry(paths)
        reg.record_provenance(reg.find_by_weights(w)["version_id"], data_domain="real_archaeological",
                              exposure={"image_ids": ["i1"], "artifact_ids": ["A1"]},       # omits what it also saw
                              source=run.relative_to(paths.models.parent).as_posix(),
                              source_sha256=hashlib.sha256(run.read_bytes()).hexdigest(), by="m", reason="r")
        self._refused(paths, w, "does not match what its source manifest says")

    def test_ssl_encoder_with_fine_tuning_is_refused(self, paths: LearningPaths) -> None:
        with pytest.raises(LearningError, match="silently ignore"):
            train_version(paths, {}, "glyph", strategy="replay", ssl_encoder="x.pt", operator="op")

    def test_experiment_models_never_get_a_clean_gold_result(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 6)
        freeze_gold_test(paths, "glyph", sorted(idx)[:2], frozen_by="pi", reason="held out", index=idx, links=[])
        _label(paths, items, truth, sorted(items))
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status, val_fraction=0.3, seed=1)
        b = _quick_model(items, snap)
        rep = evaluate_gold(b, snap, {"image_ids": [], "artifact_ids": []}, CropCache(items, 64), ["bar", "dash"],
                            experiment=True)
        assert rep["clean_unseen_artifacts"] is False and "experiment" in rep["exposure"]

    def test_the_real_migrated_research_encoder_verifies(self) -> None:
        """The project's own encoder (provenance migrated in Phase 10) passes verification read-only."""
        live = LearningPaths.for_domain("research")
        reg = Registry(live)
        try:
            v = reg.get("ssl_encoder-region-v001")
        except LearningError:
            pytest.skip("no research encoder registered")
        w = live.models.parent / v["weights"]
        if not w.exists():
            pytest.skip("encoder weights not present (git-ignored)")
        prov = _encoder_provenance(live, w)
        assert prov["verification_problems"] == [] and prov["data_domain"] == "real_archaeological"
