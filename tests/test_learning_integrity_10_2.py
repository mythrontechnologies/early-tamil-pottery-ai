"""Phase 10.2 regression tests (findings A-F of the second independent audit).

A. unified transitive exposure resolution and late-link invalidation;
B. verifiable evaluation evidence and promotion;
C. project initialisation / reviewer bootstrap;
D. recoverable ledger writes without silent evidence loss; locked reads;
E. reviewer-registry provenance in reviews and dataset snapshots;
F. divergent ledgers, queue and backup integrity manifests.

Everything runs in temporary roots; no project ledger is touched (the one read-only check of the
real project's SSL eligibility uses a temporary learning root)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest
from test_learning_integrity import _catalog, _corpus, _label, _registry

from src.integrity import append_line, verify
from src.learning import LearningError, LearningPaths
from src.learning.datasets import build_snapshot, freeze_gold_test, save_snapshot
from src.learning.evaluation import events as eval_events
from src.learning.evaluation import invalidated_ids, is_stale, record_evaluation
from src.learning.exposure import EMPTY_GRAPH, DuplicateGraph, ExposureResolver, latest_graph, refresh_graph
from src.learning.registry import Registry


@pytest.fixture
def paths(tmp_path: Path) -> LearningPaths:
    p = LearningPaths.for_domain("research", tmp_path / "learn")
    _registry(p)
    return p


def _model(paths: LearningPaths, kind: str, seen: list[str], exposure: dict | None = "auto") -> str:  # type: ignore[assignment]
    ex = {"image_ids": [f"img_{a}" for a in seen], "artifact_ids": list(seen)} if exposure == "auto" else exposure
    return Registry(paths).register(task="glyph", kind=kind, weights=f"learning/{kind}.pt", fingerprint="f" * 64,
                                    dataset_version=None, dataset_fingerprint=None, parent_version=None, strategy="s",
                                    metrics={}, data_domain="real_archaeological", exposure=ex)["version_id"]


def _gold(paths: LearningPaths, tmp_path: Path, n: int = 6) -> tuple[list[str], dict]:
    _, _, idx = _corpus(tmp_path, ["bar"], n)
    return sorted(idx), idx


# =========================================================================== A. unified exposure


class TestUnifiedExposure:
    def test_direct_exposure(self, paths: LearningPaths) -> None:
        r = ExposureResolver(paths, "glyph", EMPTY_GRAPH)
        assert r.contaminated_gold({"image_ids": ["i"], "artifact_ids": ["G"]}, ["G", "H"]) == {"G": "seen by this model"}

    @pytest.mark.parametrize("hops", [1, 2, 3])
    def test_n_hop_exposure(self, paths: LearningPaths, hops: int) -> None:
        chain = [f"N{k}" for k in range(hops + 1)]                  # N0 (gold) - N1 - ... - N<hops> (seen)
        g = DuplicateGraph.of(list(itertools.pairwise(chain)))
        bad = ExposureResolver(paths, "glyph", g).contaminated_gold(
            {"image_ids": [], "artifact_ids": [chain[-1]]}, ["N0"])
        assert bad is not None and "near-duplicate" in bad["N0"]

    def test_cycles_terminate_and_include_every_member(self, paths: LearningPaths) -> None:
        g = DuplicateGraph.of([("A", "B"), ("B", "C"), ("C", "A"), ("C", "D")])
        assert g.group("A") == frozenset({"A", "B", "C", "D"}) == g.group("D")
        bad = ExposureResolver(paths, "glyph", g).contaminated_gold({"image_ids": [], "artifact_ids": ["D"]}, ["A"])
        assert bad is not None and "A" in bad

    def test_multiple_paths_to_the_same_artifact(self, paths: LearningPaths) -> None:
        g = DuplicateGraph.of([("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")])
        assert g.group("A") == frozenset("ABCD")
        bad = ExposureResolver(paths, "glyph", g).contaminated_gold({"image_ids": [], "artifact_ids": ["D"]}, ["A", "X"])
        assert set(bad or {}) == {"A"}

    @pytest.mark.parametrize("exposure", [None, {"image_ids": ["i"], "artifact_ids": []},
                                          {"image_ids": [], "artifact_ids": [], "incomplete": True},
                                          {"artifact_ids": ["A"]}])
    def test_missing_or_incomplete_manifest_is_never_clean(self, paths: LearningPaths, exposure: dict | None) -> None:
        assert ExposureResolver(paths, "glyph", EMPTY_GRAPH).contaminated_gold(exposure, ["A"]) is None

    def test_acknowledged_contamination_is_never_clean_for_any_model(self, paths: LearningPaths, tmp_path: Path) -> None:
        arts, idx = _gold(paths, tmp_path)
        enc = _model(paths, "ssl_encoder", [arts[1]])
        freeze_gold_test(paths, "glyph", [arts[0]], frozen_by="pi", reason="x", index=idx, links=[(arts[0], arts[1])],
                         acknowledge_encoder_exposure=True)
        g = latest_graph(paths)
        r = ExposureResolver(paths, "glyph", g)
        assert r.acknowledged == {arts[0]: [enc]}
        # a model that never used that encoder and saw nothing: still not clean
        bad = r.contaminated_gold({"image_ids": [], "artifact_ids": []}, [arts[0], arts[2]])
        assert set(bad or {}) == {arts[0]} and "acknowledged" in bad[arts[0]]

    def test_gold_closure_and_training_eligibility(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 10)
        arts = sorted(idx)
        freeze_gold_test(paths, "glyph", [arts[0]], frozen_by="pi", reason="held out", index=idx, links=[])
        _label(paths, items, truth, sorted(items))
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status, seed=3)
        save_snapshot(paths, snap)
        train = next(e["artifact_id"] for e in snap["items"] if e["partition"] == "train")
        late = DuplicateGraph.of([(train, arts[0])])                    # a link discovered after the snapshot
        r = ExposureResolver(paths, "glyph", late)
        assert train in r.gold_closure() and r.training_violations(snap)
        from src.learning.incremental import train_version

        with pytest.raises(LearningError, match="cannot be trained on under the current near-duplicate graph"):
            train_version(paths, items, "glyph", operator="op", graph=late)


class TestSSLEligibility:
    def test_ssl_excludes_near_duplicates_of_gold(self, tmp_path: Path) -> None:
        from src.dataset.convert import read_jsonl
        from src.dataset.schema import RESEARCH_RECORDS_PATH
        from src.learning.ssl import eligibility_manifest

        if not RESEARCH_RECORDS_PATH.exists():
            pytest.skip("no research records")
        recs = read_jsonl(RESEARCH_RECORDS_PATH)
        arts = sorted({r["artifact_id"] for r in recs})
        g_art, linked = arts[0], arts[1]
        paths = LearningPaths.for_domain("research", tmp_path / "learn")
        _registry(paths)
        freeze_gold_test(paths, "glyph", [g_art], frozen_by="pi", reason="held out", links=[])
        refresh_graph(paths, DuplicateGraph.of([(g_art, linked)]))     # a near-duplicate of the gold artifact
        m = eligibility_manifest(paths)
        rows = {r["artifact_id"]: r for r in m if r["scope"] == "research"}
        assert not rows[g_art]["included"] and not rows[linked]["included"]
        assert "near-duplicate" in rows[linked]["reason"]
        assert any(r["included"] for a, r in rows.items() if a not in (g_art, linked))


class TestLateLinkInvalidation:
    def _evaluation(self, paths: LearningPaths, vid: str, graph: DuplicateGraph, clean: list[str]) -> dict:
        return record_evaluation(paths, {"version_id": vid, "task": "glyph", "candidate_fingerprint": "f" * 64,
                                         "parent_version": None, "parent_fingerprint": None, "dataset_version": 1,
                                         "dataset_fingerprint": "d", "gold_fingerprint": "g",
                                         "graph_fingerprint": graph.fingerprint, "exposure_fingerprint": "e",
                                         "config": {"gate": {}}, "metrics": {}, "gate": {"passed": True},
                                         "gold": {"clean_artifacts": clean, "graph_fingerprint": graph.fingerprint},
                                         "provenance": {"pipeline": "test"}})

    def test_a_late_link_invalidates_and_never_rewrites(self, paths: LearningPaths) -> None:
        g1 = refresh_graph(paths, DuplicateGraph.of([]))
        vid = _model(paths, "recognizer", ["Y"])                         # the model saw Y
        ev = self._evaluation(paths, vid, g1, ["X", "Z"])               # X and Z counted clean under g1
        before = paths.ledgers.joinpath("evaluations.jsonl").read_bytes()
        assert is_stale(paths, ev, g1.fingerprint) is None
        g2 = refresh_graph(paths, DuplicateGraph.of([("X", "Y")]))      # late discovery: X is a near-duplicate of Y
        inv = invalidated_ids(paths)[ev["evaluation_id"]]
        assert len(inv) == 1 and inv[0]["affected_artifacts"] == ["X"] and inv[0]["new_graph_fingerprint"] == g2.fingerprint
        assert is_stale(paths, ev, g2.fingerprint) is not None          # no clean score without a fresh evaluation
        after = paths.ledgers.joinpath("evaluations.jsonl").read_bytes()
        assert after.startswith(before)                                 # history appended to, never rewritten
        refresh_graph(paths, g2)                                        # same graph again: no duplicate event
        assert len([e for e in eval_events(paths) if e["event"] == "invalidated"]) == 1
        assert verify(paths.ledgers / "duplicate_graphs.jsonl").ok
        rows = [json.loads(x) for x in paths.ledgers.joinpath("duplicate_graphs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["fingerprint"] for r in rows] == [g1.fingerprint, g2.fingerprint]
        assert rows[1]["added_links"] == [["X", "Y"]]

    def test_unknown_exposure_invalidates_every_clean_artifact(self, paths: LearningPaths) -> None:
        g1 = refresh_graph(paths, DuplicateGraph.of([]))
        vid = _model(paths, "recognizer", [], exposure=None)
        ev = self._evaluation(paths, vid, g1, ["X"])
        refresh_graph(paths, DuplicateGraph.of([("P", "Q")]))
        assert invalidated_ids(paths)[ev["evaluation_id"]][0]["affected_artifacts"] == ["X"]


def test_graph_ledger_is_hash_chained(paths: LearningPaths) -> None:
    refresh_graph(paths, DuplicateGraph.of([("A", "B")]))
    p = paths.ledgers / "duplicate_graphs.jsonl"
    p.write_text(p.read_text(encoding="utf-8").replace('"A"', '"Q"'), encoding="utf-8")
    with pytest.raises(Exception, match="integrity"):
        latest_graph(paths)
    assert append_line  # (imported for later sections)


class TestGraphMonotonic:
    def test_a_recorded_link_is_never_dropped(self, paths: LearningPaths) -> None:
        g1 = refresh_graph(paths, DuplicateGraph.of([("X", "Y")]))
        g2 = refresh_graph(paths, DuplicateGraph.of([]))                # a later computation that omits X-Y
        assert ("X", "Y") in g2.links and ("X", "Y") in latest_graph(paths).links
        assert g2.fingerprint == latest_graph(paths).fingerprint
        assert g1.links == g2.links

    def test_dropping_a_link_cannot_make_contaminated_gold_clean(self, paths: LearningPaths) -> None:
        refresh_graph(paths, DuplicateGraph.of([("X", "Y")]))
        r = ExposureResolver(paths, "glyph")                             # default: the latest recorded graph
        assert set(r.contaminated_gold({"image_ids": [], "artifact_ids": ["Y"]}, ["X"]) or {}) == {"X"}
        from src.learning.exposure import effective_graph

        assert ("X", "Y") in effective_graph(paths, DuplicateGraph.of([])).links

    def test_freeze_with_links_omitted_still_sees_recorded_links(self, paths: LearningPaths, tmp_path: Path) -> None:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 10)
        other = sorted(idx)[-1]                                          # never labelled, so never used
        _label(paths, items, truth, sorted(i for i in items if items[i].artifact_id != other))
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status, seed=3)
        save_snapshot(paths, snap)
        used = next(e["artifact_id"] for e in snap["items"] if e["partition"] == "train")
        mid = "MID_ARTIFACT"
        refresh_graph(paths, DuplicateGraph.of([(other, mid), (mid, used)]))   # late: other ~ mid ~ used (2 hops)
        with pytest.raises(LearningError, match="near-duplicate"):
            freeze_gold_test(paths, "glyph", [other], frozen_by="pi", reason="held out", index=idx, links=[])


# =========================================================================== B. verifiable evidence


from test_learning_integrity import _certify, _fixture_candidate  # noqa: E402

from src.learning.evaluation import latest_evaluation, record_verification  # noqa: E402


def _fix(paths: LearningPaths, parent: str | None = None, *, certify: bool = True, top1: float = 0.8,
         gate_passed: bool = True) -> str:
    vid = _fixture_candidate(paths, parent, metrics={"val": {"top1": top1, "n": 30},
                                                     "parent_val": {"top1": 0.8, "n": 30} if parent else None},
                             gate={"passed": gate_passed, "reasons": [], "checks": {}})
    if certify:
        _certify(paths, vid)
    return vid


def _retamper(paths: LearningPaths, vid: str, **changes: object) -> dict:
    """Record a NEW evaluation of ``vid`` through the public API with some references changed (plus a
    stand-in verification of it), as a caller fabricating evidence would."""
    ev = latest_evaluation(paths, vid)
    assert ev is not None
    auto = ("event", "evaluation_id", "evaluator_version", "created_utc", "config_fingerprint", "metrics_digest",
            "evidence_fingerprint", "domain")
    new = record_evaluation(paths, {**{k: v for k, v in ev.items() if k not in auto}, **changes})
    record_verification(paths, new, new["metrics"], by="test", method="test_fixture_stand_in")
    return new


def _problems(paths: LearningPaths, vid: str) -> str:
    return "\n".join(Registry(paths).promotion_problems(vid))


class TestVerifiableEvidence:
    def test_fabricated_passing_gate_without_evidence_is_refused(self, paths: LearningPaths) -> None:
        vid = _fix(paths, certify=False)                 # registered with gate {"passed": True} and good metrics
        with pytest.raises(LearningError, match="no evaluation evidence recorded"):
            Registry(paths).promote(vid, approver="pi")

    def test_certified_fixture_promotes(self, paths: LearningPaths) -> None:
        vid = _fix(paths)
        e = Registry(paths).promote(vid, approver="pi")
        ev = latest_evaluation(paths, vid)
        assert ev is not None and e["evidence"]["evaluation_id"] == ev["evaluation_id"]
        assert e["evidence"]["evidence_fingerprint"] == ev["evidence_fingerprint"]

    def test_altered_metrics_in_the_ledger_are_detected(self, paths: LearningPaths) -> None:
        vid = _fix(paths)
        p = paths.ledgers / "evaluations.jsonl"
        p.write_text(p.read_text(encoding="utf-8").replace('"top1": 0.8', '"top1": 0.99'), encoding="utf-8")
        with pytest.raises(Exception, match="integrity"):
            Registry(paths).promote(vid, approver="pi")

    def test_a_verdict_that_does_not_follow_from_the_metrics(self, paths: LearningPaths) -> None:
        vid = _fix(paths)
        ev = latest_evaluation(paths, vid)
        assert ev is not None
        _retamper(paths, vid, metrics={**ev["metrics"], "val": {"top1": 0.8, "n": 3}},
                  gate={**ev["gate"], "passed": True, "reasons": []})          # 3 items: the gate must fail
        out = _problems(paths, vid)
        assert "does not follow from the recorded metrics" in out and "recomputed gate fails" in out

    def test_a_looser_gate_configuration_is_refused(self, paths: LearningPaths) -> None:
        vid = _fix(paths)
        ev = latest_evaluation(paths, vid)
        assert ev is not None
        _retamper(paths, vid, config={**ev["config"], "gate": {**ev["config"]["gate"], "min_val_items": 1}})
        assert "looser than the policy" in _problems(paths, vid)

    @pytest.mark.parametrize("field,value,expected", [
        ("candidate_fingerprint", "0" * 64, "different candidate"),
        ("candidate_weights_sha256", "0" * 64, "not the one that was evaluated"),
        ("parent_fingerprint", "0" * 64, "stale evaluation"),
        ("dataset_fingerprint", "0" * 64, "different dataset snapshot"),
        ("gold_fingerprint", "0" * 64, "gold set changed"),
        ("graph_fingerprint", "0" * 64, "near-duplicate graph"),
        ("exposure_fingerprint", "0" * 64, "exposure manifest changed"),
        ("evaluator_version", "learning-evaluator-0.0.1", "not the current evaluator"),
    ])
    def test_every_reference_is_checked(self, paths: LearningPaths, field: str, value: str, expected: str) -> None:
        vid = _fix(paths)
        assert _problems(paths, vid) == ""
        if field == "evaluator_version":            # record_evaluation stamps the evaluator; fake it in the record
            import src.learning.evaluation as E

            orig = E.EVALUATOR_VERSION
            E.EVALUATOR_VERSION = value
            try:
                _retamper(paths, vid)
            finally:
                E.EVALUATOR_VERSION = orig
        else:
            _retamper(paths, vid, **{field: value})
        with pytest.raises(LearningError, match=expected):
            Registry(paths).promote(vid, approver="pi")

    def test_replaced_weights_file_is_detected(self, paths: LearningPaths) -> None:
        vid = _fix(paths)
        (paths.models.parent / "w.pt").write_bytes(b"other weights")
        with pytest.raises(LearningError, match="weights file is not the one that was evaluated"):
            Registry(paths).promote(vid, approver="pi")
        (paths.models.parent / "w.pt").unlink()
        with pytest.raises(LearningError, match=r"weights file w\.pt is missing"):
            Registry(paths).promote(vid, approver="pi")

    def test_changed_graph_and_gold_after_evaluation(self, paths: LearningPaths, tmp_path: Path) -> None:
        vid = _fix(paths)
        refresh_graph(paths, DuplicateGraph.of([("P", "Q")]))                   # a late link
        assert "near-duplicate graph" in _problems(paths, vid)
        _certify(paths, vid)                                                    # fresh evidence under the new graph
        assert _problems(paths, vid) == ""
        arts, idx = _gold(paths, tmp_path)
        freeze_gold_test(paths, "glyph", [arts[0]], frozen_by="pi", reason="held out", index=idx, links=[])
        assert "gold set changed" in _problems(paths, vid)

    def test_failed_verification_blocks(self, paths: LearningPaths) -> None:
        vid = _fix(paths)
        ev = latest_evaluation(paths, vid)
        assert ev is not None
        record_verification(paths, ev, {**ev["metrics"], "val": {"top1": 0.1, "n": 30}}, by="auditor", method="t")
        assert "did NOT reproduce" in _problems(paths, vid)

    def test_reused_stale_evidence_and_promotion_after_rollback(self, paths: LearningPaths) -> None:
        reg = Registry(paths)
        v1 = _fix(paths)
        reg.promote(v1, approver="pi")
        v2 = _fix(paths, v1)
        reg.promote(v2, approver="pi")
        v3 = _fix(paths, v2)                                 # evaluated against v2
        rb = reg.rollback("glyph", to_version=v1, by="pi", reason="regression in the field")
        assert v3 in rb["stale_candidates"]
        with pytest.raises(LearningError, match="stale evaluation"):
            reg.promote(v3, approver="pi")                  # its evidence names v2, no longer current
        ev_old = latest_evaluation(paths, v3)
        reg.record_regate(v3, against=v1, gate={"passed": True, "reasons": []}, val={"top1": 0.8, "n": 30},
                          parent_val={"top1": 0.8, "n": 30}, regression=None)
        _certify(paths, v3)                                  # fresh evidence tied to v1
        ev_new = latest_evaluation(paths, v3)
        assert ev_new is not None and ev_old is not None
        assert ev_new["parent_version"] == v1 and ev_new["evaluation_id"] != ev_old["evaluation_id"]
        reg.promote(v3, approver="pi")
        assert reg.current("glyph")["version_id"] == v3

    def test_promotion_records_which_candidates_became_stale(self, paths: LearningPaths) -> None:
        reg = Registry(paths)
        v1 = _fix(paths)
        reg.promote(v1, approver="pi")
        v2, v3 = _fix(paths, v1), _fix(paths, v1)
        e = reg.promote(v2, approver="pi")
        assert e["stale_candidates"] == [v3]


class TestRealEvaluationVerification:
    """End to end with a really trained model: evidence is recorded by the pipeline, verification
    re-computes it from the weights, and fabricated metrics do not survive re-computation."""

    def test_fabricated_metrics_fail_recomputation(self, tmp_path: Path) -> None:
        from test_learning_models import FAST, _expert_label, _research
        from test_learning_models import _catalog as m_catalog
        from test_learning_models import _corpus as m_corpus

        from src.learning.incremental import audit_promotions, train_version, verify_evaluation

        paths = _research(tmp_path / "learn")
        items, truth = m_corpus(tmp_path, ["bar", "dash", "ring"], 40, seed=5)
        _expert_label(paths, items, truth, sorted(items))
        save_snapshot(paths, build_snapshot(paths, "glyph", items, m_catalog(paths, items).status, val_fraction=0.25,
                                            seed=3))
        v1 = train_version(paths, items, "glyph", rcfg=FAST, operator="op1")
        assert v1["status"] == "registered"
        vid = v1["version_id"]
        ev = latest_evaluation(paths, vid)
        assert ev is not None and ev["evaluation_id"] == v1["evaluation_id"]
        assert ev["provenance"]["pipeline"] == "train_version" and ev["config"]["evaluation"]["device"] == "cpu"
        real = verify_evaluation(paths, items, vid, by="auditor")
        assert real["match"] and real["event"] == "verified"
        # fabricate: an evaluation through the public API with better-looking metrics
        t = ev["metrics"]["val"]["top1"]
        fake_metrics = {**ev["metrics"], "val": {**ev["metrics"]["val"], "top1": round(t - 0.25 if t > 0.5 else t + 0.25, 4)}}
        auto = ("event", "evaluation_id", "evaluator_version", "created_utc", "config_fingerprint", "metrics_digest",
                "evidence_fingerprint", "domain")
        record_evaluation(paths, {**{k: v for k, v in ev.items() if k not in auto}, "metrics": fake_metrics})
        bad = verify_evaluation(paths, items, vid, by="auditor")
        assert not bad["match"] and bad["event"] == "verification_failed"
        with pytest.raises(LearningError, match="did NOT reproduce"):
            Registry(paths).promote(vid, approver="pi")
        # the honest evidence, recorded again by the pipeline and verified, is promotable
        from src.learning.incremental import regate_version

        regate_version(paths, items, vid)
        assert verify_evaluation(paths, items, vid, by="auditor")["match"]
        Registry(paths).promote(vid, approver="pi")
        audit = audit_promotions(paths, items)
        assert [r["ok"] for r in audit] == [True]


# =========================================================================== C. project initialisation


import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

from src.learning.project import (  # noqa: E402
    initialization,
    project_path,
    project_problems,
    request_recovery,
    research_activity,
)
from src.learning.reviewers import ReviewerError, ReviewerRegistry  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _fresh(tmp_path: Path, name: str = "learn") -> LearningPaths:
    return LearningPaths.for_domain("research", tmp_path / name)


def _boot(p: LearningPaths, rid: str = "pi", **kw: object) -> dict:
    return ReviewerRegistry(p).bootstrap(rid, qualification="PI", reference="charter", reason="lead",
                                         acknowledge_unauthenticated=True, **kw)  # type: ignore[arg-type]


def _activity_model(p: LearningPaths) -> None:
    Registry(p).register(task="glyph", kind="ssl_encoder", weights="learning/e.pt", fingerprint="f" * 64,
                         dataset_version=None, dataset_fingerprint=None, parent_version=None, strategy="ssl", metrics={},
                         data_domain="real_archaeological", exposure={"image_ids": [], "artifact_ids": []})


def _activity_predictions(p: LearningPaths) -> None:
    append_line(p.predictions, json.dumps({"prediction_id": "pred_1"}))


def _activity_snapshot(p: LearningPaths) -> None:
    save_snapshot(p, build_snapshot(p, "glyph", {}, {}, seed=1))


def _activity_queue(p: LearningPaths) -> None:
    p.queues.mkdir(parents=True, exist_ok=True)
    (p.queues / "queue_glyph_x_active.json").write_text("{}", encoding="utf-8")


def _activity_training_run(p: LearningPaths) -> None:
    d = p.models / "ssl" / "ssl_run"
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text("{}", encoding="utf-8")


def _activity_evaluation(p: LearningPaths) -> None:
    append_line(p.ledgers / "evaluations.jsonl", json.dumps({"event": "evaluated", "evaluation_id": "e"}))


def _activity_gold(p: LearningPaths) -> None:
    append_line(p.gold_test, json.dumps({"entry_id": "gold_glyph_001"}))


class TestBootstrapTrustBoundary:
    @pytest.mark.parametrize("make,source", [
        (_activity_model, "model_registry.jsonl"), (_activity_predictions, "predictions.jsonl"),
        (_activity_snapshot, "datasets/"), (_activity_queue, "queues/"), (_activity_training_run, "models/"),
        (_activity_evaluation, "evaluations.jsonl"), (_activity_gold, "gold_test.jsonl"),
    ])
    def test_ordinary_bootstrap_refused_after_any_activity(self, tmp_path: Path, make, source: str) -> None:  # type: ignore[no-untyped-def]
        p = _fresh(tmp_path)
        make(p)
        assert source in [a["source"] for a in research_activity(p)]
        with pytest.raises(ReviewerError, match="already has research activity"):
            _boot(p)
        assert not (p.ledgers / "reviewers.jsonl").exists() and not project_path(p).exists()

    def test_a_new_project_bootstraps_and_records_its_instance(self, tmp_path: Path) -> None:
        p = _fresh(tmp_path)
        e = _boot(p)
        init = initialization(p)
        assert init is not None and init["mode"] == "ordinary" and init["activity"] == []
        assert e["project_instance_id"] == init["project_instance_id"] and e["qualification_status"] == \
            "self_declared_unverified"
        assert project_problems(p) == [] and verify(project_path(p)).ok

    def test_deleting_the_registry_never_reopens_bootstrap(self, tmp_path: Path) -> None:
        p = _fresh(tmp_path)
        _boot(p)
        for f in ("reviewers.jsonl", "reviewers.jsonl.ledger"):
            (p.ledgers / f).unlink()
        with pytest.raises(ReviewerError, match="already has research activity"):
            _boot(p, "mallory")
        assert any("registry is missing" in x for x in project_problems(p))
        with pytest.raises(ReviewerError, match="initialisation conflict"):
            ReviewerRegistry(p).require("pi", "approve_model")

    def test_duplicate_bootstrap_events(self, tmp_path: Path) -> None:
        p = _fresh(tmp_path)
        e = _boot(p)
        with pytest.raises(ReviewerError, match="bootstrap happens once"):
            _boot(p, "other")
        forged = {**e, "reviewer_id": "mallory"}                    # appended outside the API, chain-consistent
        append_line(p.ledgers / "reviewers.jsonl", json.dumps(forged, sort_keys=True))
        assert any("bootstrap events" in x for x in project_problems(p))
        with pytest.raises(ReviewerError, match="initialisation conflict"):
            ReviewerRegistry(p).require("mallory", "manage_registry")

    def test_two_independent_clones_are_detected_on_merge(self, tmp_path: Path) -> None:
        a, b = _fresh(tmp_path, "clone_a"), _fresh(tmp_path, "clone_b")
        _boot(a, "alice")
        _boot(b, "bob")
        ia, ib = initialization(a), initialization(b)
        assert ia and ib and ia["project_instance_id"] != ib["project_instance_id"]
        # merge 1: clone A takes clone B's registry ("theirs" in a merge)
        m1 = tmp_path / "merge1"
        shutil.copytree(a.ledgers.parent.parent, m1)
        pm1 = LearningPaths.for_domain("research", m1)
        for f in ("reviewers.jsonl", "reviewers.jsonl.ledger"):
            shutil.copy(b.ledgers / f, pm1.ledgers / f)
        assert any("another clone" in x for x in project_problems(pm1))
        with pytest.raises(ReviewerError, match="initialisation conflict"):
            ReviewerRegistry(pm1).require("bob", "approve_model")
        # merge 2: both project records concatenated (a union merge): the hash chain breaks
        m2 = tmp_path / "merge2"
        shutil.copytree(a.ledgers.parent.parent, m2)
        pm2 = LearningPaths.for_domain("research", m2)
        pp = project_path(pm2)
        pp.write_bytes(pp.read_bytes() + project_path(b).read_bytes())
        assert any("cannot be read" in x for x in project_problems(pm2))
        with pytest.raises(ReviewerError):
            ReviewerRegistry(pm2).require("alice", "approve_model")

    def test_recovery_procedure_authorisation(self, tmp_path: Path) -> None:
        p = _fresh(tmp_path)
        _activity_model(p)
        _activity_predictions(p)
        with pytest.raises(ReviewerError, match="research activity"):
            _boot(p)
        req = request_recovery(p, requested_by="pi", reason="research material predates the registry")
        good = {"request_id": req["request_id"], "inventory_fingerprint": req["inventory_fingerprint"],
                "reviewed_by": "co_pi", "reference": "minute 2026-12-16"}
        for bad, msg in [({**good, "inventory_fingerprint": "0" * 64}, "not the request's"),
                         ({**good, "reviewed_by": "pi"}, "someone other than the new administrator"),
                         ({**good, "request_id": "recovery_nope"}, "no recovery request"),
                         ({**good, "reference": ""}, "written reference")]:
            with pytest.raises(LearningError, match=msg):
                _boot(p, recovery=bad)
        _activity_queue(p)                                           # activity changed since the request
        with pytest.raises(LearningError, match="changed since the recovery request"):
            _boot(p, recovery=good)
        (p.queues / "queue_glyph_x_active.json").unlink()
        e = _boot(p, recovery=good)
        assert e["source"] == "bootstrap_recovery" and e["recovery"]["reviewed_by"] == "co_pi"
        init = initialization(p)
        assert init and init["mode"] == "recovery" and init["recovery_request_id"] == req["request_id"]
        assert project_problems(p) == []
        assert ReviewerRegistry(p).require("pi", "manage_registry")
        with pytest.raises(ReviewerError, match="bootstrap happens once"):
            _boot(p, "again", recovery=good)

    def test_the_real_project_needs_the_recovery_procedure(self) -> None:
        """Read-only: the research ledgers already hold activity (an SSL encoder, predictions, queues), so
        an ordinary bootstrap there would be refused."""
        real = LearningPaths.for_domain("research")
        if not real.registry.exists():
            pytest.skip("no research ledgers in this checkout")
        assert research_activity(real)


_BOOTER = """
import os, sys, time
sys.path.insert(0, {root!r})
from src.learning import LearningPaths
from src.learning.reviewers import ReviewerRegistry
while not os.path.exists({go!r}):
    time.sleep(0.005)
try:
    ReviewerRegistry(LearningPaths.for_domain("research", {root_l!r})).bootstrap(
        {who!r}, qualification="q", reference="r", reason="r", acknowledge_unauthenticated=True)
    print("BOOTSTRAPPED")
except Exception as exc:
    print("REFUSED", type(exc).__name__)
"""


def test_concurrent_bootstrap_attempts(tmp_path: Path) -> None:
    p = _fresh(tmp_path)
    go = tmp_path / "go"
    procs = [subprocess.Popen([sys.executable, "-c", _BOOTER.format(root=str(ROOT), go=str(go),
                                                                    root_l=str(tmp_path / "learn"), who=w)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for w in ("alice", "bob", "carol")]
    time.sleep(3.0)
    go.write_text("go", encoding="utf-8")
    outs = [x.communicate(timeout=240) for x in procs]
    assert all(x.returncode == 0 for x in procs), [o[1][-1500:] for o in outs]
    res = sorted(o[0].strip().split()[0] for o in outs)
    assert res == ["BOOTSTRAPPED", "REFUSED", "REFUSED"], outs
    assert len([e for e in ReviewerRegistry(p).events() if e.get("source") == "bootstrap"]) == 1
    assert project_problems(p) == []


# =========================================================================== E. reviewer provenance


from src.learning.datasets import verify_reviewer_provenance  # noqa: E402
from src.learning.labels import statuses  # noqa: E402
from src.learning.ledger import ReviewLedger  # noqa: E402


class TestReviewerProvenance:
    def _setup(self, paths: LearningPaths, tmp_path: Path) -> tuple[dict, dict, dict]:
        items, truth, idx = _corpus(tmp_path, ["bar", "dash"], 8)
        _label(paths, items, truth, sorted(items), who="e1")
        return items, truth, idx

    def test_every_review_carries_decision_time_authority(self, paths: LearningPaths, tmp_path: Path) -> None:
        self._setup(paths, tmp_path)
        rev = ReviewLedger(paths).all()[0]
        a = rev["authorization"]
        assert a["role"] == "expert" and "verify_training_label" in a["permissions"] and a["active"] is True
        assert a["identity"] == "selected_unauthenticated" and a["qualification_status"] == "self_declared_unverified"
        reg = ReviewerRegistry(paths)
        assert reg.chain_at(a["registry_events"]) == a["registry_fingerprint"]

    def test_a_caller_cannot_supply_its_own_authority(self, paths: LearningPaths, tmp_path: Path) -> None:
        from src.learning.ledger import review_from_registry

        items, truth, _ = _corpus(tmp_path, ["bar"], 1)
        iid = sorted(items)[0]
        rec = review_from_registry(paths, items[iid], "corrected", reviewer_id="ann", label=truth[iid])
        rec["authorization"] = {"role": "senior_expert", "permissions": ["verify_training_label"], "active": True,
                                "registry_fingerprint": "x"}
        ReviewLedger(paths).append(rec, items=items, predictions={})
        stored = ReviewLedger(paths).all()[-1]["authorization"]
        assert stored["role"] == "project_annotator" and "verify_training_label" not in stored["permissions"]

    @pytest.mark.parametrize("change", ["role_changed", "deactivated"])
    def test_a_later_change_does_not_alter_an_earlier_decision(self, paths: LearningPaths, tmp_path: Path,
                                                               change: str) -> None:
        items, _, _ = self._setup(paths, tmp_path)
        reg = ReviewerRegistry(paths)
        if change == "role_changed":
            reg.change_role("e1", role="project_annotator", by="pi", reason="left the project's expert panel")
        else:
            reg.deactivate("e1", by="pi", reason="left the project")
        assert reg.get("e1").role != "expert" or not reg.get("e1").active
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status, seed=3)
        assert snap["items"], "decisions made while e1 was an active expert still verify the labels"
        prov = snap["reviewer_provenance"]
        dec = next(iter(prov["decisions"].values()))
        assert dec["authorization"]["role"] == "expert"                 # the authority it had then
        assert reg.state_at(dec["authorization"]["registry_events"])["e1"].role == "expert"
        assert verify_reviewer_provenance(paths, snap) == []

    def test_registry_changed_after_snapshot(self, paths: LearningPaths, tmp_path: Path) -> None:
        from src.learning.datasets import verify_snapshot

        items, _, _ = self._setup(paths, tmp_path)
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status, seed=3)
        save_snapshot(paths, snap)
        n0 = snap["reviewer_provenance"]["registry_events"]
        ReviewerRegistry(paths).register("e9", role="expert", qualification="q", granted_by="pi", reference="r",
                                         by="pi", reason="new")
        assert len(ReviewerRegistry(paths).events()) == n0 + 1
        assert verify_snapshot(snap) == [] and verify_reviewer_provenance(paths, snap) == []
        assert ReviewerRegistry(paths).chain_at(n0) == snap["reviewer_provenance"]["registry_fingerprint"]

    def test_stripping_provenance_from_a_snapshot_breaks_its_fingerprint(self, paths: LearningPaths,
                                                                        tmp_path: Path) -> None:
        from src.learning.datasets import verify_snapshot

        items, _, _ = self._setup(paths, tmp_path)
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status, seed=3)
        stripped = {**snap, "reviewer_provenance": None}
        assert any("fingerprint" in x for x in verify_snapshot(stripped))

    def test_missing_provenance_blocks_training_label_eligibility(self, paths: LearningPaths, tmp_path: Path) -> None:
        from src.learning.ledger import make_review

        items, truth, _ = _corpus(tmp_path, ["bar", "dash"], 4)
        iid = sorted(items)[0]
        # a review written around the ledger API: no decision-time authorisation recorded
        rec = make_review(items[iid], "corrected", reviewer_id="e1", role="expert", qualification="PhD",
                          label=truth[iid], verifies_training_labels=True)
        append_line(paths.reviews, json.dumps(rec, sort_keys=True))
        st = statuses(items, ReviewLedger(paths).heads(), {})
        assert not st[iid].verified

    def test_forged_decision_time_authority_is_caught_by_replay(self, paths: LearningPaths, tmp_path: Path) -> None:
        from src.learning.ledger import make_review

        items, truth, _ = _corpus(tmp_path, ["bar", "dash"], 6)
        reg = ReviewerRegistry(paths)
        n = len(reg.events())
        recs = []
        for iid in sorted(items):
            rec = make_review(items[iid], "corrected", reviewer_id="ann", role="expert", qualification="PhD",
                              label=truth[iid], verifies_training_labels=True)
            rec["authorization"] = {"registry_fingerprint": reg.chain_at(n), "registry_events": n,
                                    "reviewer_id": "ann", "role": "expert",
                                    "permissions": ["verify_training_label"], "active": True}
            recs.append(json.dumps(rec, sort_keys=True))
        from src.integrity import append_lines

        append_lines(paths.reviews, recs)                     # around the API: the ledger's own checks never ran
        snap = build_snapshot(paths, "glyph", items, _catalog(paths, items).status, seed=3)
        save_snapshot(paths, snap)
        assert any("does not give ann" in x for x in verify_reviewer_provenance(paths, snap))
        from src.learning.incremental import train_version

        with pytest.raises(LearningError, match="label provenance does not verify"):
            train_version(paths, items, "glyph", operator="op")


# =========================================================================== D. recovery without silent loss


import hashlib  # noqa: E402

import src.integrity as integ  # noqa: E402
from src.integrity import (  # noqa: E402
    IntegrityError,
    RecoveryHold,
    hold_path,
    incidents,
    journal_path,
    read_consistent,
    recover_interrupted,
    resolve_recovery_hold,
)


def _crash_after_record(monkeypatch: pytest.MonkeyPatch, path: Path, line: str) -> bytes:
    """Append ``line`` but crash after the record bytes, before the ledger entry. Returns the record
    file's bytes at the moment of the crash."""
    real = integ._fsync_append
    calls = {"n": 0}

    def crash(p: Path, data: bytes) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("power cut")
        real(p, data)

    monkeypatch.setattr(integ, "_fsync_append", crash)
    with pytest.raises(OSError):
        append_line(path, line)
    monkeypatch.setattr(integ, "_fsync_append", real)
    return path.read_bytes()


class TestRecoveryEvidence:
    def test_interrupted_append_is_preserved_then_rolled_back(self, tmp_path: Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        before = path.read_bytes()
        at_crash = _crash_after_record(monkeypatch, path, json.dumps({"k": 2}))
        msg = recover_interrupted(path)
        assert msg and "preserved" in msg and verify(path).ok and path.read_bytes() == before
        [inc] = incidents(path)
        assert inc["status"] == "preserved" and inc["action"] == "rolled_back" and inc["file"] == "led.jsonl"
        assert inc["file_size"] == len(at_crash) and inc["journal_ref"] == "led.jsonl.pending"
        art = tmp_path / inc["artifact_dir"]
        tail = (art / "data_tail.bin").read_bytes()
        assert hashlib.sha256(tail).hexdigest() == inc["preserved"]["data_tail.bin"]["sha256"]
        assert before + tail == at_crash                              # nothing removed that was not saved
        assert (art / "journal.json").exists() and (art / "incident.json").exists()
        assert verify(integ.incidents_path(path)).ok                  # recorded OUTSIDE the repaired ledger

    def test_recovery_twice_and_a_crash_during_recovery(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        at_crash = _crash_after_record(monkeypatch, path, json.dumps({"k": 2}))
        real = integ._truncate
        monkeypatch.setattr(integ, "_truncate", lambda p, n: (_ for _ in ()).throw(OSError("crash in recovery")))
        with pytest.raises(OSError):
            recover_interrupted(path)
        monkeypatch.setattr(integ, "_truncate", real)
        assert path.read_bytes() == at_crash and journal_path(path).exists()     # nothing lost by the crash
        assert recover_interrupted(path) and recover_interrupted(path) is None    # completes; then a no-op
        assert len(incidents(path)) == 1                                          # recorded once, not twice
        append_line(path, json.dumps({"k": 3}))
        assert [json.loads(x)["k"] for x in read_consistent(path)] == [1, 3]

    def test_interrupted_journal_creation(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        real_replace = Path.replace

        def fail_replace(self: Path, target: object) -> Path:
            if str(self).endswith(".pending.tmp"):
                raise OSError("crash while writing the journal")
            return real_replace(self, target)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "replace", fail_replace)
        with pytest.raises(OSError):
            append_line(path, json.dumps({"k": 2}))
        monkeypatch.setattr(Path, "replace", real_replace)
        tmp = journal_path(path).with_name("led.jsonl.pending.tmp")
        assert tmp.exists() and not journal_path(path).exists()
        append_line(path, json.dumps({"k": 3}))
        assert not tmp.exists() and [json.loads(x)["k"] for x in read_consistent(path)] == [1, 3]
        [inc] = incidents(path)
        assert inc["kind"] == "interrupted_journal_creation" and (tmp_path / inc["artifact_dir"] / "journal.tmp").exists()

    def test_unexpected_trailing_bytes_are_held_not_discarded(self, tmp_path: Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        _crash_after_record(monkeypatch, path, json.dumps({"k": 2}))
        with path.open("ab") as fh:                              # bytes the journal knows nothing about
            fh.write(b'{"k": "from somewhere else"}\n')
        at_hold = path.read_bytes()
        with pytest.raises(RecoveryHold):
            recover_interrupted(path)
        assert path.read_bytes() == at_hold and hold_path(path).exists()          # left in place
        for op in (lambda: append_line(path, json.dumps({"k": 9})), lambda: read_consistent(path)):
            with pytest.raises(RecoveryHold):
                op()
        assert any("recovery hold" in x for x in verify(path).problems)
        [inc] = incidents(path)
        assert inc["status"] == "rejected" and inc["kind"] == "uninterpretable_trailing_bytes"
        art = tmp_path / inc["artifact_dir"]
        assert hashlib.sha256((art / "data_tail.bin").read_bytes()).hexdigest() == \
            inc["preserved"]["data_tail.bin"]["sha256"]
        with pytest.raises(IntegrityError, match="names who"):
            resolve_recovery_hold(path, decided_by="", reason="", action="roll_back")
        r = resolve_recovery_hold(path, decided_by="pi", reason="foreign bytes, preserved", action="roll_back")
        assert r["status"] == "preserved" and not hold_path(path).exists() and verify(path).ok
        assert [e["event"] for e in incidents(path)] == ["recovery_incident", "hold_resolved"]
        append_line(path, json.dumps({"k": 3}))

    def test_corrupted_journal_is_held_and_can_be_kept(self, tmp_path: Path) -> None:
        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        journal_path(path).write_bytes(b"\x00not json")
        with pytest.raises(RecoveryHold):
            append_line(path, json.dumps({"k": 2}))
        [inc] = incidents(path)
        assert inc["kind"] == "corrupted_journal" and (tmp_path / inc["artifact_dir"] / "journal.json").read_bytes() == \
            b"\x00not json"
        with pytest.raises(IntegrityError, match="nothing to roll back"):
            resolve_recovery_hold(path, decided_by="pi", reason="r", action="roll_back")
        r = resolve_recovery_hold(path, decided_by="pi", reason="file verifies; journal was garbage", action="keep")
        assert r["status"] == "restored" and verify(path).ok and not journal_path(path).exists()

    def test_legacy_journal_with_trailing_bytes_is_held(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        path = tmp_path / "led.jsonl"
        append_line(path, json.dumps({"k": 1}))
        _crash_after_record(monkeypatch, path, json.dumps({"k": 2}))
        j = json.loads(journal_path(path).read_text(encoding="utf-8"))
        legacy = {k: j[k] for k in ("data_size", "ledger_size", "head", "lines", "appending", "utc")}
        journal_path(path).write_text(json.dumps(legacy), encoding="utf-8")   # a pre-10.2 journal: no intended bytes
        with pytest.raises(RecoveryHold, match="legacy journal"):
            recover_interrupted(path)


_APPENDER = """
import json, sys
sys.path.insert(0, {root!r})
from src.integrity import append_line
for i in range({n}):
    append_line({path!r}, json.dumps({{"i": i, "pad": "x" * 200}}))
"""


def test_reader_during_concurrent_append_never_sees_a_partial_state(tmp_path: Path) -> None:
    path = tmp_path / "led.jsonl"
    append_line(path, json.dumps({"i": -1}))
    n = 150
    proc = subprocess.Popen([sys.executable, "-c", _APPENDER.format(root=str(ROOT), n=n, path=str(path))])
    seen, last = 0, 0
    while proc.poll() is None or seen == 0:
        rows = read_consistent(path)                       # raises if it ever observed a half-written append
        assert len(rows) >= last
        last = len(rows)
        seen += 1
        assert Registry  # (the registry, reviewer registry and review ledger all read this way)
    assert proc.wait(timeout=240) == 0
    assert len(read_consistent(path)) == n + 1 and verify(path).ok and seen > 1


# =========================================================================== F. machines, queues, backups


from src.integrity import compare_ledgers, preserve_divergence  # noqa: E402


class TestCrossMachine:
    def test_shared_locations_are_refused_unless_accepted(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(integ, "shared_location_problem", lambda p: "Z: is a network drive")
        monkeypatch.delenv(integ.ALLOW_SHARED_ENV, raising=False)
        with pytest.raises(IntegrityError, match="one machine"):
            append_line(tmp_path / "x.jsonl", "{}")
        monkeypatch.setenv(integ.ALLOW_SHARED_ENV, "1")
        append_line(tmp_path / "x.jsonl", "{}")

    def test_unc_paths_are_shared(self) -> None:
        assert integ.shared_location_problem("\\\\\\\\server\\\\share\\\\led.jsonl")

    def test_divergent_histories_are_detected_preserved_and_never_merged(self, tmp_path: Path) -> None:
        a, b = tmp_path / "a" / "led.jsonl", tmp_path / "b" / "led.jsonl"
        for x in (a, b):
            x.parent.mkdir()
            append_line(x, json.dumps({"k": 1}))
        assert compare_ledgers(a, b)["status"] == "identical"
        append_line(a, json.dumps({"k": 2}))
        assert compare_ledgers(a, b)["status"] == "a_extends_b"
        append_line(b, json.dumps({"k": "other machine"}))
        cmp = compare_ledgers(a, b)
        assert cmp["status"] == "divergent" and cmp["common"] == 1
        h = {x: hashlib.sha256(x.read_bytes() + integ.ledger_path(x).read_bytes()).hexdigest() for x in (a, b)}
        rep = preserve_divergence(a, b, tmp_path / "conflict", by="pi", reason="two field laptops")
        assert {f["path"] for f in rep["files"]} == {"a/led.jsonl", "a/led.jsonl.ledger", "b/led.jsonl",
                                                    "b/led.jsonl.ledger"}
        assert all(hashlib.sha256(x.read_bytes() + integ.ledger_path(x).read_bytes()).hexdigest() == h[x] for x in (a, b))
        c = tmp_path / "cat" / "led.jsonl"                     # what a naive merge would do
        c.parent.mkdir()
        c.write_bytes(a.read_bytes() + b.read_bytes().splitlines(keepends=True)[-1])
        integ.ledger_path(c).write_bytes(integ.ledger_path(a).read_bytes() +
                                         integ.ledger_path(b).read_bytes().splitlines(keepends=True)[-1])
        assert not verify(c).ok and compare_ledgers(c, a)["status"] == "invalid"


class TestQueueAndBackupManifests:
    def test_queue_manifests(self, paths: LearningPaths, tmp_path: Path) -> None:
        from src.learning.active import save_queue
        from src.learning.manifests import adopt_queues, verify_queues

        q1 = save_queue(paths, {"task": "glyph", "strategy": "active", "items": []})
        q2 = save_queue(paths, {"task": "glyph", "strategy": "random", "items": []})
        assert verify_queues(paths)["ok"]
        q1.write_text(q1.read_text(encoding="utf-8") + " ", encoding="utf-8")
        q2.unlink()
        extra = paths.queues / "queue_glyph_handmade.json"
        extra.write_text("{}", encoding="utf-8")
        r = verify_queues(paths)
        assert r["changed"] == [q1.name] and r["missing"] == [q2.name] and r["unmanifested"] == [extra.name]
        assert not r["ok"] and r["ledger_ok"]
        adopted = adopt_queues(paths, by="pi", reason="hand-made queue reviewed")
        assert len(adopted) == 1 and adopted[0]["event"] == "queue_adopted"
        assert verify_queues(paths)["unmanifested"] == []

    def test_backup_manifests(self, tmp_path: Path) -> None:
        from src.learning.manifests import make_backup, manifest_existing_backup, verify_backups

        src = tmp_path / "meta"
        (src / "queues").mkdir(parents=True)
        (src / "a.jsonl").write_text("1\n", encoding="utf-8")
        (src / "queues" / "q.json").write_text("{}", encoding="utf-8")
        root = tmp_path / "backups"
        root.mkdir()
        make_backup(src, root / "b1", source_fingerprint="f" * 64)
        old = root / "b0"
        shutil.copytree(src, old)
        before = {f: f.read_bytes() for f in old.rglob("*") if f.is_file()}
        manifest_existing_backup(old, by="pi", reason="older backup")
        assert {f: f.read_bytes() for f in old.rglob("*") if f.is_file()} == before     # the backup is untouched
        with pytest.raises(LearningError, match="never overwritten"):
            manifest_existing_backup(old, by="pi", reason="again")
        assert all(r["ok"] for r in verify_backups(root))
        (root / "b1" / "a.jsonl").write_text("2\n", encoding="utf-8")
        (root / "b1" / "queues" / "q.json").unlink()
        (root / "b1" / "new.txt").write_text("x", encoding="utf-8")
        b1 = next(r for r in verify_backups(root) if r["backup"] == "b1")
        assert b1["changed"] == ["a.jsonl"] and b1["missing"] == ["queues/q.json"] and b1["additional"] == ["new.txt"]
        b0 = next(r for r in verify_backups(root) if r["backup"] == "b0")
        assert b0["ok"] and b0["adopted"]


def test_a_clean_gold_result_is_not_shown_after_a_late_link(paths: LearningPaths) -> None:
    """The display helper used by the Learning page: a clean score stands only while its evaluation is current."""
    from src.learning.evaluation import clean_gold_status

    vid = _fix(paths)
    gold = {"n": 5, "clean_unseen_artifacts": True, "graph_fingerprint": latest_graph(paths).fingerprint}
    assert clean_gold_status(paths, vid, gold)[0] is True
    refresh_graph(paths, DuplicateGraph.of([("LATE", "LINK")]))
    ok, why = clean_gold_status(paths, vid, gold)
    assert ok is False and "fresh evaluation is required" in why
    assert clean_gold_status(paths, _fix(paths, certify=False), gold)[0] is False      # no evidence: not established
    assert clean_gold_status(paths, vid, {"clean_unseen_artifacts": False, "exposure": "unknown"}) == (False, "unknown")
