"""Phase 8: the Learning and Review pages (streamlit.testing AppTest).

The learning store is redirected to a temporary root (ETPAI_LEARNING_ROOT) and the annotation store
to a temporary file, so no project ledger is read for decisions or written."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))


@pytest.fixture
def apptest(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ETPAI_ANNOTATIONS_PATH", str(tmp_path / "annotations.jsonl"))
    monkeypatch.setenv("ETPAI_LEARNING_ROOT", str(tmp_path / "learn"))
    monkeypatch.setenv("ETPAI_LEARNING_EXPERIMENTS", str(tmp_path / "exp"))
    return lambda name: AppTest.from_file(str(APP / name), default_timeout=300)


def _html(at) -> str:
    return "\n".join(x.proto.body for x in at.get("html"))


def _seed_queue(tmp_path: Path, register: bool = False) -> tuple:
    """One region proposal on a temporary photograph, recorded and queued."""
    from src.learning import LearningPaths
    from src.learning.active import build_queue, save_queue
    from src.learning.catalog import load_catalog
    from src.learning.items import make_item
    from src.learning.ledger import PredictionLedger, make_prediction

    arr = (np.random.default_rng(0).random((120, 160)) * 80 + 100).astype(np.uint8)
    p = tmp_path / "sherd.png"
    Image.fromarray(arr).save(p)
    paths = LearningPaths.for_domain("research", tmp_path / "learn")
    if register:
        _register(paths)            # the registry is started before any research activity exists (Phase 10.2)
    it = make_item("research", "region", artifact_id="ART1", image_id="img1",
                   image_sha256=hashlib.sha256(p.read_bytes()).hexdigest(), image_path=str(p),
                   region={"x": 0.2, "y": 0.2, "width": 0.4, "height": 0.3}, source="classical_proposal")
    pred = make_prediction(it, model={"version_id": "classical_proposals-1.0.0", "kind": "classical_proposals"},
                           top_k=[{"label": "inscription", "score": 0.48}], score_kind="heuristic_score")
    PredictionLedger(paths).append_many([pred])
    cat = load_catalog(paths, annotations=[], records={})
    q = build_queue(cat, "region", predictions={it.item_id: pred}, model=pred["model"])
    save_queue(paths, q)
    return paths, it, pred


@pytest.mark.parametrize("page", ["views/learning.py", "views/review.py"])
@pytest.mark.parametrize("mode", ["Research", "Presentation"])
def test_pages_render_empty(apptest, page, mode):
    at = apptest(page)
    at.session_state["ui_mode"] = mode
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.success
    html = _html(at)
    if page.endswith("learning.py"):
        assert "awaiting expert-verified data" in html and "No model has been trained" in html
        assert "No synthetic experiment report yet" in html
    else:
        assert "No review queue yet" in html


def test_learning_page_synthetic_domain_is_marked(apptest):
    at = apptest("views/learning.py").run()
    at.segmented_control(key="learning_domain").set_value("Synthetic (simulation)").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "SYNTHETIC — NOT ARCHAEOLOGICAL EVIDENCE" in _html(at)


def test_experiments_tab_reads_the_saved_report(apptest, tmp_path):
    rep = {"format": "learning-experiments-1.0.0", "marker": "SYNTHETIC — NOT ARCHAEOLOGICAL EVIDENCE",
           "note": "SIMULATED ORACLE", "created_utc": "2026-12-15T00:00:00Z", "seconds": 1, "quick": False,
           "device": {"device": "cpu", "gpu_name": None},
           "A": {"summary": [{"labels_per_class": 1, "arm": "random_init", "gold_top1_mean": 0.2, "gold_top1_std": 0.0,
                              "gold_macro_f1_mean": 0.1, "seeds": 1},
                             {"labels_per_class": 1, "arm": "ssl_init", "gold_top1_mean": 0.3, "gold_top1_std": 0.0,
                              "gold_macro_f1_mean": 0.2, "seeds": 1}]},
           "B": {"comparison": [{"round": 0, "verified_labels": 16, "active_gold_top1": 0.3, "random_gold_top1": 0.3, "delta": 0.0},
                                {"round": 1, "verified_labels": 48, "active_gold_top1": 0.6, "random_gold_top1": 0.5, "delta": 0.1}],
                 "annotation_hours": "not measurable"},
           "C": {"arms": {"naive": {"decision": "rejected", "v2_gold_old_class_accuracy": 0.1,
                                    "v2_gold_new_class_accuracy": 0.9, "gate": {"reasons": ["forgetting"]}}}}}
    d = tmp_path / "exp" / "exp_20261215T000000Z"
    d.mkdir(parents=True)
    (d / "report.json").write_text(json.dumps(rep), encoding="utf-8")
    at = apptest("views/learning.py").run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "A. Self-supervised initialisation" in html and "C. Incremental learning" in html


def _register(paths) -> None:
    from src.learning.reviewers import ReviewerRegistry

    reg = ReviewerRegistry(paths)
    reg.bootstrap("pi", qualification="PI", reference="charter", reason="lead", acknowledge_unauthenticated=True)
    reg.register("e1", role="expert", qualification="PhD epigraphy", granted_by="pi", reference="letter", by="pi",
                 reason="epigraphist")
    reg.register("proj", role="project_annotator", granted_by="pi", reference="contract", by="pi", reason="annotator")


def test_review_page_records_a_validated_decision(apptest, tmp_path):
    from src.learning.ledger import ReviewLedger

    paths, it, pred = _seed_queue(tmp_path, register=True)
    at = apptest("views/review.py").run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert "borderline proposal" in html or "Why this item" in html
    assert "heuristic ranking value, not a probability" in html
    # nobody chosen: no free-text identity, no form
    assert not any(b.label == "Record decision" for b in at.button)
    opts = at.selectbox(key="reviewer_id").options
    assert all(any(o.startswith(r + " ") for o in opts) for r in ("e1", "pi", "proj"))

    at.selectbox(key="reviewer_id").set_value("e1").run()
    at.radio(key="review_decision").set_value("rejected")
    next(b for b in at.button if b.label == "Record decision").click().run()
    assert not at.exception, [e.value for e in at.exception]
    revs = ReviewLedger(paths).all()
    assert len(revs) == 1 and revs[0]["decision"] == "rejected" and revs[0]["reviewer"]["reviewer_id"] == "e1"
    assert revs[0]["reviewer"]["role"] == "expert"            # from the registry, not typed
    assert revs[0]["prediction_id"] == pred["prediction_id"] and revs[0]["seconds_spent"] >= 0

    # a malformed corrected region is a clear form error, never a KeyError and never a record
    at.radio(key="review_decision").set_value("corrected")
    at.text_input(key="review_region").set_value("0.1,0.2")
    next(b for b in at.button if b.label == "Record decision").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "exactly four comma-separated numbers" in _html(at)
    at.text_input(key="review_region").set_value("0.8,0.1,0.5,0.2")
    next(b for b in at.button if b.label == "Record decision").click().run()
    assert "past the image edge" in _html(at) and len(ReviewLedger(paths).all()) == 1

    # a valid correction by the same reviewer is a versioned correction (no artificial dispute)
    at.text_input(key="review_region").set_value("0.1,0.1,0.3,0.2")
    next(b for b in at.button if b.label == "Record decision").click().run()
    assert not at.exception, [e.value for e in at.exception]
    revs = ReviewLedger(paths).all()
    assert len(revs) == 2 and revs[1]["supersedes"] == revs[0]["review_id"]
    heads = ReviewLedger(paths).heads()[it.item_id]
    assert [h["decision"] for h in heads] == ["corrected"]
    assert len(ReviewLedger(paths).history(it.item_id)) == 2           # the superseded decision is kept


def test_review_page_synthetic_is_read_only(apptest):
    at = apptest("views/review.py").run()
    at.segmented_control(key="review_domain").set_value("Synthetic (simulation, read-only)").run()
    assert not at.exception, [e.value for e in at.exception]
    assert not any(b.label == "Record decision" for b in at.button)


def test_main_navigation_lists_the_new_pages(apptest):
    text = (APP / "main.py").read_text(encoding="utf-8")
    assert 'url_path="learning"' in text and 'url_path="review"' in text
    at = apptest("main.py").run()
    assert not at.exception
    for page in ("views/learning.py", "views/review.py", "views/overview.py"):
        at.switch_page(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
