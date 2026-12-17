"""Image workbench, read authorisation and the model admission gate. Every identity, image and mark here is a
temporary TEST fixture in a temporary store; nothing is archaeological."""

from __future__ import annotations

import io
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from test_governance import _cheap_hashing, add, initialise, paths  # noqa: F401 - shared fixtures

from src.annotation.ai_draft import load_ai_draft
from src.annotation.pilot import load_review_flags
from src.epigraphy.lexicon import EpigraphyPaths
from src.epigraphy.recognition import admission_problems
from src.epigraphy.review import InscriptionReviews
from src.governance import access
from src.learning import LearningError, LearningPaths
from src.workbench import images as wb
from src.workbench import segmentation as seg
from src.workbench.marks import MarkError, Marks, assemble
from src.workbench.readiness import site_holdout
from src.workbench.status import pipeline_status

ROOT = Path(__file__).resolve().parents[1]
IMAGE = {"sha256": "a" * 64, "image_id": "TEST_img", "artifact_id": "TEST_art"}
BOX = {"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5}


@pytest.fixture(autouse=True)
def _viewer() -> Iterator[None]:
    access.set_viewer("open")
    yield
    access.set_viewer("open")


def _blob() -> bytes:
    im = Image.new("L", (300, 120), 180)
    d = ImageDraw.Draw(im)
    for x in (40, 130, 220):                       # three separate dark strokes
        d.rectangle((x, 40, x + 8, 80), fill=20)
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()


def test_ingest_quality_and_variants_leave_the_original_alone() -> None:
    blob = _blob()
    before = bytes(blob)
    img = wb.ingest(blob)
    q = wb.quality(img)
    assert (q["width_px"], q["height_px"]) == (300, 120) and "observations" in q
    gray = img.gray()
    for name in wb.VARIANT_NAMES:
        out, identity = wb.variant(gray, name)
        assert out.shape == gray.shape and identity["variant"] == name
    assert wb.rotate(gray, 90).shape == (300, 120)
    assert blob == before and np.array_equal(img.gray(), gray)
    with pytest.raises(wb.ImageRefused):
        wb.ingest(b"not an image")


def test_segmentation_proposals_order_split_and_merge() -> None:
    boxes = seg.propose_signs(wb.ingest(_blob()).gray(), {"x": 0, "y": 0, "width": 1, "height": 1})
    assert len(boxes) == 3 and [b["x"] for b in boxes] == sorted(b["x"] for b in boxes)
    assert [b["x"] for b in seg.order_boxes(boxes, "right_to_left")] == [b["x"] for b in reversed(boxes)]
    merged = seg.merge(boxes)
    left, right = seg.split(merged, 0.5)
    assert left["width"] + right["width"] == pytest.approx(merged["width"]) and right["x"] > left["x"]
    with pytest.raises(ValueError):
        seg.split(merged, 1.0)


def test_marks_need_a_session_keep_history_and_two_people_to_confirm(paths: LearningPaths) -> None:  # noqa: F811
    admin = initialise(paths)
    a, b = add(paths, admin, "test_a"), add(paths, admin, "test_b")
    marks = Marks(EpigraphyPaths(paths))
    for typed in ("test_a", str(a)):
        with pytest.raises(LearningError, match="authentication required"):
            marks.mark(by=typed, image=IMAGE, kind="inscription_region", box=BOX)
    with pytest.raises(MarkError, match="registered"):
        marks.mark(by=a, image={"sha256": "b" * 64}, kind="inscription_region", box=BOX)
    region = marks.mark(by=a, image=IMAGE, kind="inscription_region", box=BOX)["mark_id"]
    with pytest.raises(MarkError, match="different person"):
        marks.confirm(region, by=a, reason="x")
    marks.confirm(region, by=b, reason="test")
    s1 = marks.mark(by=a, image=IMAGE, kind="sign", parent=region, box={**BOX, "width": 0.1})["mark_id"]
    s2 = marks.mark(by=a, image=IMAGE, kind="sign", parent=region, box={**BOX, "x": 0.3, "width": 0.1},
                    signs=["ka", "ta"], certainty="alternative")["mark_id"]
    assert assemble(marks.signs_in_order(IMAGE["sha256"])) == "[UNCLEAR LETTER][ALTERNATIVE: ka / ta]"
    with pytest.raises(MarkError, match="every open sign"):
        marks.set_order(region, [s1], by=a)
    marks.set_order(region, [s2, s1], by=a)
    assert assemble(marks.signs_in_order(IMAGE["sha256"])) == "[ALTERNATIVE: ka / ta][UNCLEAR LETTER]"
    n = len(marks.events())
    s3 = marks.mark(by=a, image=IMAGE, kind="sign", parent=region, box={**BOX, "width": 0.1}, signs=["pa"],
                    certainty="clear", supersedes=[s1])["mark_id"]
    assert len(marks.events()) == n + 1                      # a correction appends; history stays
    assert {m["mark_id"] for m in marks.current(IMAGE["sha256"], kind="sign")} == {s2, s3}
    marks.reject(s3, by=b, reason="test")
    assert [m["mark_id"] for m in marks.signs_in_order(IMAGE["sha256"])] == [s2]


def test_restricted_records_are_withheld_from_anonymous_and_blind_pending_viewers(
        paths: LearningPaths) -> None:  # noqa: F811
    admin = initialise(paths)
    a = add(paths, admin, "test_a")
    reviews, marks = InscriptionReviews(EpigraphyPaths(paths)), Marks(EpigraphyPaths(paths))
    reviews.propose_reading("ins_x_01", "ka", by=a)
    marks.mark(by=a, image=IMAGE, kind="inscription_region", box=BOX)
    for state in ("anonymous", "blind_pending"):
        access.set_viewer(state)
        assert reviews.events() == [] and reviews.state("ins_x_01")["proposals"] == {}
        assert marks.events() == [] and marks.current(IMAGE["sha256"]) == []
        assert load_ai_draft() == {} and load_review_flags() == {}
    access.set_viewer("open")
    assert reviews.events() and marks.events() and load_review_flags()


def test_only_a_traceable_real_data_recogniser_is_admissible() -> None:
    good = {"kind": "recognizer", "data_domain": "real_archaeological", "dataset_version": 1,
            "exposure": {"image_ids": ["i"], "artifact_ids": ["a"]}}
    assert admission_problems(good) == []
    for bad in ({"data_domain": "synthetic"}, {"data_domain": "mixed"}, {"dataset_version": None},
                {"exposure": None}, {"kind": "ssl_encoder"}):
        assert admission_problems(good | bad), bad


def test_status_never_infers_presence_from_marks_and_site_holdout_does_not_leak() -> None:
    codes = [r["code"] for r in pipeline_status(regions=[{"status": "machine_proposed"}])]
    assert {"INSCRIPTION_PRESENCE_UNKNOWN", "INSCRIPTION_REGION_PROPOSED", "RECOGNITION_MODEL_NOT_AVAILABLE",
            "TRANSLITERATION_UNAVAILABLE", "LINGUISTIC_INTERPRETATION_UNAVAILABLE"} <= set(codes)
    records = [{"artifact_id": "a", "site": "s1"}, {"artifact_id": "b", "site": "s2"}, {"artifact_id": "c"}]
    assert site_holdout(records, {"s2"}) == {"train": ["a"], "test": ["b"], "unassigned": ["c"]}


def test_text_mode_reports_syntax_and_unmatched_signs() -> None:
    from streamlit.testing.v1 import AppTest

    app = ROOT / "app"
    if str(app) not in sys.path:
        sys.path.insert(0, str(app))
    at = AppTest.from_file(str(app / "views" / "text_mode.py"), default_timeout=300).run()
    at.text_area(key="tm_text").set_value("ka [ALTERNATIVE: a]")
    next(b for b in at.button if b.label == "Read").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("malformed alternative" in w.value for w in at.warning)
    assert any(m.value.startswith("0 of ") for m in at.markdown)


def test_image_mode_workbench_runs_on_a_research_photograph_without_writing() -> None:
    from streamlit.testing.v1 import AppTest

    app = ROOT / "app"
    if str(app) not in sys.path:
        sys.path.insert(0, str(app))
    ledger = ROOT / "data" / "metadata" / "epigraphy" / "region_marks.jsonl"
    at = AppTest.from_file(str(app / "views" / "image_mode.py"), default_timeout=300).run()
    at.radio(key="im_source").set_value("A research photograph").run()
    assert not at.exception, [e.value for e in at.exception]
    at.toggle(key="wb_draw").set_value(True).run()
    at.button(key="wb_save_region").click().run()
    assert not [b for b in at.button if b.key == "wb_propose"]     # signed out: no machine output
    at.toggle(key="wb_sign_draw").set_value(True).run()
    at.text_input(key="wb_sign_text").set_value("ka / ta").run()
    at.button(key="wb_save_sign").click().run()
    assert not at.exception, [e.value for e in at.exception]
    html = "\n".join(x.proto.body for x in at.get("html"))
    assert "[ALTERNATIVE: ka / ta]" in html and "RECOGNITION_MODEL_NOT_AVAILABLE" in html
    assert not ledger.exists()
