"""Closure checks: signed-in persistence through the real UI, the blind window, the machine-output gate and the
candidate interface. Reviewers, passwords, marks and candidates are temporary TEST fixtures in a temporary store
marked protected; the research store is only read (photographs) and must stay unwritten."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from test_governance import PW, _cheap_hashing, add, initialise, paths, research_files  # noqa: F401 - fixtures

from src.dataset.convert import read_jsonl
from src.dataset.schema import RESEARCH_DATA_ROOT, RESEARCH_RECORDS_PATH
from src.epigraphy.lexicon import EpigraphyPaths
from src.governance import access, auth
from src.governance.blind_review import BlindReview
from src.learning import LearningError, LearningPaths
from src.learning.reviewers import ReviewerRegistry
from src.workbench import images as wb
from src.workbench import segmentation as seg
from src.workbench.marks import MarkError, Marks

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
IMAGE = {"sha256": "a" * 64, "image_id": "TEST_img", "artifact_id": "TEST_art"}
BOX = {"x": 0.1, "y": 0.1, "width": 0.5, "height": 0.5}
YES = {"independent_review": "yes"}


@pytest.fixture(autouse=True)
def _viewer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # type: ignore[no-untyped-def]
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    monkeypatch.setenv("ETPAI_ANNOTATIONS_PATH", str(tmp_path / "annotations.jsonl"))
    access.set_viewer("open")
    yield
    access.set_viewer("open")


def _page(name: str) -> Any:
    from streamlit.testing.v1 import AppTest

    return AppTest.from_file(str(APP / "views" / name), default_timeout=300).run()


def _sign_in(at: Any, who: str) -> None:
    at.toggle(key="im_signin").set_value(True).run()
    at.text_input(key="etp_login_id").set_value(who)
    at.text_input(key="etp_login_pw").set_value(PW)
    next(b for b in at.button if b.label == "Sign in").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(who in s.value for s in at.success), "not signed in"


def _click(at: Any, key: str) -> None:
    at.button(key=key).click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_signed_in_marks_are_saved_read_back_amended_and_confirmed_through_the_ui(
        paths: LearningPaths, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    monkeypatch.setenv("ETPAI_LEARNING_ROOT", str(tmp_path / "store"))
    admin = initialise(paths)
    add(paths, admin, "test_a")
    add(paths, admin, "test_b")
    records = {r["image_id"]: r for r in read_jsonl(RESEARCH_RECORDS_PATH)}
    first = records[sorted(records)[0]]
    photo = RESEARCH_DATA_ROOT / first["image_path"]
    before = hashlib.sha256(photo.read_bytes()).hexdigest()
    real_ledger = ROOT / "data" / "metadata" / "epigraphy" / "region_marks.jsonl"

    at = _page("image_mode.py")
    _sign_in(at, "test_a")
    at.radio(key="im_source").set_value("A research photograph").run()
    at.toggle(key="wb_draw").set_value(True).run()
    _click(at, "wb_save_region")
    at.toggle(key="wb_sign_draw").set_value(True).run()
    at.text_input(key="wb_sign_text").set_value("ka / ta").run()
    _click(at, "wb_save_sign")

    ledger = Marks(EpigraphyPaths(paths))
    region, = ledger.current(before, kind="inscription_region")
    sign, = ledger.current(before, kind="sign")
    assert (region["by"], sign["by"], region["status"]) == ("test_a", "test_a", "human_marked")
    assert sign["authorization"]["identity"] == "authenticated_session"
    assert sign["signs"] == ["ka", "ta"] and sign["certainty"] == "alternative" and sign["parent"] == region["mark_id"]
    assert "[ALTERNATIVE: ka / ta]" in "".join(x.proto.body for x in at.get("html"))      # read back on the page

    at.text_input(key="wb_sign_text").set_value("pa").run()
    _click(at, "wb_fix_save")
    amended, = ledger.current(before, kind="sign")
    assert amended["signs"] == ["pa"] and amended["supersedes"] == [sign["mark_id"]]
    assert [e for e in ledger.events() if e.get("mark_id") == sign["mark_id"]], "the original stays in history"

    other = _page("image_mode.py")
    _sign_in(other, "test_b")
    other.radio(key="im_source").set_value("A research photograph").run()
    _click(other, f"wb_cf_{region['mark_id']}")
    assert ledger.current(before, kind="inscription_region")[0]["status"] == "expert_confirmed"

    ReviewerRegistry(paths).deactivate("test_a", by=admin, reason="test")       # revocation takes effect at once
    n = len(ledger.events())
    at.button(key="wb_save_region").click().run()
    assert len(ledger.events()) == n and not any("Signed in" in s.value for s in at.success)
    assert hashlib.sha256(photo.read_bytes()).hexdigest() == before and not real_ledger.exists()


def test_blind_reviewer_stays_restricted_until_the_pair_is_locked(
        paths: LearningPaths, tmp_path: Path) -> None:  # noqa: F811
    from ui.auth_ui import declare_viewer

    admin = initialise(paths)
    a, b = add(paths, admin, "test_a"), add(paths, admin, "test_b")
    files = research_files(tmp_path)
    review = BlindReview(EpigraphyPaths(paths), **files)
    review.open_round(admin, "R1", ["img1"])
    review.assign(admin, "R1", "img1", ["test_a", "test_b"])
    review.submit(a, "R1", "img1", {**YES, "inscription_present": "UNCERTAIN"})
    assert review.blind_window("test_a") == [("R1", "img1")] and not review.open_assignments("test_a")
    early = review.amend(a, "R1", "img1", {**YES, "inscription_present": "NO"}, reason="test")
    assert early["after_pair_locked"] is False

    import streamlit as st
    from ui.auth_ui import TOKEN_KEY

    st.session_state[TOKEN_KEY] = a.token
    declare_viewer(paths)
    assert access.viewer() == "blind_pending"      # submitted, but the co-reviewer has not: still restricted
    review.submit(b, "R1", "img1", {**YES, "inscription_present": "UNCERTAIN"})
    declare_viewer(paths)
    assert access.viewer() == "open"
    late = review.amend(a, "R1", "img1", {**YES, "inscription_present": "UNCERTAIN"}, reason="test")
    assert late["after_pair_locked"] is True

    auth.logout(a.token)
    declare_viewer(paths)
    assert access.viewer() == "anonymous"


def test_no_machine_output_for_a_research_photograph_unless_cleared() -> None:
    record = read_jsonl(RESEARCH_RECORDS_PATH)[0]
    blob = (RESEARCH_DATA_ROOT / record["image_path"]).read_bytes()
    img = wb.ingest(blob)
    region = {"x": 0, "y": 0, "width": 1, "height": 1}
    for state in ("anonymous", "blind_pending"):
        access.set_viewer(state)
        with pytest.raises(access.Withheld):
            wb.propose_regions(img)
        for sha in (img.sha256, None):
            with pytest.raises(access.Withheld):
                seg.propose_signs(img.gray(), region, image_sha256=sha)
        seg.propose_signs(img.gray(), region, image_sha256="f" * 64)        # the viewer's own, unregistered file
        from src.epigraphy.reader import read_image

        res = read_image(blob)
        assert res.text is None and res.recognition["candidates"] == [] and "pending blind" in res.reason
    access.set_viewer("open")
    wb.propose_regions(img)


def test_an_annotator_cannot_undo_a_confirmation_or_fork_history(paths: LearningPaths) -> None:  # noqa: F811
    admin = initialise(paths)
    a, b = add(paths, admin, "test_a"), add(paths, admin, "test_b")
    junior = add(paths, admin, "test_junior", role="project_annotator", extra=())
    marks = Marks(EpigraphyPaths(paths))
    region = marks.mark(by=a, image=IMAGE, kind="inscription_region", box=BOX)["mark_id"]
    marks.confirm(region, by=b, reason="test")
    with pytest.raises(LearningError, match="verify_training_label"):
        marks.mark(by=junior, image=IMAGE, kind="inscription_region", box=BOX, supersedes=[region])
    with pytest.raises(LearningError, match="verify_training_label"):
        marks.reject(region, by=junior, reason="test")
    marks.mark(by=a, image=IMAGE, kind="inscription_region", box=BOX, supersedes=[region])
    with pytest.raises(MarkError, match="already replaced"):
        marks.mark(by=a, image=IMAGE, kind="inscription_region", box=BOX, supersedes=[region])


def test_an_ineligible_current_model_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.epigraphy.recognition import promoted_recogniser
    from src.learning.registry import Registry

    good = {"kind": "recognizer", "data_domain": "real_archaeological", "dataset_version": 1,
            "exposure": {"image_ids": ["i"], "artifact_ids": ["a"]}, "version_id": "TEST-v1"}
    for model, admitted in ((good, True), (good | {"data_domain": "synthetic"}, False),
                            (good | {"exposure": None}, False)):
        monkeypatch.setattr(Registry, "current", lambda self, task, kind="recognizer", m=model: m)
        assert (promoted_recogniser() is not None) is admitted


def test_candidate_table_shows_lineage_score_kind_and_abstention() -> None:
    from streamlit.testing.v1 import AppTest

    def page() -> None:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path.cwd() / "app"))
        from ui.workbench import candidates_table

        candidates_table({"model_version": "TEST-v1", "candidates": [
            {"position": 0, "candidates": [{"sign": "TEST-A", "score": 0.5}], "score_kind": "uncalibrated_softmax",
             "uncertainty": "unclear"}]})

    at = AppTest.from_function(page, default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    html = "".join(x.proto.body for x in at.get("html"))
    assert "uncalibrated_softmax" in html and "unclear" in html and "TEST-A 0.50" in html
    assert any("TEST-v1" in m.value for m in at.markdown)


def test_opening_the_app_loads_no_model_library() -> None:
    code = ("import sys\nfrom streamlit.testing.v1 import AppTest\n"
            f"at = AppTest.from_file({str(APP / 'main.py')!r}, default_timeout=300).run()\n"
            "assert not at.exception\nprint('torch' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("False"), out.stdout
