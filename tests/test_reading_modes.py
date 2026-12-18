"""T4 - the two-mode reading interface: Image Mode and Text Mode, one result layout, mode separation,
and the nine research pages kept under "Research & Review"."""

from __future__ import annotations

import io
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.epigraphy.reader import NO_READING, ReadingResult, read_image, read_text
from src.epigraphy.recognition import NO_MODEL

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))
RESEARCH_PAGES = ["views/overview.py", "analyze.py", "annotate.py", "views/dataset.py", "views/evidence.py",
                  "views/workflow.py", "views/learning.py", "views/review.py", "views/about.py"]


def _png() -> bytes:
    b = io.BytesIO()
    Image.fromarray((np.random.default_rng(1).random((90, 140)) * 255).astype("uint8")).save(b, "PNG")
    return b.getvalue()


# --------------------------------------------------------------------------- service


class TestTextMode:
    def test_the_supplied_text_is_shown_exactly(self) -> None:
        t = "zz[UNCLEAR LETTER]q  [UNCLEAR WORD]"
        r = read_text(t)
        assert r.mode == "text" and r.text == t and r.text_status == "supplied"
        assert r.state == "unresolved" and r.tamil == r.english == ""
        kinds = {u["kind"] for u in r.uncertainty}
        assert {"unclear_letter", "unclear_word"} <= kinds

    def test_normalisation_is_separate_and_not_silent(self) -> None:
        r = read_text("cātaṉ")
        assert r.text == "cātaṉ" and r.normalized["status"] == "not_available" and r.normalized["text"] is None

    def test_text_mode_runs_no_image_code(self) -> None:
        code = (f"import sys; sys.path.insert(0, {str(ROOT)!r})\n"
                "from src.epigraphy.reader import read_text\n"
                "read_text('ka [UNCLEAR WORD]')\n"
                "bad = [m for m in ('src.inference', 'src.ocr', 'src.detection', 'src.epigraphy.recognition', "
                "'src.epigraphy.segmentation', 'cv2', 'torch') if m in sys.modules]\n"
                "print(bad)\n")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
        assert out.stdout.strip() == "[]", out.stdout


class TestImageMode:
    def test_without_a_validated_recogniser_nothing_is_extracted(self) -> None:
        r = read_image(_png())
        assert r.mode == "image" and r.text is None and r.text_status == "none"
        assert r.reason == NO_MODEL and r.image and r.image["registered"] is False and len(r.image["sha256"]) == 64
        assert r.tamil == r.english == "" and NO_READING in r.notes
        assert any(u["kind"] == "no_extracted_reading" for u in r.uncertainty)

    def test_a_non_image_is_refused_with_a_reason(self) -> None:
        r = read_image(b"not an image at all")
        assert r.text is None and "could not be read" in r.reason and r.problems

    def test_an_extracted_reading_is_an_ai_draft_interpreted_like_text(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import src.epigraphy.recognition as R

        monkeypatch.setattr(R, "extract_reading", lambda blob, a, paths=None: {"text": "ka[UNCLEAR LETTER]", "reason": "test",
                                                                   "graphemes": [], "model": "m"})
        r = read_image(_png())
        assert r.text == "ka[UNCLEAR LETTER]" and r.ai_draft and r.text_status == "extracted"
        assert any(u["kind"] == "unclear_letter" for u in r.uncertainty)
        assert "never an expert reading" in " ".join(r.notes)

    def test_both_modes_return_the_same_result_shape(self) -> None:
        a, b = read_text("zq"), read_image(_png())
        assert type(a) is type(b) is ReadingResult
        assert {f.name for f in fields(a)} == set(a.to_dict()) == set(b.to_dict())


# --------------------------------------------------------------------------- pages


@pytest.fixture
def apptest(tmp_path, monkeypatch):  # type: ignore[no-untyped-def]
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ETPAI_ANNOTATIONS_PATH", str(tmp_path / "annotations.jsonl"))
    monkeypatch.setenv("ETPAI_LEARNING_ROOT", str(tmp_path / "learn"))
    return lambda name: AppTest.from_file(str(APP / name), default_timeout=300)


def _html(at) -> str:  # type: ignore[no-untyped-def]
    return "\n".join(x.proto.body for x in at.get("html"))


def test_text_mode_page_shows_the_standard_layout(apptest) -> None:  # type: ignore[no-untyped-def]
    at = apptest("views/text_mode.py").run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.get("segmented_control")                   # no view switch / settings on a reading page
    at.text_area(key="tm_text").set_value("ka[UNCLEAR LETTER] [UNCLEAR WORD]")
    next(b for b in at.button if b.label == "Read").click().run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    for part in ("A. Supplied text", "B. Modern Tamil", "C. English", "D. Uncertainty", "[UNCLEAR LETTER]",
                 "Unresolved", "Not available"):
        assert part in html, part


def test_text_mode_keeps_aksharamukha_output_separate_from_source(apptest) -> None:  # type: ignore[no-untyped-def]
    at = apptest("views/text_mode.py").run()
    at.text_area(key="tm_text").set_value("𑀓𑁂")
    next(b for b in at.button if b.label == "Read").click().run()
    at.checkbox(key="tm_tb_confirm").check().run()
    at.button(key="tm_tb_convert").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(c.value == "𑀓𑁂" for c in at.code)
    assert any(c.value == "கே" for c in at.code)
    assert "TamilBrahmi" in " ".join(x.value for x in at.caption)


def test_image_mode_page_renders(apptest) -> None:  # type: ignore[no-untyped-def]
    at = apptest("views/image_mode.py").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Image Mode" in _html(at) and not at.get("segmented_control")


def test_one_layout_renders_both_kinds_of_result() -> None:
    from streamlit.testing.v1 import AppTest

    def page() -> None:
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path.cwd() / "app"))
        from ui.reading_result import render_result

        from src.epigraphy.reader import read_image, read_text

        render_result(read_text("[ALTERNATIVE: zqa / zqe]"))
        render_result(read_image(b"\x89PNG broken"))

    at = AppTest.from_function(page, default_timeout=300).run()
    assert not at.exception, [e.value for e in at.exception]
    html = _html(at)
    assert html.count('aria-label="D. Uncertainty"') == 2 and "A. Extracted text (AI draft" in html and "ALTERNATIVE" in html


def test_navigation_two_modes_first_research_pages_kept(apptest) -> None:  # type: ignore[no-untyped-def]
    text = (APP / "main.py").read_text(encoding="utf-8")
    assert '"": [st.Page("views/image_mode.py", title="Image Mode", default=True)' in text
    assert '"Research & Review": [' in text
    for p in RESEARCH_PAGES:
        assert f'"{p}"' in text and (APP / p).is_file(), p
    at = apptest("main.py").run()
    assert not at.exception, [e.value for e in at.exception]
    for page in ("views/text_mode.py", *RESEARCH_PAGES):
        at.switch_page(page).run()
        assert not at.exception, (page, [e.value for e in at.exception])
