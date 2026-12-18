"""Exploratory workflow: mapping service, availability, blind-lock protection and the two pages end to end.
The research store is only read; it must stay unwritten."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_governance import PW, _cheap_hashing, add, initialise, paths, research_files  # noqa: F401 - fixtures

from src.dataset.convert import read_jsonl
from src.dataset.schema import RESEARCH_DATA_ROOT, RESEARCH_RECORDS_PATH
from src.epigraphy.lexicon import EpigraphyPaths
from src.exploratory import mapping as mp
from src.exploratory import mode
from src.exploratory import recognise as rec
from src.governance import access, policy
from src.governance.blind_review import BlindReview
from src.learning import LearningPaths
from src.workbench import images as wb

APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):  # type: ignore[no-untyped-def]
    from streamlit import config

    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    monkeypatch.setenv("ETPAI_ANNOTATIONS_PATH", str(tmp_path / "annotations.jsonl"))
    before = config.get_option("server.address")
    access.set_viewer("open")
    access.set_exploratory(None)
    yield
    config.set_option("server.address", before)
    access.set_viewer("open")
    access.set_exploratory(None)


def _research_digest() -> str:
    h = hashlib.sha256()
    for p in sorted(policy.REAL_RESEARCH_METADATA.rglob("*")):
        if p.is_file() and not p.name.endswith(".lock"):
            h.update(p.as_posix().encode() + p.read_bytes())
    return h.hexdigest()


def test_signs_keep_word_breaks_alternatives_and_unclear_letters() -> None:
    signs = [{"value": "ka"}, {"value": "t a/ṭa", "word_end": True}, {"value": ""}]
    assert mp.assemble_signs(signs) == "ka[ALTERNATIVE: ta / ṭa] [UNCLEAR LETTER]"


def test_meanings_come_only_from_the_user_or_the_lexicon() -> None:
    bare = mp.map_reading("sathan [UNCLEAR WORD]")
    assert bare["status"] == mp.UNRESOLVED and bare["tamil"] == bare["english"] == ""
    res = mp.map_reading("ko[ALTERNATIVE: n / ṉ] [UNCLEAR LETTER]",
                         vocabulary=[{"form": "koṉ", "meaning_en": "TEST-meaning", "meaning_ta": ""}])
    first, second = res["words"]
    assert first["forms"] == ["kon", "koṉ"] and first["status"] == mp.PROVISIONAL
    assert second["status"] == mp.UNRESOLVED and res["tamil"] == ""
    assert res["english"] == "TEST-meaning ⟨[UNCLEAR LETTER]: unresolved⟩"
    assert res["status"] == mp.PROVISIONAL


def test_exploratory_mode_needs_the_switch_and_a_loopback_server(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(mode.ENV, raising=False)
    assert not mode.allowed("127.0.0.1")
    monkeypatch.setenv(mode.ENV, "1")
    assert mode.allowed("127.0.0.1", "127.0.0.1:8501") and mode.allowed("localhost", "localhost:8501")
    assert not mode.allowed(None) and not mode.allowed("0.0.0.0")
    assert not mode.allowed("127.0.0.1", "demo.example.org")


def test_a_locked_photograph_is_refused_in_every_mode_and_restricted_records_stay_hidden() -> None:
    locked, other = "a" * 64, "b" * 64
    access.set_exploratory(frozenset({locked}))
    for viewer in ("open", "anonymous", "blind_pending"):
        access.set_viewer(viewer)
        with pytest.raises(access.Withheld):
            access.require_machine_output(locked)
    access.set_viewer("anonymous")
    access.require_machine_output(other)
    assert access.withheld(policy.REAL_RESEARCH_METADATA / "annotations.jsonl")
    with pytest.raises(access.Withheld):
        access.require_machine_output(None)
    access.set_viewer("blind_pending")
    with pytest.raises(access.Withheld):          # an assigned reviewer gets nothing from a registered photograph
        access.require_machine_output(read_jsonl(RESEARCH_RECORDS_PATH)[0]["image_sha256"])


def test_the_lock_follows_the_blind_round(paths: LearningPaths, tmp_path: Path) -> None:  # noqa: F811
    admin = initialise(paths)
    a, b = add(paths, admin, "test_a"), add(paths, admin, "test_b")
    review = BlindReview(EpigraphyPaths(paths), **research_files(tmp_path))
    assert review.locked_images() == frozenset()
    review.open_round(admin, "R1", ["img1"])
    locked = review.locked_images()
    assert locked                                                   # open but unassigned is already locked
    review.assign(admin, "R1", "img1", ["test_a", "test_b"])
    answers = {"independent_review": "yes", "inscription_present": "UNCERTAIN"}
    review.submit(a, "R1", "img1", answers)
    assert review.locked_images() == locked
    review.submit(b, "R1", "img1", answers)
    assert review.locked_images() == frozenset()


def _image_page() -> Any:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP / "views" / "image_mode.py"), default_timeout=300).run()
    at.radio(key="im_source").set_value("A research photograph").run()
    return at


def _ok(at: Any) -> Any:
    assert not at.exception, [e.value for e in at.exception]
    return at


def _report(at: Any) -> str:
    return "".join(e.value for e in at.markdown) + "".join(c.value for c in at.code)


def test_photograph_to_reading_to_translation_on_a_research_photograph(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit import config

    monkeypatch.setenv(mode.ENV, "1")
    config.set_option("server.address", "127.0.0.1")
    before = _research_digest()
    at = _ok(_image_page())
    assert at.radio(key="im_flow").value.startswith("Exploratory")
    assert any("UNVERIFIED" in w.value for w in at.warning)
    _ok(at.button(key="xp_propose").click().run())
    _ok(at.toggle(key="xp_manual").set_value(True).run())
    _ok(at.button(key="xp_extract").click().run())
    proposed = sum(t.label.startswith("Sign ") for t in at.text_input)
    for _ in range(max(0, 2 - proposed)):
        _ok(at.button(key="xp_add").click().run())
    signs = [t for t in at.text_input if t.label.startswith("Sign ")]
    assert len(signs) >= 2, "no sign boxes"
    signs[0].set_value("ko")
    signs[1].set_value("n/ṉ")
    next(c for c in at.checkbox if c.key == signs[1].key.replace("xp_v_", "xp_w_")).check()
    _ok(at.run())
    assert at.code[0].value.startswith("ko[ALTERNATIVE: n / ṉ]")
    at.selectbox(key="xp_vform").set_value("koṉ")
    at.text_input(key="xp_vta").set_value("சோதனை")
    at.text_input(key="xp_ven").set_value("TEST-meaning")
    _ok(next(b for b in at.button if b.label == "Add or replace mapping").click().run())
    page = _report(at)
    assert "TEST-meaning" in page and "சோதனை" in page
    assert at.get("download_button"), "no report download"
    assert _research_digest() == before


def test_a_locked_research_photograph_gets_no_machine_output_on_the_page(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit import config

    record = sorted(read_jsonl(RESEARCH_RECORDS_PATH), key=lambda r: r["image_id"])[0]
    img = wb.ingest((RESEARCH_DATA_ROOT / record["image_path"]).read_bytes())
    monkeypatch.setenv(mode.ENV, "1")
    config.set_option("server.address", "127.0.0.1")
    monkeypatch.setattr(BlindReview, "locked_images", lambda self: frozenset({img.sha256}))
    at = _ok(_image_page())
    assert any("locked for blind" in x.value for x in at.error)
    assert not any(b.key == "xp_propose" for b in at.button)


def test_without_the_switch_the_page_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(mode.ENV, raising=False)
    at = _ok(_image_page())
    assert not any(r.key == "im_flow" for r in at.radio)


def test_text_mode_maps_words_and_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit.testing.v1 import AppTest

    before = _research_digest()
    at = AppTest.from_file(str(APP / "views" / "text_mode.py"), default_timeout=300).run()
    at.text_area(key="tm_text").set_value("sathan [UNCLEAR WORD]")
    _ok(next(b for b in at.button if b.label == "Read").click().run())
    at.selectbox(key="xp_vform").set_value("sathan")
    at.text_input(key="xp_ven").set_value("TEST-meaning")
    _ok(next(b for b in at.button if b.label == "Add or replace mapping").click().run())
    assert "TEST-meaning" in _report(at) and "[UNCLEAR WORD]" in _report(at)
    assert _research_digest() == before


def test_the_report_carries_status_and_no_reviewer_identity() -> None:
    doc = mp.report(mp.map_reading("sathan"), mode="text", signs=[{"value": "sathan"}])
    assert doc["verification"] == "UNVERIFIED" and doc["unresolved_words"] == ["sathan"]
    assert "reviewer" not in json.dumps(doc["word_mapping"], ensure_ascii=False)
    assert PW not in json.dumps(doc)


class _FakeProvider:
    """A TEST stand-in for the vision model: no real reading of anything."""

    name, model = "test", "test-model"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((prompt, len(images)))
        box = {"y0": 0, "y1": 100, "brahmi": "", "alternatives": [], "visual_evidence": "test"}
        if "inscription_present" in schema["properties"]:
            data: dict[str, Any] = {"inscription_present": True, "strokes": "lighter",
                                    "regions": [{"x0": 0, "y0": 0, "x1": 200, "y1": 100, "description": "t"}]}
        elif "sentence_en" in schema["properties"]:
            data = {"script": "tamil_brahmi", "reading_direction": "left to right", "limitations": "",
                    "sentence_ta": "", "sentence_en": "",
                    "signs": [{**box, "x0": 100 * i, "x1": 100 * i + 90, "value": v, "certainty": "clear",
                               "word_index": 0} for i, v in enumerate(["ko", "na", "ta"])],
                    "words": [{"word_index": 0, "meaning_ta": "", "meaning_en": "TEST-guess", "reason": "test"}]}
        else:
            data = {"signs": [{**box, "index": 1, "value": "ko", "certainty": "clear"},
                              {**box, "index": 2, "value": "ṉa", "certainty": "clear"},
                              {**box, "index": 3, "value": "", "certainty": "unreadable"}]}
        return {"data": data, "model": self.model, "usage": {}}


def _striped() -> Any:
    import numpy as np
    from PIL import Image

    g = np.full((100, 300), 200, np.uint8)
    for x in range(20, 290, 25):
        g[20:80, x:x + 6] = 40
    return Image.fromarray(g).convert("RGB")


def test_two_passes_merge_into_alternatives_and_unreadable_signs() -> None:
    import numpy as np

    provider = _FakeProvider()
    img = _striped()
    res = rec.recognise(rec.Views(img, np.asarray(img.convert("L"))), provider, image_sha256="f" * 64)
    assert [s["value"] for s in res["signs"]] == ["ko", "na/ṉa", ""]
    assert [s["status"] for s in res["signs"]] == ["clear", "uncertain", "unreadable"]
    assert [n for _, n in provider.calls] == [2, 1]
    assert res["signs"][0]["crop_png_base64"] and res["status"].startswith("MACHINE-GENERATED")


def test_a_box_without_strokes_is_unreadable_whatever_the_model_says() -> None:
    import numpy as np
    from PIL import Image

    blank = Image.new("RGB", (300, 100), (200, 200, 200))
    res = rec.recognise(rec.Views(blank, np.asarray(blank.convert("L"))), _FakeProvider(), image_sha256="f" * 64)
    assert {s["value"] for s in res["signs"]} == {""}


def test_nothing_is_sent_for_a_locked_photograph() -> None:
    import numpy as np

    provider = _FakeProvider()
    access.set_exploratory(frozenset({"a" * 64}))
    access.set_viewer("anonymous")
    img = _striped()
    with pytest.raises(access.Withheld):
        rec.locate(img, provider, image_sha256="a" * 64)
    with pytest.raises(access.Withheld):
        rec.recognise(rec.Views(img, np.asarray(img.convert("L"))), provider, image_sha256="a" * 64)
    assert provider.calls == []


def test_machine_hypotheses_rank_below_the_user_and_stay_labelled() -> None:
    hyp = {"kona": {"meaning_en": "TEST-guess", "meaning_ta": "", "reason": "r"}}
    res = mp.map_reading("kona", hypotheses=hyp)
    assert res["words"][0]["status"] == res["status"] == mp.MACHINE
    mine = mp.map_reading("kona", hypotheses=hyp, vocabulary=[{"form": "kona", "meaning_en": "mine"}])
    assert mine["english"] == "mine" and mine["status"] == mp.PROVISIONAL


def test_the_automatic_draft_appears_on_the_page_without_any_typing(monkeypatch: pytest.MonkeyPatch) -> None:
    from streamlit import config

    monkeypatch.setenv(mode.ENV, "1")
    config.set_option("server.address", "127.0.0.1")
    monkeypatch.setattr(rec, "unavailable_reason", lambda *a, **k: "")
    provider = _FakeProvider()
    monkeypatch.setattr(rec, "configured_provider", lambda *a, **k: provider)
    before = _research_digest()
    at = _ok(_image_page())
    assert at.button(key="xp_auto").disabled
    assert provider.calls == []
    _ok(at.checkbox(key="xp_confirm").check().run())
    assert not at.button(key="xp_auto").disabled
    _ok(at.button(key="xp_auto").click().run())
    assert len(provider.calls) == 3                       # find, read in context, read each crop
    assert at.code[0].value.startswith("ko")
    assert not [t for t in at.text_input if t.label.startswith("Sign ")]
    assert at.get("download_button")
    assert _research_digest() == before


def test_without_a_provider_the_page_says_why(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from streamlit import config

    monkeypatch.setenv(mode.ENV, "1")
    config.set_option("server.address", "127.0.0.1")
    monkeypatch.delenv(rec.PROVIDER_ENV, raising=False)
    monkeypatch.delenv(rec.GEMINI_KEY_ENV, raising=False)
    monkeypatch.delenv(rec.GOOGLE_KEY_ENV, raising=False)
    at = _ok(_image_page())
    assert any(rec.GEMINI_KEY_ENV in x.value for x in at.error)
    assert at.button(key="xp_auto").disabled

    monkeypatch.setenv(rec.PROVIDER_ENV, "anthropic")
    monkeypatch.delenv(rec.KEY_ENV, raising=False)
    for name in (rec.TOKEN_ENV, "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR"):   # no sign-in profile either
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    at = _ok(_image_page())
    assert any(rec.KEY_ENV in x.value for x in at.error)
    assert at.button(key="xp_auto").disabled


def test_the_provider_sends_the_images_and_reads_the_streamed_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real SDK against a local stand-in server with a dummy key: request shape and stream parsing only."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen: list[dict[str, Any]] = []
    answer = json.dumps({"inscription_present": False, "regions": [], "strokes": "unclear"})
    events = [
        {"type": "message_start", "message": {"id": "msg_test", "type": "message", "role": "assistant",
                                              "model": "claude-opus-5-5", "content": [], "stop_reason": None,
                                              "stop_sequence": None, "usage": {"input_tokens": 5, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": answer}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
         "usage": {"output_tokens": 9}},
        {"type": "message_stop"}]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv(rec.KEY_ENV, "test-dummy-key")
    try:
        out = rec.locate(_striped(), rec.AnthropicProvider(), image_sha256="f" * 64)
    finally:
        server.shutdown()
    assert out["regions"] == [] and out["usage"] == {"input_tokens": 5, "output_tokens": 9}
    sent = seen[0]
    assert [b["type"] for b in sent["messages"][0]["content"]] == ["image", "text"]
    assert sent["output_config"]["format"]["type"] == "json_schema" and sent["stream"] is True
