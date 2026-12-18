"""Offline tests of the exploratory recognition pipeline: image preparation, region candidates, segmentation,
model-input sizing, request construction and error handling (local stand-in server, dummy key), cost arithmetic,
evaluation rules and the live runner's safeguards.

No test here makes a billable API call, and none says anything about recognition accuracy: every image is
synthetic and every model answer is a stand-in.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image

from src.exploratory import costs, imaging, live, regions
from src.exploratory import evaluation as ev
from src.exploratory import recognise as rec
from src.governance import access
from src.preprocessing.variants import OPERATIONS
from src.workbench import segmentation as seg

SHA = "c" * 64
RNG = np.random.default_rng(7)


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """No real credentials or sign-in profile can leak into a test; the access state is reset."""
    for name in (
        rec.PROVIDER_ENV,
        rec.GEMINI_KEY_ENV,
        rec.GOOGLE_KEY_ENV,
        rec.GEMINI_MODEL_ENV,
        rec.GEMINI_TIMEOUT_ENV,
        rec.GEMINI_BASE_URL_ENV,
        rec.KEY_ENV,
        rec.TOKEN_ENV,
        "ANTHROPIC_PROFILE",
        "ANTHROPIC_IDENTITY_TOKEN",
        "ANTHROPIC_IDENTITY_TOKEN_FILE",
        "ANTHROPIC_FEDERATION_RULE_ID",
        rec.FALLBACK_ENV,
        rec.MODEL_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("ANTHROPIC_CONFIG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))      # no ~/.config/anthropic sign-in profile
    access.set_viewer("open")
    access.set_exploratory(None)
    yield
    access.set_viewer("open")
    access.set_exploratory(None)


def _glyphs(light: bool, n: int = 5, h: int = 240, w: int = 900) -> np.ndarray:
    """n separated synthetic sign shapes (no script, just strokes) on a slightly noisy surface."""
    bg, fg = (90, 215) if light else (200, 50)
    g = np.clip(RNG.normal(bg, 6, (h, w)), 0, 255).astype(np.uint8)
    for i in range(n):
        x = 60 + i * 160
        cv2.line(g, (x, 70), (x, 190), fg, 7)
        cv2.line(g, (x, 130), (x + 70, 130), fg, 7)
        cv2.line(g, (x + 70, 130), (x + 70, 190), fg, 7)
    return g


# ------------------------------------------------------------------------------------------------ preprocessing


@pytest.mark.parametrize("name", ["gamma", "illumination", "unsharp", "local_contrast", "invert"])
def test_new_processing_operations_keep_size_and_type(name: str) -> None:
    g = _glyphs(light=True)
    out = OPERATIONS[name](g)
    assert out.shape == g.shape and out.dtype == np.uint8


def test_stroke_polarity_is_measured_not_assumed() -> None:
    assert imaging.stroke_polarity(_glyphs(light=True))["choice"] == "light"
    assert imaging.stroke_polarity(_glyphs(light=False))["choice"] == "dark"
    flat = np.full((200, 400), 128, np.uint8)
    assert imaging.stroke_polarity(flat)["choice"] == "uncertain"


def test_variant_ranking_never_defaults_to_a_binary_view() -> None:
    out = imaging.assess_variants(_glyphs(light=True))
    assert out["keep"] and all(k.model_view for k in out["keep"])
    names = [a.name for a in out["ranked"]]
    binary = [n for n in names if not next(a for a in out["ranked"] if a.name == n).model_view]
    assert set(binary) == {"otsu", "adaptive", "adaptive_closed"} and names[-len(binary):] == binary
    assert all(k.image is not None and k.image.shape == (240, 900) for k in out["keep"])
    assert "not a measure of recognition accuracy" in out["note"]


# --------------------------------------------------------------------------------------------------- regions


def _sherd_photo() -> Image.Image:
    """A dark object on a light background, five light stroke groups on it, and three compact dark blobs."""
    h, w = 900, 1400
    rgb = np.full((h, w, 3), 235, np.uint8)
    cv2.ellipse(rgb, (700, 450), (600, 380), 0, 0, 360, (120, 90, 70), -1)
    rgb = np.clip(rgb.astype(np.int16) + RNG.normal(0, 5, (h, w, 1)).astype(np.int16), 0, 255).astype(np.uint8)
    for i in range(5):
        x = 420 + i * 110
        for a, b in (((x, 380), (x, 520)), ((x, 450), (x + 60, 450)), ((x + 60, 450), (x + 60, 520))):
            cv2.line(rgb, a, b, (230, 225, 215), 6)
    for c in ((300, 250), (1100, 650), (1000, 250)):
        cv2.circle(rgb, c, 14, (20, 20, 20), -1)
    return Image.fromarray(rgb)


def test_region_candidates_find_the_strokes_and_not_the_outline_or_blobs() -> None:
    out = regions.candidates(_sherd_photo(), image_sha256=SHA)
    assert out["polarity"]["choice"] == "light"
    top = out["candidates"][0]["box"]
    writing = {"x": 420 / 1400, "y": 380 / 900, "width": 500 / 1400, "height": 140 / 900}
    assert rec._iou(top, writing) > 0.6
    for blob in ((300, 250), (1100, 650), (1000, 250)):
        bx, by = blob[0] / 1400, blob[1] / 900
        assert not (top["x"] <= bx <= top["x"] + top["width"] and top["y"] <= by <= top["y"] + top["height"])
    assert "not a probability" in out["method"]["statement"]


def test_region_candidates_respect_the_blind_lock() -> None:
    access.set_exploratory(frozenset({SHA}))
    with pytest.raises(access.Withheld):
        regions.candidates(_sherd_photo(), image_sha256=SHA)
    with pytest.raises(access.Withheld):
        seg.refine_signs(_glyphs(light=True), polarity="light", image_sha256=SHA)


# ---------------------------------------------------------------------------------------------- segmentation


def test_refined_segmentation_finds_each_sign_in_reading_order() -> None:
    for light in (True, False):
        out = seg.refine_signs(_glyphs(light), polarity="light" if light else "dark")
        xs = [b["box"]["x"] for b in out["boxes"]]
        assert len(xs) == 5 and xs == sorted(xs)
        rtl = seg.refine_signs(_glyphs(light), polarity="light" if light else "dark", direction="right_to_left")
        assert [b["box"]["x"] for b in rtl["boxes"]] == sorted(xs, reverse=True)
        assert all("scale" in b and "operations" in b for b in out["boxes"])


def test_stacked_marks_merge_and_wide_boxes_split() -> None:
    sign = {"x": 100, "y": 60, "w": 40, "h": 100, "ops": [], "parts": 1}
    mark = {"x": 105, "y": 20, "w": 30, "h": 10, "ops": [], "parts": 1}
    far = {"x": 300, "y": 60, "w": 40, "h": 100, "ops": [], "parts": 1}
    merged = seg._merge_stacked([sign, mark, far], med_h=100)
    assert len(merged) == 2 and min(r["y"] for r in merged) == 20
    ink = np.zeros((100, 300), np.uint8)
    for x0 in (10, 110, 210):           # three 80-px signs joined by a thin bar
        ink[10:90, x0:x0 + 80] = 1
    ink[50:52, :] = 1
    parts = seg._split_wide({"x": 0, "y": 0, "w": 300, "h": 100, "ops": [], "parts": 1}, ink, 100)
    assert len(parts) == 3 and all("split_projection" in p["ops"] for p in parts)


def test_stroke_filter_drops_texture_specks_but_keeps_strokes() -> None:
    ink = np.zeros((200, 400), np.uint8)
    ink[20:180, 50:56] = 1               # a stroke
    for y, x in ((30, 200), (100, 300), (150, 250)):
        ink[y:y + 3, x:x + 3] = 1        # compact specks
    kept = seg.stroke_filter(ink)
    assert kept[100, 52] and not kept[31, 201] and not kept[101, 301]


# ------------------------------------------------------------------------------------------------- geometry


def test_region_and_rotation_coordinates_round_trip() -> None:
    region = {"x": 0.2, "y": 0.3, "width": 0.5, "height": 0.4}
    box = {"x": 0.1, "y": 0.5, "width": 0.2, "height": 0.25}
    src = imaging.region_to_source(box, region)
    assert src == {"x": 0.25, "y": 0.5, "width": 0.1, "height": 0.1}
    gray = np.zeros((300, 500), np.uint8)
    rotated, forward = imaging.rotation_with_matrix(gray, 17.0)
    pts = [(10.0, 20.0), (250.0, 150.0), (480.0, 290.0)]
    moved = [(forward[0, 0] * x + forward[0, 1] * y + forward[0, 2], forward[1, 0] * x + forward[1, 1] * y
              + forward[1, 2]) for x, y in pts]
    back = imaging.map_points_back(moved, forward)
    assert np.allclose(back, pts, atol=1e-6) and rotated.ndim == 2


def test_model_input_size_follows_anthropic_published_rule_and_tier() -> None:
    # Examples printed by the reference implementation in Anthropic's "Coordinates and bounding boxes" guide.
    assert imaging.resized_size(1075, 1520, 1568, 1568) == (924, 1307)
    assert imaging.resized_size(1920, 1080, 1568, 1568) == (1456, 819)
    assert imaging.resized_size(1920, 1080, 2576, 4784) == (1920, 1080)
    assert imaging.resized_size(3840, 2160, 2576, 4784) == (2576, 1449)
    assert imaging.visual_tokens(1000, 1000) == 1296
    assert imaging.vision_tier("claude-opus-5-5") == "high" and imaging.vision_tier("claude-opus-4-7") == "high"
    assert imaging.vision_tier("claude-sonnet-4-6") == "standard" and imaging.vision_tier("unknown") == "standard"


def test_the_image_sent_is_never_resized_by_the_api() -> None:
    big = Image.new("RGB", (6000, 1800), "white")
    for model in ("claude-opus-5-5", "claude-sonnet-4-6"):
        sent = imaging.for_model(big, model)
        limits = imaging.TIERS[imaging.vision_tier(model)]
        assert imaging.resized_size(sent.width, sent.height, *limits) == (sent.width, sent.height)
        assert len(sent.png) * 4 / 3 < imaging.MAX_BASE64_BYTES
    small = imaging.for_model(Image.new("RGB", (300, 100), "white"), "claude-opus-5-5", min_long_edge=1024)
    assert small.width == 1024 and small.enlarged


def test_crop_sheets_are_chunked_with_continuous_numbering() -> None:
    per = rec.signs_per_sheet("claude-opus-5-5")
    crops = [Image.new("RGB", (40, 60), "white") for _ in range(per + 3)]
    pages = rec.sheets(crops, "claude-opus-5-5")
    assert len(pages) == 2
    for page in pages:
        assert imaging.resized_size(*page.size, *imaging.TIERS["high"]) == page.size


# ------------------------------------------------------------------------------------- answers and validation


def _sign(value: str, certainty: str = "clear", alternatives: list[str] | None = None) -> dict[str, Any]:
    return {"value": value, "certainty": certainty, "alternatives": alternatives or []}


def test_merge_treats_an_empty_cleaned_value_as_unreadable() -> None:
    assert rec._merge(_sign("?", "uncertain"), _sign("ka"), 0.5) == ("", "unreadable", ["ka"])
    assert rec._merge(_sign("ka"), _sign("ka"), 0.5)[:2] == ("ka", "clear")
    assert rec._merge(_sign("ka"), _sign("ta"), 0.5)[:2] == ("ka/ta", "uncertain")
    assert rec._merge(_sign("ka"), _sign("ka"), 0.0)[1] == "unreadable"       # no stroke pixels in the box


def test_crop_pass_answers_are_checked_by_index() -> None:
    data = {"signs": [{"index": 1}, {"index": 1}, {"index": 9}, {"index": 3}]}
    found, problems = rec._verify_answers(data, 3)
    assert sorted(found) == [1, 3]
    assert any("twice" in p for p in problems) and any("outside" in p for p in problems)
    assert any("[2]" in p for p in problems)


class _Wrong:
    name, model = "test", "test-model"

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        return {"data": {"signs": "not a list"}, "model": self.model, "usage": {}}


def test_an_answer_of_the_wrong_structure_is_rejected() -> None:
    img = imaging.for_model(Image.new("RGB", (300, 100), "white"), "test-model")
    with pytest.raises(rec.RecognitionError, match="structure"):
        rec._call(_Wrong(), rec.SYSTEM, "x", [img], rec.VERIFY_SCHEMA, "test")


# --------------------------------------------------------------------------- the real SDK, a stand-in server


def _events(text: str, stop: str = "end_turn") -> list[dict[str, Any]]:
    return [
        {"type": "message_start", "message": {"id": "msg_t", "type": "message", "role": "assistant",
                                              "model": "claude-opus-5-5", "content": [], "stop_reason": None,
                                              "stop_sequence": None, "usage": {"input_tokens": 7, "output_tokens": 1}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 3}},
        {"type": "message_stop"}]


class _Server:
    """Answers every POST with one canned response; records each request body."""

    def __init__(self, status: int, payload: Any) -> None:
        self.seen: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                outer.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                if status == 200:
                    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in payload).encode()
                    kind = "text/event-stream"
                else:
                    body, kind = json.dumps(payload).encode(), "application/json"
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __enter__(self) -> _Server:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()


def _provider(monkeypatch: pytest.MonkeyPatch, server: _Server) -> rec.AnthropicProvider:
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server.server_port}")
    monkeypatch.setenv(rec.KEY_ENV, "test-dummy-key")
    return rec.AnthropicProvider(timeout=30)


_ANSWER = json.dumps({"script": "none", "evidence": "test"})


def test_request_marks_images_oversize_as_error_and_sends_no_fallback_by_default(
        monkeypatch: pytest.MonkeyPatch) -> None:
    with _Server(200, _events(_ANSWER)) as s:
        out = _provider(monkeypatch, s).complete(rec.SYSTEM, "p", [b"\x89PNG..", b"\x89PNG.."], rec.SCRIPT_SCHEMA)
    body = s.seen[0]
    images = [b for b in body["messages"][0]["content"] if b["type"] == "image"]
    assert len(images) == 2 and all(b["transformations"] == {"oversized_image": "error"} for b in images)
    assert [b["text"] for b in body["messages"][0]["content"] if b["type"] == "text"][:2] == ["Image 1:", "Image 2:"]
    assert "fallbacks" not in body and body["output_config"]["effort"] == rec.EFFORT
    assert out["request"]["model_served"] == "claude-opus-5-5" and out["usage"] == {"input_tokens": 7,
                                                                                    "output_tokens": 3}


def test_server_side_fallback_is_only_sent_when_opted_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(rec.FALLBACK_ENV, "default")
    with _Server(200, _events(_ANSWER)) as s:
        _provider(monkeypatch, s).complete(rec.SYSTEM, "p", [b"\x89PNG.."], rec.SCRIPT_SCHEMA)
    assert s.seen[0]["fallbacks"] == "default"


def test_a_refusal_is_reported_and_not_resent(monkeypatch: pytest.MonkeyPatch) -> None:
    with _Server(200, _events("", stop="refusal")) as s, pytest.raises(rec.RecognitionError, match="not re-sent"):
        _provider(monkeypatch, s).complete(rec.SYSTEM, "p", [b"\x89PNG.."], rec.SCRIPT_SCHEMA)
    assert len(s.seen) == 1


def test_a_cut_off_answer_is_an_error_not_a_reading(monkeypatch: pytest.MonkeyPatch) -> None:
    with (_Server(200, _events('{"script": "no', stop="max_tokens")) as s,
          pytest.raises(rec.RecognitionError, match="cut off")):
        _provider(monkeypatch, s).complete(rec.SYSTEM, "p", [b"\x89PNG.."], rec.SCRIPT_SCHEMA)


@pytest.mark.parametrize(("status", "kind", "message", "expect"), [
    (401, "authentication_error", "invalid x-api-key", "401"),
    (400, "invalid_request_error", "Your credit balance is too low to access the Anthropic API.", "insufficient credit"),
    (404, "not_found_error", "model: nope", "not found"),
])
def test_credential_and_credit_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch, status: int, kind: str,
                                                      message: str, expect: str) -> None:
    payload = {"type": "error", "error": {"type": kind, "message": message}}
    with _Server(status, payload) as s, pytest.raises(rec.RecognitionError, match=expect):
        _provider(monkeypatch, s).complete(rec.SYSTEM, "p", [b"\x89PNG.."], rec.SCRIPT_SCHEMA)
    assert len(s.seen) == 1, "the request was repeated"


def test_credentials_are_reported_by_kind_never_by_value(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert rec.credentials_source("gemini") == (None, "")
    assert rec.GEMINI_KEY_ENV in rec.unavailable_reason("gemini")
    monkeypatch.setenv(rec.GEMINI_KEY_ENV, "AIza-test-secret-value")
    kind, problem = rec.credentials_source("gemini")
    assert kind == rec.GEMINI_KEY_ENV and "secret" not in kind + problem and rec.unavailable_reason("gemini") == ""

    assert rec.credentials_source("anthropic") == (None, "")
    assert "ant auth login" in rec.unavailable_reason("anthropic")
    monkeypatch.setenv(rec.KEY_ENV, "sk-test-secret-value")
    kind, problem = rec.credentials_source("anthropic")
    assert kind == rec.KEY_ENV and "secret" not in kind + problem and rec.unavailable_reason("anthropic") == ""
    monkeypatch.delenv(rec.KEY_ENV)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "missing"))    # an explicit, broken configuration
    kind, problem = rec.credentials_source("anthropic")
    assert kind is None and "configuration cannot be used" in problem and problem in rec.unavailable_reason("anthropic")


# ------------------------------------------------------------------------------------------------------ costs


def test_cost_arithmetic_uses_list_prices_and_reported_usage() -> None:
    assert costs.usage_cost("claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == 24.0
    assert costs.usage_cost("claude-opus-5-5", {"cache_read_input_tokens": 1_000_000}) == 0.2
    assert costs.usage_cost("no-such-model", {"input_tokens": 10}) is None
    est = costs.estimate_call("claude-opus-5-5", [(2576, 1123)], 3500, 64000)
    assert est["image_tokens"] == math.ceil(2576 / 28) * math.ceil(1123 / 28)
    assert est["usd_typical"] is not None and est["usd_maximum"] is not None
    assert est["usd_typical"] < est["usd_maximum"]
    both = costs.total([{"model": "claude-opus-5-5", "usage": {"input_tokens": 1000}},
                        {"model": "x", "usage": {"input_tokens": 5}}])
    assert both["usage"]["input_tokens"] == 1005 and both["unpriced_calls"] == 1


# ------------------------------------------------------------------------------------------------- evaluation


def _item(aid: str, sha: str, tier: str, values: list[str], split: str | None = None) -> ev.Item:
    signs = [ev.LabelledSign({"x": 0.1 * i, "y": 0.1, "width": 0.08, "height": 0.5}, v) for i, v in enumerate(values)]
    return ev.Item(aid, sha, tier, "test labels", signs, site="site-a", split=split)


def _pred(item: ev.Item, values: list[str]) -> list[dict[str, Any]]:
    return [{"box": s.box, "value": v} for s, v in zip(item.signs, values, strict=True)]


def test_scores_count_errors_alternatives_and_abstentions() -> None:
    it = _item("a1", "1" * 64, "synthetic", ["ka", "ta", "ma"])
    perfect = ev.score_item(_pred(it, ["ka", "ta", "ma"]), it.signs)
    assert perfect["cer"] == 0.0 and perfect["signs"]["f1"] == 1.0 and perfect["segmentation"]["f1"] == 1.0
    pred = _pred(it, ["ka", "ṭa/ta", ""])
    pred[2]["candidates"] = ["ma"]
    scored = ev.score_item(pred, it.signs)
    assert scored["signs"]["correct"] == 1 and scored["alternative_recall"] == 1.0
    assert scored["abstention"]["abstained"] == 1


def test_evaluation_refuses_mixed_tiers_leaks_and_missing_provenance() -> None:
    a, b = _item("a1", "1" * 64, "synthetic", ["ka"]), _item("a2", "2" * 64, "human_exploratory", ["ka"])
    with pytest.raises(ev.EvaluationError, match="one tier"):
        ev.evaluate([a, b], {})
    leak = [_item("a1", "1" * 64, "synthetic", ["ka"], "train"), _item("a1", "3" * 64, "synthetic", ["ka"], "test")]
    with pytest.raises(ev.EvaluationError, match="leakage"):
        ev.evaluate(leak, {})
    a.provenance = ""
    with pytest.raises(ev.EvaluationError, match="provenance"):
        ev.evaluate([a], {})


def test_verified_numbers_are_withheld_below_the_minimum_and_synthetic_is_labelled() -> None:
    few = [_item(f"a{i}", f"{i:064d}", "verified_archaeological", ["ka", "ta"]) for i in range(3)]
    out = ev.evaluate(few, {it.image_sha256: _pred(it, ["ka", "ta"]) for it in few})
    assert out["status"] == "INSUFFICIENT VERIFIED LABELS" and "overall" not in out
    syn = [_item("s1", "9" * 64, "synthetic", ["ka"])]
    done = ev.evaluate(syn, {syn[0].image_sha256: _pred(syn[0], ["ka"])})
    assert done["label"] == "SYNTHETIC - NOT ARCHAEOLOGICAL EVIDENCE"
    assert ev.evaluate([_item("u", "8" * 64, "unlabelled", [])], {})["status"] == "NOT SCORABLE"


def test_the_research_corpus_supports_no_accuracy_claim_today() -> None:
    from src.dataset.convert import read_jsonl
    from src.dataset.schema import RESEARCH_RECORDS_PATH

    status = ev.corpus_label_status(read_jsonl(RESEARCH_RECORDS_PATH))
    assert status["accuracy_claim_possible"] is False


# --------------------------------------------------------------------------------------------- the live runner


def test_live_runner_refuses_to_write_under_data(tmp_path: Path) -> None:
    with pytest.raises(live.LiveRunError, match="data/"):
        live._safe_out(live.ROOT / "data" / "derived" / "x")
    assert live._safe_out(tmp_path) == tmp_path.resolve()


def test_live_runner_fails_closed_when_the_lock_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.governance.blind_review import BlindReview

    def broken(self: Any) -> frozenset[str]:
        raise OSError("unreadable")

    monkeypatch.setattr(BlindReview, "locked_images", broken)
    with pytest.raises(live.LiveRunError, match="refusing"):
        live._declare_lock()


def _photo(tmp_path: Path) -> Path:
    path = tmp_path / "synthetic.png"
    Image.fromarray(cv2.cvtColor(_glyphs(light=True), cv2.COLOR_GRAY2RGB)).save(path)
    return path


def test_a_locked_photograph_is_refused_by_the_live_runner(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from src.workbench import images as wb

    path = _photo(tmp_path)
    sha = wb.ingest(path.read_bytes()).sha256
    monkeypatch.setattr(live, "_declare_lock", lambda: access.set_exploratory(frozenset({sha})))
    with pytest.raises(access.Withheld):
        live.prepare(path, region="0,0,1,1")


def test_live_cli_sends_nothing_without_confirmation_and_dry_run_writes_evidence(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from src.exploratory.__main__ import main

    monkeypatch.setattr(live, "_declare_lock", lambda: access.set_exploratory(frozenset()))
    used: list[str] = []
    monkeypatch.setattr(rec, "configured_provider", lambda *a, **k: used.append("provider") or None)
    path, out = _photo(tmp_path), tmp_path / "bundles"
    assert main(["live", str(path), "--region", "0,0,1,1", "--out", str(out)]) == 3
    assert not used and "estimated cost" in capsys.readouterr().out
    assert main(["live", str(path), "--region", "0,0,1,1", "--out", str(out), "--yes", "--max-usd", "0.01"]) == 2
    assert not used
    assert main(["live", str(path), "--region", "0,0,1,1", "--out", str(out), "--dry-run"]) == 0
    bundle = next(out.glob("*/*"))
    names = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    assert {"run.json", "region.png", "regions.json", "sign_proposals.json", "uncertainty_report.md",
            "views/views.json"} <= names
    doc = json.loads((bundle / "run.json").read_text())
    assert doc["dry_run"] is True and "calls" not in doc and doc["status"].startswith("MACHINE-GENERATED")
    assert "No recognition was run" in (bundle / "uncertainty_report.md").read_text()
    assert not used
