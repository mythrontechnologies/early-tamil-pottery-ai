"""Mocked tests for Google Gemini Flash integration (zero API quota consumed)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import socket
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from src.epigraphy.linguistic import LexicalIndex
from src.exploratory import costs, imaging, mode
from src.exploratory import mapping as mp
from src.exploratory import providers as prov
from src.exploratory import recognise as rec
from src.governance import access

APP = Path(__file__).resolve().parents[1] / "app"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    if str(APP) not in sys.path:
        sys.path.insert(0, str(APP))
    for name in (
        prov.PROVIDER_ENV,
        prov.GEMINI_KEY_ENV,
        prov.GOOGLE_KEY_ENV,
        prov.GEMINI_MODEL_ENV,
        prov.GEMINI_TIMEOUT_ENV,
        prov.GEMINI_BASE_URL_ENV,
        prov.KEY_ENV,
        prov.TOKEN_ENV,
        prov.MODEL_ENV,
        prov.FALLBACK_ENV,
        "ANTHROPIC_PROFILE",
        "ANTHROPIC_CONFIG_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ETPAI_ANNOTATIONS_PATH", str(tmp_path / "annotations.jsonl"))
    access.set_viewer("open")
    access.set_exploratory(None)
    yield
    access.set_viewer("open")
    access.set_exploratory(None)


class _GeminiStandInServer:
    """Local HTTP server emulating Gemini Developer API Interactions + Models endpoints."""

    def __init__(self, handler_fn: Any) -> None:
        self.requests: list[dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                outer.requests.append({
                    "method": "POST",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": json.loads(raw) if raw else None,
                })
                status, payload = handler_fn("POST", self.path, outer.requests[-1])
                if status == -1:
                    time.sleep(payload)
                    return
                body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                outer.requests.append({
                    "method": "GET",
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": None,
                })
                status, payload = handler_fn("GET", self.path, outer.requests[-1])
                body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self) -> _GeminiStandInServer:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()


def _interaction_ok(
    payload_obj: dict[str, Any] | str,
    *,
    model: str = "gemini-3.8-flash",
    status: str = "completed",
    errors: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    text = payload_obj if isinstance(payload_obj, str) else json.dumps(payload_obj)
    out: dict[str, Any] = {
        "id": "int_test_001",
        "status": status,
        "model": model,
        "steps": [{"type": "model_output", "content": [{"type": "text", "text": text}]}] if text else [],
        "usage": {
            "total_input_tokens": 120,
            "total_output_tokens": 45,
            "total_thought_tokens": 18,
            "total_tokens": 183,
        },
    }
    if errors:
        out["errors"] = errors
    return out


def _striped() -> Image.Image:
    g = np.full((120, 360), 210, np.uint8)
    for x in range(30, 330, 35):
        g[25:95, x:x + 7] = 40
    return Image.fromarray(g).convert("RGB")


# ---------------------------------------------------------------------------- Provider selection & config


def test_provider_selection_explicit_gemini_and_optional_anthropic_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert prov.selected_provider_name() == "gemini"
    assert prov.configured_provider() is None
    assert prov.GEMINI_KEY_ENV in prov.unavailable_reason()

    # Having Anthropic key while Gemini is selected must NEVER trigger silent fallback to Anthropic.
    monkeypatch.setenv(prov.KEY_ENV, "sk-ant-only")
    assert prov.configured_provider() is None

    monkeypatch.setenv(prov.PROVIDER_ENV, "gemini")
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-gemini-test-key")
    p = prov.configured_provider()
    assert isinstance(p, prov.GeminiProvider) and p.name == "gemini" and p.model == "gemini-3.8-flash"

    # Switching explicitly to anthropic uses AnthropicProvider and fails if anthropic key missing.
    monkeypatch.setenv(prov.PROVIDER_ENV, "anthropic")
    p_ant = prov.configured_provider()
    assert isinstance(p_ant, prov.AnthropicProvider) and p_ant.name == "anthropic"
    monkeypatch.delenv(prov.KEY_ENV)
    assert prov.configured_provider() is None  # never falls back to Gemini

    # Invalid provider fails clearly.
    monkeypatch.setenv(prov.PROVIDER_ENV, "unknown_vendor")
    assert prov.configured_provider() is None
    assert "unknown AI provider" in prov.unavailable_reason()


def test_conflicting_google_api_key_and_explicit_gemini_key_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # GOOGLE_API_KEY alone does NOT silently authenticate when GEMINI_API_KEY is missing.
    monkeypatch.setenv(prov.GOOGLE_KEY_ENV, "AIza-wrong-google-key")
    assert prov.configured_provider("gemini") is None
    assert prov.GEMINI_KEY_ENV in prov.unavailable_reason("gemini")

    # When both are set, GEMINI_API_KEY is passed explicitly on the wire and a warning is recorded.
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-explicit-gemini-key")
    warnings = prov.provider_warnings("gemini")
    assert warnings and prov.GOOGLE_KEY_ENV in warnings[0]

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        return 200, _interaction_ok({"script": "tamil_brahmi", "evidence": "strokes"})

    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        out = rec.identify_script(_striped(), prov.configured_provider("gemini"), image_sha256="f" * 64)  # type: ignore[arg-type]
    assert out["script"] == "tamil_brahmi"
    assert srv.requests[0]["headers"]["x-goog-api-key"] == "AIza-explicit-gemini-key"


@pytest.mark.parametrize("bad_model", ["", "   ", "claude-opus-5-5", "gemini-2.5-flash", "gemini-1.5-pro", "bad model!"])
def test_invalid_or_deprecated_gemini_model_rejected_without_silent_swap(
    monkeypatch: pytest.MonkeyPatch, bad_model: str,
) -> None:
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-test")
    monkeypatch.setenv(prov.GEMINI_MODEL_ENV, bad_model)
    assert prov.configured_provider("gemini") is None
    assert prov.unavailable_reason("gemini")
    with pytest.raises(rec.RecognitionError) as exc_info:
        prov.GeminiProvider().complete("sys", "p", [b"\x89PNG\r\n\x1a\n" + b"0" * 16], rec.SCRIPT_SCHEMA)
    assert exc_info.value.code == prov.ErrorCode.MODEL_NOT_FOUND


# ---------------------------------------------------------------------------- Image requests & privacy


def test_gemini_sends_exact_image_bytes_mime_types_coordinates_and_no_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setenv(prov.PROVIDER_ENV, "gemini")
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-secret-never-in-body")
    monkeypatch.setenv(prov.KEY_ENV, "sk-ant-secret-never-in-body")

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        schema = (req["body"] or {}).get("response_format", {}).get("schema", {})
        if "sentence_en" in schema.get("properties", {}):
            data = {
                "script": "tamil_brahmi",
                "reading_direction": "left to right",
                "signs": [
                    {"x0": 50, "y0": 20, "x1": 220, "y1": 280, "value": "ka", "brahmi": "𑀓",
                     "alternatives": ["kā"], "certainty": "clear", "visual_evidence": "cross stroke",
                     "uncertainty_reason": "", "word_index": 0},
                    {"x0": 250, "y0": 20, "x1": 450, "y1": 280, "value": "na", "brahmi": "𑀦",
                     "alternatives": [], "certainty": "uncertain", "visual_evidence": "faint base",
                     "uncertainty_reason": "worn lower stroke", "word_index": 0},
                ],
                "words": [{"word_index": 0, "meaning_ta": "", "meaning_en": "TEST-hypothesis", "reason": "test"}],
                "sentence_ta": "",
                "sentence_en": "",
                "limitations": "exploratory",
            }
        else:
            data = {
                "signs": [
                    {"index": 1, "value": "ka", "brahmi": "𑀓", "alternatives": [], "certainty": "clear",
                     "visual_evidence": "cross", "uncertainty_reason": ""},
                    {"index": 2, "value": "ṉa", "brahmi": "𑀷", "alternatives": [], "certainty": "clear",
                     "visual_evidence": "vertical + hook", "uncertainty_reason": ""},
                ]
            }
        return 200, _interaction_ok(data, model="gemini-3.8-flash")

    img = _striped()
    photo_path = tmp_path / "secret_site_keeladi_sherd.png"
    img.save(photo_path, "PNG")
    before_bytes = photo_path.read_bytes()
    before_sha = hashlib.sha256(before_bytes).hexdigest()

    region_box = {"x": 0.1, "y": 0.2, "width": 0.8, "height": 0.6}
    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        provider = prov.configured_provider("gemini")
        assert provider is not None
        views = rec.Views(
            img,
            np.asarray(img.convert("L")),
            region_in_source=region_box,
            reading_direction="left_to_right",
            opencv_signs=[{"x": 0.05, "y": 0.1, "width": 0.2, "height": 0.8}],
        )
        res = rec.recognise(views, provider, image_sha256=before_sha)

    assert photo_path.read_bytes() == before_bytes
    assert len(srv.requests) == 2
    first_body = srv.requests[0]["body"]
    assert first_body["store"] is False
    content = first_body["input"][0]["content"]
    sent_images = [c for c in content if c["type"] == "image"]
    assert len(sent_images) == 2
    assert all(c["mime_type"] == "image/png" for c in sent_images)
    assert len(base64.standard_b64decode(sent_images[0]["data"])) > 100
    body_text = json.dumps([r["body"] for r in srv.requests])
    assert "AIza-secret-never-in-body" not in body_text
    assert "sk-ant-secret-never-in-body" not in body_text
    assert "keeladi" not in body_text
    assert "left to right" in body_text
    assert srv.requests[0]["headers"]["x-goog-api-key"] == "AIza-secret-never-in-body"

    assert res["provider"] == "gemini" and res["model"] == "gemini-3.8-flash"
    assert res["provisional_sequence"] == "ka[ALTERNATIVE: na / ṉa]"
    assert res["signs"][0]["box_in_source"] is not None
    assert res["signs"][1]["status"] == "uncertain"
    assert "disagreed" in res["signs"][1]["uncertainty_reason"]
    assert res["cost"]["usd_estimate"] is None
    assert res["cost"]["usage"]["thinking_tokens"] == 36


def test_gemini_mime_types_and_image_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-test")
    buf_jpg = io.BytesIO()
    _striped().save(buf_jpg, "JPEG")
    buf_webp = io.BytesIO()
    _striped().save(buf_webp, "WEBP")

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        return 200, _interaction_ok({"script": "none", "evidence": "ok"})

    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        p = prov.GeminiProvider()
        p.complete("s", "p", [buf_jpg.getvalue(), buf_webp.getvalue()], rec.SCRIPT_SCHEMA)
        sent = [c for c in srv.requests[0]["body"]["input"][0]["content"] if c["type"] == "image"]
        assert [c["mime_type"] for c in sent] == ["image/jpeg", "image/webp"]

        with pytest.raises(rec.RecognitionError) as exc_bad:
            p.complete("s", "p", [b"not-an-image-bytes"], rec.SCRIPT_SCHEMA)
        assert exc_bad.value.code == prov.ErrorCode.INVALID_IMAGE
        assert len(srv.requests) == 1  # invalid image rejected before network call

        with pytest.raises(rec.RecognitionError) as exc_big:
            p.complete("s", "p", [b"\x89PNG\r\n\x1a\n" + b"0" * prov.GEMINI_MAX_INLINE_BYTES], rec.SCRIPT_SCHEMA)
        assert exc_big.value.code == prov.ErrorCode.IMAGE_TOO_LARGE
        assert len(srv.requests) == 1


def test_blind_locked_image_never_reaches_gemini_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-test")
    called: list[str] = []

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        called.append(path)
        return 200, _interaction_ok({"script": "none", "evidence": "x"})

    sha = "d" * 64
    access.set_exploratory(frozenset({sha}))
    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        p = prov.GeminiProvider()
        with pytest.raises(access.Withheld):
            rec.locate(_striped(), p, image_sha256=sha)
        with pytest.raises(access.Withheld):
            rec.recognise(rec.Views(_striped(), np.asarray(_striped().convert("L"))), p, image_sha256=sha)
    assert called == []


# ---------------------------------------------------------------------------- Structured responses & errors


@pytest.mark.parametrize(("body", "status_field", "errors_list", "expected_code"), [
    ("not valid json {{{", "completed", None, prov.ErrorCode.MALFORMED_MODEL_RESPONSE),
    ({"wrong": "schema"}, "completed", None, prov.ErrorCode.MALFORMED_MODEL_RESPONSE),
    ({"script": "invalid_script", "evidence": "x"}, "completed", None, prov.ErrorCode.MALFORMED_MODEL_RESPONSE),
    ("", "completed", None, prov.ErrorCode.MALFORMED_MODEL_RESPONSE),
    ('{"script": "none"', "incomplete", None, prov.ErrorCode.MALFORMED_MODEL_RESPONSE),
    ("", "failed", [{"code": "SAFETY", "message": "blocked by safety filter"}], prov.ErrorCode.CONTENT_REFUSED),
])
def test_gemini_malformed_truncated_empty_and_refused_responses(
    monkeypatch: pytest.MonkeyPatch,
    body: Any,
    status_field: str,
    errors_list: list[dict[str, str]] | None,
    expected_code: prov.ErrorCode,
) -> None:
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-test")

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        return 200, _interaction_ok(body, status=status_field, errors=errors_list)

    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        p = prov.GeminiProvider()
        img_model = imaging.for_model(_striped(), p.model)
        with pytest.raises(rec.RecognitionError) as exc_info:
            rec._call(p, rec.SYSTEM, "p", [img_model], rec.SCRIPT_SCHEMA, "script")
    assert exc_info.value.code == expected_code
    assert len(srv.requests) == 1


def test_gemini_invalid_coordinates_placeholder_values_and_unreadable_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-test")

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        schema = (req["body"] or {}).get("response_format", {}).get("schema", {})
        if "sentence_en" in schema.get("properties", {}):
            data = {
                "script": "tamil_brahmi",
                "reading_direction": "left to right",
                "signs": [
                    {"x0": -50, "y0": -50, "x1": -10, "y1": -10, "value": "ka", "brahmi": "",
                     "alternatives": [], "certainty": "clear", "visual_evidence": "off-image", "word_index": 0},
                    {"x0": 40, "y0": 20, "x1": 180, "y1": 280, "value": "unknown", "brahmi": "",
                     "alternatives": [], "certainty": "uncertain", "visual_evidence": "damaged", "word_index": 0},
                ],
                "words": [], "sentence_ta": "", "sentence_en": "", "limitations": "",
            }
        else:
            data = {
                "signs": [
                    {"index": 1, "value": "?", "brahmi": "", "alternatives": [], "certainty": "uncertain",
                     "visual_evidence": "damaged"},
                    {"index": 99, "value": "ta", "brahmi": "", "alternatives": [], "certainty": "clear",
                     "visual_evidence": "bad index"},
                ]
            }
        return 200, _interaction_ok(data)

    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        res = rec.recognise(rec.Views(_striped(), np.asarray(_striped().convert("L"))),
                            prov.GeminiProvider(), image_sha256="f" * 64)
    assert len(res["signs"]) == 1
    assert res["signs"][0]["value"] == "" and res["signs"][0]["status"] == "unreadable"
    assert res["unreadable_positions"] == [1]
    assert any("outside the image" in p for p in res["problems"])
    assert any("outside 1..1" in p for p in res["problems"])


@pytest.mark.parametrize(("http_status", "err_msg", "expected_code"), [
    (400, "Invalid argument in request", prov.ErrorCode.INVALID_REQUEST),
    (400, "Unable to process input image", prov.ErrorCode.INVALID_IMAGE),
    (400, "API key not valid. Please pass a valid API key.", prov.ErrorCode.AUTHENTICATION_FAILED),
    (401, "Unauthorized API key", prov.ErrorCode.AUTHENTICATION_FAILED),
    (403, "Caller does not have permission on project", prov.ErrorCode.PROJECT_NOT_AUTHORIZED),
    (403, "Free tier is not available in your country", prov.ErrorCode.FREE_TIER_UNAVAILABLE),
    (404, "models/gemini-3.8-flash is not found", prov.ErrorCode.MODEL_NOT_FOUND),
    (429, "Resource has been exhausted (quota exceeded)", prov.ErrorCode.QUOTA_EXCEEDED),
    (429, "Too many requests per minute, slow down", prov.ErrorCode.RATE_LIMITED),
    (500, "Internal error encountered", prov.ErrorCode.PROVIDER_SERVER_ERROR),
    (503, "Service temporarily unavailable", prov.ErrorCode.PROVIDER_SERVER_ERROR),
])
def test_gemini_http_error_classification_and_no_retries(
    monkeypatch: pytest.MonkeyPatch, http_status: int, err_msg: str, expected_code: prov.ErrorCode,
) -> None:
    secret = "AIza-super-secret-value-123"
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, secret)

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        return http_status, {"error": {"code": http_status, "message": f"{err_msg} ({secret})"}}

    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        with pytest.raises(rec.RecognitionError) as exc_info:
            prov.GeminiProvider().complete("s", "p", [b"\x89PNG\r\n\x1a\n" + b"0" * 16], rec.SCRIPT_SCHEMA)
    assert exc_info.value.code == expected_code
    assert secret not in str(exc_info.value)
    assert len(srv.requests) == 1


def test_gemini_timeout_and_connection_failure_classified_and_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-test")

    def slow_handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        return -1, 2.5

    with _GeminiStandInServer(slow_handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        with pytest.raises(rec.RecognitionError) as exc_to:
            prov.GeminiProvider(timeout=1.0).complete("s", "p", [b"\x89PNG\r\n\x1a\n" + b"0" * 16], rec.SCRIPT_SCHEMA)
    assert exc_to.value.code == prov.ErrorCode.REQUEST_TIMEOUT
    assert len(srv.requests) == 1

    # Closed port -> connection error
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    closed_port = sock.getsockname()[1]
    sock.close()
    monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, f"http://127.0.0.1:{closed_port}")
    with pytest.raises(rec.RecognitionError) as exc_conn:
        prov.GeminiProvider(timeout=10.0).complete("s", "p", [b"\x89PNG\r\n\x1a\n" + b"0" * 16], rec.SCRIPT_SCHEMA)
    assert exc_conn.value.code == prov.ErrorCode.NETWORK_CONNECTION_FAILED


# ---------------------------------------------------------------------------- Diagnostics, billing, UI, integrity


def test_provider_diagnostics_checks_model_and_text_smoke_without_uploading_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(prov.PROVIDER_ENV, "gemini")
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-diag-secret")

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        if method == "GET":
            return 200, {"name": "models/gemini-3.8-flash", "displayName": "Gemini 3.8 Flash"}
        return 200, _interaction_ok({"status": "ok"})

    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        diag = prov.diagnose_provider("gemini", check_model=True, smoke_test=True)
    assert diag["ready"] is True and diag["model_available"] is True
    assert diag["smoke_test"]["ok"] is True
    assert "AIza-diag-secret" not in json.dumps(diag)
    # Smoke test must send text only, never an image block
    post_req = next(r for r in srv.requests if r["method"] == "POST")
    assert all(c["type"] == "text" for c in post_req["body"]["input"][0]["content"])


def test_gemini_cost_tracking_separate_from_anthropic_and_never_assumes_free() -> None:
    assert costs.usage_cost("gemini-3.8-flash", {"input_tokens": 1_000_000, "output_tokens": 1_000_000},
                            provider="gemini") is None
    est = costs.estimate_call("gemini-3.8-flash", [(1000, 500)], 500, 32768, provider="gemini")
    assert est["priced"] is False and est["usd_typical"] is None and est["usd_maximum"] is None
    assert est["cost_status"] == "unknown"
    summary = costs.total([{"provider": "gemini", "model": "gemini-3.8-flash",
                            "usage": {"input_tokens": 100, "output_tokens": 50, "thinking_tokens": 20}}])
    assert summary["usd_estimate"] is None and summary["usage"]["thinking_tokens"] == 20 and summary["request_count"] == 1


def test_word_mapping_categories_preserve_research_integrity() -> None:
    idx = LexicalIndex(
        entries=[{
            "lexical_id": "L1",
            "form": "kaṭa",
            "category": "noun",
            "meaning_en": "debt",
            "meaning_ta": "கடன்",
            "source_id": "Source",
            "locator": "p.1",
            "status": "approved",
        }],
        published=[{
            "id": "P1",
            "reading_as_printed": "sāttaṉ",
            "reference_ids": ["Corpus"],
            "locator": "p.2",
        }],
    )
    res = mp.map_reading(
        "kaṭa sāttaṉ koṉ unknownword",
        vocabulary=[{"form": "koṉ", "meaning_ta": "", "meaning_en": "user-gloss"}],
        index=idx,
        hypotheses={
            "kaṭa": {"meaning_en": "AI-must-not-override-approved"},
            "unknownword": {"meaning_en": "AI-hypothesis", "reason": "guess"},
        },
    )
    by_word = {w["word"]: w for w in res["words"]}
    assert by_word["kaṭa"]["evidence_category"] == mp.CATEGORY_APPROVED and by_word["kaṭa"]["meaning_en"] == "debt"
    assert by_word["sāttaṉ"]["evidence_category"] == mp.CATEGORY_SOURCE_SUPPORTED
    assert by_word["sāttaṉ"]["status"] == mp.UNRESOLVED
    assert by_word["koṉ"]["evidence_category"] == mp.CATEGORY_USER_SUPPLIED
    assert by_word["unknownword"]["evidence_category"] == mp.CATEGORY_MACHINE_GENERATED


def test_ui_displays_gemini_disclosure_requires_confirmation_and_makes_no_startup_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from streamlit import config
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv(mode.ENV, "1")
    monkeypatch.setenv(prov.PROVIDER_ENV, "gemini")
    monkeypatch.setenv(prov.GEMINI_KEY_ENV, "AIza-ui-secret")
    config.set_option("server.address", "127.0.0.1")

    seen: list[str] = []

    def handler(method: str, path: str, req: dict[str, Any]) -> tuple[int, Any]:
        seen.append(path)
        return 200, _interaction_ok({"inscription_present": False, "regions": [], "strokes": "unclear"})

    with _GeminiStandInServer(handler) as srv:
        monkeypatch.setenv(prov.GEMINI_BASE_URL_ENV, srv.base_url)
        at = AppTest.from_file(str(APP / "views" / "image_mode.py"), default_timeout=300).run()
        at.radio(key="im_source").set_value("A research photograph").run()
        assert not at.exception
        assert seen == []  # zero API calls on startup / image load
        md_text = "\n".join(m.value for m in at.markdown)
        assert "Google Gemini" in md_text and "gemini-3.8-flash" in md_text and "READY" in md_text
        assert at.button(key="xp_auto").disabled
        at.checkbox(key="xp_confirm").check().run()
        assert not at.button(key="xp_auto").disabled
        at.button(key="xp_cancel").click().run()
        assert at.button(key="xp_auto").disabled
        assert seen == []
