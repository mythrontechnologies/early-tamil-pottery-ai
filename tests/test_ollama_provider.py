import base64
import json

import pytest

from src.exploratory import providers


def test_ollama_provider_sends_image_bytes_and_parses_schema(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self):
            return json.dumps({"model": "gemma4:e4b", "digest": "sha256:test", "message": {
                "content": '{"status":"UNKNOWN"}'}, "prompt_eval_count": 7, "eval_count": 2}).encode()

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    image = b"\x89PNG\r\n\x1a\nactual-png-bytes"
    result = providers.OllamaProvider().complete("system", "inspect", [image], {
        "type": "object", "properties": {"status": {"type": "string"}}})
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert base64.b64decode(captured["body"]["messages"][1]["images"][0]) == image
    assert captured["body"]["format"]["type"] == "object"
    assert result["data"] == {"status": "UNKNOWN"}
    assert result["request"]["digest"] == "sha256:test"


def test_ollama_endpoint_rejects_non_loopback(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://example.com")
    with pytest.raises(providers.RecognitionError):
        providers.OllamaProvider()


def test_selected_ollama_never_selects_cloud_provider(monkeypatch):
    monkeypatch.setenv("ETPAI_AI_PROVIDER", "ollama")
    assert isinstance(providers.build_provider(), providers.OllamaProvider)
