"""Provider-neutral AI vision abstraction with Google Gemini (primary) and Anthropic (optional).

Gemini is the primary configurable provider (``ETPAI_AI_PROVIDER=gemini``, ``GEMINI_API_KEY``,
``GEMINI_MODEL=gemini-3.8-flash``). Anthropic remains available as an optional provider
(``ETPAI_AI_PROVIDER=anthropic``). Providers never fall back to one another silently, and a missing
or failing credential never triggers a request to the other provider.
"""

from __future__ import annotations

import base64
import importlib.metadata
import json
import os
import re
import time
from enum import StrEnum
from typing import Any, Protocol

PROVIDER_ENV = "ETPAI_AI_PROVIDER"
DEFAULT_PROVIDER = "gemini"
SUPPORTED_PROVIDERS = ("gemini", "anthropic", "ollama")

OLLAMA_BASE_URL_ENV = "OLLAMA_BASE_URL"
OLLAMA_MODEL_ENV = "OLLAMA_MODEL"
OLLAMA_TIMEOUT_ENV = "OLLAMA_TIMEOUT"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:e4b"

GEMINI_KEY_ENV = "GEMINI_API_KEY"
GOOGLE_KEY_ENV = "GOOGLE_API_KEY"
GEMINI_MODEL_ENV = "GEMINI_MODEL"
GEMINI_TIMEOUT_ENV = "GEMINI_TIMEOUT"
GEMINI_BASE_URL_ENV = "GEMINI_BASE_URL"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
GEMINI_DEFAULT_TIMEOUT_S = 180.0
GEMINI_MAX_TOKENS = 32768
GEMINI_MAX_INLINE_BYTES = 18_000_000

KEY_ENV = "ANTHROPIC_API_KEY"
TOKEN_ENV = "ANTHROPIC_AUTH_TOKEN"
MODEL_ENV = "ETPAI_VISION_MODEL"
TIMEOUT_ENV = "ETPAI_VISION_TIMEOUT"
FALLBACK_ENV = "ETPAI_VISION_FALLBACK"
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_TIMEOUT_S = 600.0
EFFORT = "high"
MAX_TOKENS = 64000

#: Gemini models deprecated or retired in the Gemini Developer API; never silently substituted.
DEPRECATED_GEMINI_MODELS = frozenset({
    "gemini-pro",
    "gemini-pro-vision",
    "gemini-1.0-pro",
    "gemini-1.5-pro",
    "gemini-1.5-pro-latest",
    "gemini-1.5-flash",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash-8b",
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-lite-001",
    "gemini-2.0-flash-lite-preview",
    "gemini-2.0-flash-lite-preview-02-05",
    "gemini-2.5-flash",
    "gemini-2.5-flash-preview-05-20",
    "gemini-2.5-flash-preview-09-2025",
    "gemini-2.5-flash-lite-preview-09-2025",
    "gemini-2.5-pro",
    "gemini-2.5-pro-preview-03-25",
    "gemini-2.5-pro-preview-05-06",
    "gemini-2.5-pro-preview-06-05",
})

_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,127}$")


class ErrorCode(StrEnum):
    API_KEY_MISSING = "API_KEY_MISSING"
    AUTHENTICATION_FAILED = "AUTHENTICATION_FAILED"
    PROJECT_NOT_AUTHORIZED = "PROJECT_NOT_AUTHORIZED"
    FREE_TIER_UNAVAILABLE = "FREE_TIER_UNAVAILABLE"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    RATE_LIMITED = "RATE_LIMITED"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    INVALID_IMAGE = "INVALID_IMAGE"
    IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
    INVALID_REQUEST = "INVALID_REQUEST"
    CONTENT_REFUSED = "CONTENT_REFUSED"
    NETWORK_CONNECTION_FAILED = "NETWORK_CONNECTION_FAILED"
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"
    PROVIDER_SERVER_ERROR = "PROVIDER_SERVER_ERROR"
    MALFORMED_MODEL_RESPONSE = "MALFORMED_MODEL_RESPONSE"


class RecognitionError(RuntimeError):
    """No result (with a classified error code and safe next action). Never replaced by a made-up one."""

    def __init__(
        self,
        message: str,
        *,
        code: str = ErrorCode.INVALID_REQUEST,
        next_action: str = "",
        provider: str = "",
        http_status: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = str(code)
        self.next_action = next_action
        self.provider = provider
        self.http_status = http_status
        self.retryable = retryable


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        """``{"data": <object matching schema>, "model": <served model>, "usage": {...}}`` (+ optional "request")."""
        ...


def _redact_secrets(text: str, *extra: str | None) -> str:
    """Scrub any API keys or auth tokens from error strings before displaying or logging."""
    out = text
    candidates = [
        *extra,
        os.environ.get(GEMINI_KEY_ENV),
        os.environ.get(GOOGLE_KEY_ENV),
        os.environ.get(KEY_ENV),
        os.environ.get(TOKEN_ENV),
    ]
    for secret in candidates:
        s = (secret or "").strip()
        if len(s) >= 6:
            out = out.replace(s, "[REDACTED]")
    out = re.sub(r"(?i)(x-goog-api-key|x-api-key|authorization)\s*[:=]\s*['\"]?[^\s,'\";]+", r"\1=[REDACTED]", out)
    return out


def detect_image_mime(blob: bytes) -> str:
    """Identify supported raster image MIME type from header bytes, or raise INVALID_IMAGE."""
    if not blob:
        raise RecognitionError(
            "the image buffer is empty",
            code=ErrorCode.INVALID_IMAGE,
            next_action="Re-select the photograph or crop a valid region before running recognition.",
        )
    if blob[:4] == b"\x89PNG":
        return "image/png"
    if blob[:2] == b"\xff\xd8":
        return "image/jpeg"
    if blob[:4] == b"RIFF" and blob[8:12] == b"WEBP":
        return "image/webp"
    if blob[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if blob[:2] == b"BM":
        return "image/bmp"
    if blob[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    raise RecognitionError(
        "the image bytes are not a supported format (PNG, JPEG, WebP, GIF, BMP or TIFF)",
        code=ErrorCode.INVALID_IMAGE,
        next_action="Provide a valid raster image.",
    )


def selected_provider_name() -> str:
    raw = os.environ.get(PROVIDER_ENV)
    if raw is None or not raw.strip():
        return DEFAULT_PROVIDER
    return raw.strip().lower()


def provider_display_name(name: str | None = None) -> str:
    p = (name or selected_provider_name()).lower()
    if p == "gemini":
        return "Google Gemini"
    if p == "anthropic":
        return "Anthropic"
    if p == "ollama":
        return "Ollama (local)"
    return p


def _normalize_gemini_model(raw: str | None) -> str:
    model = (raw or "").strip()
    if model.startswith("models/"):
        model = model[len("models/"):]
    return model


def configured_model_id(provider: str | None = None) -> str:
    p = (provider or selected_provider_name()).lower()
    if p == "gemini":
        if GEMINI_MODEL_ENV in os.environ:
            return _normalize_gemini_model(os.environ.get(GEMINI_MODEL_ENV))
        return DEFAULT_GEMINI_MODEL
    if p == "anthropic":
        if MODEL_ENV in os.environ:
            return (os.environ.get(MODEL_ENV) or "").strip()
        return DEFAULT_MODEL
    if p == "ollama":
        return (os.environ.get(OLLAMA_MODEL_ENV) or DEFAULT_OLLAMA_MODEL).strip()
    return ""


def validate_gemini_model(model: str) -> str:
    """Return an empty string if ``model`` is acceptable, or a clear configuration error."""
    if not model:
        return f"{GEMINI_MODEL_ENV} is set to an empty value; set a supported Gemini model such as {DEFAULT_GEMINI_MODEL!r}"
    if not _MODEL_ID_RE.match(model):
        return f"{GEMINI_MODEL_ENV} value {model!r} is not a valid Gemini model identifier"
    if not model.startswith("gemini-"):
        return f"model {model!r} is not a Gemini model ID (expected 'gemini-...')"
    if model in DEPRECATED_GEMINI_MODELS:
        return (f"model {model!r} is deprecated or retired in the Gemini API; set {GEMINI_MODEL_ENV} to a current "
                f"model such as {DEFAULT_GEMINI_MODEL!r}")
    return ""


def provider_warnings(provider: str | None = None) -> list[str]:
    """Non-fatal environment warnings (e.g. conflicting GOOGLE_API_KEY)."""
    p = (provider or selected_provider_name()).lower()
    warnings: list[str] = []
    if p == "gemini":
        gem = (os.environ.get(GEMINI_KEY_ENV) or "").strip()
        goog = (os.environ.get(GOOGLE_KEY_ENV) or "").strip()
        if gem and goog and gem != goog:
            warnings.append(
                f"Both {GEMINI_KEY_ENV} and {GOOGLE_KEY_ENV} are set with different values; "
                f"{GEMINI_KEY_ENV} is passed explicitly so {GOOGLE_KEY_ENV} cannot override it."
            )
        elif gem and goog:
            warnings.append(
                f"Both {GEMINI_KEY_ENV} and {GOOGLE_KEY_ENV} are set; {GEMINI_KEY_ENV} is passed explicitly."
            )
    return warnings


def credentials_source(provider: str | None = None) -> tuple[str | None, str]:
    """Return ``(credential_kind, problem)`` without ever returning a secret value."""
    p = (provider or selected_provider_name()).lower()
    if p == "gemini":
        gem = (os.environ.get(GEMINI_KEY_ENV) or "").strip()
        goog = (os.environ.get(GOOGLE_KEY_ENV) or "").strip()
        if gem:
            return GEMINI_KEY_ENV, ""
        if goog:
            return None, (
                f"{GEMINI_KEY_ENV} is not set ({GOOGLE_KEY_ENV} is present, but this application requires "
                f"{GEMINI_KEY_ENV} explicitly to avoid SDK key-precedence ambiguity)"
            )
        return None, ""
    if p == "anthropic":
        if os.environ.get(KEY_ENV):
            return KEY_ENV, ""
        if os.environ.get(TOKEN_ENV):
            return TOKEN_ENV, ""
        try:
            from anthropic.lib.credentials import default_credentials
        except ImportError:
            return None, ""
        try:
            found = default_credentials()
        except Exception as exc:  # noqa: BLE001 - a broken configuration is reported, never raised into the page
            return None, f"the Anthropic sign-in configuration cannot be used: {_redact_secrets(str(exc))[:300]}"
        if found is None:
            return None, ""
        kind = type(getattr(found, "provider", found)).__name__.lower()
        return ("federation" if "workload" in kind else "profile"), ""
    if p == "ollama":
        return None, ""
    return None, f"unknown AI provider {p!r} in {PROVIDER_ENV}; expected 'gemini', 'anthropic' or 'ollama'"


def sdk_version(provider: str | None = None) -> str | None:
    p = (provider or selected_provider_name()).lower()
    dist = "google-genai" if p == "gemini" else "anthropic" if p == "anthropic" else ""
    if not dist:
        return None
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def unavailable_reason(provider: str | None = None) -> str:
    """Why automatic recognition cannot run for the selected provider; empty when ready."""
    p = (provider or selected_provider_name()).lower()
    if p == "ollama":
        return ollama_unavailable_reason()
    if p not in SUPPORTED_PROVIDERS:
        return (f"unknown AI provider {p!r} in {PROVIDER_ENV}; set {PROVIDER_ENV}=gemini "
                f"(or 'anthropic' or 'ollama' if explicitly desired)")
    if p == "gemini":
        try:
            from google import genai  # noqa: F401
        except ImportError:
            return "the 'google-genai' package is not installed (pip install google-genai)"
        model_problem = validate_gemini_model(configured_model_id("gemini"))
        if model_problem:
            return model_problem
        source, problem = credentials_source("gemini")
        if source is None:
            return problem or (
                f"no Gemini API key: the environment variable {GEMINI_KEY_ENV} is not set in the shell "
                "that started the application"
            )
        return ""
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return "the 'anthropic' package is not installed (pip install anthropic)"
    model = configured_model_id("anthropic")
    if not model:
        return f"{MODEL_ENV} is set to an empty value"
    source, problem = credentials_source("anthropic")
    if source is None:
        return problem or (
            f"no Anthropic credentials: the environment variable {KEY_ENV} is not set in the shell "
            "that started the application, and no 'ant auth login' sign-in was found"
        )
    return ""


def _classify_gemini_http(status_code: int | None, msg: str, model: str) -> tuple[str, str, str]:
    """Return ``(ErrorCode, safe_message, next_action)`` for a Gemini HTTP/API error."""
    low = msg.lower()
    if status_code == 401 or "api_key_invalid" in low or "api key not valid" in low or "unauthenticated" in low:
        return (
            ErrorCode.AUTHENTICATION_FAILED,
            "the Gemini API rejected the API key (authentication failed). Not retried.",
            f"Check {GEMINI_KEY_ENV} in your PowerShell session, ensure it is active in Google AI Studio, and restart.",
        )
    if status_code == 403:
        if any(tok in low for tok in ("free tier", "free_tier", "freetier")):
            return (
                ErrorCode.FREE_TIER_UNAVAILABLE,
                "the Gemini API free tier is unavailable for this account, region or model (HTTP 403). Not retried.",
                "Verify free-tier eligibility in Google AI Studio or link a billed project if appropriate.",
            )
        return (
            ErrorCode.PROJECT_NOT_AUTHORIZED,
            f"the API key or project is not authorized to use model {model!r} (HTTP 403). Not retried.",
            "Check project permissions, billing/tier status, and Generative Language API enablement in Google AI Studio.",
        )
    if status_code == 404:
        return (
            ErrorCode.MODEL_NOT_FOUND,
            f"Gemini model {model!r} was not found or is unavailable for this API key (HTTP 404). Not retried.",
            f"Verify {GEMINI_MODEL_ENV} (e.g. {DEFAULT_GEMINI_MODEL!r}) via provider diagnostics.",
        )
    if status_code == 429:
        if any(tok in low for tok in ("quota", "exhausted", "resource_exhausted", "limit: 0", "daily", "billing")):
            return (
                ErrorCode.QUOTA_EXCEEDED,
                "Gemini API quota exceeded or unavailable for this project/tier (HTTP 429). Not retried.",
                "Check your Google AI Studio quota/tier limits; do not retry until quota resets or billing is configured.",
            )
        return (
            ErrorCode.RATE_LIMITED,
            "Gemini API rate limit reached (HTTP 429). Not retried automatically.",
            "Wait briefly before sending another request.",
        )
    if status_code in (400, 422):
        if any(tok in low for tok in ("free tier", "free_tier")):
            return (
                ErrorCode.FREE_TIER_UNAVAILABLE,
                "the Gemini API free tier is not available for this request (HTTP 400). Not retried.",
                "Verify account eligibility in Google AI Studio.",
            )
        if any(tok in low for tok in ("too large", "payload", "exceeds", "size limit")):
            return (
                ErrorCode.IMAGE_TOO_LARGE,
                "the image or request payload exceeded Gemini API size limits (HTTP 400). Not retried.",
                "Select a smaller inscription region before retrying.",
            )
        if any(tok in low for tok in ("image", "mime", "unable to process input image", "corrupt")):
            return (
                ErrorCode.INVALID_IMAGE,
                "the Gemini API could not process the submitted image (HTTP 400). Not retried.",
                "Verify the image format and try a different region or image.",
            )
        return (
            ErrorCode.INVALID_REQUEST,
            f"the Gemini API rejected the request (HTTP {status_code}): {msg[:240]}",
            "Check the configured model and request parameters.",
        )
    if status_code is not None and 500 <= status_code < 600:
        return (
            ErrorCode.PROVIDER_SERVER_ERROR,
            f"the Gemini API service returned a server error (HTTP {status_code}). Not retried automatically.",
            "Wait and retry manually; check Google AI status if the error persists.",
        )
    return (
        ErrorCode.INVALID_REQUEST,
        f"the Gemini API returned an error (HTTP {status_code}): {msg[:240]}",
        "Inspect diagnostics or try again later.",
    )


def _extract_gemini_error(exc: Exception, *, model: str, secret: str | None) -> RecognitionError:
    """Translate any google-genai / httpx exception into a classified RecognitionError without leaking secrets."""
    import httpx

    try:
        import httpx2
        timeout_types: tuple[type[BaseException], ...] = (httpx.TimeoutException, httpx2.TimeoutException, TimeoutError)
        http_types: tuple[type[BaseException], ...] = (httpx.HTTPError, httpx2.HTTPError, OSError)
    except ImportError:
        timeout_types = (httpx.TimeoutException, TimeoutError)
        http_types = (httpx.HTTPError, OSError)

    from google.genai import _interactions_errors, errors

    raw_msg = _redact_secrets(str(exc), secret)

    if isinstance(exc, (_interactions_errors.APITimeoutError, *timeout_types)):
        return RecognitionError(
            f"Gemini request timed out ({raw_msg[:180] or 'no answer within timeout'}). Not automatically resubmitted.",
            code=ErrorCode.REQUEST_TIMEOUT,
            next_action=f"Check connectivity or raise {GEMINI_TIMEOUT_ENV}, then retry manually if appropriate.",
            provider="gemini",
        )
    if isinstance(exc, _interactions_errors.APIConnectionError):
        return RecognitionError(
            "could not connect to the Gemini API (network connection failed). Not retried.",
            code=ErrorCode.NETWORK_CONNECTION_FAILED,
            next_action="Check internet connectivity, DNS, proxy or firewall settings.",
            provider="gemini",
        )
    if isinstance(exc, _interactions_errors.APIResponseValidationError):
        return RecognitionError(
            "the Gemini API returned a response that failed SDK validation.",
            code=ErrorCode.MALFORMED_MODEL_RESPONSE,
            next_action="Retry manually or inspect diagnostics.",
            provider="gemini",
            http_status=getattr(exc, "status_code", None),
        )
    if isinstance(exc, _interactions_errors.APIStatusError):
        status = getattr(exc, "status_code", None)
        body_msg = _redact_secrets(str(getattr(exc, "body", "") or getattr(exc, "message", "") or raw_msg), secret)
        code, safe_msg, action = _classify_gemini_http(status, body_msg, model)
        return RecognitionError(safe_msg, code=code, next_action=action, provider="gemini", http_status=status)
    if isinstance(exc, errors.APIError):
        status = getattr(exc, "code", None)
        body_msg = _redact_secrets(str(getattr(exc, "message", "") or raw_msg), secret)
        code, safe_msg, action = _classify_gemini_http(status, body_msg, model)
        return RecognitionError(safe_msg, code=code, next_action=action, provider="gemini", http_status=status)
    if isinstance(exc, http_types):
        return RecognitionError(
            f"network error reaching the Gemini API: {raw_msg[:180]}",
            code=ErrorCode.NETWORK_CONNECTION_FAILED,
            next_action="Check internet connectivity, DNS, proxy or firewall settings.",
            provider="gemini",
        )
    return RecognitionError(
        f"Gemini request failed: {raw_msg[:240]}",
        code=ErrorCode.INVALID_REQUEST,
        next_action="Run provider diagnostics to verify configuration.",
        provider="gemini",
    )


def _gemini_usage(usage_obj: Any) -> dict[str, int]:
    """Extract normalized usage metadata from an Interactions API Usage object (or generate_content usage)."""
    if usage_obj is None:
        return {}
    out: dict[str, int] = {}
    inp = getattr(usage_obj, "total_input_tokens", None)
    if inp is None:
        inp = getattr(usage_obj, "initial_input_tokens", None)
    if inp is None:
        inp = getattr(usage_obj, "prompt_token_count", None)
    out_tok = getattr(usage_obj, "total_output_tokens", None)
    if out_tok is None:
        out_tok = getattr(usage_obj, "candidates_token_count", None)
    thought = getattr(usage_obj, "total_thought_tokens", None)
    if thought is None:
        thought = getattr(usage_obj, "thoughts_token_count", None)
    cached = getattr(usage_obj, "total_cached_tokens", None)
    if cached is None:
        cached = getattr(usage_obj, "cached_content_token_count", None)
    total = getattr(usage_obj, "total_tokens", None)
    if total is None:
        total = getattr(usage_obj, "total_token_count", None)
    if inp is not None:
        out["input_tokens"] = int(inp)
    if out_tok is not None:
        out["output_tokens"] = int(out_tok)
    if thought is not None:
        out["thinking_tokens"] = int(thought)
    if cached:
        out["cached_tokens"] = int(cached)
    if total is not None:
        out["total_tokens"] = int(total)
    return out


class GeminiProvider:
    """Google Gemini Developer API provider using ``google-genai`` Interactions API."""

    name = "gemini"
    display_name = "Google Gemini"

    def __init__(
        self,
        model: str | None = None,
        *,
        timeout: float | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        resolved_model = _normalize_gemini_model(model) if model is not None else configured_model_id("gemini")
        self.model = resolved_model or DEFAULT_GEMINI_MODEL
        self._explicit_model = resolved_model
        raw_timeout = os.environ.get(GEMINI_TIMEOUT_ENV) or os.environ.get(TIMEOUT_ENV)
        self.timeout = float(timeout) if timeout is not None else float(raw_timeout or GEMINI_DEFAULT_TIMEOUT_S)
        self._api_key = api_key.strip() if api_key is not None else None
        self._base_url = base_url if base_url is not None else (os.environ.get(GEMINI_BASE_URL_ENV) or "").strip() or None

    def _resolve_key(self) -> str:
        key = self._api_key if self._api_key is not None else (os.environ.get(GEMINI_KEY_ENV) or "").strip()
        if not key:
            goog = (os.environ.get(GOOGLE_KEY_ENV) or "").strip()
            msg = (f"{GEMINI_KEY_ENV} is not set"
                   + (f" ({GOOGLE_KEY_ENV} is ignored to avoid ambiguity)" if goog else ""))
            raise RecognitionError(
                msg,
                code=ErrorCode.API_KEY_MISSING,
                next_action=f"Set {GEMINI_KEY_ENV} in your PowerShell session and restart.",
                provider="gemini",
            )
        return key

    def _build_client(self, key: str) -> Any:
        from google import genai

        # Disable automatic SDK retries so 401/403/404/429 and ambiguous network errors are never silently retried.
        http_options: dict[str, Any] = {
            "timeout": max(1000, int(self.timeout * 1000)),
            "retry_options": {"attempts": 1},
        }
        if self._base_url:
            http_options["base_url"] = self._base_url
        # Pass api_key explicitly so GOOGLE_API_KEY in the environment can never take precedence.
        return genai.Client(api_key=key, http_options=http_options)  # type: ignore[arg-type]

    def _validate_ready(self) -> tuple[str, Any]:
        problem = validate_gemini_model(self._explicit_model)
        if problem:
            raise RecognitionError(
                problem,
                code=ErrorCode.MODEL_NOT_FOUND,
                next_action=f"Set {GEMINI_MODEL_ENV} to a valid non-deprecated Gemini model such as {DEFAULT_GEMINI_MODEL!r}.",
                provider="gemini",
            )
        key = self._resolve_key()
        return key, self._build_client(key)

    def check_model_availability(self) -> dict[str, Any]:
        """Metadata GET for the configured model (no image uploaded, no inference)."""
        key, client = self._validate_ready()
        try:
            info = client.models.get(model=self.model)
        except Exception as exc:
            raise _extract_gemini_error(exc, model=self.model, secret=key) from exc
        return {
            "available": True,
            "model": getattr(info, "name", None) or self.model,
            "display_name": getattr(info, "display_name", None) or self.model,
        }

    def smoke_test(self) -> dict[str, Any]:
        """Minimal user-initiated text-only diagnostic call (no image uploaded)."""
        key, client = self._validate_ready()
        schema = {
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
            "additionalProperties": False,
        }
        started = time.monotonic()
        try:
            interaction = client.interactions.create(
                model=self.model,
                input=[{"type": "text", "text": 'Reply with JSON {"status": "ok"}.'}],
                response_format={"type": "text", "mime_type": "application/json", "schema": schema},
                generation_config={"max_output_tokens": 128},
                store=False,
                automatic_continuation=False,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise _extract_gemini_error(exc, model=self.model, secret=key) from exc
        self._check_interaction_status(interaction)
        return {
            "ok": True,
            "provider": self.name,
            "model_requested": self.model,
            "model_served": getattr(interaction, "model", None) or self.model,
            "interaction_id": getattr(interaction, "id", None),
            "usage": _gemini_usage(getattr(interaction, "usage", None)),
            "elapsed_s": round(time.monotonic() - started, 2),
        }

    def _check_interaction_status(self, interaction: Any) -> str:
        status = str(getattr(interaction, "status", "") or "")
        errors_list = getattr(interaction, "errors", None) or []
        err_text = "; ".join(
            f"{getattr(er, 'code', '')}: {getattr(er, 'message', '')}".strip(": ")
            for er in errors_list
        )
        low_err = err_text.lower()
        if status == "failed":
            if any(tok in low_err for tok in ("safety", "refus", "blocked", "prohibited", "policy")):
                raise RecognitionError(
                    "the Gemini model declined to answer (safety/policy filter). The request is not re-sent.",
                    code=ErrorCode.CONTENT_REFUSED,
                    next_action="Inspect the selected region and try a clearer crop.",
                    provider="gemini",
                )
            raise RecognitionError(
                f"the Gemini interaction failed{(': ' + err_text[:200]) if err_text else ''}.",
                code=ErrorCode.PROVIDER_SERVER_ERROR,
                next_action="Retry manually or check provider diagnostics.",
                provider="gemini",
            )
        if status in ("incomplete", "requires_continuation", "budget_exceeded", "cancelled"):
            raise RecognitionError(
                f"the Gemini response was cut off or incomplete (status: {status}).",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                next_action="Select a smaller inscription region and try again.",
                provider="gemini",
            )
        if status and status != "completed":
            raise RecognitionError(
                f"the Gemini model did not complete its answer (status: {status}).",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                next_action="Try again or check provider diagnostics.",
                provider="gemini",
            )
        text = (getattr(interaction, "output_text", None) or "").strip()
        if not text:
            if any(tok in low_err for tok in ("safety", "refus", "blocked", "prohibited")):
                raise RecognitionError(
                    "the Gemini model declined to produce output (safety/policy filter).",
                    code=ErrorCode.CONTENT_REFUSED,
                    next_action="Select a different region and retry manually.",
                    provider="gemini",
                )
            raise RecognitionError(
                "the Gemini model returned an empty response.",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                next_action="Try again or select a clearer region.",
                provider="gemini",
            )
        return text

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        key, client = self._validate_ready()
        if not images:
            raise RecognitionError(
                "no image was provided to Gemini recognition",
                code=ErrorCode.INVALID_IMAGE,
                next_action="Select an inscription photograph or region first.",
                provider="gemini",
            )
        input_items: list[dict[str, Any]] = []
        total_raw_bytes = 0
        for n, b in enumerate(images, 1):
            mime = detect_image_mime(b)
            total_raw_bytes += len(b)
            if len(images) > 1:
                input_items.append({"type": "text", "text": f"Image {n}:"})
            input_items.append({
                "type": "image",
                "data": base64.standard_b64encode(b).decode("ascii"),
                "mime_type": mime,
            })
        if total_raw_bytes * 4 // 3 > GEMINI_MAX_INLINE_BYTES:
            raise RecognitionError(
                "the combined encoded images exceed the inline Gemini request size limit.",
                code=ErrorCode.IMAGE_TOO_LARGE,
                next_action="Select a smaller inscription region before sending.",
                provider="gemini",
            )
        input_items.append({"type": "text", "text": prompt})
        started = time.monotonic()
        try:
            interaction = client.interactions.create(
                model=self.model,
                system_instruction=system,
                input=input_items,
                response_format={"type": "text", "mime_type": "application/json", "schema": schema},
                generation_config={"max_output_tokens": GEMINI_MAX_TOKENS},
                store=False,
                automatic_continuation=False,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise _extract_gemini_error(exc, model=self.model, secret=key) from exc

        text = self._check_interaction_status(interaction)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RecognitionError(
                "the Gemini model's answer was not valid JSON matching the requested structure.",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                next_action="Retry manually; malformed outputs are never treated as readings.",
                provider="gemini",
            ) from exc

        served_model = getattr(interaction, "model", None) or self.model
        usage = _gemini_usage(getattr(interaction, "usage", None))
        service_tier = getattr(interaction, "service_tier", None)
        request = {
            "request_id": getattr(interaction, "id", None),
            "api": "interactions",
            "store": False,
            "stop_reason": getattr(interaction, "status", None),
            "model_requested": self.model,
            "model_served": served_model,
            "service_tier": str(service_tier) if service_tier is not None else None,
            "fallback_used": False,
            "elapsed_s": round(time.monotonic() - started, 2),
            "images": len(images),
            "image_bytes": total_raw_bytes,
            "max_tokens": GEMINI_MAX_TOKENS,
        }
        return {"data": data, "model": served_model, "usage": usage, "request": request}


def _anthropic_usage(u: Any) -> dict[str, int]:
    out = {"input_tokens": int(u.input_tokens), "output_tokens": int(u.output_tokens)}
    for k in ("cache_creation_input_tokens", "cache_read_input_tokens"):
        v = getattr(u, k, None)
        if v:
            out[k] = int(v)
    return out


class AnthropicProvider:
    """Optional Anthropic Claude vision provider (when ``ETPAI_AI_PROVIDER=anthropic``)."""

    name = "anthropic"
    display_name = "Anthropic"

    def __init__(self, model: str | None = None, *, timeout: float | None = None) -> None:
        self.model = model or os.environ.get(MODEL_ENV) or DEFAULT_MODEL
        self.timeout = timeout or float(os.environ.get(TIMEOUT_ENV) or DEFAULT_TIMEOUT_S)
        self.fallback = os.environ.get(FALLBACK_ENV, "").strip().lower() == "default"

    def smoke_test(self) -> dict[str, Any]:
        import anthropic

        started = time.monotonic()
        try:
            client = anthropic.Anthropic(timeout=self.timeout, max_retries=0)
            msg = client.messages.create(
                model=self.model,
                max_tokens=64,
                messages=[{"role": "user", "content": 'Reply with JSON {"status":"ok"}.'}],
            )
        except Exception as exc:
            raise _classify_anthropic_error(exc, self.model, self.timeout) from exc
        return {
            "ok": True,
            "provider": self.name,
            "model_requested": self.model,
            "model_served": msg.model,
            "usage": _anthropic_usage(msg.usage),
            "elapsed_s": round(time.monotonic() - started, 2),
        }

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        import anthropic

        content: list[dict[str, Any]] = []
        for n, b in enumerate(images, 1):
            mime = detect_image_mime(b)
            if len(images) > 1:
                content.append({"type": "text", "text": f"Image {n}:"})
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg" if mime == "image/jpeg" else "image/png",
                    "data": base64.standard_b64encode(b).decode("ascii"),
                },
                "transformations": {"oversized_image": "error"},
            })
        content.append({"type": "text", "text": prompt})
        messages: Any = [{"role": "user", "content": content}]
        extra: dict[str, Any] = (
            {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"} if self.fallback else {}
        )
        output_config: Any = {"effort": EFFORT, "format": {"type": "json_schema", "schema": schema}}
        started = time.monotonic()
        try:
            client = anthropic.Anthropic(timeout=self.timeout, max_retries=2)
            with client.beta.messages.stream(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=system,
                messages=messages,
                output_config=output_config,
                **extra,
            ) as stream:
                msg = stream.get_final_message()
        except Exception as exc:
            raise _classify_anthropic_error(exc, self.model, self.timeout) from exc
        fallback_used = any(getattr(b, "type", "") == "fallback" for b in msg.content) or any(
            getattr(i, "type", "") == "fallback_message" for i in (getattr(msg.usage, "iterations", None) or [])
        )
        request = {
            "request_id": getattr(msg, "_request_id", None),
            "stop_reason": msg.stop_reason,
            "model_requested": self.model,
            "model_served": msg.model,
            "fallback_used": fallback_used,
            "elapsed_s": round(time.monotonic() - started, 2),
            "images": len(images),
            "image_bytes": sum(len(b) for b in images),
            "effort": EFFORT,
            "max_tokens": MAX_TOKENS,
        }
        if msg.stop_reason == "refusal":
            details = getattr(msg, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise RecognitionError(
                "the model declined to answer (safety classifier"
                + (f", category {category}" if category else "")
                + "). The request is not re-sent to another model",
                code=ErrorCode.CONTENT_REFUSED,
                provider="anthropic",
            )
        if msg.stop_reason == "max_tokens":
            raise RecognitionError(
                f"the answer was cut off at the {MAX_TOKENS}-token limit; select a smaller region",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                provider="anthropic",
            )
        if msg.stop_reason != "end_turn":
            raise RecognitionError(
                f"the model did not finish its answer (stop reason: {msg.stop_reason})",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                provider="anthropic",
            )
        text = "".join(b.text for b in msg.content if b.type == "text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RecognitionError(
                "the model's answer was not the requested structure",
                code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                provider="anthropic",
            ) from exc
        return {"data": data, "model": msg.model, "usage": _anthropic_usage(msg.usage), "request": request}


def _classify_anthropic_error(exc: Exception, model: str, timeout: float) -> RecognitionError:
    import anthropic

    if isinstance(exc, anthropic.AuthenticationError):
        return RecognitionError(
            "the API rejected the credentials (HTTP 401): set a valid key in the shell that "
            "starts the application, or sign in again, then restart it. Not retried",
            code=ErrorCode.AUTHENTICATION_FAILED,
            next_action=f"Check {KEY_ENV} or switch {PROVIDER_ENV}=gemini with {GEMINI_KEY_ENV}.",
            provider="anthropic",
            http_status=401,
        )
    if isinstance(exc, anthropic.PermissionDeniedError):
        return RecognitionError(
            f"the credentials may not use this model or feature (HTTP 403): {_redact_secrets(exc.message)}",
            code=ErrorCode.PROJECT_NOT_AUTHORIZED,
            provider="anthropic",
            http_status=403,
        )
    if isinstance(exc, anthropic.NotFoundError):
        return RecognitionError(
            f"model {model!r} was not found for these credentials (HTTP 404)",
            code=ErrorCode.MODEL_NOT_FOUND,
            provider="anthropic",
            http_status=404,
        )
    if isinstance(exc, anthropic.RateLimitError):
        return RecognitionError(
            "rate limited (HTTP 429) after the SDK's retries; try again later",
            code=ErrorCode.RATE_LIMITED,
            provider="anthropic",
            http_status=429,
        )
    if isinstance(exc, anthropic.BadRequestError):
        if "credit balance" in str(exc.message).lower():
            return RecognitionError(
                "the API account has insufficient credit (HTTP 400); add credit in the Claude Console. Not retried",
                code=ErrorCode.QUOTA_EXCEEDED,
                provider="anthropic",
                http_status=400,
            )
        return RecognitionError(
            f"the API refused the request (HTTP 400): {_redact_secrets(exc.message)}",
            code=ErrorCode.INVALID_REQUEST,
            provider="anthropic",
            http_status=400,
        )
    if isinstance(exc, anthropic.APIStatusError):
        code = ErrorCode.PROVIDER_SERVER_ERROR if exc.status_code >= 500 else ErrorCode.INVALID_REQUEST
        return RecognitionError(
            f"the API returned an error (HTTP {exc.status_code}): {_redact_secrets(exc.message)}",
            code=code,
            provider="anthropic",
            http_status=exc.status_code,
        )
    if isinstance(exc, anthropic.APITimeoutError):
        return RecognitionError(
            f"no answer within {timeout:.0f} s (after retries); try again or set {TIMEOUT_ENV}",
            code=ErrorCode.REQUEST_TIMEOUT,
            provider="anthropic",
        )
    if isinstance(exc, anthropic.APIConnectionError):
        return RecognitionError(
            "the API could not be reached; check the network",
            code=ErrorCode.NETWORK_CONNECTION_FAILED,
            provider="anthropic",
        )
    return RecognitionError(
        f"Anthropic request failed: {_redact_secrets(str(exc))[:240]}",
        code=ErrorCode.INVALID_REQUEST,
        provider="anthropic",
    )


def _ollama_url() -> str:
    from urllib.parse import urlsplit

    value = (os.environ.get(OLLAMA_BASE_URL_ENV) or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    parsed = urlsplit(value)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.path:
        raise RecognitionError(
            f"{OLLAMA_BASE_URL_ENV} must be a local HTTP endpoint (default {DEFAULT_OLLAMA_BASE_URL})",
            code=ErrorCode.INVALID_REQUEST, provider="ollama",
        )
    return value


def _ollama_json(path: str, payload: dict[str, Any] | None = None, *, timeout: float = 5.0) -> dict[str, Any]:
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    url = _ollama_url() + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    try:
        with urlopen(req, timeout=timeout) as response:
            parsed = json.loads(response.read())
    except TimeoutError as exc:
        raise RecognitionError("Ollama request timed out.", code=ErrorCode.REQUEST_TIMEOUT,
                               next_action="Check the local Ollama server or increase OLLAMA_TIMEOUT.",
                               provider="ollama", retryable=True) from exc
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        code = ErrorCode.MODEL_NOT_FOUND if exc.code == 404 else ErrorCode.PROVIDER_SERVER_ERROR
        raise RecognitionError(f"Ollama returned HTTP {exc.code}: {body}", code=code,
                               next_action="Check Ollama server logs and the configured model.",
                               provider="ollama", http_status=exc.code) from exc
    except (URLError, OSError) as exc:
        raise RecognitionError("Ollama local server is unavailable.", code=ErrorCode.NETWORK_CONNECTION_FAILED,
                               next_action="Start Ollama and verify its local API at 127.0.0.1:11434.",
                               provider="ollama", retryable=True) from exc
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RecognitionError("Ollama returned malformed JSON.", code=ErrorCode.MALFORMED_MODEL_RESPONSE,
                               provider="ollama") from exc
    if not isinstance(parsed, dict):
        raise RecognitionError("Ollama returned an invalid response structure.",
                               code=ErrorCode.MALFORMED_MODEL_RESPONSE, provider="ollama")
    return parsed


def ollama_unavailable_reason() -> str:
    model = configured_model_id("ollama")
    if not model:
        return f"{OLLAMA_MODEL_ENV} is empty"
    try:
        tags = _ollama_json("/api/tags")
        models = tags.get("models", [])
        match = next((m for m in models if m.get("name") == model or m.get("model") == model), None)
        if match is None:
            return f"Ollama is available but model {model!r} is not installed"
        info = _ollama_json("/api/show", {"model": model})
        capabilities = info.get("capabilities", [])
        if "vision" not in capabilities:
            return f"Ollama model {model!r} does not report vision capability"
    except RecognitionError as exc:
        return str(exc)
    return ""


class OllamaProvider:
    """Local Ollama multimodal provider; requests are restricted to loopback HTTP."""

    name = "ollama"
    display_name = "Ollama (local)"

    def __init__(self, model: str | None = None, *, timeout: float | None = None) -> None:
        self.model = model or configured_model_id("ollama")
        self.timeout = timeout or float(os.environ.get(OLLAMA_TIMEOUT_ENV) or 300)
        self.base_url = _ollama_url()

    def check_model_availability(self) -> dict[str, Any]:
        tags = _ollama_json("/api/tags", timeout=min(self.timeout, 10))
        match = next((m for m in tags.get("models", []) if m.get("name") == self.model or
                      m.get("model") == self.model), None)
        if match is None:
            raise RecognitionError(f"Ollama model {self.model!r} is not installed.",
                                   code=ErrorCode.MODEL_NOT_FOUND, provider="ollama",
                                   next_action=f"Run: ollama pull {self.model}")
        info = _ollama_json("/api/show", {"model": self.model}, timeout=min(self.timeout, 10))
        caps = info.get("capabilities", [])
        return {"available": True, "model": match.get("name", self.model),
                "digest": match.get("digest"), "capabilities": caps,
                "vision": "vision" in caps, "details": info.get("details", {})}

    def smoke_test(self) -> dict[str, Any]:
        self.check_model_availability()
        started = time.monotonic()
        result = _ollama_json("/api/chat", {"model": self.model, "messages": [
            {"role": "user", "content": 'Reply with JSON only: {"status":"ok"}.'}],
            "format": {"type": "object", "properties": {"status": {"type": "string"}},
                       "required": ["status"], "additionalProperties": False},
            "stream": False, "keep_alive": "5m"}, timeout=self.timeout)
        return {"ok": True, "provider": self.name, "model_requested": self.model,
                "model_served": result.get("model", self.model), "elapsed_s": round(time.monotonic() - started, 2)}

    def complete(self, system: str, prompt: str, images: list[bytes], schema: dict[str, Any]) -> dict[str, Any]:
        if not images:
            raise RecognitionError("no image was provided to Ollama recognition", code=ErrorCode.INVALID_IMAGE,
                                   provider="ollama")
        for blob in images:
            detect_image_mime(blob)
        started = time.monotonic()
        result = _ollama_json("/api/chat", {"model": self.model, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt, "images": [base64.b64encode(b).decode("ascii") for b in images]}],
            "format": schema, "stream": False, "keep_alive": "5m",
            "options": {"num_ctx": 8192}}, timeout=self.timeout)
        message = result.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        try:
            data = json.loads(text or "")
        except (json.JSONDecodeError, TypeError) as exc:
            raise RecognitionError("Ollama response was not valid structured JSON.",
                                   code=ErrorCode.MALFORMED_MODEL_RESPONSE, provider="ollama") from exc
        return {"data": data, "model": result.get("model", self.model),
                "usage": {"input_tokens": result.get("prompt_eval_count", 0),
                          "output_tokens": result.get("eval_count", 0)},
                "request": {"model_requested": self.model, "model_served": result.get("model", self.model),
                            "digest": result.get("digest"), "elapsed_s": round(time.monotonic() - started, 2),
                            "images": len(images), "image_bytes": sum(map(len, images)),
                            "total_duration_ns": result.get("total_duration"), "fallback_used": False}}


def build_provider(provider_name: str | None = None, *, model: str | None = None, timeout: float | None = None) -> Provider:
    """Instantiate the selected provider without silently falling back to another."""
    p = (provider_name or selected_provider_name()).lower()
    if p == "gemini":
        return GeminiProvider(model=model, timeout=timeout)
    if p == "anthropic":
        return AnthropicProvider(model=model, timeout=timeout)
    if p == "ollama":
        return OllamaProvider(model=model, timeout=timeout)
    raise RecognitionError(
        f"unknown AI provider {p!r}; expected 'gemini' or 'anthropic'",
        code=ErrorCode.INVALID_REQUEST,
        next_action=f"Set {PROVIDER_ENV}=gemini (or 'anthropic').",
        provider=p,
    )


def configured_provider(provider_name: str | None = None) -> Provider | None:
    """Return the selected provider when configured and ready, else None (never silently switches providers)."""
    p = (provider_name or selected_provider_name()).lower()
    if unavailable_reason(p):
        return None
    return build_provider(p)


def diagnose_provider(
    provider_name: str | None = None,
    *,
    check_model: bool = True,
    smoke_test: bool = False,
) -> dict[str, Any]:
    """Non-destructive diagnostic report for the selected AI provider.

    Never reveals secrets and never uploads an archaeological image.
    ``smoke_test=True`` makes a minimal, user-initiated text-only API request.
    """
    p = (provider_name or selected_provider_name()).lower()
    source, cred_problem = credentials_source(p)
    ver = sdk_version(p)
    model = configured_model_id(p)
    reason = unavailable_reason(p)
    report: dict[str, Any] = {
        "provider": p,
        "display_name": provider_display_name(p),
        "key_present": source is not None,
        "credential_source": source,
        "credential_problem": cred_problem,
        "warnings": provider_warnings(p),
        "sdk_installed": ver is not None,
        "sdk_version": ver,
        "model": model,
        "model_valid": not validate_gemini_model(model) if p == "gemini" else bool(model),
        "ready": not reason,
        "unavailable_reason": reason,
        "model_available": None,
        "smoke_test": None,
        "error_code": None,
        "error": None,
        "next_action": None,
    }
    if p == "ollama":
        report.update({"endpoint": os.environ.get(OLLAMA_BASE_URL_ENV, DEFAULT_OLLAMA_BASE_URL),
                       "server_available": None, "vision_capable": None, "digest": None})
        try:
            _ollama_json("/api/tags", timeout=min(float(os.environ.get(OLLAMA_TIMEOUT_ENV) or 10), 10))
            report["server_available"] = True
            if check_model:
                metadata = OllamaProvider(model=model).check_model_availability()
                report["model_available"] = True
                report["model_metadata"] = metadata
                report["vision_capable"] = metadata["vision"]
                report["digest"] = metadata.get("digest")
                if not metadata["vision"]:
                    report["ready"] = False
                    report["error"] = f"Ollama model {model!r} does not report vision capability"
        except RecognitionError as exc:
            report["ready"] = False
            report["error_code"] = exc.code
            report["error"] = str(exc)
            report["next_action"] = exc.next_action
            if exc.code == ErrorCode.NETWORK_CONNECTION_FAILED:
                report["server_available"] = False
            elif exc.code == ErrorCode.MODEL_NOT_FOUND:
                report["server_available"] = True
                report["model_available"] = False
            return report
        if smoke_test:
            try:
                report["smoke_test"] = OllamaProvider(model=model).smoke_test()
            except RecognitionError as exc:
                report["ready"] = False
                report["error_code"] = exc.code
                report["error"] = str(exc)
                report["smoke_test"] = {"ok": False, "error_code": exc.code, "error": str(exc)}
        return report
    if reason:
        if source is None:
            report["error_code"] = ErrorCode.API_KEY_MISSING if p in SUPPORTED_PROVIDERS else ErrorCode.INVALID_REQUEST
        elif p == "gemini" and validate_gemini_model(model):
            report["error_code"] = ErrorCode.MODEL_NOT_FOUND
        else:
            report["error_code"] = ErrorCode.INVALID_REQUEST
        report["error"] = reason
        return report

    prov = build_provider(p)
    if check_model and isinstance(prov, GeminiProvider):
        try:
            avail = prov.check_model_availability()
            report["model_available"] = avail["available"]
            report["model_metadata"] = avail
        except RecognitionError as exc:
            report["model_available"] = False
            report["ready"] = False
            report["error_code"] = exc.code
            report["error"] = str(exc)
            report["next_action"] = exc.next_action
            return report

    if smoke_test:
        try:
            if isinstance(prov, (GeminiProvider, AnthropicProvider)):
                report["smoke_test"] = prov.smoke_test()
        except RecognitionError as exc:
            report["ready"] = False
            report["error_code"] = exc.code
            report["error"] = str(exc)
            report["next_action"] = exc.next_action
            report["smoke_test"] = {"ok": False, "error_code": exc.code, "error": str(exc)}
    return report


__all__ = [
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_PROVIDER",
    "DEFAULT_TIMEOUT_S",
    "DEPRECATED_GEMINI_MODELS",
    "EFFORT",
    "FALLBACK_ENV",
    "GEMINI_BASE_URL_ENV",
    "GEMINI_DEFAULT_TIMEOUT_S",
    "GEMINI_KEY_ENV",
    "GEMINI_MAX_INLINE_BYTES",
    "GEMINI_MAX_TOKENS",
    "GEMINI_MODEL_ENV",
    "GEMINI_TIMEOUT_ENV",
    "GOOGLE_KEY_ENV",
    "KEY_ENV",
    "MAX_TOKENS",
    "MODEL_ENV",
    "OLLAMA_BASE_URL_ENV",
    "OLLAMA_MODEL_ENV",
    "OLLAMA_TIMEOUT_ENV",
    "PROVIDER_ENV",
    "SUPPORTED_PROVIDERS",
    "TIMEOUT_ENV",
    "TOKEN_ENV",
    "AnthropicProvider",
    "ErrorCode",
    "GeminiProvider",
    "OllamaProvider",
    "Provider",
    "RecognitionError",
    "build_provider",
    "configured_model_id",
    "configured_provider",
    "credentials_source",
    "detect_image_mime",
    "diagnose_provider",
    "provider_display_name",
    "provider_warnings",
    "sdk_version",
    "selected_provider_name",
    "unavailable_reason",
    "validate_gemini_model",
]
