"""Token and cost accounting for automatic recognition (provider-separated; estimates only).

Anthropic prices in :data:`PRICES` apply ONLY to Anthropic models.
Gemini usage and pricing are tracked separately: free-tier availability, quotas and billing tier
depend on the active Google account and project, so when the active tier/rate cannot be established
for a Gemini request, cost is reported as ``None`` (unknown) rather than inventing a number or
assuming requests are free.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from .imaging import visual_tokens

#: Anthropic model id -> (input, output, cache read) USD per 1M tokens.
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}

#: Gemini paid Standard tier reference rates (input, output_incl_thinking, cached_input) USD per 1M tokens.
#: Used ONLY when the caller/response explicitly establishes that paid Standard tier applies.
GEMINI_PAID_STANDARD_PRICES: dict[str, tuple[float, float, float]] = {
    # gemini-3.8-flash: $0.75 input / $3.75 output (incl. thinking) / $0.075 cache read through 2026-12-31.
    "gemini-3.8-flash": (0.75, 3.75, 0.075),
}
GEMINI_PAID_STANDARD_PRICES_2027: dict[str, tuple[float, float, float]] = {
    "gemini-3.8-flash": (1.50, 7.50, 0.15),
}

CACHE_WRITE_FACTOR = 1.25
#: Assumed output per call for Anthropic pre-call range (thinking + JSON).
TYPICAL_OUTPUT_TOKENS = 6000
CHARS_PER_TOKEN = 3.5            # rough, for prompt text only


def text_tokens(*texts: str) -> int:
    return math.ceil(sum(len(t) for t in texts) / CHARS_PER_TOKEN)


def _infer_provider(model: str, provider: str | None) -> str:
    if provider:
        return provider.strip().lower()
    if model.startswith("gemini-"):
        return "gemini"
    if model.startswith("claude-"):
        return "anthropic"
    return "unknown"


def _gemini_paid_rate(model: str, *, as_of: datetime | None = None) -> tuple[float, float, float] | None:
    now = as_of or datetime.now(UTC)
    table = GEMINI_PAID_STANDARD_PRICES_2027 if now.year >= 2027 else GEMINI_PAID_STANDARD_PRICES
    return table.get(model)


def usage_cost(
    model: str,
    usage: dict[str, Any],
    *,
    provider: str | None = None,
    usage_tier: str | None = None,
    as_of: datetime | None = None,
) -> float | None:
    """USD for one call's reported usage; ``None`` when the model or active tier rate is unknown.

    Never reuses Anthropic rates for Gemini and never assumes Gemini is free.
    """
    prov = _infer_provider(model, provider)
    if prov == "gemini":
        # Without an explicit confirmed paid tier, the active Google account's billing tier is unknown.
        tier = (usage_tier or "").strip().lower()
        if tier not in ("paid", "paid_standard", "standard_paid"):
            return None
        rate = _gemini_paid_rate(model, as_of=as_of)
        if rate is None:
            return None
        inp, out, cached_rate = rate
        input_tok = int(usage.get("input_tokens", 0) or 0)
        output_tok = int(usage.get("output_tokens", 0) or 0)
        thinking_tok = int(usage.get("thinking_tokens", 0) or 0)
        cached_tok = int(usage.get("cached_tokens", 0) or 0)
        # Gemini Developer API output rate covers output + thinking tokens.
        cost = (input_tok * inp + (output_tok + thinking_tok) * out + cached_tok * cached_rate) / 1e6
        return round(cost, 6)

    if prov != "anthropic":
        return None
    price = PRICES.get(model)
    if price is None:
        return None
    inp, out, read = price
    cost = (
        int(usage.get("input_tokens", 0) or 0) * inp
        + int(usage.get("output_tokens", 0) or 0) * out
        + int(usage.get("cache_creation_input_tokens", 0) or 0) * inp * CACHE_WRITE_FACTOR
        + int(usage.get("cache_read_input_tokens", 0) or 0) * read
    ) / 1e6
    return round(cost, 6)


def estimate_call(
    model: str,
    image_sizes: list[tuple[int, int]],
    prompt_chars: int,
    max_tokens: int,
    *,
    provider: str | None = None,
    usage_tier: str | None = None,
) -> dict[str, Any]:
    """Pre-call estimate for one request, separated by provider.

    For Gemini, account eligibility, quotas and pricing are controlled by Google; unless the active
    tier is explicitly known, ``usd_typical`` and ``usd_maximum`` remain ``None`` (unknown).
    """
    prov = _infer_provider(model, provider)
    if prov == "gemini":
        text_tok = math.ceil(prompt_chars / CHARS_PER_TOKEN)
        rate = _gemini_paid_rate(model) if (usage_tier or "").lower() in ("paid", "paid_standard", "standard_paid") else None
        return {
            "provider": "gemini",
            "model": model,
            "input_tokens_estimate": None,
            "prompt_text_tokens_estimate": text_tok,
            "image_tokens": None,
            "image_count": len(image_sizes),
            "usd_typical": None if rate is None else round((text_tok * rate[0] + min(TYPICAL_OUTPUT_TOKENS, max_tokens) * rate[1]) / 1e6, 4),
            "usd_maximum": None if rate is None else round((text_tok * rate[0] + max_tokens * rate[1]) / 1e6, 4),
            "priced": rate is not None,
            "cost_status": "known_paid_tier" if rate is not None else "unknown",
            "pricing_note": (
                "Google controls Gemini API account eligibility, quotas and pricing; free-tier requests may "
                "use submitted content to improve Google products."
            ),
        }

    image_tok = sum(visual_tokens(w, h) for w, h in image_sizes)
    inp = image_tok + math.ceil(prompt_chars / CHARS_PER_TOKEN)
    price = PRICES.get(model) if prov == "anthropic" else None
    low = high = None
    if price:
        low = round((inp * price[0] + min(TYPICAL_OUTPUT_TOKENS, max_tokens) * price[1]) / 1e6, 4)
        high = round((inp * price[0] + max_tokens * price[1]) / 1e6, 4)
    return {
        "provider": prov,
        "model": model,
        "input_tokens_estimate": inp,
        "image_tokens": image_tok,
        "usd_typical": low,
        "usd_maximum": high,
        "priced": price is not None,
        "cost_status": "estimated" if price is not None else "unknown",
    }


def total(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum of reported usage and estimated cost over calls ``{"provider", "model", "usage", ...}``."""
    keys = (
        "input_tokens",
        "output_tokens",
        "thinking_tokens",
        "cached_tokens",
        "total_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    usage = {k: sum(int((c.get("usage") or {}).get(k, 0) or 0) for c in calls) for k in keys}
    providers = list(dict.fromkeys(str(c.get("provider") or _infer_provider(str(c.get("model", "")), None)) for c in calls))
    models = list(dict.fromkeys(str(c.get("model_requested") or c.get("model") or "") for c in calls if c.get("model_requested") or c.get("model")))
    served = list(dict.fromkeys(str(c.get("model_served") or c.get("model") or "") for c in calls if c.get("model_served") or c.get("model")))
    tiers = list(dict.fromkeys(str(c.get("service_tier") or c.get("usage_tier") or "unknown") for c in calls))
    call_costs = [
        usage_cost(
            str(c.get("model_served") or c.get("model") or ""),
            c.get("usage") or {},
            provider=c.get("provider"),
            usage_tier=c.get("usage_tier"),
        )
        for c in calls
    ]
    known = [c for c in call_costs if c is not None]
    unpriced = len(call_costs) - len(known)
    note = (
        "Gemini billing depends on the active Google account tier and quotas; cost is reported as unknown "
        "when the tier rate cannot be established."
        if "gemini" in providers
        else "Estimate from list prices and reported usage; the provider Console's billing is authoritative."
    )
    return {
        "provider": providers[0] if len(providers) == 1 else (",".join(providers) if providers else "unknown"),
        "providers": providers,
        "model": models[0] if len(models) == 1 else ",".join(models),
        "reported_model_version": served[0] if len(served) == 1 else ",".join(served),
        "usage_tier": tiers[0] if len(tiers) == 1 else ",".join(tiers),
        "calls": len(calls),
        "request_count": len(calls),
        "usage": usage,
        "usd_estimate": round(sum(known), 6) if known and unpriced == 0 else (round(sum(known), 6) if known else None),
        "cost_known": bool(known) and unpriced == 0,
        "unpriced_calls": unpriced,
        "note": note,
    }


__all__ = [
    "GEMINI_PAID_STANDARD_PRICES",
    "GEMINI_PAID_STANDARD_PRICES_2027",
    "PRICES",
    "estimate_call",
    "text_tokens",
    "total",
    "usage_cost",
]
