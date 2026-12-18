"""Token and cost accounting for automatic recognition. ESTIMATES: the Claude Console's billing is authoritative.

Prices are Anthropic first-party list prices in USD per million tokens (as published for these models when this
module was written); a model not listed has no estimate rather than a guessed one. Cache writes (5-minute) cost
1.25 x input and cache reads are listed per model.
"""

from __future__ import annotations

import math
from typing import Any

from .imaging import visual_tokens

#: model id -> (input, output, cache read) USD per 1M tokens
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}
CACHE_WRITE_FACTOR = 1.25
#: Assumed output per call for the pre-call range (thinking + JSON). The upper bound is the request's max_tokens.
TYPICAL_OUTPUT_TOKENS = 6000
CHARS_PER_TOKEN = 3.5            # rough, for prompt text only


def text_tokens(*texts: str) -> int:
    return math.ceil(sum(len(t) for t in texts) / CHARS_PER_TOKEN)


def usage_cost(model: str, usage: dict[str, Any]) -> float | None:
    """USD for one call's reported usage; None when the model has no listed price."""
    price = PRICES.get(model)
    if price is None:
        return None
    inp, out, read = price
    cost = (usage.get("input_tokens", 0) * inp + usage.get("output_tokens", 0) * out
            + usage.get("cache_creation_input_tokens", 0) * inp * CACHE_WRITE_FACTOR
            + usage.get("cache_read_input_tokens", 0) * read) / 1e6
    return round(cost, 6)


def estimate_call(model: str, image_sizes: list[tuple[int, int]], prompt_chars: int, max_tokens: int) -> dict[str, Any]:
    """Pre-call estimate for one request: input tokens (images by Anthropic's patch formula + text), and a cost
    range from a typical to the maximum output."""
    image_tok = sum(visual_tokens(w, h) for w, h in image_sizes)
    inp = image_tok + math.ceil(prompt_chars / CHARS_PER_TOKEN)
    price = PRICES.get(model)
    low = high = None
    if price:
        low = round((inp * price[0] + min(TYPICAL_OUTPUT_TOKENS, max_tokens) * price[1]) / 1e6, 4)
        high = round((inp * price[0] + max_tokens * price[1]) / 1e6, 4)
    return {"model": model, "input_tokens_estimate": inp, "image_tokens": image_tok,
            "usd_typical": low, "usd_maximum": high, "priced": price is not None}


def total(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum of reported usage and estimated cost over calls ``{"model", "usage"}``."""
    keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    usage = {k: sum(int(c.get("usage", {}).get(k, 0) or 0) for c in calls) for k in keys}
    costs = [usage_cost(c.get("model", ""), c.get("usage", {})) for c in calls]
    known = [c for c in costs if c is not None]
    return {"calls": len(calls), "usage": usage, "usd_estimate": round(sum(known), 6) if known else None,
            "unpriced_calls": len(costs) - len(known),
            "note": "Estimate from list prices and reported usage; the Console's billing is authoritative."}


__all__ = ["PRICES", "estimate_call", "text_tokens", "total", "usage_cost"]
