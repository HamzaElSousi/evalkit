"""Rough cost estimate for judge token usage.

Prices are USD per 1M tokens (blended prompt+completion). Free OpenRouter slugs
cost $0. This is an estimate for the report, not billing — unknown models fall
back to 0 so the number is never misleadingly large.
"""

from __future__ import annotations

# USD per 1M tokens (blended). Extend as needed.
_PRICE_PER_M: dict[str, float] = {
    "google/gemma-4-31b-it:free": 0.0,
    "google/gemma-3-27b-it:free": 0.0,
    "qwen/qwen3-next-80b-a3b-instruct:free": 0.0,
    "anthropic/claude-3.5-haiku": 1.0,
    "anthropic/claude-3.5-sonnet": 6.0,
    "openai/gpt-4o-mini": 0.375,
    "openai/gpt-4o": 7.5,
}


def estimate_cost(model: str, total_tokens: int) -> float:
    """Estimate USD cost for `total_tokens` on `model`. Free/unknown → 0.0."""
    if model.endswith(":free"):
        return 0.0
    price = _PRICE_PER_M.get(model, 0.0)
    return price * total_tokens / 1_000_000
