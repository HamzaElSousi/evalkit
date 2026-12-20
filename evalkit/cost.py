"""Token cost estimation for judge and target models.

Supports separate prompt (input) and completion (output) token pricing when
usage splits are available, and falls back to blended per-1M pricing when only
a total token count is reported. Free (`:free`) and unknown models return 0.0
so reports never show misleading estimates.
"""

from __future__ import annotations

# USD per 1M tokens: (input_per_1m, output_per_1m).
_MODEL_PRICING: dict[str, tuple[float, float]] = {
    # Anthropic
    "anthropic/claude-3.5-haiku": (0.80, 4.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-3-5-haiku-20241022": (0.80, 4.00),
    "anthropic/claude-3.5-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet-latest": (3.00, 15.00),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "anthropic/claude-haiku-4.5": (1.00, 5.00),
    "claude-haiku-4-5": (1.00, 5.00),
    # OpenAI
    "openai/gpt-4o-mini": (0.15, 0.60),
    "gpt-4o-mini": (0.15, 0.60),
    "openai/gpt-4o": (2.50, 10.00),
    "gpt-4o": (2.50, 10.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1": (2.00, 8.00),
    "gpt-4.1": (2.00, 8.00),
    # Google Gemini (generative + Decisions API: 0 output tokens)
    "google/gemini-decision-2": (0.10, 0.00),
    "gemini-decision-2": (0.10, 0.00),
    "google/gemini-decision-1": (0.10, 0.00),
    "gemini-decision-1": (0.10, 0.00),
    "google/gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "google/gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash": (0.15, 0.60),
    "google/gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "google/gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
}

# Legacy blended USD per 1M tokens (used when only total_tokens is known).
_PRICE_PER_M: dict[str, float] = {
    "google/gemma-4-31b-it:free": 0.0,
    "google/gemma-3-27b-it:free": 0.0,
    "qwen/qwen3-next-80b-a3b-instruct:free": 0.0,
    "anthropic/claude-3.5-haiku": 1.0,
    "anthropic/claude-3.5-sonnet": 6.0,
    "openai/gpt-4o-mini": 0.375,
    "openai/gpt-4o": 7.5,
}


def _lookup_split(model: str) -> tuple[float, float] | None:
    if model in _MODEL_PRICING:
        return _MODEL_PRICING[model]
    if "/" in model:
        bare = model.split("/", 1)[1]
        if bare in _MODEL_PRICING:
            return _MODEL_PRICING[bare]
    return None


def estimate_cost(
    model: str | None,
    total_tokens: int = 0,
    *,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
) -> float:
    """Estimate USD cost for token usage on `model`. Free/unknown -> 0.0.

    When `prompt_tokens` or `completion_tokens` is provided and split pricing
    is known for the model, exact input/output pricing is used. Otherwise falls
    back to blended per-1M pricing on `total_tokens`.
    """
    if not model or model.endswith(":free"):
        return 0.0

    has_split = (prompt_tokens is not None and prompt_tokens > 0) or (
        completion_tokens is not None and completion_tokens > 0
    )
    if has_split:
        split = _lookup_split(model)
        if split is not None:
            in_rate, out_rate = split
            p = max(0, int(prompt_tokens or 0))
            c = max(0, int(completion_tokens or 0))
            return (p * in_rate + c * out_rate) / 1_000_000
        # Model has only blended pricing or unknown split.
        combined = int(prompt_tokens or 0) + int(completion_tokens or 0)
        total_tokens = combined or total_tokens

    if total_tokens <= 0:
        return 0.0

    if model in _PRICE_PER_M:
        return _PRICE_PER_M[model] * total_tokens / 1_000_000

    split = _lookup_split(model)
    if split is not None:
        blended = (split[0] + split[1]) / 2.0
        return blended * total_tokens / 1_000_000

    return 0.0
