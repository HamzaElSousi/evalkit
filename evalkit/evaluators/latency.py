"""Latency threshold evaluator."""

from __future__ import annotations

from evalkit.evaluators.base import EvalContext, Evaluator
from evalkit.models import ConfigError, EvalResult, EvalStatus


class LatencyEvaluator(Evaluator):
    type = "latency"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        if spec.max_ms is None:
            raise ConfigError("evaluator 'latency' requires 'max_ms'.")
        self.max_ms = spec.max_ms

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.latency_ms is None:
            return self._result(EvalStatus.SKIP, reasoning="No latency was measured.")
        ok = ctx.latency_ms <= self.max_ms
        reasoning = (
            None if ok else f"{ctx.latency_ms:.0f}ms exceeded the {self.max_ms:.0f}ms threshold."
        )
        # Score = how far under budget (1.0 at 0ms, 0.0 at/over the threshold).
        score = max(0.0, min(1.0, 1.0 - ctx.latency_ms / self.max_ms)) if self.max_ms else 0.0
        return self._result(
            EvalStatus.PASS if ok else EvalStatus.FAIL, score=score, reasoning=reasoning
        )
