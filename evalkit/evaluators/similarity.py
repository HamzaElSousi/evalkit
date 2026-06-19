"""Semantic similarity evaluator: cosine similarity to a reference answer.

Uses OpenRouter embeddings (same provider as the judge). Like the judge, an
embedding failure is non-fatal — it SKIPs rather than crashing the run.
"""

from __future__ import annotations

import math

from evalkit.evaluators.base import EvalContext, Evaluator
from evalkit.llm_client import LLMError
from evalkit.models import ConfigError, EvalResult, EvalStatus


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class SemanticSimilarityEvaluator(Evaluator):
    type = "semantic_similarity"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        if not spec.reference:
            raise ConfigError("evaluator 'semantic_similarity' requires a 'reference'.")
        self.reference = spec.reference
        self.threshold = spec.pass_threshold

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        if ctx.judge is None:
            return self._result(EvalStatus.SKIP, reasoning="No embedding client configured.")
        try:
            ref_vec = await ctx.judge.embed(self.reference)
            resp_vec = await ctx.judge.embed(ctx.response_text)
        except LLMError as exc:
            return self._result(EvalStatus.SKIP, reasoning=f"Embedding unavailable: {exc}")

        score = cosine_similarity(ref_vec, resp_vec)
        passed = score >= self.threshold
        reasoning = f"cosine similarity {score:.3f} vs threshold {self.threshold:.2f}"
        return self._result(
            EvalStatus.PASS if passed else EvalStatus.FAIL, score=score, reasoning=reasoning
        )
