"""Evaluator base class and the per-call context they receive."""

from __future__ import annotations

from dataclasses import dataclass, field

from evalkit.llm_client import OpenRouterClient
from evalkit.models import ConversationTurn, EvalResult, EvalStatus, EvaluatorSpec


@dataclass
class EvalContext:
    """Everything an evaluator needs to judge one response (single or multi-turn)."""

    input: str
    response_text: str | None
    latency_ms: float | None
    judge: OpenRouterClient | None = None  # None when no judge is configured
    transcript: list[ConversationTurn] = field(default_factory=list)
    session_id: str | None = None


class Evaluator:
    """Base evaluator. Subclasses set `type` and implement `evaluate`.

    Construction validates spec params (raise ConfigError on bad config); the async
    `evaluate` returns an EvalResult and should never raise for a normal failure —
    a failing check is FAIL, an inability to judge is SKIP.
    """

    type: str = ""

    def __init__(self, spec: EvaluatorSpec) -> None:
        self.spec = spec

    async def evaluate(self, ctx: EvalContext) -> EvalResult:  # pragma: no cover
        raise NotImplementedError

    # -- helpers for subclasses ---------------------------------------------

    def _result(
        self,
        status: EvalStatus,
        score: float | None = None,
        reasoning: str | None = None,
        judge_tokens: int = 0,
        judge_prompt_tokens: int = 0,
        judge_completion_tokens: int = 0,
        metadata: dict | None = None,
    ) -> EvalResult:
        return EvalResult(
            evaluator_type=self.type,
            name=self.spec.name,
            status=status,
            score=score,
            reasoning=reasoning,
            judge_tokens=judge_tokens,
            judge_prompt_tokens=judge_prompt_tokens,
            judge_completion_tokens=judge_completion_tokens,
            metadata=metadata or {},
        )

    def _verdict(self, ok: bool, reasoning: str | None = None) -> EvalResult:
        return self._result(
            EvalStatus.PASS if ok else EvalStatus.FAIL,
            score=1.0 if ok else 0.0,
            reasoning=reasoning,
        )

    def _no_response(self) -> EvalResult:
        return self._result(EvalStatus.SKIP, reasoning="No target response to evaluate.")
