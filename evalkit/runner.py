"""Async run engine: execute a suite against a target and aggregate results.

Each test case calls the target once under `target_concurrency` (defaulting to
`suite.concurrency`), then runs its evaluators concurrently while throttling
LLM judge / embedding calls under a separate `judge_concurrency` semaphore and
optional `judge_rps` rate limiter.
"""

from __future__ import annotations

import asyncio
import time
from typing import Callable

from evalkit.cost import estimate_cost
from evalkit.evaluators.base import EvalContext
from evalkit.evaluators.registry import EvaluatorRegistry, default_registry
from evalkit.llm_client import ChatResult
from evalkit.models import (
    CaseResult,
    EvalResult,
    EvalStatus,
    RunResult,
    RunStats,
    Suite,
)
from evalkit.target import Target

ProgressCb = Callable[[CaseResult], None]


class _ThrottledJudge:
    """Wraps a judge client to enforce separate concurrency and RPS limits."""

    def __init__(self, inner, concurrency: int | None = None, rps: float | None = None) -> None:
        self._inner = inner
        self._sem = asyncio.Semaphore(max(1, concurrency)) if concurrency is not None else None
        self._min_interval = (1.0 / rps) if (rps is not None and rps > 0) else 0.0
        self._pace_lock = asyncio.Lock()
        self._next_allowed = 0.0

    @property
    def model(self) -> str:
        return getattr(self._inner, "model", "")

    async def _pace(self) -> None:
        if self._min_interval <= 0:
            return
        async with self._pace_lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                await asyncio.sleep(wait)
                now = time.monotonic()
            self._next_allowed = now + self._min_interval

    async def chat(self, messages: list[dict], max_tokens: int = 1024) -> ChatResult:
        if self._sem is None:
            await self._pace()
            return await self._inner.chat(messages, max_tokens=max_tokens)
        async with self._sem:
            await self._pace()
            return await self._inner.chat(messages, max_tokens=max_tokens)

    async def embed(self, text: str) -> list[float]:
        if self._sem is None:
            await self._pace()
            return await self._inner.embed(text)
        async with self._sem:
            await self._pace()
            return await self._inner.embed(text)

    async def aclose(self) -> None:
        await self._inner.aclose()


def _parse_usage(usage: dict | None) -> tuple[int, int, int]:
    """Extract (prompt_tokens, completion_tokens, total_tokens) from provider usage dict."""
    if not isinstance(usage, dict):
        return 0, 0, 0
    prompt_t = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    completion_t = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    total_t = int(usage.get("total_tokens") or (prompt_t + completion_t) or 0)
    return prompt_t, completion_t, total_t


class RunEngine:
    def __init__(
        self,
        suite: Suite,
        target: Target,
        judge=None,
        registry: EvaluatorRegistry | None = None,
        progress_cb: ProgressCb | None = None,
    ) -> None:
        self.suite = suite
        self.target = target
        self.judge = judge
        self.registry = registry or default_registry
        self.progress_cb = progress_cb
        # Build evaluators up front so config errors surface before any network call.
        self._evaluators = {
            case.id: [self.registry.build(spec) for spec in case.evaluators]
            for case in suite.tests
        }

    async def run(self) -> RunResult:
        target_limit = max(1, self.suite.target_concurrency or self.suite.concurrency)
        target_sem = asyncio.Semaphore(target_limit)

        throttled_judge = self.judge
        if self.judge is not None and (
            self.suite.judge_concurrency is not None or self.suite.judge_rps is not None
        ):
            throttled_judge = _ThrottledJudge(
                self.judge,
                concurrency=self.suite.judge_concurrency,
                rps=self.suite.judge_rps,
            )

        async def run_one(case) -> CaseResult:
            result = await self._run_case(case, target_sem=target_sem, judge=throttled_judge)
            if self.progress_cb:
                self.progress_cb(result)
            return result

        cases = await asyncio.gather(*(run_one(c) for c in self.suite.tests))
        target_model = self.suite.target.model if self.suite.target else None
        stats = _aggregate(cases, self.suite.llm_judge.model, target_model=target_model)
        return RunResult(
            suite_name=self.suite.name,
            judge_model=self.suite.llm_judge.model,
            cases=list(cases),
            stats=stats,
        )

    async def _run_case(self, case, *, target_sem: asyncio.Semaphore, judge) -> CaseResult:
        async with target_sem:
            resp = await self.target.call(case.input)

        t_prompt, t_comp, t_total = _parse_usage(resp.usage)
        target_model = self.suite.target.model if self.suite.target else None
        t_cost = estimate_cost(
            target_model,
            t_total,
            prompt_tokens=t_prompt if (t_prompt or t_comp) else None,
            completion_tokens=t_comp if (t_prompt or t_comp) else None,
        )

        case_result = CaseResult(
            id=case.id,
            input=case.input,
            response_text=resp.text,
            latency_ms=resp.latency_ms,
            target_error=resp.error,
            target_prompt_tokens=t_prompt,
            target_completion_tokens=t_comp,
            target_tokens=t_total,
            target_cost_usd=t_cost,
        )
        if resp.error:
            # Skip evaluation if the target never answered; the case fails.
            return case_result

        ctx = EvalContext(
            input=case.input,
            response_text=resp.text,
            latency_ms=resp.latency_ms,
            judge=judge,
        )
        case_result.results = await asyncio.gather(
            *(_safe_eval(ev, ctx) for ev in self._evaluators[case.id])
        )
        return case_result


async def _safe_eval(evaluator, ctx: EvalContext) -> EvalResult:
    """An evaluator bug must not crash the run — convert exceptions to ERROR."""
    try:
        return await evaluator.evaluate(ctx)
    except Exception as exc:  # noqa: BLE001
        return EvalResult(
            evaluator_type=getattr(evaluator, "type", "unknown"),
            name=getattr(evaluator.spec, "name", None),
            status=EvalStatus.ERROR,
            reasoning=f"Evaluator crashed: {exc}",
        )


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (pct in 0..100)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _aggregate(cases, judge_model: str, target_model: str | None = None) -> RunStats:
    total = len(cases)
    passed = sum(1 for c in cases if c.passed)
    latencies = [c.latency_ms for c in cases if c.latency_ms is not None]
    judge_tokens = sum(r.judge_tokens for c in cases for r in c.results)
    judge_prompt = sum(r.judge_prompt_tokens for c in cases for r in c.results)
    judge_comp = sum(r.judge_completion_tokens for c in cases for r in c.results)

    has_judge_split = (judge_prompt > 0) or (judge_comp > 0)
    judge_cost = estimate_cost(
        judge_model,
        judge_tokens,
        prompt_tokens=judge_prompt if has_judge_split else None,
        completion_tokens=judge_comp if has_judge_split else None,
    )

    target_tokens = sum(c.target_tokens for c in cases)
    target_cost = sum(c.target_cost_usd for c in cases)
    if target_cost == 0.0 and target_tokens > 0 and target_model:
        target_cost = estimate_cost(target_model, target_tokens)

    return RunStats(
        total=total,
        passed=passed,
        failed=total - passed,
        pass_rate=(passed / total) if total else 0.0,
        latency_p50=_percentile(latencies, 50) if latencies else None,
        latency_p95=_percentile(latencies, 95) if latencies else None,
        latency_max=max(latencies) if latencies else None,
        judge_tokens=judge_tokens,
        judge_prompt_tokens=judge_prompt,
        judge_completion_tokens=judge_comp,
        judge_cost_usd=judge_cost,
        target_tokens=target_tokens,
        target_cost_usd=target_cost,
        cost_usd=judge_cost + target_cost,
    )
