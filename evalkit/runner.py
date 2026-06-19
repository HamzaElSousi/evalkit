"""Async run engine: execute a suite against a target and aggregate results.

Each test case calls the target once, then runs its evaluators concurrently. Cases
themselves run with bounded concurrency (suite.concurrency). The judge client and
target are injected, so tests drive the whole engine with fakes and zero API calls.
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from evalkit.cost import estimate_cost
from evalkit.evaluators.base import EvalContext
from evalkit.evaluators.registry import EvaluatorRegistry, default_registry
from evalkit.llm_client import OpenRouterClient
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


class RunEngine:
    def __init__(
        self,
        suite: Suite,
        target: Target,
        judge: OpenRouterClient | None = None,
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
        sem = asyncio.Semaphore(max(1, self.suite.concurrency))

        async def run_one(case) -> CaseResult:
            async with sem:
                result = await self._run_case(case)
            if self.progress_cb:
                self.progress_cb(result)
            return result

        cases = await asyncio.gather(*(run_one(c) for c in self.suite.tests))
        stats = _aggregate(cases, self.suite.llm_judge.model)
        return RunResult(
            suite_name=self.suite.name,
            judge_model=self.suite.llm_judge.model,
            cases=list(cases),
            stats=stats,
        )

    async def _run_case(self, case) -> CaseResult:
        resp = await self.target.call(case.input)
        case_result = CaseResult(
            id=case.id,
            input=case.input,
            response_text=resp.text,
            latency_ms=resp.latency_ms,
            target_error=resp.error,
        )
        if resp.error:
            # Skip evaluation if the target never answered; the case fails.
            return case_result

        ctx = EvalContext(
            input=case.input,
            response_text=resp.text,
            latency_ms=resp.latency_ms,
            judge=self.judge,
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


def _aggregate(cases, judge_model: str) -> RunStats:
    total = len(cases)
    passed = sum(1 for c in cases if c.passed)
    latencies = [c.latency_ms for c in cases if c.latency_ms is not None]
    judge_tokens = sum(r.judge_tokens for c in cases for r in c.results)
    return RunStats(
        total=total,
        passed=passed,
        failed=total - passed,
        pass_rate=(passed / total) if total else 0.0,
        latency_p50=_percentile(latencies, 50) if latencies else None,
        latency_p95=_percentile(latencies, 95) if latencies else None,
        latency_max=max(latencies) if latencies else None,
        judge_tokens=judge_tokens,
        cost_usd=estimate_cost(judge_model, judge_tokens),
    )
