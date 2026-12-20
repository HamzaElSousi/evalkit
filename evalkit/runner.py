"""Async run engine: execute a suite against a target and aggregate results.

Each test case calls the target `suite.trials` time(s) under `target_concurrency`
(defaulting to `suite.concurrency`), then runs its evaluators concurrently while
throttling LLM judge / embedding calls under `judge_concurrency` and optional
`judge_rps`. If a suite defines a `gate:` policy, RunEngine computes the
SHIP / WARN / BLOCK release decision automatically.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Callable

from evalkit.cost import estimate_cost
from evalkit.decision_metrics import compute_classification_metrics
from evalkit.evaluators.base import EvalContext
from evalkit.evaluators.registry import EvaluatorRegistry, default_registry
from evalkit.gate import evaluate_gate
from evalkit.llm_client import ChatResult
from evalkit.models import (
    CaseResult,
    ConversationTurn,
    EvalResult,
    EvalStatus,
    RunResult,
    RunStats,
    Suite,
    TrialResult,
)
from evalkit.stats import bootstrap_mean_ci
from evalkit.target import Target, TargetResponse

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


def _single_trial_passed(target_error: str | None, results: list[EvalResult]) -> bool:
    if target_error or not results:
        return False
    return all(r.status in (EvalStatus.PASS, EvalStatus.SKIP) for r in results)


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
        stats = _aggregate(
            cases,
            self.suite.llm_judge.model,
            target_model=target_model,
            trials=self.suite.trials,
            cost_matrix=self.suite.cost_matrix,
        )
        run_result = RunResult(
            suite_name=self.suite.name,
            judge_model=self.suite.llm_judge.model,
            cases=list(cases),
            stats=stats,
        )
        if self.suite.gate is not None:
            run_result.gate_decision = evaluate_gate(run_result, self.suite.gate)
        return run_result

    async def _call_target_turn(
        self, turn_text: str, *, session_id: str | None, history: list[dict]
    ) -> TargetResponse:
        """Invoke target.call, passing session_id/history only when accepted."""
        sig = inspect.signature(self.target.call)
        kwargs: dict = {}
        if "session_id" in sig.parameters:
            kwargs["session_id"] = session_id
        if "history" in sig.parameters:
            kwargs["history"] = history
        return await self.target.call(turn_text, **kwargs)

    async def _execute_one_trial(
        self, case, *, target_sem: asyncio.Semaphore, judge
    ) -> tuple[
        str | None,
        float | None,
        str | None,
        int,
        int,
        int,
        float,
        list[EvalResult],
        list[ConversationTurn],
    ]:
        # Pre-recorded response/transcript path (e.g. VoiceAgent or shadow exports).
        if case.response is not None:
            transcript = list(case.normalized_turns())
            transcript.append(ConversationTurn(role="assistant", content=case.response))
            ctx = EvalContext(
                input=case.display_input(),
                response_text=case.response,
                latency_ms=0.0,
                judge=judge,
                transcript=transcript,
                session_id=case.session_id,
            )
            results = list(
                await asyncio.gather(*(_safe_eval(ev, ctx) for ev in self._evaluators[case.id]))
            )
            return case.response, 0.0, None, 0, 0, 0, 0.0, results, transcript

        if self.target is None:
            return None, None, "No target configured and no recorded response provided.", 0, 0, 0, 0.0, [], []

        turns = case.normalized_turns()
        session_id = case.session_id or (f"evalkit-{case.id}" if len(turns) > 1 else None)
        transcript: list[ConversationTurn] = []
        history_dicts: list[dict] = []
        total_lat = 0.0
        tp_sum = tc_sum = tt_sum = 0
        cost_sum = 0.0
        last_text: str | None = None
        target_model = self.suite.target.model if self.suite.target else None

        for turn in turns:
            if turn.role != "user":
                # Seed prior system/assistant context directly into history.
                transcript.append(turn)
                history_dicts.append({"role": turn.role, "content": turn.content})
                continue

            async with target_sem:
                resp = await self._call_target_turn(
                    turn.content, session_id=session_id, history=list(history_dicts)
                )

            total_lat += resp.latency_ms
            t_prompt, t_comp, t_total = _parse_usage(resp.usage)
            tp_sum += t_prompt
            tc_sum += t_comp
            tt_sum += t_total
            cost_sum += estimate_cost(
                target_model,
                t_total,
                prompt_tokens=t_prompt if (t_prompt or t_comp) else None,
                completion_tokens=t_comp if (t_prompt or t_comp) else None,
            )

            transcript.append(turn)
            history_dicts.append({"role": turn.role, "content": turn.content})
            if resp.error:
                return resp.text, total_lat, resp.error, tp_sum, tc_sum, tt_sum, cost_sum, [], transcript

            last_text = resp.text
            if resp.text is not None:
                transcript.append(ConversationTurn(role="assistant", content=resp.text))
                history_dicts.append({"role": "assistant", "content": resp.text})

        ctx = EvalContext(
            input=case.display_input(),
            response_text=last_text,
            latency_ms=total_lat,
            judge=judge,
            transcript=transcript if len(turns) > 1 else [],
            session_id=session_id,
        )
        results = list(
            await asyncio.gather(*(_safe_eval(ev, ctx) for ev in self._evaluators[case.id]))
        )
        return (
            last_text,
            total_lat,
            None,
            tp_sum,
            tc_sum,
            tt_sum,
            cost_sum,
            results,
            transcript if len(turns) > 1 else [],
        )

    async def _run_case(self, case, *, target_sem: asyncio.Semaphore, judge) -> CaseResult:
        n_trials = max(1, self.suite.trials)
        display_in = case.display_input()
        if n_trials == 1:
            text, lat, err, tp, tc, tt, cost, results, transcript = await self._execute_one_trial(
                case, target_sem=target_sem, judge=judge
            )
            return CaseResult(
                id=case.id,
                input=display_in,
                session_id=case.session_id,
                transcript=transcript,
                tags=list(case.tags),
                response_text=text,
                latency_ms=lat,
                target_error=err,
                target_prompt_tokens=tp,
                target_completion_tokens=tc,
                target_tokens=tt,
                target_cost_usd=cost,
                results=results,
                min_trial_pass_rate=self.suite.min_trial_pass_rate,
            )

        raw_trials = await asyncio.gather(
            *(
                self._execute_one_trial(case, target_sem=target_sem, judge=judge)
                for _ in range(n_trials)
            )
        )
        trial_objs: list[TrialResult] = []
        latencies: list[float] = []
        tp_sum = tc_sum = tt_sum = 0
        cost_sum = 0.0
        rep_transcript: list[ConversationTurn] = []
        for idx, (text, lat, err, tp, tc, tt, cost, results, transcript) in enumerate(raw_trials):
            passed = _single_trial_passed(err, results)
            trial_objs.append(
                TrialResult(
                    trial_index=idx,
                    passed=passed,
                    response_text=text,
                    latency_ms=lat,
                    target_error=err,
                    results=results,
                )
            )
            if not rep_transcript and transcript:
                rep_transcript = transcript
            if lat is not None:
                latencies.append(lat)
            tp_sum += tp
            tc_sum += tc
            tt_sum += tt
            cost_sum += cost

        passed_count = sum(1 for t in trial_objs if t.passed)
        pass_rate = passed_count / n_trials
        rep = next((t for t in trial_objs if not t.passed), trial_objs[0])
        return CaseResult(
            id=case.id,
            input=display_in,
            session_id=case.session_id,
            transcript=rep_transcript,
            tags=list(case.tags),
            response_text=rep.response_text,
            latency_ms=(sum(latencies) / len(latencies)) if latencies else None,
            target_error=rep.target_error,
            target_prompt_tokens=tp_sum,
            target_completion_tokens=tc_sum,
            target_tokens=tt_sum,
            target_cost_usd=cost_sum,
            results=rep.results,
            trials=trial_objs,
            trial_pass_rate=pass_rate,
            pass_at_k=1.0 if passed_count > 0 else 0.0,
            pass_all_k=1.0 if passed_count == n_trials else 0.0,
            min_trial_pass_rate=self.suite.min_trial_pass_rate,
        )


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


def _all_eval_results(case: CaseResult) -> list[EvalResult]:
    if case.trials:
        return [r for t in case.trials for r in t.results]
    return case.results


def _aggregate(
    cases: list[CaseResult],
    judge_model: str,
    target_model: str | None = None,
    trials: int = 1,
    cost_matrix: dict[str, dict[str, float]] | None = None,
) -> RunStats:
    total = len(cases)
    passed = sum(1 for c in cases if c.passed)
    pass_vec = [1.0 if c.passed else 0.0 for c in cases]
    ci_low, ci_high = bootstrap_mean_ci(pass_vec) if pass_vec else (None, None)

    latencies: list[float] = []
    for c in cases:
        if c.trials:
            latencies.extend(t.latency_ms for t in c.trials if t.latency_ms is not None)
        elif c.latency_ms is not None:
            latencies.append(c.latency_ms)

    all_evals = [r for c in cases for r in _all_eval_results(c)]
    scores = [r.score for r in all_evals if r.score is not None]
    mean_score = (sum(scores) / len(scores)) if scores else None

    judge_tokens = sum(r.judge_tokens for r in all_evals)
    judge_prompt = sum(r.judge_prompt_tokens for r in all_evals)
    judge_comp = sum(r.judge_completion_tokens for r in all_evals)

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

    pass_at_k_rate = None
    pass_all_k_rate = None
    if trials > 1 and total > 0:
        pass_at_k_rate = sum(c.pass_at_k or 0.0 for c in cases) / total
        pass_all_k_rate = sum(c.pass_all_k or 0.0 for c in cases) / total

    # Cascade escalation stats
    cascade_evals = [r for r in all_evals if r.evaluator_type == "cascade"]
    cascade_total = len(cascade_evals)
    cascade_escalated = sum(1 for r in cascade_evals if r.metadata.get("escalated") is True)
    cascade_rate = (cascade_escalated / cascade_total) if cascade_total else None

    # Skip tracking (surfaces judge outages / billing errors instead of silent passes)
    total_evaluators = len(all_evals)
    skipped_evaluators = sum(1 for r in all_evals if r.status is EvalStatus.SKIP)
    skip_rate = (skipped_evaluators / total_evaluators) if total_evaluators else 0.0

    # Decision-model classification & calibration stats
    cls_records: list[tuple[str, str, float | None]] = []
    for r in all_evals:
        exp = r.metadata.get("expected_label")
        pred = r.metadata.get("predicted_label")
        if exp is not None and pred is not None:
            conf = r.metadata.get("confidence")
            cls_records.append((str(exp), str(pred), float(conf) if conf is not None else None))
    classification = compute_classification_metrics(cls_records, cost_matrix=cost_matrix)

    return RunStats(
        total=total,
        passed=passed,
        failed=total - passed,
        pass_rate=(passed / total) if total else 0.0,
        pass_rate_ci_low=ci_low,
        pass_rate_ci_high=ci_high,
        mean_score=mean_score,
        trials=trials,
        pass_at_k_rate=pass_at_k_rate,
        pass_all_k_rate=pass_all_k_rate,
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
        cascade_total=cascade_total,
        cascade_escalated=cascade_escalated,
        cascade_escalation_rate=cascade_rate,
        total_evaluators=total_evaluators,
        skipped_evaluators=skipped_evaluators,
        skip_rate=skip_rate,
        classification=classification,
    )
