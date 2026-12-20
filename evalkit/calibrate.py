"""Judge calibration (`evalkit calibrate`): benchmark candidate judges against a
human-labeled gold dataset using Cohen's kappa, Spearman rho, FP/FN rates, and
estimated cost per 1,000 evaluations.
"""

from __future__ import annotations

import time
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evalkit.cost import estimate_cost
from evalkit.decision_metrics import cohen_kappa, spearman_rho
from evalkit.evaluators.base import EvalContext
from evalkit.evaluators.llm_judge import LLMJudgeEvaluator
from evalkit.llm_client import build_llm_client
from evalkit.models import ConfigError, EvalStatus, EvaluatorSpec, JudgeConfig


class CalibrationCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    response: str
    human_pass: bool
    human_score: float | None = None
    rubric: str | None = None


class CalibrationSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    rubric: str | None = None  # default rubric when omitted per case
    pass_threshold: float = 0.7
    judges: list[JudgeConfig] = Field(min_length=1)
    cases: list[CalibrationCase] = Field(min_length=1)


class JudgeCalibrationScore(BaseModel):
    provider: str
    model: str
    evaluated: int
    skipped: int
    agreement: float
    cohen_kappa: float
    spearman_rho: float | None = None
    false_positive_rate: float
    false_negative_rate: float
    avg_latency_ms: float
    total_tokens: int
    est_cost_per_1k_evals_usd: float


class CalibrationReport(BaseModel):
    suite_name: str
    total_cases: int
    judges: list[JudgeCalibrationScore] = Field(default_factory=list)


def load_calibration_suite(path: str | Path) -> CalibrationSuite:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Calibration file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Calibration YAML is invalid: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Calibration file must be a YAML mapping.")
    try:
        return CalibrationSuite.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid calibration suite '{p}': {exc}") from exc


async def calibrate_judges(
    suite: CalibrationSuite,
    *,
    client_factory=None,
) -> CalibrationReport:
    """Run every candidate judge against the labeled gold set and rank by kappa."""
    results: list[JudgeCalibrationScore] = []

    for jc in suite.judges:
        client = client_factory(jc) if client_factory is not None else build_llm_client(jc)
        try:
            human_bools: list[bool] = []
            judge_bools: list[bool] = []
            human_scores: list[float] = []
            judge_scores: list[float] = []
            skipped = 0
            total_tokens = 0
            prompt_tokens = 0
            completion_tokens = 0
            latencies: list[float] = []

            for case in suite.cases:
                rubric = case.rubric or suite.rubric
                if not rubric:
                    raise ConfigError(
                        f"Calibration case '{case.id}' has no rubric and suite has no default rubric."
                    )
                ev = LLMJudgeEvaluator(
                    EvaluatorSpec(
                        type="llm_judge",
                        rubric=rubric,
                        pass_threshold=suite.pass_threshold,
                    )
                )
                t0 = time.perf_counter()
                res = await ev.evaluate(
                    EvalContext(input=case.input, response_text=case.response, latency_ms=0.0, judge=client)
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)
                total_tokens += res.judge_tokens
                prompt_tokens += res.judge_prompt_tokens
                completion_tokens += res.judge_completion_tokens

                if res.status in (EvalStatus.SKIP, EvalStatus.ERROR):
                    skipped += 1
                    continue

                j_pass = res.status is EvalStatus.PASS
                human_bools.append(case.human_pass)
                judge_bools.append(j_pass)
                if case.human_score is not None and res.score is not None:
                    human_scores.append(case.human_score)
                    judge_scores.append(res.score)

            evaluated = len(human_bools)
            agreed = sum(1 for h, j in zip(human_bools, judge_bools) if h == j)
            agreement = (agreed / evaluated) if evaluated else 0.0
            kappa = cohen_kappa(human_bools, judge_bools) if evaluated else 0.0
            rho = spearman_rho(human_scores, judge_scores) if len(human_scores) >= 2 else None

            neg_total = sum(1 for h in human_bools if not h)
            pos_total = sum(1 for h in human_bools if h)
            fp = sum(1 for h, j in zip(human_bools, judge_bools) if (not h) and j)
            fn = sum(1 for h, j in zip(human_bools, judge_bools) if h and (not j))
            fpr = (fp / neg_total) if neg_total else 0.0
            fnr = (fn / pos_total) if pos_total else 0.0

            has_split = (prompt_tokens > 0) or (completion_tokens > 0)
            total_cost = estimate_cost(
                jc.model,
                total_tokens,
                prompt_tokens=prompt_tokens if has_split else None,
                completion_tokens=completion_tokens if has_split else None,
            )
            cost_per_1k = (total_cost / len(suite.cases)) * 1000.0 if suite.cases else 0.0

            results.append(
                JudgeCalibrationScore(
                    provider=jc.provider,
                    model=jc.model,
                    evaluated=evaluated,
                    skipped=skipped,
                    agreement=agreement,
                    cohen_kappa=kappa,
                    spearman_rho=rho,
                    false_positive_rate=fpr,
                    false_negative_rate=fnr,
                    avg_latency_ms=(sum(latencies) / len(latencies)) if latencies else 0.0,
                    total_tokens=total_tokens,
                    est_cost_per_1k_evals_usd=cost_per_1k,
                )
            )
        finally:
            await client.aclose()

    # Rank candidate judges highest Cohen's kappa first, then lowest cost.
    results.sort(key=lambda r: (-r.cohen_kappa, r.est_cost_per_1k_evals_usd))
    return CalibrationReport(
        suite_name=suite.name,
        total_cases=len(suite.cases),
        judges=results,
    )
