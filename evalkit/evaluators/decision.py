"""Decision-model evaluators:
1. `decision_model`: scores classifiers/routers (label + optional confidence) and emits
   structured metadata so RunEngine computes F1, confusion matrix, ECE, and cost loss.
2. `cascade`: tiered verifier -> frontier LLM-as-judge escalation. Runs a fast/cheap
   Stage-1 decision model first and only calls the expensive LLM judge when Stage-1
   confidence falls inside the uncertain escalation band [escalate_low, escalate_high).
"""

from __future__ import annotations

import asyncio
import json

import httpx

from evalkit.evaluators.base import EvalContext, Evaluator
from evalkit.evaluators.llm_judge import LLMJudgeEvaluator
from evalkit.models import ConfigError, EvalResult, EvalStatus, EvaluatorSpec
from evalkit.target import _import_callable, extract_path


def _extract_raw_path(data: object, path: str | None):
    if path is None:
        return None
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


class DecisionModelEvaluator(Evaluator):
    """Evaluate classification / routing / decision-model outputs."""

    type = "decision_model"

    def __init__(self, spec: EvaluatorSpec) -> None:
        super().__init__(spec)
        if not spec.expected_label:
            raise ConfigError("evaluator 'decision_model' requires 'expected_label'.")
        self.expected_label = spec.expected_label
        self.label_path = spec.label_path
        self.confidence_path = spec.confidence_path
        self.min_confidence = spec.min_confidence
        self.case_sensitive = spec.case_sensitive

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()

        predicted: str | None = None
        confidence: float | None = None
        raw_text = ctx.response_text.strip()

        parsed: object = None
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError:
            parsed = None

        if isinstance(parsed, dict):
            if self.label_path:
                predicted = extract_path(parsed, self.label_path)
            elif "label" in parsed:
                predicted = str(parsed["label"])
            elif "decision" in parsed:
                predicted = str(parsed["decision"])
            elif "class" in parsed:
                predicted = str(parsed["class"])

            conf_val = None
            if self.confidence_path:
                conf_val = _extract_raw_path(parsed, self.confidence_path)
            elif "confidence" in parsed:
                conf_val = parsed["confidence"]
            elif "probability" in parsed:
                conf_val = parsed["probability"]
            if conf_val is not None:
                try:
                    confidence = max(0.0, min(1.0, float(conf_val)))
                except (TypeError, ValueError):
                    confidence = None
        elif not self.label_path:
            predicted = raw_text

        if predicted is None:
            return self._result(
                EvalStatus.FAIL,
                score=0.0,
                reasoning=(
                    f"Could not extract predicted label"
                    + (f" at '{self.label_path}'" if self.label_path else "")
                    + " from response."
                ),
                metadata={"expected_label": self.expected_label, "predicted_label": "<missing>"},
            )

        pred_cmp = predicted if self.case_sensitive else predicted.strip().lower()
        exp_cmp = self.expected_label if self.case_sensitive else self.expected_label.strip().lower()
        label_ok = pred_cmp == exp_cmp

        conf_ok = True
        if self.min_confidence is not None:
            conf_ok = confidence is not None and confidence >= self.min_confidence

        ok = label_ok and conf_ok
        reasons: list[str] = []
        if not label_ok:
            reasons.append(f"predicted {predicted!r}, expected {self.expected_label!r}")
        if not conf_ok:
            reasons.append(
                f"confidence {confidence} below min_confidence {self.min_confidence}"
            )

        meta: dict = {
            "expected_label": exp_cmp,
            "predicted_label": pred_cmp,
            "decision_source": "decision_model",
        }
        if confidence is not None:
            meta["confidence"] = confidence

        return self._result(
            EvalStatus.PASS if ok else EvalStatus.FAIL,
            score=1.0 if ok else 0.0,
            reasoning="; ".join(reasons) if reasons else f"matched label {predicted!r}",
            metadata=meta,
        )


def _normalize_verifier_output(raw) -> tuple[float, str | None]:
    """Accept float, (score, reasoning), or {'score': ..., 'reasoning': ...}."""
    if isinstance(raw, (int, float)):
        return max(0.0, min(1.0, float(raw))), None
    if isinstance(raw, tuple) and len(raw) >= 1:
        score = max(0.0, min(1.0, float(raw[0])))
        reason = str(raw[1]) if len(raw) > 1 and raw[1] is not None else None
        return score, reason
    if isinstance(raw, dict) and "score" in raw:
        score = max(0.0, min(1.0, float(raw["score"])))
        reason = str(raw["reasoning"]) if raw.get("reasoning") is not None else None
        return score, reason
    raise ValueError(f"Verifier returned unsupported shape: {type(raw).__name__}")


class CascadeEvaluator(Evaluator):
    """Tiered decision-model cascade: fast Stage-1 verifier -> LLM judge escalation.

    Stage 1 calls either a local Python verifier (`verifier_fn: "mod:fn"`) or an
    HTTP verifier endpoint (`verifier_url`). When Stage-1 score falls inside the
    uncertain band `[escalate_low, escalate_high)`, the case escalates to an
    `LLMJudgeEvaluator` using `rubric`. High-confidence passes and fails skip
    the frontier judge completely, saving latency and judge tokens.
    """

    type = "cascade"

    def __init__(self, spec: EvaluatorSpec) -> None:
        super().__init__(spec)
        if not spec.verifier_fn and not spec.verifier_url:
            raise ConfigError(
                "evaluator 'cascade' requires 'verifier_fn' ('module:callable') or 'verifier_url'."
            )
        if not spec.rubric:
            raise ConfigError("evaluator 'cascade' requires 'rubric' for escalated judge calls.")
        low = spec.escalate_low
        high = spec.escalate_high
        if not (0.0 <= low <= high <= 1.0):
            raise ConfigError(
                f"evaluator 'cascade' requires 0 <= escalate_low <= escalate_high <= 1, got [{low}, {high}]."
            )

        self._fn = _import_callable(spec.verifier_fn) if spec.verifier_fn else None
        self._url = spec.verifier_url
        self.escalate_low = low
        self.escalate_high = high
        self.threshold = spec.pass_threshold
        self._judge_eval = LLMJudgeEvaluator(
            EvaluatorSpec(
                type="llm_judge",
                name=spec.name,
                rubric=spec.rubric,
                pass_threshold=spec.pass_threshold,
            )
        )

    async def _run_stage1(self, ctx: EvalContext) -> tuple[float, str | None]:
        if self._fn is not None:
            out = self._fn(ctx.input, ctx.response_text)
            if asyncio.iscoroutine(out):
                out = await out
            return _normalize_verifier_output(out)

        assert self._url is not None
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                self._url,
                json={"input": ctx.input, "response": ctx.response_text},
            )
            resp.raise_for_status()
            return _normalize_verifier_output(resp.json())

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()

        stage1_score, stage1_reason = await self._run_stage1(ctx)

        # Confident fast-path decision: skip expensive frontier LLM judge.
        if stage1_score >= self.escalate_high:
            return self._result(
                EvalStatus.PASS,
                score=stage1_score,
                reasoning=stage1_reason or f"Stage-1 verifier confident PASS ({stage1_score:.2f} >= {self.escalate_high:.2f})",
                metadata={
                    "decision_source": "stage1_verifier",
                    "escalated": False,
                    "stage1_score": stage1_score,
                },
            )
        if stage1_score < self.escalate_low:
            return self._result(
                EvalStatus.FAIL,
                score=stage1_score,
                reasoning=stage1_reason or f"Stage-1 verifier confident FAIL ({stage1_score:.2f} < {self.escalate_low:.2f})",
                metadata={
                    "decision_source": "stage1_verifier",
                    "escalated": False,
                    "stage1_score": stage1_score,
                },
            )

        # Borderline confidence -> escalate to frontier LLM judge.
        if ctx.judge is None:
            passed = stage1_score >= self.threshold
            return self._result(
                EvalStatus.PASS if passed else EvalStatus.FAIL,
                score=stage1_score,
                reasoning=(
                    f"Borderline Stage-1 score ({stage1_score:.2f}); no LLM judge configured to escalate."
                ),
                metadata={
                    "decision_source": "stage1_fallback_no_judge",
                    "escalated": False,
                    "stage1_score": stage1_score,
                },
            )

        judge_res = await self._judge_eval.evaluate(ctx)
        meta = dict(judge_res.metadata)
        meta.update(
            {
                "decision_source": "escalated_judge",
                "escalated": True,
                "stage1_score": stage1_score,
            }
        )
        return EvalResult(
            evaluator_type=self.type,
            name=self.spec.name,
            status=judge_res.status,
            score=judge_res.score,
            reasoning=f"[Escalated from stage1={stage1_score:.2f}] {judge_res.reasoning or ''}".strip(),
            judge_tokens=judge_res.judge_tokens,
            judge_prompt_tokens=judge_res.judge_prompt_tokens,
            judge_completion_tokens=judge_res.judge_completion_tokens,
            metadata=meta,
        )
