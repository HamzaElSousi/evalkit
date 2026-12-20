"""Decision-model evaluators:
1. `decision_model`: scores classifiers/routers (label + optional confidence) and emits
   structured metadata so RunEngine computes F1, confusion matrix, ECE, and cost loss.
2. `gemini_decision`: native Google Gemini Decisions API (/v1beta/decisions, models
   `gemini-decision-2` / `gemini-decision-1`) evaluating `noul` (yes/no), `choice`, and
   `score` rubric questions in a single forward pass with 0 output tokens and calibrated
   probabilities + confidence.
3. `cascade`: tiered verifier -> frontier LLM-as-judge escalation. Runs a fast/cheap
   Stage-1 verifier (`verifier_fn`, `verifier_url`, or `verifier_decision_model` via
   Gemini Decisions API) and only calls the expensive generative LLM judge when Stage-1
   falls inside the uncertain escalation band `[escalate_low, escalate_high)`.
"""

from __future__ import annotations

import asyncio
import json
import os

import httpx

from evalkit.evaluators.base import EvalContext, Evaluator
from evalkit.evaluators.llm_judge import LLMJudgeEvaluator
from evalkit.llm_client import GEMINI_DECISIONS_URL, GeminiDecisionClient, LLMError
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


def _format_decision_input(ctx: EvalContext) -> str:
    if ctx.transcript and len(ctx.transcript) > 2:
        convo = "\n".join(f"{t.role.upper()}: {t.content}" for t in ctx.transcript)
        return f"Conversation transcript:\n{convo}\n\nFinal assistant response:\n{ctx.response_text}"
    return f"User input:\n{ctx.input}\n\nAssistant response:\n{ctx.response_text}"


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
                    "Could not extract predicted label"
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


class GeminiDecisionEvaluator(Evaluator):
    """Native Google Gemini Decisions API evaluator (/v1beta/decisions).

    Supports all three zero-output-token question types:
    - `noul` (yes/no probability in [0, 1] + confidence)
    - `choice` (single-select classification with per-option probabilities -> feeds F1/ECE)
    - `score` (ordered rubric levels returning expected score normalized to [0, 1])
    """

    type = "gemini_decision"

    def __init__(self, spec: EvaluatorSpec) -> None:
        super().__init__(spec)
        qtype = spec.question_type.lower()
        if qtype not in ("noul", "choice", "score"):
            raise ConfigError(
                f"evaluator 'gemini_decision' question_type must be noul, choice, or score; got {spec.question_type!r}."
            )
        instructions = spec.instructions or spec.rubric
        if not instructions:
            raise ConfigError(
                "evaluator 'gemini_decision' requires 'instructions' (or 'rubric')."
            )
        if qtype == "choice":
            if not isinstance(spec.criteria, dict) or len(spec.criteria) < 2:
                raise ConfigError(
                    "evaluator 'gemini_decision' with question_type='choice' requires 'criteria' mapping >= 2 options."
                )
            if not spec.expected_label:
                raise ConfigError(
                    "evaluator 'gemini_decision' with question_type='choice' requires 'expected_label'."
                )
        if qtype == "score":
            if not isinstance(spec.criteria, list) or len(spec.criteria) < 2:
                raise ConfigError(
                    "evaluator 'gemini_decision' with question_type='score' requires 'criteria' list of >= 2 rubric levels."
                )

        self.qtype = qtype
        self.instructions = instructions
        self.criteria = spec.criteria
        self.model = spec.decision_model
        self.expected_label = spec.expected_label
        self.threshold = spec.pass_threshold
        self.min_confidence = spec.min_confidence
        self.case_sensitive = spec.case_sensitive
        self.api_key_env = spec.api_key_env or "GEMINI_API_KEY"
        self.url = spec.decision_url or os.environ.get("EVALKIT_DECISION_URL") or GEMINI_DECISIONS_URL

    def _build_question(self) -> dict:
        q: dict = {"type": self.qtype, "instructions": self.instructions}
        if self.criteria is not None:
            q["criteria"] = self.criteria
        return q

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()

        api_key = os.environ.get(self.api_key_env, "")
        try:
            client = GeminiDecisionClient(api_key=api_key, model=self.model, url=self.url)
        except LLMError as exc:
            return self._result(EvalStatus.SKIP, reasoning=f"Gemini Decision unavailable: {exc}")

        try:
            res = await client.decide(
                _format_decision_input(ctx),
                {"eval": self._build_question()},
            )
        except LLMError as exc:
            return self._result(EvalStatus.SKIP, reasoning=f"Gemini Decision unavailable: {exc}")
        finally:
            await client.aclose()

        ans = res.answers.get("eval")
        if not isinstance(ans, dict):
            return self._result(
                EvalStatus.SKIP,
                reasoning="Gemini Decision response missing 'eval' answer.",
                judge_tokens=res.input_tokens,
                judge_prompt_tokens=res.input_tokens,
                judge_completion_tokens=0,
            )

        confidence = float(ans["confidence"]) if ans.get("confidence") is not None else None
        conf_ok = True if self.min_confidence is None else (
            confidence is not None and confidence >= self.min_confidence
        )

        if self.qtype == "noul":
            raw_prob = ans.get("noul") if ans.get("noul") is not None else ans.get("value", 0.0)
            prob = max(0.0, min(1.0, float(raw_prob)))
            ok = (prob >= self.threshold) and conf_ok
            conf_s = f", confidence={confidence:.3f}" if confidence is not None else ""
            return self._result(
                EvalStatus.PASS if ok else EvalStatus.FAIL,
                score=prob,
                reasoning=f"gemini_decision ({self.model}) noul prob={prob:.3f}{conf_s}",
                judge_tokens=res.input_tokens,
                judge_prompt_tokens=res.input_tokens,
                judge_completion_tokens=0,
                metadata={
                    "decision_source": "gemini_decision",
                    "decision_model": self.model,
                    "question_type": "noul",
                    "confidence": confidence,
                },
            )

        if self.qtype == "choice":
            probs = ans.get("probabilities") or {}
            raw_choice = ans.get("choice") if ans.get("choice") is not None else ans.get("value")
            if raw_choice is None and isinstance(probs, dict) and probs:
                raw_choice = max(probs.items(), key=lambda kv: float(kv[1]))[0]
            predicted = str(raw_choice or "")
            pred_cmp = predicted if self.case_sensitive else predicted.strip().lower()
            exp_cmp = (
                self.expected_label
                if self.case_sensitive
                else (self.expected_label or "").strip().lower()
            )
            ok = (pred_cmp == exp_cmp) and conf_ok
            conf_s = f", confidence={confidence:.3f}" if confidence is not None else ""
            return self._result(
                EvalStatus.PASS if ok else EvalStatus.FAIL,
                score=1.0 if ok else 0.0,
                reasoning=f"gemini_decision ({self.model}) choice={predicted!r} (expected {self.expected_label!r}{conf_s})",
                judge_tokens=res.input_tokens,
                judge_prompt_tokens=res.input_tokens,
                judge_completion_tokens=0,
                metadata={
                    "decision_source": "gemini_decision",
                    "decision_model": self.model,
                    "question_type": "choice",
                    "expected_label": exp_cmp,
                    "predicted_label": pred_cmp,
                    "confidence": confidence,
                    "probabilities": probs,
                },
            )

        # question_type == "score"
        assert isinstance(self.criteria, list)
        max_level = max(1, len(self.criteria) - 1)
        raw_score = float(ans.get("score", 0.0))
        norm_score = max(0.0, min(1.0, raw_score / max_level))
        ok = (norm_score >= self.threshold) and conf_ok
        conf_s = f", confidence={confidence:.3f}" if confidence is not None else ""
        return self._result(
            EvalStatus.PASS if ok else EvalStatus.FAIL,
            score=norm_score,
            reasoning=f"gemini_decision ({self.model}) score={raw_score:.2f}/{max_level} (norm={norm_score:.3f}{conf_s})",
            judge_tokens=res.input_tokens,
            judge_prompt_tokens=res.input_tokens,
            judge_completion_tokens=0,
            metadata={
                "decision_source": "gemini_decision",
                "decision_model": self.model,
                "question_type": "score",
                "raw_score": raw_score,
                "max_level": max_level,
                "confidence": confidence,
                "probabilities": ans.get("probabilities") or {},
            },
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

    Stage 1 calls one of:
    - a local Python verifier (`verifier_fn: "module:callable"`),
    - an HTTP verifier endpoint (`verifier_url`), or
    - Google's Gemini Decisions API (`verifier_decision_model: "gemini-decision-2"`).

    When Stage-1 score falls inside the uncertain band `[escalate_low, escalate_high)`,
    the case escalates to an `LLMJudgeEvaluator` using `rubric`. High-confidence passes
    and fails skip the generative frontier judge completely.
    """

    type = "cascade"

    def __init__(self, spec: EvaluatorSpec) -> None:
        super().__init__(spec)
        if not spec.verifier_fn and not spec.verifier_url and not spec.verifier_decision_model:
            raise ConfigError(
                "evaluator 'cascade' requires 'verifier_fn', 'verifier_url', or 'verifier_decision_model'."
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
        self._decision_model = spec.verifier_decision_model
        self._decision_url = (
            spec.decision_url or os.environ.get("EVALKIT_DECISION_URL") or GEMINI_DECISIONS_URL
        )
        self._api_key_env = spec.api_key_env or "GEMINI_API_KEY"
        self.rubric = spec.rubric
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

    async def _run_stage1(self, ctx: EvalContext) -> tuple[float, str | None, int]:
        if self._decision_model:
            api_key = os.environ.get(self._api_key_env, "")
            client = GeminiDecisionClient(
                api_key=api_key, model=self._decision_model, url=self._decision_url
            )
            try:
                res = await client.decide(
                    _format_decision_input(ctx),
                    {"verify": {"type": "noul", "instructions": self.rubric}},
                )
            finally:
                await client.aclose()
            ans = res.answers.get("verify") or {}
            raw_prob = ans.get("noul") if ans.get("noul") is not None else ans.get("value", 0.5)
            prob = max(0.0, min(1.0, float(raw_prob)))
            conf = ans.get("confidence")
            conf_s = f", confidence={float(conf):.3f}" if conf is not None else ""
            return prob, f"{self._decision_model} noul prob={prob:.3f}{conf_s}", res.input_tokens

        if self._fn is not None:
            out = self._fn(ctx.input, ctx.response_text)
            if asyncio.iscoroutine(out):
                out = await out
            s, r = _normalize_verifier_output(out)
            return s, r, 0

        assert self._url is not None
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                self._url,
                json={"input": ctx.input, "response": ctx.response_text},
            )
            resp.raise_for_status()
            s, r = _normalize_verifier_output(resp.json())
            return s, r, 0

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()

        try:
            stage1_score, stage1_reason, stage1_tokens = await self._run_stage1(ctx)
        except LLMError as exc:
            return self._result(EvalStatus.SKIP, reasoning=f"Cascade Stage-1 unavailable: {exc}")

        stage1_source = (
            f"gemini_decision:{self._decision_model}" if self._decision_model else "stage1_verifier"
        )

        # Confident fast-path decision: skip expensive frontier LLM judge.
        if stage1_score >= self.escalate_high:
            return self._result(
                EvalStatus.PASS,
                score=stage1_score,
                reasoning=stage1_reason
                or f"Stage-1 verifier confident PASS ({stage1_score:.2f} >= {self.escalate_high:.2f})",
                judge_tokens=stage1_tokens,
                judge_prompt_tokens=stage1_tokens,
                judge_completion_tokens=0,
                metadata={
                    "decision_source": stage1_source,
                    "escalated": False,
                    "stage1_score": stage1_score,
                },
            )
        if stage1_score < self.escalate_low:
            return self._result(
                EvalStatus.FAIL,
                score=stage1_score,
                reasoning=stage1_reason
                or f"Stage-1 verifier confident FAIL ({stage1_score:.2f} < {self.escalate_low:.2f})",
                judge_tokens=stage1_tokens,
                judge_prompt_tokens=stage1_tokens,
                judge_completion_tokens=0,
                metadata={
                    "decision_source": stage1_source,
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
                judge_tokens=stage1_tokens,
                judge_prompt_tokens=stage1_tokens,
                judge_completion_tokens=0,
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
            judge_tokens=stage1_tokens + judge_res.judge_tokens,
            judge_prompt_tokens=stage1_tokens + judge_res.judge_prompt_tokens,
            judge_completion_tokens=judge_res.judge_completion_tokens,
            metadata=meta,
        )
