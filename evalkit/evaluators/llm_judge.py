"""LLM-as-judge evaluator: rubric + response -> 0..1 score.

Reliability (PRD): the judge returns strict JSON {"score", "reasoning"}. Malformed
JSON is retried up to 2 times, then the case is marked SKIP — the run never crashes
on a bad judge response.
"""

from __future__ import annotations

import json
import re

from evalkit.evaluators.base import EvalContext, Evaluator
from evalkit.llm_client import LLMError
from evalkit.models import ConfigError, EvalResult, EvalStatus

MAX_JSON_RETRIES = 2

JUDGE_SYSTEM = """You are EvalJudge, a strict, impartial evaluator of AI responses.
You are given a rubric and a response. Score how well the response satisfies the
rubric on a scale from 0.0 (completely fails) to 1.0 (fully satisfies).

Respond with ONLY a JSON object, no prose and no markdown fences:
{"score": <float 0..1>, "reasoning": "<one or two sentences explaining the score>"}"""


def extract_json_object(text: str) -> dict:
    """Pull a JSON object out of an LLM response, tolerating fences and prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("Judge response contains no JSON object")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"Judge JSON is malformed: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMError(f"Judge JSON is {type(parsed).__name__}, expected object")
    return parsed


def _coerce_score(obj: dict) -> float:
    if "score" not in obj:
        raise LLMError("Judge JSON has no 'score' field")
    try:
        score = float(obj["score"])
    except (TypeError, ValueError) as exc:
        raise LLMError(f"Judge 'score' is not a number: {obj['score']!r}") from exc
    return max(0.0, min(1.0, score))


class LLMJudgeEvaluator(Evaluator):
    type = "llm_judge"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        if not spec.rubric:
            raise ConfigError("evaluator 'llm_judge' requires a 'rubric'.")
        self.rubric = spec.rubric
        self.threshold = spec.pass_threshold

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        if ctx.judge is None:
            return self._result(EvalStatus.SKIP, reasoning="No LLM judge configured.")

        if ctx.transcript and len(ctx.transcript) > 2:
            convo = "\n".join(f"{t.role.upper()}: {t.content}" for t in ctx.transcript)
            user = (
                f"Rubric:\n{self.rubric}\n\n"
                f"Full conversation transcript:\n{convo}\n\n"
                f"Final assistant response to evaluate:\n{ctx.response_text}\n\n"
                "Return the JSON object now."
            )
        else:
            user = (
                f"Rubric:\n{self.rubric}\n\n"
                f"User input:\n{ctx.input}\n\n"
                f"Response to evaluate:\n{ctx.response_text}\n\n"
                "Return the JSON object now."
            )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ]

        tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        last_error = "unknown error"
        for attempt in range(1 + MAX_JSON_RETRIES):
            try:
                chat = await ctx.judge.chat(messages, max_tokens=512)
            except LLMError as exc:
                # HTTP-level failure (already retried inside the client) — SKIP.
                return self._result(
                    EvalStatus.SKIP,
                    reasoning=f"Judge unavailable: {exc}",
                    judge_tokens=tokens,
                    judge_prompt_tokens=prompt_tokens,
                    judge_completion_tokens=completion_tokens,
                )
            tokens += chat.total_tokens
            prompt_tokens += getattr(chat, "prompt_tokens", 0)
            completion_tokens += getattr(chat, "completion_tokens", 0)
            try:
                obj = extract_json_object(chat.content)
                score = _coerce_score(obj)
            except LLMError as exc:
                last_error = str(exc)
                messages = messages[:2] + [
                    {"role": "assistant", "content": chat.content[:1000]},
                    {
                        "role": "user",
                        "content": "That was not valid JSON. Respond again with ONLY the "
                        '{"score", "reasoning"} object, nothing else.',
                    },
                ]
                continue

            reasoning = str(obj.get("reasoning", "")).strip() or None
            passed = score >= self.threshold
            return self._result(
                EvalStatus.PASS if passed else EvalStatus.FAIL,
                score=score,
                reasoning=reasoning,
                judge_tokens=tokens,
                judge_prompt_tokens=prompt_tokens,
                judge_completion_tokens=completion_tokens,
            )

        return self._result(
            EvalStatus.SKIP,
            reasoning=f"Judge returned malformed JSON after {1 + MAX_JSON_RETRIES} attempts ({last_error}).",
            judge_tokens=tokens,
            judge_prompt_tokens=prompt_tokens,
            judge_completion_tokens=completion_tokens,
        )
