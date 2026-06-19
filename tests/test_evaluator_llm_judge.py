from evalkit.evaluators.base import EvalContext
from evalkit.evaluators.llm_judge import LLMJudgeEvaluator, extract_json_object
from evalkit.llm_client import LLMError
from evalkit.models import EvalStatus, EvaluatorSpec
from tests.conftest import FakeJudge


def make(rubric="be good", threshold=0.7):
    return LLMJudgeEvaluator(EvaluatorSpec(type="llm_judge", rubric=rubric, pass_threshold=threshold))


def ctx(judge, text="an answer"):
    return EvalContext(input="q", response_text=text, latency_ms=10.0, judge=judge)


def test_extract_handles_fences_and_prose():
    assert extract_json_object('```json\n{"score": 0.5}\n```')["score"] == 0.5
    assert extract_json_object('Here: {"score": 1.0, "reasoning": "ok"} done')["score"] == 1.0


async def test_judge_pass():
    judge = FakeJudge(chat_responses=['{"score": 0.9, "reasoning": "great"}'])
    r = await make(threshold=0.8).evaluate(ctx(judge))
    assert r.status is EvalStatus.PASS
    assert r.score == 0.9
    assert r.reasoning == "great"
    assert r.judge_tokens == 10


async def test_judge_fail_below_threshold():
    judge = FakeJudge(chat_responses=['{"score": 0.4, "reasoning": "meh"}'])
    r = await make(threshold=0.8).evaluate(ctx(judge))
    assert r.status is EvalStatus.FAIL
    assert r.score == 0.4


async def test_judge_retries_then_succeeds():
    judge = FakeJudge(chat_responses=["garbage", '{"score": 1.0}'])
    r = await make().evaluate(ctx(judge))
    assert r.status is EvalStatus.PASS
    assert judge.chat_calls == 2
    assert r.judge_tokens == 20  # tokens accrue across retries


async def test_judge_malformed_after_retries_skips():
    judge = FakeJudge(chat_responses=["bad", "still bad", "nope"])
    r = await make().evaluate(ctx(judge))
    assert r.status is EvalStatus.SKIP
    assert judge.chat_calls == 3  # 1 + 2 retries


async def test_judge_http_error_skips():
    judge = FakeJudge(chat_responses=[LLMError("429 rate limited")])
    r = await make().evaluate(ctx(judge))
    assert r.status is EvalStatus.SKIP
    assert "unavailable" in (r.reasoning or "")


async def test_no_judge_configured_skips():
    r = await make().evaluate(EvalContext(input="q", response_text="x", latency_ms=1.0, judge=None))
    assert r.status is EvalStatus.SKIP


async def test_score_clamped():
    judge = FakeJudge(chat_responses=['{"score": 5}'])
    r = await make().evaluate(ctx(judge))
    assert r.score == 1.0
