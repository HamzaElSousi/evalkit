from evalkit.evaluators.registry import default_registry
from evalkit.loader import load_suite_dict
from evalkit.runner import RunEngine, _percentile
from evalkit.target import TargetResponse
from tests.conftest import FakeJudge, FakeTarget


def test_percentile_interpolates():
    assert _percentile([10, 20, 30, 40], 50) == 25.0
    assert _percentile([5], 95) == 5.0
    assert _percentile([], 50) == 0.0


def suite_with(target_block_tests):
    return load_suite_dict({"name": "S", "tests": target_block_tests})


async def test_run_aggregates_pass_rate_and_latency():
    suite = suite_with(
        [
            {"id": "a", "input": "q1", "evaluators": [{"type": "substring_contains", "value": "ok"}]},
            {"id": "b", "input": "q2", "evaluators": [{"type": "substring_contains", "value": "ok"}]},
        ]
    )
    target = FakeTarget(
        {
            "q1": TargetResponse(text="ok", latency_ms=100.0),
            "q2": TargetResponse(text="nope", latency_ms=300.0),
        }
    )
    result = await RunEngine(suite, target=target, registry=default_registry).run()
    assert result.stats.total == 2
    assert result.stats.passed == 1
    assert result.stats.pass_rate == 0.5
    assert result.stats.latency_max == 300.0


async def test_target_error_fails_case_without_evaluating():
    suite = suite_with(
        [{"id": "a", "input": "q", "evaluators": [{"type": "substring_contains", "value": "x"}]}]
    )
    target = FakeTarget({"q": TargetResponse(text=None, latency_ms=5.0, error="boom")})
    result = await RunEngine(suite, target=target, registry=default_registry).run()
    case = result.cases[0]
    assert case.passed is False
    assert case.target_error == "boom"
    assert case.results == []


async def test_judge_tokens_and_cost_aggregate():
    suite = suite_with(
        [{"id": "a", "input": "q", "evaluators": [{"type": "llm_judge", "rubric": "ok"}]}]
    )
    suite.llm_judge.model = "anthropic/claude-3.5-haiku"
    target = FakeTarget({"q": TargetResponse(text="answer", latency_ms=10.0)})
    judge = FakeJudge(chat_responses=['{"score": 0.9}'], tokens=1_000_000)
    result = await RunEngine(suite, target=target, judge=judge, registry=default_registry).run()
    assert result.stats.judge_tokens == 1_000_000
    assert result.stats.cost_usd == 1.0  # $1/M for haiku


async def test_skip_does_not_fail_case():
    suite = suite_with(
        [{"id": "a", "input": "q", "evaluators": [{"type": "llm_judge", "rubric": "ok"}]}]
    )
    target = FakeTarget({"q": TargetResponse(text="answer", latency_ms=10.0)})
    judge = FakeJudge(chat_responses=["bad", "bad", "bad"])  # malformed -> SKIP
    result = await RunEngine(suite, target=target, judge=judge, registry=default_registry).run()
    assert result.cases[0].passed is True  # SKIP is not a failure
