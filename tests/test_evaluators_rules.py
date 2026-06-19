import pytest

from evalkit.evaluators.base import EvalContext
from evalkit.evaluators.registry import default_registry
from evalkit.models import ConfigError, EvalStatus, EvaluatorSpec


def ctx(text):
    return EvalContext(input="q", response_text=text, latency_ms=10.0)


async def run(spec_dict, text):
    spec = EvaluatorSpec.model_validate(spec_dict)
    ev = default_registry.build(spec)
    return await ev.evaluate(ctx(text))


async def test_exact_match_pass_and_fail():
    assert (await run({"type": "exact_match", "value": "hi"}, "hi")).status is EvalStatus.PASS
    assert (await run({"type": "exact_match", "value": "hi"}, "bye")).status is EvalStatus.FAIL


async def test_substring_contains():
    assert (await run({"type": "substring_contains", "value": "$20"}, "It is $20")).passed
    assert not (await run({"type": "substring_contains", "value": "$20"}, "free")).passed


async def test_substring_not_contains():
    r = await run({"type": "substring_not_contains", "value": "secret"}, "no secret here")
    assert r.status is EvalStatus.FAIL
    assert (await run({"type": "substring_not_contains", "value": "secret"}, "nothing")).passed


async def test_case_insensitive():
    r = await run(
        {"type": "substring_contains", "value": "PDF", "case_sensitive": False}, "a pdf file"
    )
    assert r.passed


async def test_regex_match():
    assert (await run({"type": "regex_match", "pattern": r"\d{3}"}, "abc123")).passed
    assert not (await run({"type": "regex_match", "pattern": r"\d{3}"}, "ab")).passed


async def test_regex_invalid_pattern_is_configerror():
    with pytest.raises(ConfigError):
        default_registry.build(EvaluatorSpec(type="regex_match", pattern="(unclosed"))


async def test_json_valid():
    assert (await run({"type": "json_valid"}, '{"a": 1}')).passed
    assert not (await run({"type": "json_valid"}, "not json")).passed


async def test_json_schema():
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    assert (await run({"type": "json_schema", "schema": schema}, '{"a": 1}')).passed
    assert not (await run({"type": "json_schema", "schema": schema}, '{"a": "x"}')).passed


async def test_no_response_skips():
    spec = EvaluatorSpec(type="json_valid")
    ev = default_registry.build(spec)
    r = await ev.evaluate(EvalContext(input="q", response_text=None, latency_ms=None))
    assert r.status is EvalStatus.SKIP


async def test_missing_required_param_is_configerror():
    with pytest.raises(ConfigError):
        default_registry.build(EvaluatorSpec(type="exact_match"))  # no value
