"""Tests for engine concurrency separation, split token pricing, and native judge clients."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from evalkit.cost import estimate_cost
from evalkit.evaluators.registry import default_registry
from evalkit.llm_client import (
    AnthropicClient,
    ChatResult,
    GeminiClient,
    LLMError,
    OpenAIClient,
    build_llm_client,
)
from evalkit.loader import load_suite_dict
from evalkit.models import JudgeConfig
from evalkit.runner import RunEngine
from evalkit.target import Target, TargetResponse


def test_split_input_output_cost_estimation():
    # gpt-4o-mini: $0.15/1M in, $0.60/1M out
    cost = estimate_cost("gpt-4o-mini", prompt_tokens=1_000_000, completion_tokens=500_000)
    assert cost == pytest.approx(0.45)

    # Free models always cost $0 regardless of split tokens
    assert estimate_cost("google/gemma-4-31b-it:free", prompt_tokens=500_000, completion_tokens=500_000) == 0.0

    # Legacy total_tokens fallback still works identically
    assert estimate_cost("anthropic/claude-3.5-haiku", 1_000_000) == pytest.approx(1.0)


def test_judge_config_resolves_native_providers():
    oa = JudgeConfig(provider="openai", model="gpt-4o-mini")
    assert oa.resolved_base_url() == "https://api.openai.com/v1"
    assert oa.resolved_api_key_env() == "OPENAI_API_KEY"

    an = JudgeConfig(provider="anthropic", model="claude-3-5-haiku-latest")
    assert an.resolved_base_url() == "https://api.anthropic.com/v1"
    assert an.resolved_api_key_env() == "ANTHROPIC_API_KEY"

    gm = JudgeConfig(provider="gemini", model="gemini-2.5-flash")
    assert gm.resolved_base_url() == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert gm.resolved_api_key_env() == "GEMINI_API_KEY"

    ol = JudgeConfig(provider="ollama", model="qwen3:4b")
    assert ol.resolved_api_key_env() == ""


async def test_anthropic_client_parses_messages_and_usage():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode())
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": '{"score": 0.9, "reasoning": "solid"}'}],
                "usage": {"input_tokens": 120, "output_tokens": 30},
            },
        )

    client = AnthropicClient(api_key="sk-ant-test", model="claude-3-5-haiku-latest")
    await client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))

    res = await client.chat(
        [
            {"role": "system", "content": "Be strict."},
            {"role": "user", "content": "Score this."},
        ],
        max_tokens=256,
    )
    await client.aclose()

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["body"]["system"] == "Be strict."
    assert captured["body"]["messages"] == [{"role": "user", "content": "Score this."}]
    assert res.content == '{"score": 0.9, "reasoning": "solid"}'
    assert res.prompt_tokens == 120
    assert res.completion_tokens == 30
    assert res.total_tokens == 150


async def test_anthropic_client_embed_raises_clear_error():
    client = AnthropicClient(api_key="sk-ant-test", model="claude-3-5-haiku-latest")
    with pytest.raises(LLMError, match="embeddings"):
        await client.embed("hello")
    await client.aclose()


def test_build_llm_client_factory():
    c1 = build_llm_client(JudgeConfig(provider="anthropic", model="claude-3-5-haiku-latest"), api_key="k")
    assert isinstance(c1, AnthropicClient)
    c2 = build_llm_client(JudgeConfig(provider="openai", model="gpt-4o-mini"), api_key="k")
    assert isinstance(c2, OpenAIClient)
    c3 = build_llm_client(JudgeConfig(provider="gemini", model="gemini-2.5-flash"), api_key="k")
    assert isinstance(c3, GeminiClient)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        build_llm_client(JudgeConfig(provider="gemini", model="gemini-2.5-flash"), api_key="")


async def test_separate_target_and_judge_concurrency():
    suite = load_suite_dict(
        {
            "name": "ConcurrencyTest",
            "target": {"type": "http", "url": "http://example", "model": "gpt-4o-mini"},
            "llm_judge": {"provider": "openai", "model": "gpt-4o-mini"},
            "target_concurrency": 4,
            "judge_concurrency": 1,
            "tests": [
                {"id": f"c{i}", "input": f"q{i}", "evaluators": [{"type": "llm_judge", "rubric": "ok"}]}
                for i in range(4)
            ],
        }
    )

    class SlowTarget(Target):
        def __init__(self):
            self.active = 0
            self.max_active = 0

        async def call(self, input_text: str) -> TargetResponse:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.02)
            self.active -= 1
            return TargetResponse(
                text="ok",
                latency_ms=20.0,
                usage={"prompt_tokens": 1000, "completion_tokens": 500},
            )

    class SlowJudge:
        def __init__(self):
            self.active = 0
            self.max_active = 0

        async def chat(self, messages, max_tokens=512):
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            await asyncio.sleep(0.02)
            self.active -= 1
            return ChatResult('{"score": 0.9, "reasoning": "good"}', 300, prompt_tokens=200, completion_tokens=100)

    tgt = SlowTarget()
    jdg = SlowJudge()
    result = await RunEngine(suite, target=tgt, judge=jdg, registry=default_registry).run()

    assert tgt.max_active >= 2  # target ran concurrently
    assert jdg.max_active == 1  # judge strictly bounded to 1
    assert result.stats.target_tokens == 4 * 1500
    assert result.stats.target_cost_usd > 0
    assert result.stats.judge_prompt_tokens == 4 * 200
    assert result.stats.judge_completion_tokens == 4 * 100
    assert result.stats.judge_cost_usd > 0
    assert result.stats.cost_usd == pytest.approx(
        result.stats.judge_cost_usd + result.stats.target_cost_usd
    )
