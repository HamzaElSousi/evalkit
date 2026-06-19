"""Shared test fixtures — fakes only, no real API calls ever happen in the suite."""

from __future__ import annotations

import pytest

from evalkit.llm_client import ChatResult, LLMError
from evalkit.target import Target, TargetResponse


class FakeJudge:
    """Stand-in for OpenRouterClient.

    chat_responses: list of strings (or LLMError instances) returned in order.
    embeddings: dict mapping text -> vector for embed().
    """

    def __init__(self, chat_responses=None, embeddings=None, tokens=10):
        self._chat = list(chat_responses or [])
        self._embeddings = embeddings or {}
        self.tokens = tokens
        self.chat_calls = 0
        self.embed_calls = 0

    async def chat(self, messages, max_tokens=512):
        self.chat_calls += 1
        if not self._chat:
            raise LLMError("no scripted chat response")
        item = self._chat.pop(0)
        if isinstance(item, Exception):
            raise item
        return ChatResult(item, self.tokens)

    async def embed(self, text):
        self.embed_calls += 1
        if text not in self._embeddings:
            raise LLMError(f"no scripted embedding for {text!r}")
        return self._embeddings[text]

    async def aclose(self):
        pass


class FakeTarget(Target):
    """Returns scripted responses keyed by input, or a default."""

    def __init__(self, responses: dict[str, TargetResponse], default=None):
        self.responses = responses
        self.default = default
        self.calls: list[str] = []

    async def call(self, input_text: str) -> TargetResponse:
        self.calls.append(input_text)
        return self.responses.get(input_text, self.default)

    async def aclose(self) -> None:
        pass


@pytest.fixture
def fake_judge():
    return FakeJudge


@pytest.fixture
def make_target_response():
    def _make(text, latency_ms=100.0, error=None):
        return TargetResponse(text=text, latency_ms=latency_ms, error=error)

    return _make
