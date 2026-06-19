"""Provider/base_url resolution for the judge client (no network calls)."""

import pytest

from evalkit.llm_client import LLMError, OpenRouterClient
from evalkit.loader import load_suite_dict
from evalkit.models import JudgeConfig


def _suite(judge: dict):
    return load_suite_dict(
        {
            "name": "x",
            "llm_judge": judge,
            "tests": [{"id": "a", "input": "q", "evaluators": [{"type": "json_valid"}]}],
        }
    )


def test_default_provider_is_openrouter():
    assert JudgeConfig().resolved_base_url() == "https://openrouter.ai/api/v1"


def test_ollama_provider_resolves_local_url():
    suite = _suite({"provider": "ollama", "model": "gemma4:e4b"})
    assert suite.llm_judge.resolved_base_url() == "http://localhost:11434/v1"


def test_explicit_base_url_overrides_provider():
    jc = JudgeConfig(provider="ollama", base_url="http://gpu-box:11434/v1")
    assert jc.resolved_base_url() == "http://gpu-box:11434/v1"


def test_client_requires_key_for_openrouter():
    with pytest.raises(LLMError, match="API key"):
        OpenRouterClient(api_key="", model="m")  # default base_url is OpenRouter


def test_client_allows_no_key_for_local_provider():
    c = OpenRouterClient(api_key="", model="gemma4:e4b", base_url="http://localhost:11434/v1")
    assert c._chat_url == "http://localhost:11434/v1/chat/completions"
    assert c._embed_url == "http://localhost:11434/v1/embeddings"
