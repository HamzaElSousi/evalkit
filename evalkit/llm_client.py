"""Async clients for LLM judges and embeddings.

Supports:
- OpenRouter (default OpenAI-compatible provider)
- Ollama / any OpenAI-compatible local or hosted server
- Native OpenAI (`provider: openai`)
- Native Anthropic Messages API (`provider: anthropic`)

Reliability pattern:
- Exponential backoff on 429 / 5xx / transport errors
- Hard, clear failure on 401/403 (bad API key)
- Any failure raises LLMError; evaluators decide whether to SKIP
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from evalkit.models import JudgeConfig

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com/v1"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
OLLAMA_BASE_URL = "http://localhost:11434/v1"
ANTHROPIC_VERSION = "2023-06-01"

APP_URL = "https://github.com/HamzaElSousi/evalkit"
APP_TITLE = "EvalKit"


class LLMError(Exception):
    """Raised when the LLM cannot produce a usable response."""


class ChatResult:
    __slots__ = ("content", "total_tokens", "prompt_tokens", "completion_tokens")

    def __init__(
        self,
        content: str,
        total_tokens: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        self.content = content
        self.prompt_tokens = int(prompt_tokens or 0)
        self.completion_tokens = int(completion_tokens or 0)
        computed = self.prompt_tokens + self.completion_tokens
        self.total_tokens = int(total_tokens or computed or 0)


class OpenRouterClient:
    """OpenAI-compatible chat/embeddings client (OpenRouter, OpenAI, Ollama)."""

    provider_label = "OpenRouter"

    def __init__(
        self,
        api_key: str,
        model: str,
        embed_model: str = "text-embedding-3-small",
        base_url: str = OPENROUTER_BASE_URL,
        temperature: float = 0.1,
        timeout: float = 90.0,
        max_http_retries: int = 3,
        retry_base_delay: float = 5.0,
        require_api_key: bool | None = None,
    ) -> None:
        # OpenRouter & OpenAI require a key; local providers like Ollama do not.
        needs_key = (
            require_api_key
            if require_api_key is not None
            else ("openrouter.ai" in base_url or "api.openai.com" in base_url)
        )
        if not api_key and needs_key:
            if "generativelanguage.googleapis.com" in base_url or self.provider_label == "Gemini":
                env_hint = "GEMINI_API_KEY"
            elif "api.openai.com" in base_url:
                env_hint = "OPENAI_API_KEY"
            else:
                env_hint = "OPENROUTER_API_KEY"
            raise LLMError(
                f"No API key provided for the {self.provider_label} judge. Set {env_hint} "
                "(or the api_key_env named in your suite)."
            )
        self.model = model
        self.embed_model = embed_model
        self.temperature = temperature
        self.max_http_retries = max_http_retries
        self.retry_base_delay = retry_base_delay
        self._chat_url = f"{base_url.rstrip('/')}/chat/completions"
        self._embed_url = f"{base_url.rstrip('/')}/embeddings"
        headers = {"Content-Type": "application/json"}
        if "openrouter.ai" in base_url:
            headers["X-Title"] = APP_TITLE
            headers["HTTP-Referer"] = APP_URL
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.AsyncClient(timeout=timeout, headers=headers)

    async def chat(self, messages: list[dict], max_tokens: int = 1024) -> ChatResult:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        data = await self._post(self._chat_url, payload)
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected {self.provider_label} chat response shape: {exc}") from exc
        if content is None:
            raise LLMError(f"{self.provider_label} returned an empty completion")
        usage = data.get("usage") or {}
        prompt_t = int(usage.get("prompt_tokens") or 0)
        completion_t = int(usage.get("completion_tokens") or 0)
        total_t = int(usage.get("total_tokens") or (prompt_t + completion_t) or 0)
        return ChatResult(content, total_t, prompt_tokens=prompt_t, completion_tokens=completion_t)

    async def embed(self, text: str) -> list[float]:
        payload = {"model": self.embed_model, "input": text}
        data = await self._post(self._embed_url, payload)
        try:
            return data["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                f"Unexpected {self.provider_label} embedding response shape: {exc}"
            ) from exc

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, url: str, payload: dict) -> dict:
        last_error = "unknown"
        for attempt in range(self.max_http_retries):
            if attempt > 0:
                await asyncio.sleep(min(self.retry_base_delay * 2 ** (attempt - 1), 30.0))
            try:
                resp = await self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"network error: {exc}"
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                continue
            if resp.status_code in (401, 403):
                raise LLMError(
                    f"{self.provider_label} rejected the API key (HTTP {resp.status_code}). "
                    "Check your API key environment variable."
                )
            if resp.status_code != 200:
                raise LLMError(
                    f"{self.provider_label} error HTTP {resp.status_code}: {resp.text[:300]}"
                )
            try:
                return resp.json()
            except json.JSONDecodeError as exc:
                raise LLMError(f"{self.provider_label} returned non-JSON: {exc}") from exc

        raise LLMError(
            f"{self.provider_label} unavailable after {self.max_http_retries} attempts "
            f"(last: {last_error})"
        )


class OpenAIClient(OpenRouterClient):
    """Native OpenAI chat/embeddings client."""

    provider_label = "OpenAI"

    def __init__(
        self,
        api_key: str,
        model: str,
        embed_model: str = "text-embedding-3-small",
        base_url: str = OPENAI_BASE_URL,
        temperature: float = 0.1,
        timeout: float = 90.0,
        max_http_retries: int = 3,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            embed_model=embed_model,
            base_url=base_url,
            temperature=temperature,
            timeout=timeout,
            max_http_retries=max_http_retries,
            require_api_key=True,
        )


class GeminiClient(OpenRouterClient):
    """Native Google Gemini client via Google's OpenAI-compatible endpoint."""

    provider_label = "Gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        embed_model: str = "text-embedding-004",
        base_url: str = GEMINI_BASE_URL,
        temperature: float = 0.1,
        timeout: float = 90.0,
        max_http_retries: int = 3,
        retry_base_delay: float = 5.0,
    ) -> None:
        super().__init__(
            api_key=api_key,
            model=model,
            embed_model=embed_model,
            base_url=base_url,
            temperature=temperature,
            timeout=timeout,
            max_http_retries=max_http_retries,
            retry_base_delay=retry_base_delay,
            require_api_key=True,
        )


class DecisionResult:
    """Response from Google's Gemini Decisions API (/v1beta/decisions)."""

    __slots__ = ("answers", "input_tokens", "cached_tokens")

    def __init__(self, answers: dict, input_tokens: int = 0, cached_tokens: int = 0) -> None:
        self.answers = answers
        self.input_tokens = int(input_tokens or 0)
        self.cached_tokens = int(cached_tokens or 0)


class GeminiDecisionClient:
    """Async REST client for Google's Gemini Decisions API (/v1beta/decisions).

    Evaluates structured noul (yes/no), choice, and score questions over a shared
    input in a single forward pass with zero output tokens and calibrated confidence.
    """

    provider_label = "Gemini Decisions"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-decision-2",
        url: str = GEMINI_DECISIONS_URL,
        timeout: float = 60.0,
        max_http_retries: int = 3,
        retry_base_delay: float = 5.0,
    ) -> None:
        if not api_key and "generativelanguage.googleapis.com" in url:
            raise LLMError(
                "No API key provided for Gemini Decisions API. Set GEMINI_API_KEY "
                "(or api_key_env on the evaluator)."
            )
        self.model = model
        self._url = url
        self.max_http_retries = max_http_retries
        self.retry_base_delay = retry_base_delay
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = api_key
        self._client = httpx.AsyncClient(timeout=timeout, headers=headers)

    async def decide(self, input_text: str, questions: dict[str, dict]) -> DecisionResult:
        payload = {
            "model": self.model,
            "input": input_text,
            "questions": questions,
        }
        data = await self._post(self._url, payload)
        answers = data.get("answers")
        if not isinstance(answers, dict):
            raise LLMError(f"Unexpected Gemini Decisions response shape: missing 'answers'")
        usage = data.get("usage") or {}
        in_tokens = int(
            usage.get("total_input_tokens")
            or usage.get("totalInputTokens")
            or usage.get("initial_input_tokens")
            or usage.get("initialInputTokens")
            or usage.get("total_tokens")
            or 0
        )
        cached = int(usage.get("total_cached_tokens") or usage.get("totalCachedTokens") or 0)
        return DecisionResult(answers=answers, input_tokens=in_tokens, cached_tokens=cached)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, url: str, payload: dict) -> dict:
        last_error = "unknown"
        for attempt in range(self.max_http_retries):
            if attempt > 0:
                await asyncio.sleep(min(self.retry_base_delay * 2 ** (attempt - 1), 30.0))
            try:
                resp = await self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"network error: {exc}"
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                continue
            if resp.status_code in (401, 403):
                raise LLMError(
                    f"Gemini Decisions rejected the API key (HTTP {resp.status_code}). "
                    "Check your GEMINI_API_KEY."
                )
            if resp.status_code != 200:
                raise LLMError(
                    f"Gemini Decisions error HTTP {resp.status_code}: {resp.text[:300]}"
                )
            try:
                return resp.json()
            except json.JSONDecodeError as exc:
                raise LLMError(f"Gemini Decisions returned non-JSON: {exc}") from exc

        raise LLMError(
            f"Gemini Decisions unavailable after {self.max_http_retries} attempts (last: {last_error})"
        )


class AnthropicClient:
    """Native Anthropic Messages API client (/v1/messages)."""

    provider_label = "Anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = ANTHROPIC_BASE_URL,
        temperature: float = 0.1,
        timeout: float = 90.0,
        max_http_retries: int = 3,
        retry_base_delay: float = 5.0,
    ) -> None:
        if not api_key:
            raise LLMError(
                "No API key provided for the Anthropic judge. Set ANTHROPIC_API_KEY "
                "(or the api_key_env named in your suite)."
            )
        self.model = model
        self.temperature = temperature
        self.max_http_retries = max_http_retries
        self.retry_base_delay = retry_base_delay
        self._messages_url = f"{base_url.rstrip('/')}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        }
        self._client = httpx.AsyncClient(timeout=timeout, headers=headers)

    async def chat(self, messages: list[dict], max_tokens: int = 1024) -> ChatResult:
        system_parts: list[str] = []
        convo: list[dict] = []
        for msg in messages:
            if msg.get("role") == "system":
                system_parts.append(str(msg.get("content", "")))
            else:
                convo.append({"role": msg["role"], "content": str(msg.get("content", ""))})

        payload: dict = {
            "model": self.model,
            "messages": convo,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        data = await self._post(self._messages_url, payload)
        try:
            blocks = data["content"]
            text_parts = [
                b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"
            ]
            content = "".join(text_parts)
        except (KeyError, TypeError) as exc:
            raise LLMError(f"Unexpected Anthropic response shape: {exc}") from exc
        if not content:
            raise LLMError("Anthropic returned an empty completion")

        usage = data.get("usage") or {}
        in_t = int(usage.get("input_tokens") or 0)
        out_t = int(usage.get("output_tokens") or 0)
        return ChatResult(content, in_t + out_t, prompt_tokens=in_t, completion_tokens=out_t)

    async def embed(self, text: str) -> list[float]:
        raise LLMError(
            "Anthropic does not provide an embeddings endpoint. Configure an OpenAI, "
            "OpenRouter, or Ollama judge for semantic_similarity."
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, url: str, payload: dict) -> dict:
        last_error = "unknown"
        for attempt in range(self.max_http_retries):
            if attempt > 0:
                await asyncio.sleep(min(self.retry_base_delay * 2 ** (attempt - 1), 30.0))
            try:
                resp = await self._client.post(url, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"network error: {exc}"
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                continue
            if resp.status_code in (401, 403):
                raise LLMError(
                    f"Anthropic rejected the API key (HTTP {resp.status_code}). "
                    "Check your ANTHROPIC_API_KEY."
                )
            if resp.status_code != 200:
                raise LLMError(f"Anthropic error HTTP {resp.status_code}: {resp.text[:300]}")
            try:
                return resp.json()
            except json.JSONDecodeError as exc:
                raise LLMError(f"Anthropic returned non-JSON: {exc}") from exc

        raise LLMError(
            f"Anthropic unavailable after {self.max_http_retries} attempts (last: {last_error})"
        )


def build_llm_client(
    jc: JudgeConfig,
    *,
    api_key: str | None = None,
    model_override: str | None = None,
    embed_override: str | None = None,
) -> OpenRouterClient | AnthropicClient:
    """Instantiate the right async LLM client for a JudgeConfig."""
    provider = jc.provider.lower()
    env_var = jc.resolved_api_key_env()
    key = api_key if api_key is not None else (os.environ.get(env_var, "") if env_var else "")
    model = model_override or jc.model
    embed = embed_override or jc.embed_model
    base_url = jc.resolved_base_url()

    if provider == "anthropic":
        return AnthropicClient(
            api_key=key,
            model=model,
            base_url=base_url,
            temperature=jc.temperature,
        )
    if provider == "gemini":
        return GeminiClient(
            api_key=key,
            model=model,
            embed_model=embed,
            base_url=base_url,
            temperature=jc.temperature,
        )
    if provider == "openai":
        return OpenAIClient(
            api_key=key,
            model=model,
            embed_model=embed,
            base_url=base_url,
            temperature=jc.temperature,
        )
    return OpenRouterClient(
        api_key=key,
        model=model,
        embed_model=embed,
        base_url=base_url,
        temperature=jc.temperature,
    )
