"""Async client for the LLM judge and embeddings.

Talks to any OpenAI-compatible /chat/completions + /embeddings endpoint, so the
same code drives OpenRouter (the series default), a local Ollama server, or any
other compatible provider — just point base_url at it.

Ported from reviewbot's reviewer._chat reliability pattern:
- exponential backoff on 429 / 5xx / transport errors
- hard, clear failure on 401/403 (bad API key)
- a chat/embedding failure raises LLMError; callers decide whether to SKIP
"""

from __future__ import annotations

import asyncio
import json

import httpx

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

APP_URL = "https://github.com/HamzaElSousi/evalkit"
APP_TITLE = "EvalKit"


class LLMError(Exception):
    """Raised when the LLM cannot produce a usable response."""


class ChatResult:
    __slots__ = ("content", "total_tokens")

    def __init__(self, content: str, total_tokens: int) -> None:
        self.content = content
        self.total_tokens = total_tokens


class OpenRouterClient:
    """OpenAI-compatible chat/embeddings client (OpenRouter by default)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        embed_model: str = "text-embedding-3-small",
        base_url: str = OPENROUTER_BASE_URL,
        temperature: float = 0.1,
        timeout: float = 90.0,
        max_http_retries: int = 3,
    ) -> None:
        # OpenRouter requires a key; local providers like Ollama do not.
        if not api_key and "openrouter.ai" in base_url:
            raise LLMError(
                "No API key provided for the LLM judge. Set OPENROUTER_API_KEY "
                "(or the api_key_env named in your suite)."
            )
        self.model = model
        self.embed_model = embed_model
        self.temperature = temperature
        self.max_http_retries = max_http_retries
        self._chat_url = f"{base_url.rstrip('/')}/chat/completions"
        self._embed_url = f"{base_url.rstrip('/')}/embeddings"
        headers = {"Content-Type": "application/json", "X-Title": APP_TITLE, "HTTP-Referer": APP_URL}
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
            raise LLMError(f"Unexpected OpenRouter chat response shape: {exc}") from exc
        if content is None:
            raise LLMError("OpenRouter returned an empty completion")
        total = (data.get("usage") or {}).get("total_tokens", 0)
        return ChatResult(content, int(total or 0))

    async def embed(self, text: str) -> list[float]:
        payload = {"model": self.embed_model, "input": text}
        data = await self._post(self._embed_url, payload)
        try:
            return data["data"][0]["embedding"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected OpenRouter embedding response shape: {exc}") from exc

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _post(self, url: str, payload: dict) -> dict:
        last_error = "unknown"
        for attempt in range(self.max_http_retries):
            if attempt > 0:
                await asyncio.sleep(min(5 * 2 ** (attempt - 1), 30))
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
                    f"OpenRouter rejected the API key (HTTP {resp.status_code}). "
                    "Check your OPENROUTER_API_KEY."
                )
            if resp.status_code != 200:
                raise LLMError(
                    f"OpenRouter error HTTP {resp.status_code}: {resp.text[:300]}"
                )
            try:
                return resp.json()
            except json.JSONDecodeError as exc:
                raise LLMError(f"OpenRouter returned non-JSON: {exc}") from exc

        raise LLMError(
            f"OpenRouter unavailable after {self.max_http_retries} attempts "
            f"(last: {last_error})"
        )
