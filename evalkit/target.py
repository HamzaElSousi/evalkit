"""Target adapters — how EvalKit calls the app under test.

Three adapter types (PRD): http, fn, cli. Each takes a test input string and
returns a TargetResponse with the extracted text, latency, and optional token
usage. A target failure is captured as an error string — it never crashes the run.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import shlex
import time
from dataclasses import dataclass, field

import httpx

from evalkit.models import ConfigError, TargetConfig

# Sent as OpenRouter-style attribution headers when present; harmless elsewhere.
DEFAULT_HEADERS = {"Content-Type": "application/json"}


@dataclass
class TargetResponse:
    text: str | None
    latency_ms: float
    error: str | None = None
    raw: object = None
    usage: dict = field(default_factory=dict)  # {"total_tokens": ...} if the app reports it


class Target:
    """Base adapter interface."""

    async def call(self, input_text: str) -> TargetResponse:  # pragma: no cover
        raise NotImplementedError

    async def aclose(self) -> None:  # pragma: no cover
        pass


def build_target(config: TargetConfig) -> Target:
    """Factory: pick the adapter for config.type, validating required fields."""
    t = config.type.lower()
    if t == "http":
        if not config.url:
            raise ConfigError("target.type 'http' requires a 'url'.")
        return HttpTarget(config)
    if t == "fn":
        if not config.function:
            raise ConfigError("target.type 'fn' requires 'function' as 'module:callable'.")
        return FnTarget(config)
    if t == "cli":
        if not config.command:
            raise ConfigError("target.type 'cli' requires a 'command'.")
        return CliTarget(config)
    raise ConfigError(f"Unknown target type '{config.type}' (expected http, fn, or cli).")


def extract_path(data: object, path: str | None) -> str | None:
    """Pull a value out of a (possibly nested) JSON response by dotted path.

    No path → stringify the whole response. Missing key → None (caller reports it).
    """
    if path is None:
        return data if isinstance(data, str) else json.dumps(data)
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current if isinstance(current, str) else json.dumps(current)


def render_body(
    template: str,
    input_text: str,
    *,
    session_id: str | None = None,
    history: list[dict] | None = None,
) -> str:
    """Render a body_template, substituting {{input}}, {{session_id}}, and {{history}}."""
    # json.dumps gives us proper escaping, then strip the surrounding quotes so the
    # value drops cleanly into the template's existing quotes.
    safe = json.dumps(input_text)[1:-1]
    rendered = template.replace("{{input}}", safe)
    if "{{session_id}}" in rendered:
        safe_sid = json.dumps(session_id or "")[1:-1]
        rendered = rendered.replace("{{session_id}}", safe_sid)
    if "{{history}}" in rendered:
        rendered = rendered.replace("{{history}}", json.dumps(history or []))
    return rendered


class HttpTarget(Target):
    def __init__(self, config: TargetConfig) -> None:
        self.config = config
        headers = {**DEFAULT_HEADERS, **config.headers}
        self._client = httpx.AsyncClient(timeout=config.timeout, headers=headers)

    async def call(
        self,
        input_text: str,
        *,
        session_id: str | None = None,
        history: list[dict] | None = None,
    ) -> TargetResponse:
        cfg = self.config
        method = cfg.method.upper()
        start = time.perf_counter()
        try:
            if method == "GET":
                params = {"input": input_text}
                if session_id:
                    params["session_id"] = session_id
                resp = await self._client.get(cfg.url, params=params)
            else:
                body = render_body(
                    cfg.body_template or '{"input": "{{input}}"}',
                    input_text,
                    session_id=session_id,
                    history=history,
                )
                resp = await self._client.request(
                    method, cfg.url, content=body.encode("utf-8")
                )
        except httpx.HTTPError as exc:
            latency = (time.perf_counter() - start) * 1000
            detail = str(exc) or type(exc).__name__  # timeouts stringify to ""
            return TargetResponse(None, latency, error=f"request failed: {detail}")

        latency = (time.perf_counter() - start) * 1000
        if resp.status_code >= 400:
            return TargetResponse(
                None, latency, error=f"target returned HTTP {resp.status_code}"
            )

        try:
            data = resp.json()
        except json.JSONDecodeError:
            # Non-JSON response — treat the raw body as the answer.
            return TargetResponse(resp.text, latency, raw=resp.text)

        text = extract_path(data, cfg.response_path)
        if text is None:
            return TargetResponse(
                None,
                latency,
                error=f"response_path '{cfg.response_path}' not found in response",
                raw=data,
            )
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        return TargetResponse(text, latency, raw=data, usage=usage or {})

    async def aclose(self) -> None:
        await self._client.aclose()


class FnTarget(Target):
    """Call an in-process callable 'module:callable'. Useful for unit-level evals."""

    def __init__(self, config: TargetConfig) -> None:
        self.config = config
        self._fn = _import_callable(config.function)

    async def call(self, input_text: str) -> TargetResponse:
        start = time.perf_counter()
        try:
            result = self._fn(input_text)
            if asyncio.iscoroutine(result):
                result = await result
        except Exception as exc:  # noqa: BLE001 - target errors must not crash the run
            latency = (time.perf_counter() - start) * 1000
            return TargetResponse(None, latency, error=f"function raised: {exc}")
        latency = (time.perf_counter() - start) * 1000
        text = result if isinstance(result, str) else json.dumps(result)
        return TargetResponse(text, latency, raw=result)


class CliTarget(Target):
    """Run a shell command, pipe the input to stdin, read stdout as the answer."""

    def __init__(self, config: TargetConfig) -> None:
        self.config = config

    async def call(self, input_text: str) -> TargetResponse:
        start = time.perf_counter()
        try:
            proc = await asyncio.create_subprocess_exec(
                *shlex.split(self.config.command),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(input_text.encode("utf-8")),
                timeout=self.config.timeout,
            )
        except (OSError, asyncio.TimeoutError) as exc:
            latency = (time.perf_counter() - start) * 1000
            return TargetResponse(None, latency, error=f"command failed: {exc}")
        latency = (time.perf_counter() - start) * 1000
        if proc.returncode != 0:
            return TargetResponse(
                None, latency, error=f"command exited {proc.returncode}: {stderr.decode()[:200]}"
            )
        return TargetResponse(stdout.decode("utf-8").strip(), latency)


def _import_callable(spec: str):
    if ":" not in spec:
        raise ConfigError(f"function must be 'module:callable', got '{spec}'.")
    module_name, fn_name = spec.split(":", 1)
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(f"Could not import module '{module_name}': {exc}") from exc
    fn = getattr(module, fn_name, None)
    if not callable(fn):
        raise ConfigError(f"'{spec}' is not a callable.")
    return fn
