"""Deterministic rule evaluators: string, regex, and JSON checks."""

from __future__ import annotations

import json
import re

import jsonschema

from evalkit.evaluators.base import EvalContext, Evaluator
from evalkit.models import ConfigError, EvalResult


def _need(spec, field: str, evaluator: str):
    value = getattr(spec, field)
    if value is None:
        raise ConfigError(f"evaluator '{evaluator}' requires '{field}'.")
    return value


class ExactMatchEvaluator(Evaluator):
    type = "exact_match"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self.expected = _need(spec, "value", self.type)

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        a, b = ctx.response_text, self.expected
        if not self.spec.case_sensitive:
            a, b = a.lower(), b.lower()
        return self._verdict(a == b, reasoning=None if a == b else "Output did not match exactly.")


class SubstringContainsEvaluator(Evaluator):
    type = "substring_contains"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self.needle = _need(spec, "value", self.type)

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        hay, needle = ctx.response_text, self.needle
        if not self.spec.case_sensitive:
            hay, needle = hay.lower(), needle.lower()
        ok = needle in hay
        return self._verdict(ok, reasoning=None if ok else f"Missing required substring: {self.needle!r}")


class SubstringNotContainsEvaluator(Evaluator):
    type = "substring_not_contains"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self.needle = _need(spec, "value", self.type)

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        hay, needle = ctx.response_text, self.needle
        if not self.spec.case_sensitive:
            hay, needle = hay.lower(), needle.lower()
        ok = needle not in hay
        return self._verdict(ok, reasoning=None if ok else f"Output contains forbidden substring: {self.needle!r}")


class RegexMatchEvaluator(Evaluator):
    type = "regex_match"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        pattern = _need(spec, "pattern", self.type)
        try:
            self.regex = re.compile(pattern)
        except re.error as exc:
            raise ConfigError(f"evaluator 'regex_match' has an invalid pattern: {exc}") from exc

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        ok = self.regex.search(ctx.response_text) is not None
        return self._verdict(ok, reasoning=None if ok else f"No match for pattern: {self.regex.pattern!r}")


class JsonValidEvaluator(Evaluator):
    type = "json_valid"

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        try:
            json.loads(ctx.response_text)
        except json.JSONDecodeError as exc:
            return self._verdict(False, reasoning=f"Output is not valid JSON: {exc}")
        return self._verdict(True)


class JsonSchemaEvaluator(Evaluator):
    type = "json_schema"

    def __init__(self, spec) -> None:
        super().__init__(spec)
        self.schema = _need(spec, "json_schema_def", self.type)

    async def evaluate(self, ctx: EvalContext) -> EvalResult:
        if ctx.response_text is None:
            return self._no_response()
        try:
            instance = json.loads(ctx.response_text)
        except json.JSONDecodeError as exc:
            return self._verdict(False, reasoning=f"Output is not valid JSON: {exc}")
        try:
            jsonschema.validate(instance, self.schema)
        except jsonschema.ValidationError as exc:
            return self._verdict(False, reasoning=f"Schema validation failed: {exc.message}")
        return self._verdict(True)
