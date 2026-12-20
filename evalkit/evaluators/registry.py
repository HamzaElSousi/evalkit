"""EvaluatorRegistry: map a spec's `type` to an Evaluator instance.

Built-in evaluators register themselves here. Third parties can register their own
with `default_registry.register(MyEvaluator)`, making EvalKit extensible without
forking — the plugin interface is just the Evaluator base class.
"""

from __future__ import annotations

from evalkit.evaluators.base import Evaluator
from evalkit.evaluators.decision import (
    CascadeEvaluator,
    DecisionModelEvaluator,
    GeminiDecisionEvaluator,
)
from evalkit.evaluators.latency import LatencyEvaluator
from evalkit.evaluators.llm_judge import LLMJudgeEvaluator
from evalkit.evaluators.rules import (
    ExactMatchEvaluator,
    JsonSchemaEvaluator,
    JsonValidEvaluator,
    RegexMatchEvaluator,
    SubstringContainsEvaluator,
    SubstringNotContainsEvaluator,
)
from evalkit.evaluators.similarity import SemanticSimilarityEvaluator
from evalkit.models import ConfigError, EvaluatorSpec

_BUILTINS = [
    LLMJudgeEvaluator,
    ExactMatchEvaluator,
    SubstringContainsEvaluator,
    SubstringNotContainsEvaluator,
    RegexMatchEvaluator,
    JsonValidEvaluator,
    JsonSchemaEvaluator,
    LatencyEvaluator,
    SemanticSimilarityEvaluator,
    DecisionModelEvaluator,
    GeminiDecisionEvaluator,
    CascadeEvaluator,
]


class EvaluatorRegistry:
    def __init__(self) -> None:
        self._types: dict[str, type[Evaluator]] = {}

    def register(self, cls: type[Evaluator]) -> None:
        if not cls.type:
            raise ValueError(f"{cls.__name__} must set a non-empty `type`.")
        self._types[cls.type] = cls

    def known_types(self) -> list[str]:
        return sorted(self._types)

    def build(self, spec: EvaluatorSpec) -> Evaluator:
        """Construct the evaluator for `spec.type`, validating its params."""
        cls = self._types.get(spec.type)
        if cls is None:
            raise ConfigError(
                f"Unknown evaluator type '{spec.type}'. "
                f"Known types: {', '.join(self.known_types())}."
            )
        return cls(spec)


default_registry = EvaluatorRegistry()
for _cls in _BUILTINS:
    default_registry.register(_cls)
