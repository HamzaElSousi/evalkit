"""Evaluators: pluggable scorers that turn a target response into a verdict."""

from evalkit.evaluators.registry import EvaluatorRegistry, default_registry

__all__ = ["EvaluatorRegistry", "default_registry"]
