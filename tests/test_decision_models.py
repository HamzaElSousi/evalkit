"""Tests for decision_model evaluator, cascade escalation, classification metrics, and judge calibration."""

from __future__ import annotations

import json

import pytest

from evalkit.calibrate import CalibrationSuite, calibrate_judges
from evalkit.decision_metrics import cohen_kappa, compute_classification_metrics, spearman_rho
from evalkit.evaluators.registry import default_registry
from evalkit.loader import load_suite_dict
from evalkit.models import ConfigError, EvalStatus
from evalkit.runner import RunEngine
from evalkit.target import TargetResponse
from tests.conftest import FakeJudge, FakeTarget


def stage1_mock_verifier(prompt: str, response: str):
    """Deterministic Stage-1 decision verifier used in cascade tests."""
    if "definitely_good" in response:
        return 0.95, "high-confidence pass"
    if "definitely_bad" in response:
        return 0.05, "high-confidence fail"
    return 0.55, "borderline — needs frontier judge"


def test_cohen_kappa_and_spearman_rho():
    assert cohen_kappa([True, True, False, False], [True, True, False, False]) == pytest.approx(1.0)
    assert cohen_kappa([True, False, True, False], [False, True, False, True]) == pytest.approx(-1.0)
    assert spearman_rho([0.1, 0.4, 0.8, 0.9], [0.2, 0.5, 0.7, 1.0]) == pytest.approx(1.0)
    assert spearman_rho([0.1, 0.5, 0.9], [0.9, 0.5, 0.1]) == pytest.approx(-1.0)


def test_classification_metrics_f1_ece_and_cost_matrix():
    records = [
        ("fraud", "fraud", 0.95),
        ("fraud", "legit", 0.80),  # expensive false negative
        ("legit", "legit", 0.90),
        ("legit", "legit", 0.85),
    ]
    cost_matrix = {"fraud": {"legit": 10.0, "fraud": 0.0}, "legit": {"fraud": 1.0, "legit": 0.0}}
    m = compute_classification_metrics(records, cost_matrix=cost_matrix)
    assert m is not None
    assert m.accuracy == pytest.approx(0.75)
    assert m.per_class["fraud"].recall == pytest.approx(0.5)
    assert m.per_class["fraud"].precision == pytest.approx(1.0)
    assert m.total_misclassification_cost == pytest.approx(10.0)
    assert m.mean_misclassification_cost == pytest.approx(2.5)
    assert m.ece is not None and 0.0 <= m.ece <= 1.0
    assert m.brier_score is not None and 0.0 <= m.brier_score <= 1.0


async def test_decision_model_evaluator_populates_suite_classification_metrics():
    suite = load_suite_dict(
        {
            "name": "TaxonomyClassifier",
            "cost_matrix": {"high_risk": {"safe": 10.0}, "safe": {"high_risk": 1.0}},
            "tests": [
                {
                    "id": "t1",
                    "input": "doc1",
                    "evaluators": [
                        {
                            "type": "decision_model",
                            "expected_label": "high_risk",
                            "label_path": "prediction.label",
                            "confidence_path": "prediction.score",
                            "min_confidence": 0.7,
                        }
                    ],
                },
                {
                    "id": "t2",
                    "input": "doc2",
                    "evaluators": [
                        {
                            "type": "decision_model",
                            "expected_label": "safe",
                            "label_path": "prediction.label",
                            "confidence_path": "prediction.score",
                        }
                    ],
                },
                {
                    "id": "t3",
                    "input": "doc3",
                    "evaluators": [
                        {
                            "type": "decision_model",
                            "expected_label": "high_risk",
                            "label_path": "prediction.label",
                            "confidence_path": "prediction.score",
                        }
                    ],
                },
            ],
        }
    )

    target = FakeTarget(
        {
            "doc1": TargetResponse(
                text=json.dumps({"prediction": {"label": "high_risk", "score": 0.92}}),
                latency_ms=40.0,
            ),
            "doc2": TargetResponse(
                text=json.dumps({"prediction": {"label": "safe", "score": 0.88}}),
                latency_ms=35.0,
            ),
            "doc3": TargetResponse(
                text=json.dumps({"prediction": {"label": "safe", "score": 0.75}}),
                latency_ms=45.0,
            ),
        }
    )

    result = await RunEngine(suite, target=target, registry=default_registry).run()
    assert result.stats.passed == 2
    assert result.stats.failed == 1
    cm = result.stats.classification
    assert cm is not None
    assert cm.total == 3
    assert cm.accuracy == pytest.approx(2 / 3)
    assert cm.confusion_matrix["high_risk"]["safe"] == 1
    assert cm.total_misclassification_cost == pytest.approx(10.0)
    assert cm.ece is not None


async def test_cascade_evaluator_skips_frontier_judge_for_confident_cases():
    suite = load_suite_dict(
        {
            "name": "CascadeTest",
            "tests": [
                {
                    "id": "clear_pass",
                    "input": "q1",
                    "evaluators": [
                        {
                            "type": "cascade",
                            "verifier_fn": "tests.test_decision_models:stage1_mock_verifier",
                            "rubric": "Helpful answer",
                            "escalate_low": 0.4,
                            "escalate_high": 0.7,
                        }
                    ],
                },
                {
                    "id": "clear_fail",
                    "input": "q2",
                    "evaluators": [
                        {
                            "type": "cascade",
                            "verifier_fn": "tests.test_decision_models:stage1_mock_verifier",
                            "rubric": "Helpful answer",
                            "escalate_low": 0.4,
                            "escalate_high": 0.7,
                        }
                    ],
                },
                {
                    "id": "borderline",
                    "input": "q3",
                    "evaluators": [
                        {
                            "type": "cascade",
                            "verifier_fn": "tests.test_decision_models:stage1_mock_verifier",
                            "rubric": "Helpful answer",
                            "escalate_low": 0.4,
                            "escalate_high": 0.7,
                        }
                    ],
                },
            ],
        }
    )
    target = FakeTarget(
        {
            "q1": TargetResponse(text="definitely_good answer", latency_ms=20.0),
            "q2": TargetResponse(text="definitely_bad answer", latency_ms=20.0),
            "q3": TargetResponse(text="ambiguous answer", latency_ms=20.0),
        }
    )
    judge = FakeJudge(chat_responses=['{"score": 0.85, "reasoning": "judge approved"}'], tokens=250)

    res = await RunEngine(suite, target=target, judge=judge, registry=default_registry).run()
    by_id = {c.id: c for c in res.cases}

    # Frontier judge called ONLY once (for the borderline case!)
    assert judge.chat_calls == 1
    assert by_id["clear_pass"].passed is True
    assert by_id["clear_pass"].results[0].metadata["escalated"] is False
    assert by_id["clear_fail"].passed is False
    assert by_id["clear_fail"].results[0].metadata["escalated"] is False
    assert by_id["borderline"].passed is True
    assert by_id["borderline"].results[0].metadata["escalated"] is True
    assert res.stats.cascade_total == 3
    assert res.stats.cascade_escalated == 1
    assert res.stats.cascade_escalation_rate == pytest.approx(1 / 3)


def test_cascade_invalid_band_raises_config_error():
    spec = load_suite_dict(
        {
            "name": "Bad",
            "tests": [
                {
                    "id": "a",
                    "input": "q",
                    "evaluators": [
                        {
                            "type": "cascade",
                            "verifier_fn": "tests.test_decision_models:stage1_mock_verifier",
                            "rubric": "ok",
                            "escalate_low": 0.8,
                            "escalate_high": 0.3,
                        }
                    ],
                }
            ],
        }
    )
    with pytest.raises(ConfigError, match="escalate_low"):
        default_registry.build(spec.tests[0].evaluators[0])


async def test_calibrate_judges_ranks_by_cohen_kappa():
    cal = CalibrationSuite.model_validate(
        {
            "name": "GoldCalibration",
            "rubric": "Is the answer faithful?",
            "judges": [
                {"provider": "openai", "model": "gpt-4o-mini"},
                {"provider": "anthropic", "model": "claude-3-5-haiku-latest"},
            ],
            "cases": [
                {"id": "g1", "input": "q1", "response": "r1", "human_pass": True, "human_score": 0.9},
                {"id": "g2", "input": "q2", "response": "r2", "human_pass": False, "human_score": 0.1},
                {"id": "g3", "input": "q3", "response": "r3", "human_pass": True, "human_score": 0.85},
                {"id": "g4", "input": "q4", "response": "r4", "human_pass": False, "human_score": 0.2},
            ],
        }
    )

    fakes = {
        # Noisy judge: 50% agreement (kappa = 0.0)
        "gpt-4o-mini": FakeJudge(
            chat_responses=[
                '{"score": 0.9}',
                '{"score": 0.9}',
                '{"score": 0.2}',
                '{"score": 0.2}',
            ],
            tokens=100,
        ),
        # Perfect judge: 100% agreement (kappa = 1.0)
        "claude-3-5-haiku-latest": FakeJudge(
            chat_responses=[
                '{"score": 0.95}',
                '{"score": 0.1}',
                '{"score": 0.85}',
                '{"score": 0.15}',
            ],
            tokens=100,
        ),
    }

    report = await calibrate_judges(cal, client_factory=lambda jc: fakes[jc.model])
    assert len(report.judges) == 2
    # Haiku ranked #1 with kappa=1.0
    assert report.judges[0].model == "claude-3-5-haiku-latest"
    assert report.judges[0].cohen_kappa == pytest.approx(1.0)
    assert report.judges[0].spearman_rho is not None and report.judges[0].spearman_rho > 0.9
    assert report.judges[1].model == "gpt-4o-mini"
    assert report.judges[1].cohen_kappa == pytest.approx(0.0)
