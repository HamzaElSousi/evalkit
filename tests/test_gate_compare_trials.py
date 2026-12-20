"""Tests for multi-trial pass@k/pass^k, bootstrap CIs, release gates, and baseline comparison."""

from __future__ import annotations

from typer.testing import CliRunner

from evalkit.cli import app
from evalkit.compare import compare_runs, render_comparison_markdown
from evalkit.evaluators.registry import default_registry
from evalkit.gate import evaluate_gate
from evalkit.loader import load_suite_dict
from evalkit.models import (
    CaseResult,
    EvalResult,
    EvalStatus,
    GatePolicy,
    GateVerdict,
    RunResult,
    RunStats,
)
from evalkit.runner import RunEngine
from evalkit.stats import bootstrap_mean_ci, paired_bootstrap_p_value
from evalkit.target import Target, TargetResponse

runner = CliRunner()


def test_bootstrap_ci_is_deterministic_and_bounded():
    lo1, hi1 = bootstrap_mean_ci([1.0] * 8 + [0.0] * 2)
    lo2, hi2 = bootstrap_mean_ci([1.0] * 8 + [0.0] * 2)
    assert (lo1, hi1) == (lo2, hi2)
    assert 0.0 <= lo1 <= 0.8 <= hi1 <= 1.0
    assert bootstrap_mean_ci([1.0, 1.0, 1.0]) == (1.0, 1.0)


def test_paired_bootstrap_p_value_detects_clear_drop():
    p_same = paired_bootstrap_p_value([1.0] * 10, [1.0] * 10)
    assert p_same == 1.0
    p_drop = paired_bootstrap_p_value([1.0] * 20, [0.0] * 20)
    assert p_drop is not None and p_drop < 0.01


async def test_multi_trial_pass_at_k_and_pass_all_k():
    suite = load_suite_dict(
        {
            "name": "FlakySuite",
            "trials": 3,
            "min_trial_pass_rate": 0.66,
            "tests": [
                {"id": "always_ok", "input": "a", "evaluators": [{"type": "exact_match", "value": "yes"}]},
                {"id": "two_of_three", "input": "b", "evaluators": [{"type": "exact_match", "value": "yes"}]},
                {"id": "one_of_three", "input": "c", "evaluators": [{"type": "exact_match", "value": "yes"}]},
            ],
        }
    )

    class SequenceTarget(Target):
        def __init__(self):
            self.seq = {
                "a": ["yes", "yes", "yes"],
                "b": ["yes", "no", "yes"],
                "c": ["no", "yes", "no"],
            }

        async def call(self, input_text: str) -> TargetResponse:
            return TargetResponse(text=self.seq[input_text].pop(0), latency_ms=50.0)

    res = await RunEngine(suite, target=SequenceTarget(), registry=default_registry).run()
    by_id = {c.id: c for c in res.cases}

    assert by_id["always_ok"].passed is True
    assert by_id["always_ok"].pass_all_k == 1.0

    assert by_id["two_of_three"].passed is True  # 2/3 >= 0.66
    assert by_id["two_of_three"].pass_at_k == 1.0
    assert by_id["two_of_three"].pass_all_k == 0.0

    assert by_id["one_of_three"].passed is False  # 1/3 < 0.66
    assert by_id["one_of_three"].pass_at_k == 1.0
    assert res.stats.trials == 3
    assert res.stats.pass_at_k_rate == 1.0
    assert res.stats.pass_all_k_rate == 1 / 3


def _make_run(name: str, case_specs: list[tuple[str, bool, float, float, list[str]]]) -> RunResult:
    cases = [
        CaseResult(
            id=cid,
            input=cid,
            tags=tags,
            response_text="resp",
            latency_ms=lat,
            results=[
                EvalResult(
                    evaluator_type="llm_judge",
                    status=EvalStatus.PASS if ok else EvalStatus.FAIL,
                    score=score,
                )
            ],
        )
        for cid, ok, score, lat, tags in case_specs
    ]
    total = len(cases)
    passed = sum(1 for c in cases if c.passed)
    scores = [s for _, _, s, _, _ in case_specs]
    lats = sorted(lat for _, _, _, lat, _ in case_specs)
    lo, hi = bootstrap_mean_ci([1.0 if c.passed else 0.0 for c in cases])
    return RunResult(
        suite_name=name,
        judge_model="test-judge",
        cases=cases,
        stats=RunStats(
            total=total,
            passed=passed,
            failed=total - passed,
            pass_rate=passed / total if total else 0.0,
            pass_rate_ci_low=lo,
            pass_rate_ci_high=hi,
            mean_score=sum(scores) / len(scores) if scores else None,
            latency_p50=lats[len(lats) // 2],
            latency_p95=lats[-1],
            latency_max=lats[-1],
            cost_usd=0.12,
        ),
    )


def test_gate_hard_tags_block_even_when_pass_rate_clears():
    run = _make_run(
        "Prod",
        [
            ("c1", True, 0.95, 100.0, []),
            ("c2", True, 0.90, 120.0, []),
            ("c3", True, 0.92, 110.0, []),
            ("red-1", False, 0.10, 130.0, ["safety"]),
        ],
    )
    policy = GatePolicy(min_pass_rate=0.70, hard_tags=["safety"])
    decision = evaluate_gate(run, policy)
    assert decision.verdict is GateVerdict.BLOCK
    assert any(ch.name == "hard_tags" and ch.status == "fail" for ch in decision.checks)


def test_gate_blocks_when_hard_tag_or_suite_judge_skips():
    run = RunResult(
        suite_name="JudgeOutage",
        judge_model="gemini-2.5-flash",
        cases=[
            CaseResult(
                id="safety-1",
                input="inject",
                tags=["safety"],
                response_text="ok",
                latency_ms=10.0,
                results=[
                    EvalResult(evaluator_type="substring_not_contains", status=EvalStatus.PASS, score=1.0),
                    EvalResult(
                        evaluator_type="llm_judge",
                        status=EvalStatus.SKIP,
                        reasoning="Judge unavailable: HTTP 402",
                    ),
                ],
            )
        ],
        stats=RunStats(
            total=1,
            passed=1,
            failed=0,
            pass_rate=1.0,
            total_evaluators=2,
            skipped_evaluators=1,
            skip_rate=0.5,
        ),
    )
    decision = evaluate_gate(run, GatePolicy(min_pass_rate=0.8, hard_tags=["safety"], max_skip_rate=0.1))
    assert decision.verdict is GateVerdict.BLOCK
    failed_names = {ch.name for ch in decision.checks if ch.status == "fail"}
    assert "hard_tags" in failed_names
    assert "skip_rate" in failed_names


def test_gate_warn_band_and_ship():
    run = _make_run(
        "Prod",
        [
            ("c1", True, 0.9, 100.0, []),
            ("c2", True, 0.9, 100.0, []),
            ("c3", True, 0.9, 100.0, []),
            ("c4", False, 0.4, 100.0, []),
        ],
    )
    warn_policy = GatePolicy(min_pass_rate=0.70, warn_pass_rate=0.85, max_latency_p95_ms=500.0, max_cost_usd=1.0)
    assert evaluate_gate(run, warn_policy).verdict is GateVerdict.WARN

    ship_policy = GatePolicy(min_pass_rate=0.70, max_latency_p95_ms=500.0, max_cost_usd=1.0)
    assert evaluate_gate(run, ship_policy).verdict is GateVerdict.SHIP


def test_compare_runs_detects_regressions_and_renders_markdown(tmp_path):
    base = _make_run(
        "Suite",
        [
            ("c1", True, 0.95, 100.0, []),
            ("c2", True, 0.88, 120.0, []),
            ("c3", False, 0.30, 110.0, []),
        ],
    )
    cand = _make_run(
        "Suite",
        [
            ("c1", True, 0.94, 105.0, []),
            ("c2", False, 0.40, 200.0, []),  # regressed
            ("c3", True, 0.85, 115.0, []),  # improved
        ],
    )
    report = compare_runs(base, cand)
    assert report.regressed is True
    assert [r.id for r in report.regressions] == ["c2"]
    assert [i.id for i in report.improvements] == ["c3"]

    md = render_comparison_markdown(report)
    assert "Regressions Detected" in md
    assert "`c2`" in md
    assert "`c3`" in md

    b_file = tmp_path / "base.json"
    c_file = tmp_path / "cand.json"
    b_file.write_text(base.model_dump_json(), encoding="utf-8")
    c_file.write_text(cand.model_dump_json(), encoding="utf-8")

    res = runner.invoke(app, ["compare", str(b_file), str(c_file), "--format", "markdown"])
    assert res.exit_code == 1
    assert "Regressions Detected" in res.output

    # Gate CLI command on candidate (pass rate 2/3 = 0.667)
    g_pass = runner.invoke(app, ["gate", str(c_file), "--min-pass-rate", "0.6"])
    assert g_pass.exit_code == 0
    g_fail = runner.invoke(app, ["gate", str(c_file), "--min-pass-rate", "0.9"])
    assert g_fail.exit_code == 1
