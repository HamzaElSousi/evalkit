from typer.testing import CliRunner

from evalkit.cli import app
from evalkit.models import (
    CaseResult,
    EvalResult,
    EvalStatus,
    RunResult,
    RunStats,
)
from evalkit.report import render_html, write_report

runner = CliRunner()


def sample_run():
    return RunResult(
        suite_name="Sample",
        judge_model="google/gemma-4-31b-it:free",
        cases=[
            CaseResult(
                id="pass-case",
                input="q1",
                response_text="ok",
                latency_ms=120.0,
                results=[EvalResult(evaluator_type="substring_contains", status=EvalStatus.PASS, score=1.0)],
            ),
            CaseResult(
                id="fail-case",
                input="q2",
                response_text="bad",
                latency_ms=420.0,
                results=[
                    EvalResult(
                        evaluator_type="llm_judge",
                        status=EvalStatus.FAIL,
                        score=0.2,
                        reasoning="invented a fact",
                    )
                ],
            ),
        ],
        stats=RunStats(total=2, passed=1, failed=1, pass_rate=0.5,
                       latency_p50=270.0, latency_p95=420.0, latency_max=420.0,
                       judge_tokens=50, cost_usd=0.0),
    )


def test_render_html_contains_key_numbers():
    html = render_html(sample_run())
    assert "Sample" in html
    assert "50%" in html  # pass rate
    assert "invented a fact" in html  # judge reasoning for failed case
    assert "fail-case" in html


def test_write_report_creates_files(tmp_path):
    html_path = write_report(sample_run(), tmp_path)
    assert html_path.exists()
    assert (tmp_path / "results.json").exists()
    assert "Sample" in html_path.read_text()


def test_cli_offline_suite_passes(tmp_path):
    result = runner.invoke(
        app, ["run", "examples/offline-rules.yaml", "--out", str(tmp_path), "--no-report"]
    )
    assert result.exit_code == 0, result.output
    assert "3/3 passed" in result.output


def test_cli_invalid_suite_exits_2(tmp_path):
    result = runner.invoke(app, ["run", "does/not/exist.yaml"])
    assert result.exit_code == 2
    assert "Config error" in result.output


def test_cli_unknown_builtin_suite_exits_2():
    result = runner.invoke(app, ["run", "--suite", "nope"])
    assert result.exit_code == 2
