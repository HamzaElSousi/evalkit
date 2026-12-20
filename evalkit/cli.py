"""EvalKit command-line interface."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console

from evalkit.builtin_suites import builtin_names, resolve_builtin
from evalkit.calibrate import calibrate_judges, load_calibration_suite
from evalkit.compare import compare_runs, load_run_result, render_comparison_markdown
from evalkit.evaluators.registry import default_registry
from evalkit.gate import evaluate_gate
from evalkit.llm_client import LLMError, build_llm_client
from evalkit.loader import load_suite
from evalkit.models import ConfigError, GatePolicy, GateVerdict, RunResult, Suite
from evalkit.report import write_report
from evalkit.runner import RunEngine
from evalkit.target import build_target

app = typer.Typer(add_completion=False, help="Systematic LLM testing in a YAML file.")
console = Console()


@app.callback()
def _main() -> None:
    """EvalKit — point it at an LLM app and run a YAML test suite."""
    # Presence of a callback keeps `run` as an explicit subcommand.

# Evaluators that need an LLM client (judge / embeddings / cascade escalation).
_NEEDS_JUDGE = {"llm_judge", "semantic_similarity", "cascade"}


@app.command()
def run(
    suite_path: str = typer.Argument(
        None, help="Path to a suite.yaml. Omit when using --suite."
    ),
    suite: str = typer.Option(
        None, "--suite", help=f"Built-in suite name ({', '.join(builtin_names())})."
    ),
    target: str = typer.Option(
        None, "--target", help="Override the target URL from the suite."
    ),
    body_template: str = typer.Option(
        None, "--body-template", help="Override the HTTP body template."
    ),
    response_path: str = typer.Option(
        None, "--response-path", help="Override the dotted JSON path to the answer."
    ),
    out: str = typer.Option("evalkit-report", "--out", help="Report output directory."),
    no_report: bool = typer.Option(False, "--no-report", help="Skip writing the HTML report."),
    strict_warn: bool = typer.Option(
        False, "--strict-warn", help="Exit 1 when a suite gate verdict is WARN."
    ),
) -> None:
    """Run a suite against a target and write an HTML report."""
    load_dotenv()

    try:
        suite_obj = _resolve_suite(suite_path, suite)
        _apply_target_overrides(suite_obj, target, body_template, response_path)
        if suite_obj.target is None and any(c.response is None for c in suite_obj.tests):
            raise ConfigError("No target configured. Add a 'target:' block or pass --target.")
    except ConfigError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=2)

    try:
        result = asyncio.run(_run_async(suite_obj))
    except (ConfigError, LLMError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2)

    _print_summary(result)
    if not no_report:
        path = write_report(result, out)
        console.print(f"\n[green]Report:[/green] {path}")

    if result.gate_decision is not None:
        verdict = result.gate_decision.verdict
        if verdict is GateVerdict.BLOCK or (strict_warn and verdict is GateVerdict.WARN):
            raise typer.Exit(code=1)
        raise typer.Exit(code=0)

    # Default CI behavior when no gate policy is defined.
    raise typer.Exit(code=0 if result.stats.failed == 0 else 1)


@app.command()
def compare(
    baseline_path: str = typer.Argument(..., help="Path to baseline results.json."),
    candidate_path: str = typer.Argument(..., help="Path to candidate results.json."),
    fmt: str = typer.Option("text", "--format", help="Output format: text, markdown, or json."),
    out: str | None = typer.Option(None, "--out", help="Optional path to write the diff output."),
    max_pass_rate_drop: float = typer.Option(
        0.0, "--max-pass-rate-drop", help="Max tolerated pass-rate drop (0..1)."
    ),
    max_score_drop: float = typer.Option(
        0.05, "--max-score-drop", help="Max tolerated mean-score drop."
    ),
    max_p95_increase_pct: float | None = typer.Option(
        None, "--max-p95-increase-pct", help="Max tolerated p95 latency increase (%)."
    ),
    allow_case_regressions: bool = typer.Option(
        False, "--allow-case-regressions", help="Do not automatically fail on individual PASS->FAIL flips."
    ),
) -> None:
    """Compare baseline and candidate results.json files and detect regressions."""
    try:
        baseline = load_run_result(baseline_path)
        candidate = load_run_result(candidate_path)
    except ConfigError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=2)

    report = compare_runs(
        baseline,
        candidate,
        fail_on_case_regression=not allow_case_regressions,
        max_pass_rate_drop=max_pass_rate_drop,
        max_score_drop=max_score_drop,
        max_p95_increase_pct=max_p95_increase_pct,
    )

    fmt_l = fmt.lower()
    if fmt_l == "json":
        rendered = report.model_dump_json(indent=2)
    elif fmt_l == "markdown":
        rendered = render_comparison_markdown(report)
    else:
        rendered = render_comparison_markdown(report)

    if out:
        Path(out).write_text(rendered, encoding="utf-8")

    if fmt_l in ("json", "markdown"):
        typer.echo(rendered)
    else:
        badge = "[red]BLOCK[/red]" if report.regressed else "[green]SHIP[/green]"
        console.print(
            f"{badge} pass rate {report.baseline_pass_rate * 100:.1f}% -> "
            f"{report.candidate_pass_rate * 100:.1f}% ({report.pass_rate_delta * 100:+.1f}pp) · "
            f"regressions={len(report.regressions)} · improvements={len(report.improvements)}"
        )
        for reason in report.reasons:
            console.print(f"  [red]- {reason}[/red]")

    raise typer.Exit(code=1 if report.regressed else 0)


@app.command()
def gate(
    results_path: str = typer.Argument(..., help="Path to results.json to evaluate."),
    min_pass_rate: float = typer.Option(1.0, "--min-pass-rate", help="Minimum pass rate (0..1)."),
    warn_pass_rate: float | None = typer.Option(
        None, "--warn-pass-rate", help="Optional warning threshold above min-pass-rate."
    ),
    ci_lower_bound: bool = typer.Option(
        False, "--ci-lower-bound", help="Require 95% bootstrap CI lower bound >= min-pass-rate."
    ),
    min_mean_score: float | None = typer.Option(None, "--min-mean-score", help="Minimum mean score."),
    hard_tag: list[str] = typer.Option(
        [], "--hard-tag", help="Zero-tolerance case tag (repeatable, e.g. --hard-tag safety)."
    ),
    max_p95_ms: float | None = typer.Option(None, "--max-p95-ms", help="Maximum p95 latency (ms)."),
    max_cost_usd: float | None = typer.Option(None, "--max-cost-usd", help="Maximum cost (USD)."),
    max_error_rate: float = typer.Option(0.0, "--max-error-rate", help="Maximum error rate (0..1)."),
    max_skip_rate: float = typer.Option(
        0.10, "--max-skip-rate", help="Maximum skipped-evaluator rate (0..1)."
    ),
    strict_warn: bool = typer.Option(False, "--strict-warn", help="Exit 1 on WARN verdict."),
) -> None:
    """Evaluate a saved results.json against a release-decision gate policy."""
    try:
        run_res = load_run_result(results_path)
    except ConfigError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=2)

    policy = GatePolicy(
        min_pass_rate=min_pass_rate,
        warn_pass_rate=warn_pass_rate,
        use_ci_lower_bound=ci_lower_bound,
        min_mean_score=min_mean_score,
        hard_tags=list(hard_tag),
        max_latency_p95_ms=max_p95_ms,
        max_cost_usd=max_cost_usd,
        max_error_rate=max_error_rate,
        max_skip_rate=max_skip_rate,
    )
    decision = evaluate_gate(run_res, policy)
    _print_gate_decision(decision)
    if decision.verdict is GateVerdict.BLOCK or (strict_warn and decision.verdict is GateVerdict.WARN):
        raise typer.Exit(code=1)
    raise typer.Exit(code=0)


@app.command()
def calibrate(
    gold_path: str = typer.Argument(..., help="Path to a calibration YAML gold dataset."),
    out: str | None = typer.Option(None, "--out", help="Optional path to save calibration JSON."),
    min_kappa: float | None = typer.Option(
        None, "--min-kappa", help="Exit 1 if the top-ranked judge has Cohen's kappa below this floor."
    ),
) -> None:
    """Benchmark candidate LLM judges against a human-labeled gold set (Cohen's kappa, cost/1k)."""
    load_dotenv()
    try:
        cal_suite = load_calibration_suite(gold_path)
    except ConfigError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=2)

    try:
        report = asyncio.run(calibrate_judges(cal_suite))
    except (ConfigError, LLMError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=2)
    if out:
        Path(out).write_text(report.model_dump_json(indent=2), encoding="utf-8")

    console.print(
        f"\n[bold]Judge Calibration:[/bold] {report.suite_name} ({report.total_cases} gold cases)"
    )
    for j in report.judges:
        rho_s = f" · rho={j.spearman_rho:.3f}" if j.spearman_rho is not None else ""
        console.print(
            f"  [bold]{j.provider}/{j.model}[/bold]: "
            f"kappa={j.cohen_kappa:.3f} · agree={j.agreement * 100:.1f}%{rho_s} · "
            f"FPR={j.false_positive_rate * 100:.1f}% · FNR={j.false_negative_rate * 100:.1f}% · "
            f"${j.est_cost_per_1k_evals_usd:.2f}/1k"
        )

    if min_kappa is not None and (not report.judges or report.judges[0].cohen_kappa < min_kappa):
        raise typer.Exit(code=1)
    raise typer.Exit(code=0)


def _resolve_suite(suite_path: str | None, named: str | None) -> Suite:
    if named:
        path = resolve_builtin(named)
        if path is None:
            raise ConfigError(
                f"Unknown built-in suite '{named}'. Available: {', '.join(builtin_names())}."
            )
        return load_suite(path)
    if suite_path:
        return load_suite(suite_path)
    raise ConfigError("Provide a suite file path or --suite <name>.")


def _apply_target_overrides(
    suite_obj: Suite, url: str | None, body: str | None, resp_path: str | None
) -> None:
    if not any([url, body, resp_path]):
        return
    tgt = suite_obj.target
    if tgt is None:
        from evalkit.models import TargetConfig

        tgt = TargetConfig(type="http")
        suite_obj.target = tgt
    if url:
        tgt.url = url
    if body:
        tgt.body_template = body
    if resp_path:
        tgt.response_path = resp_path


def _needs_judge(suite_obj: Suite) -> bool:
    return any(
        spec.type in _NEEDS_JUDGE
        for case in suite_obj.tests
        for spec in case.evaluators
    )


def _build_judge(suite_obj: Suite):
    if not _needs_judge(suite_obj):
        return None
    jc = suite_obj.llm_judge.model_copy()
    if os.environ.get("EVALKIT_JUDGE_PROVIDER"):
        jc.provider = os.environ["EVALKIT_JUDGE_PROVIDER"]
    if os.environ.get("EVALKIT_JUDGE_BASE_URL"):
        jc.base_url = os.environ["EVALKIT_JUDGE_BASE_URL"]
    model = os.environ.get("EVALKIT_JUDGE_MODEL", jc.model)
    embed = os.environ.get("EVALKIT_EMBED_MODEL", jc.embed_model)
    return build_llm_client(jc, model_override=model, embed_override=embed)


async def _run_async(suite_obj: Suite) -> RunResult:
    target = build_target(suite_obj.target) if suite_obj.target is not None else None
    judge = _build_judge(suite_obj)
    done = 0
    total = len(suite_obj.tests)

    def progress(case_result) -> None:
        nonlocal done
        done += 1
        mark = "[green]✓[/green]" if case_result.passed else "[red]✗[/red]"
        console.print(f"  {mark} [{done}/{total}] {case_result.id}")

    engine = RunEngine(
        suite_obj, target=target, judge=judge, registry=default_registry, progress_cb=progress
    )
    console.print(f"[bold]Running[/bold] {suite_obj.name} — {total} cases")
    try:
        return await engine.run()
    finally:
        if target is not None:
            await target.aclose()
        if judge is not None:
            await judge.aclose()


def _print_gate_decision(decision) -> None:
    colors = {GateVerdict.SHIP: "green", GateVerdict.WARN: "yellow", GateVerdict.BLOCK: "red"}
    c = colors[decision.verdict]
    console.print(f"\n[bold]Release Gate:[/bold] [{c}]{decision.verdict.value.upper()}[/{c}]")
    for ch in decision.checks:
        icon = {"pass": "[green]✓[/green]", "warn": "[yellow]![/yellow]", "fail": "[red]✗[/red]"}[ch.status]
        console.print(f"  {icon} {ch.name}: {ch.actual} (policy {ch.threshold})")


def _print_summary(result: RunResult) -> None:
    s = result.stats
    color = "green" if s.failed == 0 else "red"
    ci_str = ""
    if s.pass_rate_ci_low is not None and s.pass_rate_ci_high is not None and s.total > 1:
        ci_str = f" [95% CI {s.pass_rate_ci_low * 100:.0f}–{s.pass_rate_ci_high * 100:.0f}%]"
    console.print(
        f"\n[bold]{result.suite_name}[/bold]: "
        f"[{color}]{s.passed}/{s.total} passed[/{color}] "
        f"({s.pass_rate * 100:.0f}%){ci_str}"
    )
    if s.trials > 1 and s.pass_at_k_rate is not None and s.pass_all_k_rate is not None:
        console.print(
            f"  trials={s.trials} · pass@{s.trials} {s.pass_at_k_rate * 100:.0f}% · "
            f"pass^{s.trials} {s.pass_all_k_rate * 100:.0f}%"
        )
    if s.latency_p50 is not None:
        console.print(
            f"  latency p50 {s.latency_p50:.0f}ms · p95 {s.latency_p95:.0f}ms · "
            f"max {s.latency_max:.0f}ms"
        )
    if s.judge_tokens or s.target_tokens:
        console.print(
            f"  tokens judge={s.judge_tokens:,} target={s.target_tokens:,} · "
            f"est. cost ${s.cost_usd:.4f}"
        )
    if s.cascade_total > 0 and s.cascade_escalation_rate is not None:
        saved = (1.0 - s.cascade_escalation_rate) * 100.0
        console.print(
            f"  cascade {s.cascade_escalated}/{s.cascade_total} escalated "
            f"({saved:.0f}% frontier judge calls saved)"
        )
    if s.classification is not None:
        cm = s.classification
        ece_s = f" · ECE={cm.ece:.3f}" if cm.ece is not None else ""
        cost_s = (
            f" · avg_loss={cm.mean_misclassification_cost:.2f}"
            if cm.mean_misclassification_cost is not None
            else ""
        )
        console.print(
            f"  classification acc={cm.accuracy * 100:.1f}% · "
            f"macro_F1={cm.macro_f1:.3f}{ece_s}{cost_s}"
        )
    if s.skipped_evaluators > 0:
        console.print(
            f"  [yellow]warning:[/yellow] {s.skipped_evaluators}/{s.total_evaluators} "
            f"evaluator check(s) skipped ({s.skip_rate * 100:.0f}%)"
        )
    if result.gate_decision is not None:
        _print_gate_decision(result.gate_decision)


if __name__ == "__main__":  # pragma: no cover
    app()
