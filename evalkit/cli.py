"""EvalKit command-line interface."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console

from evalkit.builtin_suites import builtin_names, resolve_builtin
from evalkit.evaluators.registry import default_registry
from evalkit.llm_client import OpenRouterClient
from evalkit.loader import load_suite
from evalkit.models import ConfigError, RunResult, Suite
from evalkit.report import write_report
from evalkit.runner import RunEngine
from evalkit.target import build_target

app = typer.Typer(add_completion=False, help="Systematic LLM testing in a YAML file.")
console = Console()


@app.callback()
def _main() -> None:
    """EvalKit — point it at an LLM app and run a YAML test suite."""
    # Presence of a callback keeps `run` as an explicit subcommand.

# Evaluators that need an LLM client (judge / embeddings).
_NEEDS_JUDGE = {"llm_judge", "semantic_similarity"}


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
) -> None:
    """Run a suite against a target and write an HTML report."""
    load_dotenv()

    try:
        suite_obj = _resolve_suite(suite_path, suite)
        _apply_target_overrides(suite_obj, target, body_template, response_path)
        if suite_obj.target is None:
            raise ConfigError("No target configured. Add a 'target:' block or pass --target.")
    except ConfigError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        raise typer.Exit(code=2)

    result = asyncio.run(_run_async(suite_obj))

    _print_summary(result)
    if not no_report:
        path = write_report(result, out)
        console.print(f"\n[green]Report:[/green] {path}")

    # Non-zero exit when any case failed — CI-friendly.
    raise typer.Exit(code=0 if result.stats.failed == 0 else 1)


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


def _build_judge(suite_obj: Suite) -> OpenRouterClient | None:
    if not _needs_judge(suite_obj):
        return None
    jc = suite_obj.llm_judge
    api_key = os.environ.get(jc.api_key_env, "")
    model = os.environ.get("EVALKIT_JUDGE_MODEL", jc.model)
    embed = os.environ.get("EVALKIT_EMBED_MODEL", jc.embed_model)
    return OpenRouterClient(
        api_key=api_key,
        model=model,
        embed_model=embed,
        base_url=jc.resolved_base_url(),
        temperature=jc.temperature,
    )


async def _run_async(suite_obj: Suite) -> RunResult:
    target = build_target(suite_obj.target)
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
        await target.aclose()
        if judge is not None:
            await judge.aclose()


def _print_summary(result: RunResult) -> None:
    s = result.stats
    color = "green" if s.failed == 0 else "red"
    console.print(
        f"\n[bold]{result.suite_name}[/bold]: "
        f"[{color}]{s.passed}/{s.total} passed[/{color}] "
        f"({s.pass_rate * 100:.0f}%)"
    )
    if s.latency_p50 is not None:
        console.print(
            f"  latency p50 {s.latency_p50:.0f}ms · p95 {s.latency_p95:.0f}ms · "
            f"max {s.latency_max:.0f}ms"
        )
    if s.judge_tokens:
        console.print(f"  judge tokens {s.judge_tokens:,} · est. cost ${s.cost_usd:.4f}")


if __name__ == "__main__":  # pragma: no cover
    app()
