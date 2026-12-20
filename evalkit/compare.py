"""Baseline vs. candidate run comparison and GitHub PR Markdown rendering."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from evalkit.models import CaseResult, ConfigError, RunResult
from evalkit.stats import paired_bootstrap_p_value


class CaseDiff(BaseModel):
    id: str
    status_change: str  # "regressed" | "improved" | "unchanged_pass" | "unchanged_fail" | "added" | "removed"
    baseline_passed: bool | None = None
    candidate_passed: bool | None = None
    baseline_score: float | None = None
    candidate_score: float | None = None
    score_delta: float | None = None
    baseline_latency_ms: float | None = None
    candidate_latency_ms: float | None = None
    latency_delta_ms: float | None = None


class ComparisonReport(BaseModel):
    baseline_suite: str
    candidate_suite: str
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_mean_score: float | None = None
    candidate_mean_score: float | None = None
    mean_score_delta: float | None = None
    baseline_latency_p95: float | None = None
    candidate_latency_p95: float | None = None
    latency_p95_delta_ms: float | None = None
    latency_p95_delta_pct: float | None = None
    cost_delta_usd: float = 0.0
    p_value: float | None = None
    regressions: list[CaseDiff] = Field(default_factory=list)
    improvements: list[CaseDiff] = Field(default_factory=list)
    added: list[CaseDiff] = Field(default_factory=list)
    removed: list[CaseDiff] = Field(default_factory=list)
    cases: list[CaseDiff] = Field(default_factory=list)
    regressed: bool = False
    reasons: list[str] = Field(default_factory=list)


def _case_mean_score(case: CaseResult) -> float | None:
    scores = [r.score for r in case.results if r.score is not None]
    return (sum(scores) / len(scores)) if scores else None


def load_run_result(path: str | Path) -> RunResult:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Results file not found: {p}")
    try:
        return RunResult.model_validate_json(p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"Invalid EvalKit results JSON '{p}': {exc}") from exc


def compare_runs(
    baseline: RunResult,
    candidate: RunResult,
    *,
    fail_on_case_regression: bool = True,
    max_pass_rate_drop: float = 0.0,
    max_score_drop: float | None = 0.05,
    max_p95_increase_pct: float | None = None,
) -> ComparisonReport:
    """Compare two RunResult objects and detect quality or latency regressions."""
    base_map = {c.id: c for c in baseline.cases}
    cand_map = {c.id: c for c in candidate.cases}
    ordered_ids = list(dict.fromkeys([*base_map.keys(), *cand_map.keys()]))

    diffs: list[CaseDiff] = []
    regressions: list[CaseDiff] = []
    improvements: list[CaseDiff] = []
    added: list[CaseDiff] = []
    removed: list[CaseDiff] = []

    paired_base_pass: list[float] = []
    paired_cand_pass: list[float] = []

    for cid in ordered_ids:
        b = base_map.get(cid)
        c = cand_map.get(cid)
        if b is not None and c is not None:
            paired_base_pass.append(1.0 if b.passed else 0.0)
            paired_cand_pass.append(1.0 if c.passed else 0.0)
            b_score = _case_mean_score(b)
            c_score = _case_mean_score(c)
            s_delta = (c_score - b_score) if (b_score is not None and c_score is not None) else None
            l_delta = (
                (c.latency_ms - b.latency_ms)
                if (b.latency_ms is not None and c.latency_ms is not None)
                else None
            )
            if b.passed and not c.passed:
                change = "regressed"
            elif not b.passed and c.passed:
                change = "improved"
            elif c.passed:
                change = "unchanged_pass"
            else:
                change = "unchanged_fail"

            diff = CaseDiff(
                id=cid,
                status_change=change,
                baseline_passed=b.passed,
                candidate_passed=c.passed,
                baseline_score=b_score,
                candidate_score=c_score,
                score_delta=s_delta,
                baseline_latency_ms=b.latency_ms,
                candidate_latency_ms=c.latency_ms,
                latency_delta_ms=l_delta,
            )
            diffs.append(diff)
            if change == "regressed":
                regressions.append(diff)
            elif change == "improved":
                improvements.append(diff)
        elif c is not None:
            diff = CaseDiff(
                id=cid,
                status_change="added",
                candidate_passed=c.passed,
                candidate_score=_case_mean_score(c),
                candidate_latency_ms=c.latency_ms,
            )
            diffs.append(diff)
            added.append(diff)
        else:
            assert b is not None
            diff = CaseDiff(
                id=cid,
                status_change="removed",
                baseline_passed=b.passed,
                baseline_score=_case_mean_score(b),
                baseline_latency_ms=b.latency_ms,
            )
            diffs.append(diff)
            removed.append(diff)

    pr_delta = candidate.stats.pass_rate - baseline.stats.pass_rate
    b_mean = baseline.stats.mean_score
    c_mean = candidate.stats.mean_score
    ms_delta = (c_mean - b_mean) if (b_mean is not None and c_mean is not None) else None

    b_p95 = baseline.stats.latency_p95
    c_p95 = candidate.stats.latency_p95
    p95_delta = (c_p95 - b_p95) if (b_p95 is not None and c_p95 is not None) else None
    p95_pct = ((p95_delta / b_p95) * 100.0) if (p95_delta is not None and b_p95 and b_p95 > 0) else None

    cost_delta = candidate.stats.cost_usd - baseline.stats.cost_usd
    p_val = paired_bootstrap_p_value(paired_base_pass, paired_cand_pass)

    reasons: list[str] = []
    if fail_on_case_regression and regressions:
        ids = ", ".join(r.id for r in regressions[:5])
        reasons.append(f"{len(regressions)} case(s) regressed PASS->FAIL ({ids})")
    if pr_delta < -abs(max_pass_rate_drop) - 1e-9:
        reasons.append(
            f"Pass rate dropped by {abs(pr_delta) * 100:.1f}pp (allowed: {abs(max_pass_rate_drop) * 100:.1f}pp)"
        )
    if max_score_drop is not None and ms_delta is not None and ms_delta < -abs(max_score_drop) - 1e-9:
        reasons.append(
            f"Mean score dropped by {abs(ms_delta):.3f} (allowed: {abs(max_score_drop):.3f})"
        )
    if max_p95_increase_pct is not None and p95_pct is not None and p95_pct > max_p95_increase_pct:
        reasons.append(
            f"p95 latency increased by {p95_pct:.1f}% (allowed: {max_p95_increase_pct:.1f}%)"
        )

    return ComparisonReport(
        baseline_suite=baseline.suite_name,
        candidate_suite=candidate.suite_name,
        baseline_pass_rate=baseline.stats.pass_rate,
        candidate_pass_rate=candidate.stats.pass_rate,
        pass_rate_delta=pr_delta,
        baseline_mean_score=b_mean,
        candidate_mean_score=c_mean,
        mean_score_delta=ms_delta,
        baseline_latency_p95=b_p95,
        candidate_latency_p95=c_p95,
        latency_p95_delta_ms=p95_delta,
        latency_p95_delta_pct=p95_pct,
        cost_delta_usd=cost_delta,
        p_value=p_val,
        regressions=regressions,
        improvements=improvements,
        added=added,
        removed=removed,
        cases=diffs,
        regressed=bool(reasons),
        reasons=reasons,
    )


def render_comparison_markdown(report: ComparisonReport) -> str:
    """Render a clean GitHub PR comment Markdown report."""
    verdict = "BLOCK — Regressions Detected" if report.regressed else "SHIP — No Regressions"
    icon = "🔴" if report.regressed else "🟢"
    lines = [
        f"## {icon} EvalKit Regression Check: {verdict}",
        "",
        f"**Suite:** `{report.candidate_suite}` (baseline: `{report.baseline_suite}`)",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| Pass rate | {report.baseline_pass_rate * 100:.1f}% | "
            f"{report.candidate_pass_rate * 100:.1f}% | "
            f"{report.pass_rate_delta * 100:+.1f}pp |"
        ),
    ]
    if report.baseline_mean_score is not None and report.candidate_mean_score is not None:
        lines.append(
            f"| Mean score | {report.baseline_mean_score:.3f} | "
            f"{report.candidate_mean_score:.3f} | {report.mean_score_delta:+.3f} |"
        )
    if report.baseline_latency_p95 is not None and report.candidate_latency_p95 is not None:
        pct_str = f" ({report.latency_p95_delta_pct:+.1f}%)" if report.latency_p95_delta_pct is not None else ""
        lines.append(
            f"| Latency p95 | {report.baseline_latency_p95:.0f} ms | "
            f"{report.candidate_latency_p95:.0f} ms | {report.latency_p95_delta_ms:+.0f} ms{pct_str} |"
        )
    lines.append(f"| Cost delta | — | — | ${report.cost_delta_usd:+.4f} |")
    if report.p_value is not None:
        lines.append(f"\n*Paired bootstrap p-value (pass rate): `{report.p_value:.4f}`*")

    if report.reasons:
        lines.append("\n### Gate Failures")
        for r in report.reasons:
            lines.append(f"- {r}")

    if report.regressions:
        lines.append(f"\n### Regressed Cases ({len(report.regressions)})")
        lines.append("| Case | Baseline Score | Candidate Score | Score Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
        for d in report.regressions:
            bs = f"{d.baseline_score:.2f}" if d.baseline_score is not None else "—"
            cs = f"{d.candidate_score:.2f}" if d.candidate_score is not None else "—"
            sd = f"{d.score_delta:+.2f}" if d.score_delta is not None else "—"
            lines.append(f"| `{d.id}` | {bs} | {cs} | {sd} |")

    if report.improvements:
        lines.append(f"\n### Improved Cases ({len(report.improvements)})")
        for d in report.improvements:
            lines.append(f"- `{d.id}` (FAIL -> PASS)")

    return "\n".join(lines) + "\n"
