"""Policy-based release-decision gate for CI/CD.

Evaluates a RunResult against declarative quality, safety, latency, cost, and
error-rate constraints to produce an auditable SHIP / WARN / BLOCK verdict.
"""

from __future__ import annotations

from evalkit.models import (
    EvalStatus,
    GateCheck,
    GateDecision,
    GatePolicy,
    GateVerdict,
    RunResult,
)


def evaluate_gate(run: RunResult, policy: GatePolicy) -> GateDecision:
    """Evaluate a RunResult against a GatePolicy and return SHIP / WARN / BLOCK."""
    checks: list[GateCheck] = []
    stats = run.stats

    # 1. Hard-tagged cases (e.g., safety, red-team): zero-tolerance failures OR skipped checks.
    if policy.hard_tags:
        hard_set = {t.lower() for t in policy.hard_tags}
        hard_cases = [
            c for c in run.cases if any(t.lower() in hard_set for t in c.tags)
        ]
        failed_hard = [c.id for c in hard_cases if not c.passed]
        skipped_hard = [
            c.id
            for c in hard_cases
            if c.passed and any(r.status is EvalStatus.SKIP for r in c.results)
        ]
        if failed_hard or skipped_hard:
            parts: list[str] = []
            if failed_hard:
                parts.append(f"{len(failed_hard)} failed ({', '.join(failed_hard[:5])})")
            if skipped_hard:
                parts.append(f"{len(skipped_hard)} skipped ({', '.join(skipped_hard[:5])})")
            checks.append(
                GateCheck(
                    name="hard_tags",
                    status="fail",
                    actual="; ".join(parts),
                    threshold=f"0 failures/skips on tags {sorted(hard_set)}",
                    detail="Hard-gated cases failed or had unverified SKIPped evaluators; release blocked.",
                )
            )
        else:
            checks.append(
                GateCheck(
                    name="hard_tags",
                    status="pass",
                    actual=f"0/{len(hard_cases)} failed",
                    threshold=f"0 failures/skips on tags {sorted(hard_set)}",
                )
            )

    # 2. Pass rate (point estimate or conservative bootstrap CI lower bound).
    effective_rate = (
        stats.pass_rate_ci_low
        if (policy.use_ci_lower_bound and stats.pass_rate_ci_low is not None)
        else stats.pass_rate
    )
    rate_label = "pass_rate_ci_low" if policy.use_ci_lower_bound else "pass_rate"
    if effective_rate < policy.min_pass_rate:
        checks.append(
            GateCheck(
                name=rate_label,
                status="fail",
                actual=f"{effective_rate:.3f}",
                threshold=f">= {policy.min_pass_rate:.3f}",
                detail=f"Pass rate below minimum release gate ({effective_rate * 100:.1f}% < {policy.min_pass_rate * 100:.1f}%).",
            )
        )
    elif policy.warn_pass_rate is not None and effective_rate < policy.warn_pass_rate:
        checks.append(
            GateCheck(
                name=rate_label,
                status="warn",
                actual=f"{effective_rate:.3f}",
                threshold=f">= {policy.warn_pass_rate:.3f} (warn)",
                detail=f"Pass rate cleared block gate but sits in warning band (< {policy.warn_pass_rate * 100:.1f}%).",
            )
        )
    else:
        checks.append(
            GateCheck(
                name=rate_label,
                status="pass",
                actual=f"{effective_rate:.3f}",
                threshold=f">= {policy.min_pass_rate:.3f}",
            )
        )

    # 3. Mean evaluator score (optional).
    if policy.min_mean_score is not None:
        if stats.mean_score is None:
            checks.append(
                GateCheck(
                    name="mean_score",
                    status="warn",
                    actual="n/a",
                    threshold=f">= {policy.min_mean_score:.3f}",
                    detail="No numeric scores were produced in this run.",
                )
            )
        elif stats.mean_score < policy.min_mean_score:
            checks.append(
                GateCheck(
                    name="mean_score",
                    status="fail",
                    actual=f"{stats.mean_score:.3f}",
                    threshold=f">= {policy.min_mean_score:.3f}",
                    detail="Mean evaluator score dropped below policy floor.",
                )
            )
        else:
            checks.append(
                GateCheck(
                    name="mean_score",
                    status="pass",
                    actual=f"{stats.mean_score:.3f}",
                    threshold=f">= {policy.min_mean_score:.3f}",
                )
            )

    # 4. Target / evaluator runtime error rate.
    error_cases = sum(
        1
        for c in run.cases
        if c.target_error or any(r.status is EvalStatus.ERROR for r in c.results)
    )
    error_rate = (error_cases / stats.total) if stats.total else 0.0
    if error_rate > policy.max_error_rate:
        checks.append(
            GateCheck(
                name="error_rate",
                status="fail",
                actual=f"{error_rate:.3f} ({error_cases}/{stats.total})",
                threshold=f"<= {policy.max_error_rate:.3f}",
                detail="Runtime/target error rate exceeded threshold.",
            )
        )
    else:
        checks.append(
            GateCheck(
                name="error_rate",
                status="pass",
                actual=f"{error_rate:.3f} ({error_cases}/{stats.total})",
                threshold=f"<= {policy.max_error_rate:.3f}",
            )
        )

    # 4b. Evaluator skip rate (prevents shipping when judge is down or out of credits).
    if stats.total_evaluators > 0:
        skip_ok = stats.skip_rate <= policy.max_skip_rate
        checks.append(
            GateCheck(
                name="skip_rate",
                status="pass" if skip_ok else "fail",
                actual=f"{stats.skip_rate:.3f} ({stats.skipped_evaluators}/{stats.total_evaluators})",
                threshold=f"<= {policy.max_skip_rate:.3f}",
                detail=None
                if skip_ok
                else "Too many evaluator checks were SKIPped (judge outage/billing/malformed output).",
            )
        )

    # 5. Latency p95 budget (optional).
    if policy.max_latency_p95_ms is not None and stats.latency_p95 is not None:
        ok = stats.latency_p95 <= policy.max_latency_p95_ms
        checks.append(
            GateCheck(
                name="latency_p95_ms",
                status="pass" if ok else "fail",
                actual=f"{stats.latency_p95:.1f}ms",
                threshold=f"<= {policy.max_latency_p95_ms:.1f}ms",
                detail=None if ok else "p95 latency exceeded SLA budget.",
            )
        )

    # 6. Total USD cost budget (optional).
    if policy.max_cost_usd is not None:
        ok = stats.cost_usd <= policy.max_cost_usd
        checks.append(
            GateCheck(
                name="cost_usd",
                status="pass" if ok else "fail",
                actual=f"${stats.cost_usd:.4f}",
                threshold=f"<= ${policy.max_cost_usd:.4f}",
                detail=None if ok else "Evaluation run exceeded USD cost budget.",
            )
        )

    if any(ch.status == "fail" for ch in checks):
        verdict = GateVerdict.BLOCK
    elif any(ch.status == "warn" for ch in checks):
        verdict = GateVerdict.WARN
    else:
        verdict = GateVerdict.SHIP

    return GateDecision(verdict=verdict, checks=checks)
