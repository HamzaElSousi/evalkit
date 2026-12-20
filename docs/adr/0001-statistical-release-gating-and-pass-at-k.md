# ADR 0001: Statistical Release-Decision Gating (`SHIP` / `WARN` / `BLOCK`) Over Binary Exit Codes

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

In EvalKit `v0.1.0`, the CLI exited `0` only if every single test case passed and `1` otherwise. That works for deterministic unit tests, but breaks down on production LLM suites:
1. **Stochastic variance causes false CI breaks:** A single non-deterministic generation flipping from 0.71 to 0.69 blocks a deploy even when overall quality improved.
2. **Not all failures carry equal severity:** A red-team prompt-injection leak must *always* block release (0% tolerance), whereas a 2% dip on a soft style rubric should trigger a warning or require checking statistical confidence.
3. **Teams need baseline diffs, not isolated scores:** Knowing "88% passed" matters less than knowing "we regressed 3 previously passing cases and p95 latency jumped 40% versus `main`."

## Decision

Introduce three layered decision primitives in `v0.2.0` using pure Python stdlib math (zero NumPy/SciPy footprint):
1. **Multi-trial reliability (`trials > 1`):** Track `pass@k` (capability) alongside `pass^k` (consistency) per case and across the suite.
2. **Declarative `gate:` policies (`evalkit/gate.py`):** Combine zero-tolerance `hard_tags` (e.g., `safety`, `compliance`) with soft pass-rate floors (optionally checked against the deterministic 95% bootstrap CI lower bound), latency p95 budgets, and USD cost caps -> emitting an auditable `SHIP`, `WARN`, or `BLOCK` verdict.
3. **Baseline regression diff (`evalkit compare`):** Match cases by ID, report `PASS -> FAIL` regressions, compute paired bootstrap p-values, and render GitHub PR Markdown directly.

## Rejected Alternatives

1. **Require NumPy/SciPy for statistical tests:**
   - Adds ~100 MB of wheels to a lightweight CLI meant to install in 2 seconds inside GitHub Actions. Pure-stdlib seeded bootstrap (2,000 resamples) runs in <15 ms for typical suites (<500 cases) with zero extra dependencies.
2. **Simple average pass-rate threshold only:**
   - Allows a critical safety regression to slip through as long as enough easy cases pass to keep the global average above 90%. Separating `hard_tags` from soft thresholds prevents that failure mode.

## Consequences & Tradeoffs

- **Pros:** Backwards-compatible (suites without a `gate:` block keep exact v0.1.0 exit semantics); directly usable as a PR merge gate; auditable check-by-check verdict in JSON and HTML reports.
- **Cons:** Small suites (<15 cases) have wide bootstrap confidence intervals; setting `use_ci_lower_bound: true` on a 5-case suite will be overly conservative unless the suite is expanded or `trials` is increased.

## What Breaks at 10x Scale

At 10x suite size (5,000+ cases or 20+ trials per case), storing every raw trial transcript inline inside one monolithic `results.json` inflates file size into tens of megabytes and slows JSON loading during `compare`. At that scale, `results.json` should split into a lightweight summary manifest plus streaming JSONL per-case records (or Parquet/DuckDB for historical trend queries).
