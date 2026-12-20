"""Statistical helpers for stochastic LLM evaluation (zero external deps).

Provides:
- Deterministic bootstrap confidence intervals for pass rates and mean scores
- pass@k / pass^k reliability summaries for multi-trial runs
- Paired bootstrap significance check for comparing baseline vs candidate runs
"""

from __future__ import annotations

import random


def bootstrap_mean_ci(
    values: list[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return deterministic percentile bootstrap (low, high) CI for the mean."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return values[0], values[0]

    # Fast path when all observations are identical.
    if all(v == values[0] for v in values):
        return values[0], values[0]

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)

    means.sort()
    alpha = max(0.0, min(1.0, 1.0 - confidence))
    lo_idx = int((alpha / 2.0) * (resamples - 1))
    hi_idx = int((1.0 - alpha / 2.0) * (resamples - 1))
    return means[lo_idx], means[hi_idx]


def paired_bootstrap_p_value(
    baseline: list[float],
    candidate: list[float],
    *,
    resamples: int = 2000,
    seed: int = 42,
) -> float | None:
    """Two-sided paired bootstrap p-value testing H0: mean(candidate - baseline) == 0."""
    n = min(len(baseline), len(candidate))
    if n < 2:
        return None
    diffs = [candidate[i] - baseline[i] for i in range(n)]
    obs = sum(diffs) / n
    if obs == 0.0:
        return 1.0

    # Shift differences to have mean 0 under the null hypothesis.
    centered = [d - obs for d in diffs]
    rng = random.Random(seed)
    extreme = 0
    abs_obs = abs(obs)
    for _ in range(resamples):
        total = 0.0
        for _ in range(n):
            total += centered[rng.randrange(n)]
        if abs(total / n) >= abs_obs:
            extreme += 1
    return (extreme + 1) / (resamples + 1)
