# ADR 0002: Tiered Decision-Model Cascade & Cohen's Kappa Judge Calibration

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Running a frontier LLM-as-judge on every test case in CI is slow and expensive—and teams rarely verify whether a cheaper judge actually agrees with human reviewers before trusting it as a merge gate. Meanwhile, many production LLM systems are **decision models** (content classifiers, intent routers, fraud/risk scorers) where accuracy alone hides class imbalance, overconfident miscalibration, and asymmetric misclassification costs.

## Decision

1. **First-class `decision_model` evaluator + suite-level `ClassificationMetrics`:** Extract predicted labels and optional confidence scores, then automatically compute per-class/macro Precision, Recall, F1, confusion matrices, Expected Calibration Error (ECE), Brier score, and optional asymmetric `cost_matrix` loss.
2. **Tiered `cascade` evaluator (`evalkit/evaluators/decision.py`):** Run a fast, cheap Stage-1 verifier (`verifier_fn` or HTTP classifier endpoint) first. Confident passes (`>= escalate_high`) and confident fails (`< escalate_low`) return immediately with zero frontier judge tokens; only borderline scores inside `[escalate_low, escalate_high)` escalate to `llm_judge`.
3. **Judge calibration (`evalkit calibrate`):** Benchmark candidate judges against a human-labeled gold set using chance-adjusted **Cohen's κ**, **Spearman ρ**, **FPR/FNR**, and **estimated \$/1k evals**, ranking judges scientifically.

## Rejected Alternatives

1. **LLM-as-judge for everything:**
   - Wastes 60–85% of judge spend re-evaluating obvious passes and obvious failures, and introduces unnecessary latency and rate-limit pressure in CI.
2. **Raw agreement % without Cohen's κ:**
   - Misleading on imbalanced datasets (e.g., if 90% of gold cases pass, a broken judge that always outputs `PASS` gets 90% raw agreement but κ = 0.0).

## Consequences & Tradeoffs

- **Pros:** Cuts frontier judge spend dramatically via `cascade`, prevents trusting uncalibrated judges via `calibrate`, and makes EvalKit immediately useful for production classification/routing platforms.
- **Cons:** Cascade accuracy depends on choosing sensible `[escalate_low, escalate_high)` bounds—setting the band too narrow lets Stage-1 errors escape unescalated. Users should validate Stage-1 thresholds against a gold set before tightening the band.

## What Breaks at 10x Scale

At 10x volume (100k+ online shadow evaluations/day), invoking a Python `verifier_fn` synchronously inside one process or making single-item HTTP calls per case becomes I/O-bound. At that scale, Stage-1 verifiers need micro-batched inference (`batch_size=32–64`) over ONNX/Torch/HTTP and asynchronous worker queues consuming from a message log.
