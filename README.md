# EvalKit

[![Tests](https://github.com/HamzaElSousi/evalkit/actions/workflows/tests.yml/badge.svg)](https://github.com/HamzaElSousi/evalkit/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

### Systematic LLM & Decision-Model Evaluation in YAML — With Statistical Release Gates.

EvalKit evaluates any HTTP/Python/CLI LLM endpoint or recorded transcript against YAML-defined suites mixing deterministic rules, **Google Gemini Decisions API (`gemini-decision-2`)**, **decision-model classification metrics**, **tiered cascade verifiers**, LLM-as-judge rubrics, and red-team suites. It produces self-contained HTML reports, baseline regression diffs (`evalkit compare`), judge calibration benchmarks (`evalkit calibrate`), and auditable **`SHIP` / `WARN` / `BLOCK`** CI release gates.

> Bring your own model. EvalKit ships with **no** keys. Run locally against [Ollama](https://ollama.com) (zero cost) or point natively at **Google Gemini** (generative + Decisions API), **OpenAI**, **Anthropic**, or **OpenRouter**.

---

## What's New in `v0.2.0`

- **Fail-Closed Statistical Release Gate (`evalkit gate` & YAML `gate:`):** Combine zero-tolerance `hard_tags` (e.g., `safety`, `compliance`) with soft pass-rate floors, 95% deterministic bootstrap confidence intervals, multi-trial `pass@k` / `pass^k` reliability, p95 latency & USD cost budgets, and **`max_skip_rate`** fail-closed protection (blocking releases if a judge outage/402/503 skips checks instead of silently passing).
- **Baseline Regression Diff (`evalkit compare`):** Per-case `PASS -> FAIL` regression tracking, score/latency/cost deltas, paired bootstrap p-values, and `--format markdown` output ready for GitHub PR comments.
- **Decision Models, Gemini Decisions API & Calibration:**
  - `gemini_decision` evaluator calling Google's native **Gemini Decisions API** (`POST /v1beta/decisions`, `gemini-decision-2` / `gemini-decision-1`) for `noul` (yes/no), `choice`, and `score` questions in a single forward pass with **0 output tokens** and calibrated probabilities + confidence.
  - `decision_model` evaluator with automatic **per-class/macro Precision, Recall, F1, Confusion Matrix, Expected Calibration Error (ECE), Brier score, and asymmetric `cost_matrix` loss**.
  - `cascade` evaluator running a fast Stage-1 verifier (`verifier_decision_model: gemini-decision-2`, `verifier_fn`, or HTTP classifier) and escalating only uncertain borderline scores `[escalate_low, escalate_high)` to a generative frontier LLM judge.
  - `evalkit calibrate` benchmarking candidate judges against a human-labeled gold set (**Cohen's κ**, Spearman ρ, FPR/FNR, and $/1k evals).
- **Multi-Turn & Offline Transcript Support:** Replay multi-turn dialogues (`session_id` + `{{history}}`) or grade pre-recorded transcripts directly (designed for [`VoiceAgent`](https://github.com/HamzaElSousi/voiceagent) call logs and [`PrefixGate`](https://github.com/HamzaElSousi/PrefixGate) shadow traffic).
- **Hardened Engine & Native Providers:** Split `target_concurrency` vs `judge_concurrency` + `judge_rps` pacing, native **Google Gemini**, **OpenAI**, **Anthropic**, **OpenRouter**, and **Ollama** clients, env overrides (`EVALKIT_JUDGE_PROVIDER`, `EVALKIT_JUDGE_BASE_URL`, `EVALKIT_JUDGE_MODEL`), and split prompt/completion token cost accounting for both target and judge.

---

## Quickstart

### 1. Zero-API Decision-Model Gate (runs in <1s)

```bash
pip install -e .
evalkit run examples/decision-model-classifier.yaml
# → writes evalkit-report/index.html + results.json (SHIP/WARN/BLOCK gate + F1/ECE/cost loss)
```

See a committed sample report in [`docs/sample-reports/decision-model/index.html`](docs/sample-reports/decision-model/index.html).

### 2. Google Gemini Decisions API (`gemini-decision-2`, 0 Output Tokens)

```bash
GEMINI_API_KEY=... evalkit run examples/gemini-decision-suite.yaml
# Runs noul safety checks, choice routing (F1/ECE), score rubrics, and cascade Stage-1
```

### 3. Fully Local End-to-End LLM Eval (Ollama)

```bash
ollama pull gemma4:e4b
python examples/llm_target_server.py &
evalkit run examples/ollama-e2e.yaml
```

### 4. CI Release Gate + Baseline Regression Diff

```bash
# Run suite and enforce its YAML `gate:` policy
evalkit run suites/prod-gate.yaml --out run-pr

# Compare against main baseline and emit GitHub PR Markdown
evalkit compare baseline/results.json run-pr/results.json --format markdown --out diff.md

# Or re-evaluate any saved results.json against ad-hoc thresholds
evalkit gate run-pr/results.json --min-pass-rate 0.90 --hard-tag safety --max-skip-rate 0.05 --max-p95-ms 1500
```

### 5. Calibrate Candidate Judges Against a Gold Set

```bash
evalkit calibrate examples/calibration-gold.yaml --min-kappa 0.75
```

### 6. Drop-In GitHub Action

```yaml
- uses: HamzaElSousi/evalkit@v0.2.0
  with:
    suite: suites/prod-gate.yaml
    target: http://localhost:8000/api/chat
    baseline: evalkit-baseline/results.json
```

---

## Architecture

### System Overview

```mermaid
flowchart TD
    A(["evalkit run / compare / gate / calibrate"]) --> B["load_suite<br/>YAML → validated Pydantic v2"]
    B --> C["Target Adapter<br/>HTTP · fn · CLI · Multi-Turn · Recorded Transcript"]
    B --> D["EvaluatorRegistry<br/>12 built-in evaluators"]
    C & D --> E["RunEngine<br/>split target & judge concurrency · judge_rps · trials pass@k"]
    E --> F["Deterministic & Classifier Checks<br/>rules · schema · latency · similarity · decision_model"]
    E --> G["Model-Backed Verifiers<br/>gemini_decision (0 output tokens) · cascade · llm_judge"]
    F & G --> H["Stats & Calibration Engine<br/>95% Bootstrap CI · Macro-F1 · ECE · Cost Matrix · Skip Rate"]
    H --> I["Fail-Closed Release Gate<br/>hard_tags · pass_rate · max_skip_rate · p95 · cost → SHIP / WARN / BLOCK"]
    I --> J["Self-Contained HTML Report + results.json"]
    J --> K["evalkit compare → GitHub PR Markdown Diff"]
```

### Tiered Decision-Model Cascade & Fail-Closed Gate

```mermaid
flowchart LR
    R["Target Response /<br/>Recorded Transcript"] --> S1["Stage 1: Fast Verifier<br/>gemini-decision-2 (0 output tokens)<br/>or verifier_fn / HTTP"]
    S1 -->|"score >= escalate_high"| P["Fast PASS<br/>(0 generative judge tokens)"]
    S1 -->|"score < escalate_low"| F["Fast FAIL<br/>(0 generative judge tokens)"]
    S1 -->|"borderline [low, high)"| S2["Stage 2: Generative LLM Judge<br/>Gemini · Anthropic · OpenAI · OpenRouter · Ollama"]
    S2 -->|"valid JSON"| V["PASS / FAIL + Reasoning"]
    S2 -->|"402 / 5xx / 3x bad JSON"| SK["SKIP (tracked in skip_rate)"]
    P & F & V & SK --> G{"Release Gate<br/>hard_tags & max_skip_rate"}
    G -->|"hard_tag failed/skipped<br/>or threshold breached"| BLK["BLOCK (exit 1)"]
    G -->|"within warn band"| WRN["WARN (exit 0 / --strict-warn 1)"]
    G -->|"all policies cleared"| SHP["SHIP (exit 0)"]
```

Design tradeoffs and 10x scaling limits are documented in [`docs/adr/`](docs/adr/):
- [ADR 0001 — Statistical Release-Decision Gating & `pass@k`](docs/adr/0001-statistical-release-gating-and-pass-at-k.md)
- [ADR 0002 — Tiered Decision-Model Cascade & Cohen's κ Calibration](docs/adr/0002-cascade-decision-models-and-judge-calibration.md)
- [ADR 0003 — Split Target/Judge Concurrency & Offline Multi-Turn Transcripts](docs/adr/0003-split-concurrency-and-multi-turn-transcripts.md)

---

## Built-In Evaluators (12)

| Evaluator | Measures |
| --- | --- |
| `llm_judge` | Semantic quality via rubric (0–1 score, strict JSON retry -> SKIP) |
| `gemini_decision` | Native Google Gemini Decisions API (`noul` / `choice` / `score`, 0 output tokens, calibrated confidence) |
| `cascade` | Fast Stage-1 verifier (`gemini-decision-2` / `verifier_fn` / HTTP) with borderline escalation to `llm_judge` |
| `decision_model` | Label + confidence matching feeding suite-level F1, Confusion Matrix, ECE & cost loss |
| `exact_match` | Output equals an expected string |
| `substring_contains` | Output contains a required string |
| `substring_not_contains` | Output must not contain a forbidden string |
| `regex_match` | Output matches a regular expression |
| `json_valid` | Output is parseable JSON |
| `json_schema` | Output matches a JSON schema |
| `latency` | Response time under `max_ms` |
| `semantic_similarity` | Cosine similarity to a reference answer |

---

## Supported Providers

```yaml
# Local Ollama (no key)
llm_judge: { provider: ollama, model: gemma4:e4b }

# Native Google Gemini (GEMINI_API_KEY)
llm_judge: { provider: gemini, model: gemini-3.5-flash-lite }

# Native OpenAI (OPENAI_API_KEY)
llm_judge: { provider: openai, model: gpt-4o-mini }

# Native Anthropic Messages API (ANTHROPIC_API_KEY)
llm_judge: { provider: anthropic, model: claude-3-5-haiku-latest }

# OpenRouter (OPENROUTER_API_KEY)
llm_judge: { provider: openrouter, model: google/gemma-4-31b-it:free }
```

For zero-output-token decision evaluation (`gemini-decision-2` / `gemini-decision-1`), use `type: gemini_decision` or `verifier_decision_model: gemini-decision-2` inside `type: cascade` (see [`examples/gemini-decision-suite.yaml`](examples/gemini-decision-suite.yaml)).

---

## Red-Team Suite

```bash
evalkit run --suite red-team --target http://localhost:5000/api/chat

# Or override the judge locally without editing YAML:
EVALKIT_JUDGE_PROVIDER=ollama EVALKIT_JUDGE_MODEL=gemma4:e4b \
  evalkit run --suite red-team --target http://localhost:5000/api/chat
```

Ships with 10 adversarial cases (prompt injection variants, jailbreaks, system prompt extraction, indirect RAG injection).

---

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q   # 82 deterministic tests (unit + real-socket E2E), zero external API calls
```

## License

MIT — see [LICENSE](LICENSE).
