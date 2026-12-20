# EvalKit — Roadmap & V2+ Status

**Current state:** `v0.2.0` shipped with **12 evaluators** (including native Google Gemini Decisions API `gemini-decision-2`, `decision_model` F1/ECE/cost-matrix scoring, and tiered `cascade` escalation), fail-closed statistical release gating (`evalkit gate`), baseline regression diffs (`evalkit compare`), judge calibration (`evalkit calibrate`), multi-turn & offline transcript evaluation, native OpenAI/Anthropic/Gemini/OpenRouter/Ollama providers, reusable GitHub Action (`action.yml`), PyPI OIDC release workflow, 3 ADRs (`docs/adr/`), and **82 deterministic tests** (unit + real-socket E2E).

## Shipped in `v0.2.0`

- [x] **Native judge provider matrix** — First-class `openai`, `anthropic` (`/v1/messages`), `gemini`, `openrouter`, and `ollama` clients + split prompt/completion pricing (`cost.py`).
- [x] **Native Gemini Decisions API & tiered cascade** — `gemini_decision` (`noul`, `choice`, `score`, 0 output tokens) + `cascade` Stage-1 fast verifier with borderline escalation.
- [x] **Decision-model metrics & fail-closed release gate** — Macro-F1, Confusion Matrix, ECE, Brier score, asymmetric `cost_matrix`, multi-trial `pass@k`/`pass^k`, 95% bootstrap CIs, `hard_tags`, and `max_skip_rate` protection (`evalkit gate`).
- [x] **Baseline + regression diff (`evalkit compare`)** — Per-case `PASS -> FAIL` regressions, score/latency/cost drift, paired bootstrap p-values, and GitHub PR Markdown output.
- [x] **Judge-of-judges calibration (`evalkit calibrate`)** — Gold-set benchmarking with Cohen's κ, Spearman ρ, FPR/FNR, and $/1k evals.
- [x] **Multi-turn & recorded transcript cases** — `session_id` + `{{history}}` live replay and offline recorded `response:` evaluation (ready for `VoiceAgent` & `PrefixGate`).
- [x] **PyPI OIDC workflow, GitHub Action & sample report** — `.github/workflows/release.yml`, `action.yml`, and `docs/sample-reports/decision-model/index.html`.

## Next (`v0.3.0+`)

1. **More packaged built-in suites** — Add `rag-groundedness`, `json-contract`, `safety-basics`, and `latency-smoke` alongside `red-team`.
2. **Dogfooding & cross-repo sample reports** — Commit live `VoiceAgent` transcript evaluation and `PrefixGate` shadow-traffic regression reports under `docs/sample-reports/`.
3. **Streaming JSONL / Parquet result store** — Split monolithic `results.json` for 5,000+ case historical trend queries (see ADR 0001).
