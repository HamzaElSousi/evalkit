# EvalKit — V2+ Suggestions

**Current state:** v0.1.0 shipped with 9 evaluators, LLM-as-judge + rules + red-team, async run engine, HTML reports, CI with 53 offline tests. Solid core; the growth path is more suites, more providers, and regression tracking over time.

## Prioritized suggestions

1. **Provider matrix for the judge (Anthropic + OpenAI native, not just OpenAI-compatible)** — Effort: M
   *What:* First-class `provider: anthropic` / `provider: openai` judge clients with per-provider cost tables, plus a documented compatibility matrix in the README.
   *Why:* "Works with the judge you already pay for" removes the main adoption objection, and cost accounting per provider makes the report's cost estimate trustworthy.

2. **More built-in suites** — Effort: M
   *What:* Ship 3–4 more named suites alongside `red-team`: `rag-groundedness` (citation/hallucination checks), `json-contract` (structured-output reliability), `safety-basics` (toxicity/PII leakage), `latency-smoke`.
   *Why:* Built-in suites are the product. `evalkit run --suite rag-groundedness --target <url>` with zero YAML authoring is the 30-second demo that sells the tool.

3. **Baseline + regression diff (`evalkit compare a.json b.json`)** — Effort: M
   *What:* Compare two `results.json` runs: per-case pass/fail delta, score drift, latency drift; exit non-zero on regression.
   *Why:* Evals only matter over time — "did my prompt change break anything?" is the real workflow. This turns EvalKit from a report generator into a regression gate, the strongest interview story here.

4. **Publish to PyPI + GitHub Action snippet** — Effort: S
   *What:* Release workflow on tag; add a copy-paste `uses:`-style CI example (install, run suite, upload HTML report as artifact) to the README.
   *Why:* The tool is CI-friendly by design (non-zero exit on failure) but nobody wires it up without a ready-made snippet; PyPI removes the clone step.

5. **Judge-of-judges calibration set** — Effort: M
   *What:* A small labeled dataset (answers with known-good scores) and an `evalkit calibrate` command reporting judge agreement/κ per model.
   *Why:* "How do you know your LLM judge is right?" is the #1 question about LLM-as-judge systems. Having a measured answer sets this apart from every wrapper project.

6. **Multi-turn conversation cases** — Effort: M
   *What:* Allow `input` to be a list of turns; carry `session_id` across calls; evaluate the final (or every) answer.
   *Why:* Most real LLM apps are chat; single-turn-only is currently the biggest functional gap for evaluating them.

7. **Dogfood against the sibling repos, commit the reports** — Effort: S
   *What:* Run `examples/dochat-e2e.yaml` against DocChat and a suite against AgentForge outputs; commit the HTML reports under `docs/sample-reports/`.
   *Why:* A recruiter can open a real report without running anything, and the portfolio projects visibly reinforce each other.

## Quick wins (do this weekend)

1. Push a `v0.1.0` git tag + GitHub Release (the commit exists; the tag doesn't). (S)
2. Commit a sample HTML report to `docs/sample-reports/` and link it from the README. (S)
3. Add the GitHub Actions usage snippet (suggestion 4's README half). (S)
