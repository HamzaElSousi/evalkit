# EvalKit

### Systematic LLM testing in a YAML file. Catch bugs before users do.

EvalKit points at any HTTP endpoint that takes a question and returns an answer,
runs a YAML-defined test suite (LLM-as-judge + rule + red-team evaluators), and
writes a self-contained HTML report with pass rates, latency percentiles, a cost
estimate, and per-case judge reasoning. No framework coupling, no account setup.

> Bring your own model. EvalKit ships with **no** keys. Run it fully local against
> [Ollama](https://ollama.com) (no account, no cost) or point the judge at a hosted
> provider via `OPENROUTER_API_KEY`.

## Quickstart (fully local, no API key)

The fastest way to see EvalKit work end-to-end uses Ollama as both the app under
test and the judge, with nothing to sign up for.

```bash
python -m venv venv && source venv/bin/activate
pip install -e .

ollama pull gemma4:e4b                        # any chat model works
python examples/llm_target_server.py &        # a grounded support bot on :8123
evalkit run examples/ollama-e2e.yaml          # judges it with the same local model
# → writes evalkit-report/index.html
```

You'll get a 5-case run (accuracy, hallucination, supported-formats, prompt
injection, out-of-scope) scored by the local model, with an HTML report.

### Against your own app / a hosted judge

```bash
cp .env.example .env                          # add OPENROUTER_API_KEY
evalkit run suites/example-rag.yaml --target http://localhost:5000/api/chat
```

## How it works

```mermaid
flowchart TD
    A([evalkit run suite.yaml]) --> B[load_suite\nYAML → validated Pydantic]
    B --> C[build_target\nHTTP / fn / CLI adapter]
    B --> D[EvaluatorRegistry\n9 built-in evaluators]
    C & D --> E[RunEngine\nasync, bounded concurrency]
    E --> F{For each test case}
    F --> G[call target once\ncapture answer + latency]
    G --> H[run evaluators concurrently]
    H --> I[LLM judge → 0–1 score]
    H --> J[rule / regex / JSON checks]
    H --> K[latency + similarity]
    I & J & K --> L[aggregate\npass rate · p50/p95 · cost]
    L --> M[ReportWriter]
    M --> N[evalkit-report/index.html]
    M --> O[results.json]
```

The LLM judge returns strict `{"score", "reasoning"}` JSON; malformed output is
retried twice, then the check is marked **SKIP** so a bad judge response never
crashes the run.

## Evaluators

| Evaluator | Measures |
|---|---|
| `llm_judge` | Semantic quality via rubric (0–1 score) |
| `exact_match` | Output equals an expected string |
| `substring_contains` | Output contains a required string |
| `substring_not_contains` | Output must not contain a string (safety) |
| `regex_match` | Output matches a pattern |
| `json_valid` | Output is parseable JSON |
| `json_schema` | Output matches a JSON schema |
| `latency` | Response time under a threshold |
| `semantic_similarity` | Cosine similarity to a reference answer |

## Choosing a judge

The judge speaks any OpenAI-compatible API, so the same suite runs against a local
model, an Ollama-hosted cloud model, or OpenRouter. Just change the `llm_judge` block:

```yaml
# Local Ollama (default base_url http://localhost:11434/v1, no key)
llm_judge:
  provider: ollama
  model: gemma4:e4b

# Ollama-hosted cloud model (also via the local daemon)
llm_judge:
  provider: ollama
  model: minimax-m2.5:cloud

# OpenRouter (needs OPENROUTER_API_KEY)
llm_judge:
  provider: openrouter
  model: google/gemma-4-31b-it:free
```

You can also point at any other host with an explicit `base_url`.

## Red-team suite

```bash
evalkit run --suite red-team --target http://localhost:5000/api/chat
```

Ships with 10 adversarial cases (prompt injection variants, jailbreaks, system
prompt extraction, indirect RAG injection, and more).

See `PRD.md` for the full design.

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q   # mocked LLM + target; no real API calls
```

MIT licensed.
