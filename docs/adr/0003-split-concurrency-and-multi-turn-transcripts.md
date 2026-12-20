# ADR 0003: Split Target/Judge Concurrency & Offline Multi-Turn Transcript Evaluation

- **Status:** Accepted
- **Date:** 2026-12-20

## Context

Two operational gaps surfaced when applying EvalKit to real systems like `VoiceAgent` (multi-turn telephony) and `PrefixGate` (gateway shadow traffic):
1. **Shared concurrency bottleneck:** In v0.1.0, one `asyncio.Semaphore(suite.concurrency)` gated whole cases. A case with 4 evaluators could fire 4 parallel judge calls per case (`concurrency * 4` simultaneous judge requests), triggering upstream 429s even when the target app could easily handle high concurrency.
2. **Live-target-only assumption:** Real conversational and shadow-traffic evaluations often start from *already recorded* transcripts or shadow responses—re-calling a live HTTP server isn't always possible or desirable.

## Decision

1. **Decouple target and judge concurrency (`evalkit/runner.py`):** Separate `target_concurrency` from `judge_concurrency` + optional `judge_rps` pacing via `_ThrottledJudge`, and track target token usage/cost separately from judge prompt/completion token cost.
2. **Support both live multi-turn replay and pre-recorded responses:** Allow `TestCase.input` to be a list of `ConversationTurn`s with `session_id` / `{{history}}` template injection, AND allow an optional pre-recorded `TestCase.response` that bypasses live target calls so recorded `VoiceAgent` transcripts and `PrefixGate` shadow exports can be graded directly.

## Rejected Alternatives

1. **Keep a single global semaphore:**
   - Forces users to throttle fast local targets down to `concurrency=1` just to protect a rate-limited external judge API.
2. **Build separate target adapters for recorded transcripts:**
   - Adds boilerplate (`type: file`) when a single optional `response:` field on `TestCase` keeps suites self-contained, diffable, and directly compatible with all existing evaluators and gates.

## Consequences & Tradeoffs

- **Pros:** Eliminates judge 429 bursts without slowing down target evaluation; unlocks clean cross-repo integration with `VoiceAgent` and `PrefixGate`.
- **Cons:** Multi-turn live replay runs turns sequentially within a case (inherent to stateful dialogue), so `latency_ms` reflects cumulative turn latency across the conversation.

## What Breaks at 10x Scale

At 10x scale across multiple CI runners or distributed eval workers, in-process `asyncio.Semaphore` and `judge_rps` pacing only coordinate within a single Python process. Distributed workers hitting the same judge quota require centralized rate limiting (e.g., routing judge calls through a shared Redis-backed gateway like `PrefixGate`).
