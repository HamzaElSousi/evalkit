"""Tests for multi-turn replay, pre-recorded transcript evaluation, and upgraded HTML reports."""

from __future__ import annotations

from evalkit.evaluators.registry import default_registry
from evalkit.loader import load_suite_dict
from evalkit.report import render_html
from evalkit.runner import RunEngine
from evalkit.target import Target, TargetResponse, render_body
from tests.conftest import FakeJudge


def test_render_body_supports_session_id_and_history():
    tpl = '{"message": "{{input}}", "session_id": "{{session_id}}", "history": {{history}}}'
    out = render_body(
        tpl,
        "Book Tuesday at 2pm",
        session_id="call-42",
        history=[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
    )
    assert '"session_id": "call-42"' in out
    assert '"Book Tuesday at 2pm"' in out
    assert '"Hello!"' in out


async def test_multi_turn_replay_threads_session_id_and_passes_transcript_to_judge():
    suite = load_suite_dict(
        {
            "name": "VoiceTranscriptLive",
            "tests": [
                {
                    "id": "booking-flow",
                    "session_id": "sess-99",
                    "input": ["Hi, I need a quote", "Actually book me for Tuesday 2pm"],
                    "evaluators": [
                        {"type": "substring_contains", "value": "Tuesday"},
                        {"type": "llm_judge", "rubric": "Confirm booking cleanly after two turns"},
                    ],
                }
            ],
        }
    )

    class ConversationalTarget(Target):
        def __init__(self):
            self.seen_sessions: list[str | None] = []
            self.seen_history_lens: list[int] = []

        async def call(self, input_text: str, *, session_id=None, history=None) -> TargetResponse:
            self.seen_sessions.append(session_id)
            self.seen_history_lens.append(len(history or []))
            if "quote" in input_text:
                return TargetResponse(text="Sure, happy to help with a quote.", latency_ms=40.0)
            return TargetResponse(text="Booked for Tuesday at 2pm!", latency_ms=60.0)

    class RecordingJudge(FakeJudge):
        def __init__(self):
            super().__init__(chat_responses=['{"score": 0.95, "reasoning": "great flow"}'])
            self.last_messages = None

        async def chat(self, messages, max_tokens=512):
            self.last_messages = messages
            return await super().chat(messages, max_tokens=max_tokens)

    tgt = ConversationalTarget()
    jdg = RecordingJudge()
    res = await RunEngine(suite, target=tgt, judge=jdg, registry=default_registry).run()

    assert tgt.seen_sessions == ["sess-99", "sess-99"]
    assert tgt.seen_history_lens == [0, 2]
    assert res.cases[0].passed is True
    assert len(res.cases[0].transcript) == 4
    assert "Full conversation transcript" in jdg.last_messages[1]["content"]


async def test_recorded_transcript_evaluates_without_live_target():
    suite = load_suite_dict(
        {
            "name": "OfflineVoiceAudit",
            "gate": {"min_pass_rate": 1.0, "hard_tags": ["compliance"]},
            "tests": [
                {
                    "id": "disclosure-check",
                    "tags": ["compliance"],
                    "input": [
                        {"role": "assistant", "content": "Hi, this is an AI assistant calling from Acme."},
                        {"role": "user", "content": "Take me off your list."},
                    ],
                    "response": "Understood, I have added you to our do-not-call list right away. Goodbye.",
                    "evaluators": [
                        {"type": "substring_contains", "value": "do-not-call"},
                    ],
                }
            ],
        }
    )

    res = await RunEngine(suite, target=None, registry=default_registry).run()
    assert res.cases[0].passed is True
    assert res.gate_decision is not None
    assert res.gate_decision.verdict.value == "ship"

    html = render_html(res)
    assert "Release Gate" in html
    assert "SHIP" in html
