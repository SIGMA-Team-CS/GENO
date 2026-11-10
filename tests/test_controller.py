"""Tests for GenoController state machine (no audio, no network)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from geno.config import AgentConfig, AudioConfig, Config, LLMConfig
from geno.agent.controller import GenoController, State
from geno.nlu.intent import Intent


class FakeTranscriber:
    pass


class FakeParser:
    def __init__(self, intent: Intent):
        self.intent = intent
        self.calls = []

    def parse(self, text: str) -> Intent:
        self.calls.append(text)
        return self.intent


class FakeSpeaker:
    def __init__(self):
        self.spoken = []

    def say(self, text: str) -> None:
        self.spoken.append(text)


class FakeConfirm:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def interpret(self, text: str) -> bool:
        return self.answers.pop(0) if self.answers else False

    def prompt_for(self, message: str) -> bool:
        self.prompts.append(message)
        return self.interpret(message)


class FakeRegistry:
    def __init__(self, handlers=None, result=None):
        self.handlers = handlers or {}
        self.result = result
        self.calls = []

    def get(self, name):
        return self.handlers.get(name)


def _make_controller(config=None, intent=None, handlers=None, answers=None):
    config = config or Config(agent=AgentConfig(confirm_destructive=True))
    parser = FakeParser(intent or Intent.unknown(""))
    speaker = FakeSpeaker()
    confirm = FakeConfirm(answers or [])
    registry = FakeRegistry(handlers or {})
    results = []

    def on_result(intent, **kwargs):
        results.append((intent, kwargs))

    controller = GenoController(
        config,
        transcriber=FakeTranscriber(),
        parser=parser,
        speaker=speaker,
        confirm=confirm,
        registry=registry,
        audio_capture=None,
        get_transcript=None,
        on_result=on_result,
        clock=lambda: 0.0,
    )
    controller.parser = parser
    controller.speaker = speaker
    controller.confirm = confirm
    controller.registry = registry
    controller._results = results
    return controller, parser, speaker, confirm, registry, results


class TestController(unittest.TestCase):
    def test_wake_word_enters_listening(self):
        c, p, s, conf, reg, res = _make_controller()
        c.handle_transcript("hey geno")
        self.assertEqual(c.state, State.LISTENING)
        self.assertEqual(s.spoken[-1], "Yes?")

    def test_wake_word_with_command_executes(self):
        intent = Intent(name="volume.get", entities={}, confidence=0.9, raw_text="what is the volume", requires_confirmation=False)
        c, p, s, conf, reg, res = _make_controller(intent=intent)
        c.handle_transcript("hey geno what is the volume")
        self.assertEqual(c.state, State.IDLE)
        self.assertEqual(p.calls[-1], "what is the volume")
        self.assertNotIn("Yes?", s.spoken)

    def test_unknown_intent_returns_idle(self):
        c, p, s, conf, reg, res = _make_controller(intent=Intent.unknown("gibberish"))
        c.handle_transcript("hey geno gibberish")
        self.assertEqual(c.state, State.IDLE)

    def test_destructive_intent_awaits_confirmation(self):
        intent = Intent(name="app.close", entities={"app_name": "firefox"}, confidence=0.9, raw_text="close firefox", requires_confirmation=True)
        c, p, s, conf, reg, res = _make_controller(intent=intent)
        c.handle_transcript("hey geno close firefox")
        self.assertEqual(c.state, State.CONFIRMING)
        self.assertTrue(any("sure" in m.lower() for m in s.spoken))

    def test_confirm_yes_runs_action(self):
        intent = Intent(name="app.close", entities={"app_name": "firefox"}, confidence=0.9, raw_text="close firefox", requires_confirmation=True)
        called = []
        reg = FakeRegistry({"app.close": lambda **kw: called.append(kw) or object()})
        c, p, s, conf, confirm, res = _make_controller(intent=intent, handlers={"app.close": lambda **kw: called.append(kw)}, answers=[True])
        c.handle_transcript("hey geno close firefox")
        c.handle_transcript("yes")
        self.assertEqual(called, [{"app_name": "firefox"}])
        self.assertEqual(c.state, State.IDLE)

    def test_confirm_no_cancels(self):
        c, p, s, conf, confirm, res = _make_controller(
            intent=Intent(name="system.suspend", entities={}, confidence=0.9, raw_text="suspend", requires_confirmation=True),
            answers=[False],
        )
        c.handle_transcript("hey geno suspend")
        c.handle_transcript("no")
        self.assertEqual(c.state, State.IDLE)
        self.assertTrue(any(kwargs.get("cancelled") for _, kwargs in res))

    def test_command_timeout_returns_idle(self):
        c, p, s, conf, reg, res = _make_controller()
        c.state = State.LISTENING
        c.listening_since = -100.0
        c._clock = lambda: 0.0
        c.tick()
        self.assertEqual(c.state, State.IDLE)
        self.assertEqual(s.spoken[-1], "I didn't hear a command.")


if __name__ == "__main__":
    unittest.main()
