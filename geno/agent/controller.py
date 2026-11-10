"""GenoController: transcript-driven state machine for the voice agent."""

from __future__ import annotations

import logging
import re
import time
from enum import Enum
from typing import Callable, Optional

from geno.audio_ai.transcriber import VoskTranscriber
from geno.config import AgentConfig, Config
from geno.nlu.intent import Intent
from geno.nlu.parser import LLMIntentParser

log = logging.getLogger(__name__)


class State(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    CONFIRMING = "confirming"


class GenoController:
    def __init__(
        self,
        config: Config,
        *,
        transcriber: VoskTranscriber,
        parser: LLMIntentParser,
        speaker,
        confirm,
        registry,
        audio_capture,
        get_transcript: Callable[[], Optional[str]],
        on_result: Callable[..., None],
        clock=time.monotonic,
    ):
        self.config = config
        self.transcriber = transcriber
        self.parser = parser
        self.speaker = speaker
        self.confirm = confirm
        self.registry = registry
        self.audio = audio_capture
        self.get_transcript = get_transcript
        self.on_result = on_result
        self._clock = clock

        self.state = State.IDLE
        self.command_text = ""
        self.listening_since: Optional[float] = None
        self.current_intent: Optional[Intent] = None

    def _is_wake_word(self, text: str) -> bool:
        lowered = text.strip().lower()
        return any(
            re.search(rf"\b{re.escape(wake)}\b", lowered)
            for wake in self.config.agent.wake_words
        )

    def _strip_wake_word(self, text: str) -> str:
        lowered = text.strip().lower()
        for wake in sorted(self.config.agent.wake_words, key=len, reverse=True):
            lowered, count = re.subn(rf"\b{re.escape(wake)}\b", " ", lowered, count=1)
            if count:
                break
        return " ".join(lowered.split())

    def _say(self, text: str) -> None:
        """Speak text and flush microphone/transcriber buffers so Geno ignores its own voice."""
        self.speaker.say(text)
        if self.audio is not None and hasattr(self.audio, "flush"):
            self.audio.flush()
        if self.transcriber is not None and hasattr(self.transcriber, "reset"):
            self.transcriber.reset()

    def handle_transcript(self, text: str, require_wake_word: bool = True) -> None:
        if not text:
            return
        log.info("transcript: %s", text)

        if self.state == State.CONFIRMING:
            self._handle_confirm(text)
            return

        if self.state == State.IDLE:
            has_wake = self._is_wake_word(text)
            if has_wake or not require_wake_word:
                self.state = State.LISTENING
                self.listening_since = self._clock()
                self.command_text = ""
                command = self._strip_wake_word(text) if has_wake else text.strip()
                if command:
                    self.command_text = command
                    self._execute_command()
                else:
                    self._say("Yes?")
            return

        command = self._strip_wake_word(text) if self._is_wake_word(text) else text.strip()
        if not command:
            self.listening_since = self._clock()
            return
        self.command_text = (self.command_text + " " + command).strip()
        self.listening_since = self._clock()
        self._execute_command()

    def handle_text(self, text: str) -> None:
        self.handle_transcript(text, require_wake_word=False)

    def tick(self) -> None:
        if self.state == State.LISTENING and self.listening_since is not None:
            if self._clock() - self.listening_since > self.config.agent.command_timeout:
                log.info("command timeout; returning to idle")
                self.state = State.IDLE
                self.listening_since = None
                self.command_text = ""
                self._say("I didn't hear a command.")
        elif self.state == State.CONFIRMING and self.listening_since is not None:
            if self._clock() - self.listening_since > self.config.agent.confirm_timeout:
                log.info("confirmation timeout; cancelling")
                self.state = State.IDLE
                self.listening_since = None
                self.command_text = ""
                self.current_intent = None
                self._say("Cancelled.")

    def _execute_command(self) -> None:
        if not self.command_text:
            return
        intent = self.parser.parse(self.command_text)
        self.current_intent = intent
        log.info("intent: %s (%.2f) %s", intent.name, intent.confidence, intent.entities)

        if intent.name == "unknown":
            self.on_result(intent)
            self.state = State.IDLE
            self.listening_since = None
            self.command_text = ""
            self.current_intent = None
            return

        if self.config.agent.confirm_destructive and intent.requires_confirmation:
            self.state = State.CONFIRMING
            self.listening_since = self._clock()
            question = f"Are you sure you want to {intent.name.replace('_', ' ')}?"
            self._say(question)
            self.on_result(intent, awaiting_confirmation=True)
            return

        self._run_action(intent)

    def _handle_confirm(self, text: str) -> None:
        intent = self.current_intent
        if intent is None:
            self.state = State.IDLE
            self.listening_since = None
            self.command_text = ""
            return
        if self.confirm.interpret(text):
            self._run_action(intent)
        else:
            self.on_result(intent, cancelled=True)
            log.info("user cancelled %s", intent.name)
        self.state = State.IDLE
        self.listening_since = None
        self.command_text = ""
        self.current_intent = None

    def _run_action(self, intent: Intent) -> None:
        handler = self.registry.get(intent.name)
        if handler is None:
            self.on_result(intent, result="no handler")
            self.state = State.IDLE
            self.listening_since = None
            self.command_text = ""
            self.current_intent = None
            return
        try:
            result = handler(**intent.entities)
        except TypeError as exc:
            log.warning("bad entities for %s: %s", intent.name, exc)
            self.on_result(intent, result="invalid parameters")
            self.state = State.IDLE
            self.listening_since = None
            self.command_text = ""
            self.current_intent = None
            return
        if self.config.agent.tts and getattr(result, "message", None):
            self._say(result.message)
        elif self.audio is not None and hasattr(self.audio, "flush"):
            self.audio.flush()
        self.on_result(intent, result=result)
        self.state = State.IDLE
        self.listening_since = None
        self.command_text = ""
        self.current_intent = None

    def run(self) -> None:
        if self.transcriber is not None:
            self.transcriber.reset()
        try:
            with self.audio:
                while True:
                    block = self.audio.read_clean_block()
                    if block is None:
                        self.tick()
                        continue
                    from geno.audio_ai.capture import float_to_int16_bytes

                    final, partial = self.transcriber.process(float_to_int16_bytes(block))
                    if final:
                        print(f"\n[Heard]: {final}" + " " * 20, flush=True)
                        self.handle_transcript(final, require_wake_word=False)
                    elif partial:
                        print(f"🎤 Listening: {partial}" + " " * 20, end="\r", flush=True)
                    self.tick()
        except KeyboardInterrupt:
            log.info("shutting down")
