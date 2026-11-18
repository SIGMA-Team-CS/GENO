"""Geno entry point.

Usage:
  python main.py            # voice mode (wake word -> command)
  python main.py --text     # keyboard mode: type commands, press Enter
  python main.py --no-tts   # disable speech feedback
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from typing import Optional

from database import DatabaseManager
from geno.agent.langchain_agent import GenoLangChainAgent
from geno.agent.registry import build_default_registry
from geno.audio.capture import AudioCapture
from geno.audio.transcriber import VoskTranscriber
from geno.config import load_config
from geno.nlu.parser import LLMIntentParser
from geno.safety.confirm import ConfirmationManager
from geno.tts.speaker import Speaker
from geno.agent.controller import GenoController, State
from geno.utils.logging import setup_logging

log = logging.getLogger("geno")


def _make_parser(config) -> LLMIntentParser:
    agent = GenoLangChainAgent(config.llm)
    return LLMIntentParser(config.llm, agent=agent)


class _ConsoleIO:
    """Keyboard-driven transcript source + prompt for --text mode."""

    def __init__(self):
        self.pending: Optional[str] = None

    def get_transcript(self) -> Optional[str]:
        line = self.pending
        self.pending = None
        return line

    def feed(self, text: str) -> None:
        self.pending = text

    def prompt(self, message: str) -> Optional[str]:
        try:
            return input(f"{message} (yes/no): ")
        except EOFError:
            return None


class _VoiceIO:
    """Real hardware: microphone capture + spd-say TTS + console confirm."""

    def __init__(self, config, no_tts: bool = False):
        self.config = config
        self.audio = AudioCapture(config.audio)
        self.transcriber = VoskTranscriber(config.audio.model_path, config.audio.rate)
        self.speaker = Speaker(enabled=config.agent.tts and not no_tts)

    def get_transcript(self) -> Optional[str]:
        return None  # transcripts arrive inside controller.run via read_clean_block

    def prompt(self, message: str) -> Optional[str]:
        try:
            return input(f"{message} (yes/no): ")
        except EOFError:
            return None


def _on_result(intent, *, result=None, awaiting_confirmation=False, cancelled=False):
    if cancelled:
        print(f"[Geno] Cancelled: {intent.name}")
        return
    if awaiting_confirmation:
        print(f"[Geno] Please confirm: {intent.name} {intent.entities}")
        return
    if result is not None:
        print(f"[Geno] {getattr(result, 'message', result)}")
    else:
        print(f"[Geno] {intent.name} {intent.entities}")


def run_text_mode(config, no_tts: bool) -> int:
    io = _ConsoleIO()
    speaker = Speaker(enabled=config.agent.tts and not no_tts)
    parser = _make_parser(config)
    registry = build_default_registry()
    confirm = ConfirmationManager(prompt=io.prompt, timeout=config.agent.confirm_timeout)

    controller = GenoController(
        config,
        transcriber=None,
        parser=parser,
        speaker=speaker,
        confirm=confirm,
        registry=registry,
        audio_capture=None,
        get_transcript=io.get_transcript,
        on_result=_on_result,
        clock=time.monotonic,
    )
    print("Geno text mode. Type commands (wake word optional). Ctrl+D to quit.")
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        line = line.strip()
        if not line:
            continue
        controller.handle_text(line)
        # Pump the state machine until it returns to IDLE (handles confirmations).
        # In text mode each input line is a complete transcript, so no tick-based
        # timeout is needed — just process confirmations immediately.
        while controller.state != State.IDLE:
            # Re-read the next line as the confirmation response.
            try:
                confirm_line = input("> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            confirm_line = confirm_line.strip()
            if not confirm_line:
                continue
            controller.handle_transcript(confirm_line, require_wake_word=False)
    return 0


def run_voice_mode(config, no_tts: bool) -> int:
    io = _VoiceIO(config, no_tts=no_tts)
    parser = _make_parser(config)
    registry = build_default_registry()
    confirm = ConfirmationManager(prompt=io.prompt, timeout=config.agent.confirm_timeout)

    controller = GenoController(
        config,
        transcriber=io.transcriber,
        parser=parser,
        speaker=io.speaker,
        confirm=confirm,
        registry=registry,
        audio_capture=io.audio,
        get_transcript=io.get_transcript,
        on_result=_on_result,
        clock=time.monotonic,
    )

    # Initial noise-profile pass.
    print("🤫 Stay quiet for a couple of seconds while Geno samples room noise...")
    io.audio.capture_noise_profile()
    print("🎤 Listening for voice commands (speak directly or say 'hey geno <command>')...")
    controller.run()
    return 0


def main(argv=None) -> int:
    arg_parser = argparse.ArgumentParser(description="Geno - voice-controlled Linux assistant")
    arg_parser.add_argument("--text", action="store_true", help="keyboard/text mode")
    arg_parser.add_argument("--no-tts", action="store_true", help="disable speech feedback")
    args = arg_parser.parse_args(argv)

    load_config()  # reads .env if present
    config = load_config()
    setup_logging(config.agent.log_level)

    DatabaseManager.connect()
    try:
        if args.text:
            return run_text_mode(config, args.no_tts)
        return run_voice_mode(config, args.no_tts)
    finally:
        DatabaseManager.close()


if __name__ == "__main__":
    sys.exit(main())

