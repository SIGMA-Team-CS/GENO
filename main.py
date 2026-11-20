"""Geno entry point.

Usage:
    python main.py          # Voice mode
    python main.py --text   # Text mode
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path
import re

# Agent components
from geno.agent.langchain_agent import GenoLangChainAgent
from geno.agent.registry import build_default_registry
from geno.agent.controller import GenoController

# Configuration
from geno.config import load_config

# NLU
from geno.nlu.parser import LLMIntentParser

# Audio functions
from geno.audio_ai.audio_convert import (
    sound_to_text,
    say,
    delete_audio,
)

from audio.player import Player
from audio.engine import Engine

# Logging
from geno.utils.logging import setup_logging


log = logging.getLogger("geno")


# =========================
# Configuration
# =========================

controller = None

LANGUAGE = "ar"

CHECK_INTERVAL = 0.5


# =========================
# Parser Initialization
# =========================

def make_parser(config):
    """Create one shared LLM agent and parser."""

    agent = GenoLangChainAgent(config.llm)

    parser = LLMIntentParser(
        config.llm,
        agent=agent,
    )

    return parser


# =========================
# Language Detection
# =========================

def get_current_language() -> str:
    """Get the language detected for the current request."""

    if controller is not None:
        language = controller.current_language

        if language in ("ar", "en"):
            return language

    return LANGUAGE


# =========================
# Text To Speech
# =========================

def speak(text: str):
    """Generate and play speech using the detected language."""

    if not text:
        return

    audio_path = None

    language = get_current_language()

    try:
        while True:
            try:
              text=re.sub(r'[^\w\s]','',text)
              audio_path = asyncio.run(
            say(text, language)
               )
              if audio_path :
                  break
            except Exception as e:
                log.warning(f"tts faild: {e}")
            time.sleep(1)      

        if not audio_path:
            log.warning("TTS did not return an audio path.")
            return

        player = Player()

        player.play_file(audio_path)
        delete_audio(audio_path)
    except Exception:
        log.exception("Audio playback error")

    finally:
        if audio_path:
            try:
                delete_audio(audio_path)

            except Exception:
                log.exception("Audio deletion error")


# =========================
# Controller Result Handler
# =========================

def on_result(
    intent,
    *,
    result=None,
    message=None,
    awaiting_confirmation=False,
    cancelled=False,
):
    """
    Display and speak LLM-generated responses.

    No hardcoded conversational or execution responses.
    """

    if not message:
        log.warning(
            "No LLM-generated response received for intent: %s",
            getattr(intent, "name", "unknown"),
        )
        return

    response = str(message).strip()

    if not response:
        return

    print(f"\n[Geno] {response}")

    speak(response)


# =========================
# Voice Mode
# =========================

def run_voice_mode(INPUT_AUDIO):
    """Watch for audio, transcribe it and process the transcript."""

    INPUT_AUDIO = Path(INPUT_AUDIO)

    print("[Geno] Voice mode started.")
    print(f"[Geno] Watching: {INPUT_AUDIO}")

    while True:
        try:

            # Wait for audio file.
            if not INPUT_AUDIO.is_file():
               time.sleep(CHECK_INTERVAL)
               continue

            # Convert audio to text.
            transcript = sound_to_text(
                str(INPUT_AUDIO)
            )

            # Delete audio after transcription.
            try:
                delete_audio(str(INPUT_AUDIO))

            except Exception:
                #log.exception("Audio deletion error")


            # Ignore empty transcripts without stopping voice mode.
            if not transcript or not transcript.strip():
                continue

            print(f"\n[You] {transcript}")

            # Send transcript to controller.
            if controller is not None:
                controller.handle_text(transcript)

            # Stop after one test request.

        except KeyboardInterrupt:
            print("\n[Geno] Shutting down...")
            break

        except FileNotFoundError:
            time.sleep(CHECK_INTERVAL)
            continue

        except Exception:
            log.exception("Voice processing error")
            time.sleep(CHECK_INTERVAL)
# =========================
# Text Mode
# =========================

def run_text_mode(controller):
    """Receive commands from keyboard."""

    print("[Geno] Text mode started.")
    print("[Geno] Type 'exit' to quit.")

    while True:
        try:

            text = input("\nYou: ").strip()

            if text.lower() == "exit":
                break

            if text:
                controller.handle_text(text)

        except (KeyboardInterrupt, EOFError):
            print("\n[Geno] Shutting down...")
            break


# =========================
# Application Initialization
# =========================

def create_controller(config):
    """Initialize and connect all Geno components."""

    # Create parser and shared agent.
    parser = make_parser(config)

    # Build desktop action registry.
    registry = build_default_registry()

    # Use the exact same agent instance.
    agent = parser.agent

    return GenoController(
        config,
        parser=parser,
        registry=registry,
        on_result=on_result,
        language=LANGUAGE,
        agent=agent,
    )


# =========================
# Main
# =========================

def main(argv=None):
    global controller

    arg_parser = argparse.ArgumentParser(
        description="Geno - Bilingual AI Desktop Assistant"
    )

    arg_parser.add_argument(
        "--text",
        action="store_true",
        help="Run in text mode",
    )

    args = arg_parser.parse_args(argv)

    # Load configuration.
    config = load_config()

    # Setup logging.
    setup_logging(config.agent.log_level)

    # Initialize controller and shared LLM agent.
    controller = create_controller(config)

    # Start application.
    if args.text:

        run_text_mode(controller)

    else:

        engine = Engine(run_voice_mode)

        engine.start_streaming()
    return 0


if __name__ == "__main__":
    sys.exit(main())