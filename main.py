"""Geno entry point.

Usage:
    python main.py          # Voice mode
    python main.py --text   # Text mode
"""

from __future__ import annotations

import threading
import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

# from database import DatabaseManager
# Agent components
# from geno.agent.langchain_agent import GenoLangChainAgent
# from geno.agent.registry import build_default_registry
# from geno.agent.controller import GenoController

# Configuration
# from geno.config import load_config

# NLU
# from geno.nlu.parser import LLMIntentParser

# Audio functions
# from geno.audio_ai.audio_convert import (
#     sound_to_text,
#     say,
#     delete_audio,
# )
# from audio.player import Player
# from audio.engine import Engine

# Logging
# from geno.utils.logging import setup_logging


log = logging.getLogger("geno")

# GUI
from database import DatabaseManager
from gui.home_page import run_gui, set_status, set_gain

try:
    from database import DatabaseManager
    from geno.agent.langchain_agent import GenoLangChainAgent
    from geno.agent.registry import build_default_registry
    from geno.agent.controller import GenoController
    from geno.config import load_config
    from geno.nlu.parser import LLMIntentParser
    from geno.audio_ai.audio_convert import sound_to_text, say, delete_audio
    from audio.player import Player
    from audio.engine import Engine
    from geno.utils.logging import setup_logging
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False

# =========================
# Configuration
# =========================

controller=None

LANGUAGE = "ar"

CHECK_INTERVAL = 0.5


# =========================
# Parser Initialization
# =========================

def make_parser(config):
    """Create the LLM parser and its agent."""

    agent = GenoLangChainAgent(config.llm)

    return LLMIntentParser(
        config.llm,
        agent=agent,
    )


# =========================
# Text To Speech
# =========================

def speak(text: str):
    """Convert text to audio, play it, then delete the audio file."""

    if not text:
        return

    audio_path = None

    try:
        # Convert text to an audio file
        audio_path = asyncio.run(say(text, LANGUAGE))

        if not audio_path:
            log.warning("TTS did not return an audio path.")
            return
        player=Player()
        # Play generated audio
        player.play_file(audio_path)

    except Exception:
        log.exception("Audio playback error")

    finally:
        # Delete audio file after playback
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
    """Display and speak controller responses."""

    response = None

    if message:
        response = str(message)

    elif cancelled:
        response = "Operation cancelled."

    elif awaiting_confirmation:
        response = "Waiting for confirmation."

    elif result is not None:
        response = str(
            getattr(result, "message", result)
        )

    elif intent is not None:
        response = f"{intent.name} {intent.entities}"

    if response:
        print(f"\n[Geno] {response}")
        speak(response)


# =========================
# Voice Mode
# =========================

def run_voice_mode(INPUT_AUDIO):
    """Watch for an audio file, transcribe it, then delete it."""

    INPUT_AUDIO = Path(INPUT_AUDIO)

    print("[Geno] Voice mode started.")
    print(f"[Geno] Watching: {INPUT_AUDIO}")

    while True:
        try:
            # Check if audio file exists
            if not INPUT_AUDIO.is_file():
                time.sleep(CHECK_INTERVAL)
                continue

            # Convert audio to text
            transcript = sound_to_text(str(INPUT_AUDIO))

            # Delete audio file immediately after transcription
            try:
                delete_audio(str(INPUT_AUDIO))
            except Exception:
                log.exception("Audio deletion error")

            # Process transcript
            if not transcript or not transcript.strip():
                return

            print(f"\n[You] {transcript}")

            if controller is not None:
                controller.handle_text(transcript)
            return

        except KeyboardInterrupt:
            print("\n[Geno] Shutting down...")
            break

        except FileNotFoundError:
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
    """Initialize and return GenoController."""

    parser = make_parser(config)

    registry = build_default_registry()

    return GenoController(
        config,
        parser=parser,
        registry=registry,
        on_result=on_result,
        language=LANGUAGE,
    )


# =========================
# Main
# =========================

def main(argv=None):
    global controller

    arg_parser = argparse.ArgumentParser(
        description="Geno - Voice-controlled assistant"
    )

    arg_parser.add_argument("--text",action="store_true",help="Run in text mode",)

    arg_parser.add_argument("--gui", action="store_true", help="Run GUI only")

    args = arg_parser.parse_args(argv)

    DatabaseManager.connect()

    status = "waiting"   # الحالات المتاحة: "waiting", "listening", "reasoning", "speaking"
    gain = -60.0         # مستوى علو الصوت (dB): حولين -11 أو أعلى يعني صوت مسموع
    set_status(status)
    set_gain(gain)

    # لو طلبت الواجهة بس أو مكتبات الـ AI مش متسطبة على جهازك
    if args.gui or not BACKEND_AVAILABLE:
        run_gui()
        return 0

    # Load configuration
    config = load_config()

    # Setup logging
    setup_logging(config.agent.log_level)

    # Initialize controller
    controller = create_controller(config)

    # Start application
    if args.text:
        run_text_mode(controller)
    else:
        # تشغيل محرك الصوت في الخلفية عشان ميهنجش الواجهة
        engine = Engine(run_voice_mode)
        voice_thread = threading.Thread(target=engine.start_streaming, daemon=True)
        voice_thread.start()

        # تشغيل واجهة GENO الرسومية في الواجهة الرئيسية
        run_gui()

    DatabaseManager.close() 

    return 0


if __name__ == "__main__":
    sys.exit(main())