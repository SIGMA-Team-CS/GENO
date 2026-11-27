"""GENO main entry point (Process 1: GUI Process + CLI controller).

Architecture (2 independent OS processes):
    - Process 1 (Main / GUI)       : `python main.py` or `geno`
        Opens the desktop GUI window. Ensures the Background Services Process
        is running detached, connects to it over Unix socket IPC, and exits
        ONLY the GUI process when the user closes the window.
    - Process 2 (Background Daemon): `python main.py --daemon` or `geno-daemon`
        Runs continuously on Linux login (systemd / XDG autostart) hosting:
          * Thread 1: Audio wake-word & speech listener
          * Thread 2: AI Agent (create_agent) & Tools worker
          * Thread 3: Unix socket IPC server (+ reminder watcher & memory extractor)

CLI modes:
    python main.py                  # Launch GUI Process (auto-starts detached daemon if needed)
    python main.py --daemon         # Run ONLY Background Services Process
    python main.py --status         # Show Background Services Process status
    python main.py --stop-daemon    # Stop running Background Services Process
    python main.py --text           # Interactive terminal text mode
    python main.py --voice          # Foreground voice mode (debugging)
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from ipc import GenoIPCClient
from paths import SRC_ROOT, ensure_desktop_entry, get_cache_dir

log = logging.getLogger("geno")


def ensure_background_daemon_running(
    *,
    no_voice: bool = False,
    wait_seconds: float = 0.0,
) -> bool:
    """Ensure Process 2 (Background Services Daemon) is running as a detached process.

    By default ``wait_seconds=0.0`` (non-blocking) so the GUI window opens instantly
    without waiting for Vosk/LLM initialization in the background process.
    """
    client = GenoIPCClient()
    if client.is_daemon_running(timeout=0.12):
        return True

    daemon_script = SRC_ROOT / "daemon.py"
    cmd = [sys.executable, str(daemon_script)]
    if no_voice:
        cmd.append("--no-voice")

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(SRC_ROOT)
    if src_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str

    daemon_log_path = get_cache_dir(create=True) / "daemon.log"
    try:
        log_fh = open(daemon_log_path, "ab")
    except OSError:
        log_fh = None

    try:
        subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh if log_fh is not None else subprocess.DEVNULL,
            stderr=log_fh if log_fh is not None else subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    except OSError as exc:
        log.warning("Failed to spawn detached background daemon: %s", exc)
        return False
    finally:
        if log_fh is not None:
            log_fh.close()

    if wait_seconds <= 0:
        return True

    deadline = time.monotonic() + wait_seconds
    while time.monotonic() < deadline:
        if client.is_daemon_running(timeout=0.3):
            return True
        time.sleep(0.15)
    return False


def _stream_daemon_logs(*, follow: bool = True, tail_lines: int = 80) -> int:
    """Print (and optionally follow) the Background Services Process log file in terminal."""
    log_path = get_cache_dir(create=True) / "daemon.log"
    if not log_path.is_file():
        print(f"No daemon log file found yet at: {log_path}")
        print("Start the background service with: python main.py --daemon")
        return 1

    print(f"=== GENO Background Service Logs ({log_path}) ===")
    if follow:
        print("(Press Ctrl+C to exit log viewer — background service will keep running)\n")

    with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
        for line in lines[-tail_lines:]:
            print(line, end="")
        sys.stdout.flush()

        if not follow:
            return 0

        try:
            while True:
                chunk = fh.readline()
                if chunk:
                    print(chunk, end="", flush=True)
                else:
                    time.sleep(0.25)
        except KeyboardInterrupt:
            print("\n[Log viewer closed — GENO Background Service is still running]")
            return 0


def _run_text_mode_standalone(config, *, enable_tts: bool = False) -> int:
    """Interactive terminal text mode running the agent directly in-process."""
    import asyncio
    import re
    from database.db_manager import DatabaseManager
    import database.link_db_with_ai  # noqa: F401  (MUST import before GenoLangChainAgent)
    from agent.controller import GenoController
    from agent.langchain_agent import GenoLangChainAgent
    from agent.registry import build_default_registry
    from nlu.parser import LLMIntentParser
    from tools.reminder_tool import start_reminder_watcher, stop_reminder_watcher

    if not DatabaseManager.is_connected():
        DatabaseManager.connect()
    start_reminder_watcher()

    controller_ref: list = []

    def _speak_response(response_text: str) -> None:
        if not enable_tts or not response_text:
            return
        from audio.audio_convert import delete_audio, say
        from audio.player import Player

        lang = "ar"
        if controller_ref:
            cur = getattr(controller_ref[0], "current_language", None)
            if cur in ("ar", "en"):
                lang = cur

        audio_path = None
        try:
            clean_text = re.sub(r"[^\w\s]", "", response_text)
            for _ in range(3):
                try:
                    audio_path = asyncio.run(say(clean_text, lang))
                    if audio_path:
                        break
                except Exception:
                    time.sleep(1)
            if audio_path:
                Player().play_file(audio_path)
        except Exception as exc:
            log.warning("TTS playback failed in text mode: %s", exc)
        finally:
            if audio_path:
                try:
                    delete_audio(audio_path)
                except Exception:
                    pass

    def _print_result(_intent, *, message=None, **_kwargs):
        if message:
            text_out = str(message).strip()
            print(f"\n[Geno] {text_out}", flush=True)
            _speak_response(text_out)

    agent = GenoLangChainAgent(
        config.llm,
        confirm_destructive=config.agent.confirm_destructive,
    )
    parser = LLMIntentParser(config.llm, agent=agent)
    controller = GenoController(
        config,
        parser=parser,
        registry=build_default_registry(),
        on_result=_print_result,
        language="ar",
        agent=agent,
    )
    controller_ref.append(controller)

    mode_label = "Text + TTS mode" if enable_tts else "Text mode"
    print(f"[Geno] {mode_label} started. Type 'exit' to quit.")
    try:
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
    finally:
        stop_reminder_watcher()
        if DatabaseManager.is_connected():
            DatabaseManager.close()

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    arg_parser = argparse.ArgumentParser(
        description="GENO — Bilingual AI Desktop Voice Assistant"
    )
    mode = arg_parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--daemon",
        action="store_true",
        help="Run ONLY the Background Services Process (Audio Listener + AI Agent + IPC)",
    )
    mode.add_argument(
        "--text",
        action="store_true",
        help="Run interactive terminal text mode",
    )
    mode.add_argument(
        "--voice",
        action="store_true",
        help="Run Background Services Process in foreground terminal (debug voice mode)",
    )
    mode.add_argument(
        "--status",
        action="store_true",
        help="Check whether the Background Services Process is running",
    )
    mode.add_argument(
        "--logs",
        action="store_true",
        help="Stream live logs of the Background Services Process in this terminal",
    )
    mode.add_argument(
        "--stop-daemon",
        action="store_true",
        help="Stop the running Background Services Process cleanly",
    )
    arg_parser.add_argument(
        "--no-daemon",
        action="store_true",
        help="When launching GUI, do not auto-spawn the Background Services Process",
    )
    arg_parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Disable microphone wake-word listener when running --daemon",
    )
    arg_parser.add_argument(
        "--tts",
        "--speak",
        dest="tts",
        action="store_true",
        help="Enable voice speech playback (TTS) when running in --text mode",
    )
    arg_parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable speech playback when running --daemon / --voice / --text",
    )

    args = arg_parser.parse_args(argv)

    if args.logs:
        return _stream_daemon_logs(follow=True)

    if args.status:
        client = GenoIPCClient()
        info = client.get_status()
        log_path = get_cache_dir() / "daemon.log"
        if info and info.get("ok"):
            print(
                f"GENO Background Service: RUNNING "
                f"(PID={info.get('pid')}, status={info.get('status')}, "
                f"listening={info.get('listening_enabled')}, uptime={info.get('uptime_seconds')}s)\n"
                f"Logs: {log_path}  (run `python main.py --logs` to follow live)"
            )
            return 0
        print(f"GENO Background Service: STOPPED\nLogs: {log_path}")
        return 1

    if args.stop_daemon:
        client = GenoIPCClient()
        reply = client.shutdown_daemon()
        if reply and reply.get("ok"):
            print("GENO Background Service shutdown requested.")
            return 0
        print("GENO Background Service is not running.")
        return 1

    if args.daemon or args.voice:
        import daemon as daemon_mod

        daemon_args: list[str] = []
        if args.no_voice:
            daemon_args.append("--no-voice")
        if args.no_tts:
            daemon_args.append("--no-tts")
        return daemon_mod.main(daemon_args)

    if args.text:
        from config import load_config
        from utilities.logging import setup_logging

        config = load_config()
        setup_logging(config.agent.log_level)
        return _run_text_mode_standalone(
            config,
            enable_tts=bool(args.tts and not args.no_tts),
        )

    # Default mode: Process 1 (GUI Process).
    # Skip heavy config/logging imports here so the GUI opens as fast as possible.
    ensure_desktop_entry(sys.executable)
    os.environ["GENO_DESKTOP_READY"] = "1"
    if args.no_daemon:
        os.environ["GENO_NO_AUTO_DAEMON"] = "1"
    else:
        os.environ.pop("GENO_NO_AUTO_DAEMON", None)
    if args.no_voice:
        os.environ["GENO_DAEMON_NO_VOICE"] = "1"
    else:
        os.environ.pop("GENO_DAEMON_NO_VOICE", None)

    # Defer spawning the background daemon until AFTER the GUI window paints so
    # daemon module imports never contend with GUI startup on slower disks.
    from gui import launch

    launch()
    return 0


if __name__ == "__main__":
    sys.exit(main())
