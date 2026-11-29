"""GENO Background Services Process (`geno-daemon`).

Runs independently of the GUI window (designed to auto-start on Linux login).
Closing the GUI Process never stops this service.

Internal threads:
    1. `geno-audio-listener` : Continuous wake-word + speech capture thread.
                               Enqueues recorded WAV files without blocking the mic.
    2. `geno-agent-worker`   : Consumes voice & GUI text jobs from `command_queue`,
                               runs STT -> ReAct Agent & Tools -> TTS, persists to SQLite,
                               and broadcasts live status/logs/history events over IPC.
    3. `geno-ipc-server`     : Unix Domain Socket server (`$XDG_RUNTIME_DIR/geno/daemon.sock`)
                               so the GUI Process can connect/disconnect at any time.
    (+ background reminder watcher & memory extractor daemon threads)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import Config, load_config
from ipc import GenoIPCClient, GenoIPCServer
from paths import (
    PROJECT_ROOT,
    SRC_ROOT,
    get_app_icon_path,
    get_cache_dir,
    get_daemon_pid_path,
    get_ipc_socket_path,
)
from utilities.logging import setup_logging

log = logging.getLogger("geno.daemon")

DEFAULT_LANGUAGE = "ar"


class _DaemonLogBridge(logging.Handler):
    """Forward concise runtime progress logs from agent/tools directly into GUI IPC logs."""

    _ALLOWED_PREFIXES = ("geno.agent", "geno.tools", "geno.audio")

    def __init__(self, emit_fn) -> None:
        super().__init__(level=logging.INFO)
        self._emit_fn = emit_fn

    def emit(self, record: logging.LogRecord) -> None:
        name = record.name or ""
        if not name.startswith(self._ALLOWED_PREFIXES):
            return
        try:
            msg = record.getMessage().strip()
        except Exception:
            return
        if not msg:
            return
        if record.levelno >= logging.ERROR:
            lvl = "ERR"
        elif record.levelno >= logging.WARNING:
            lvl = "INFO"
        else:
            lvl = "INFO"
        try:
            self._emit_fn(lvl, msg[:240])
        except Exception:
            pass


class GenoBackgroundService:
    """Multi-threaded background daemon hosting Audio Listener, AI Agent Worker, and IPC."""

    def __init__(
        self,
        config: Config,
        *,
        enable_voice: bool = True,
        enable_tts: Optional[bool] = None,
        enable_tray: bool = True,
        socket_path: Optional[Path] = None,
        pid_path: Optional[Path] = None,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.config = config
        self.enable_voice = enable_voice
        self._cli_disable_tts: bool = enable_tts is False
        self.enable_tts = config.agent.tts if enable_tts is None else enable_tts
        self.enable_tray = enable_tray
        self.socket_path = Path(socket_path) if socket_path is not None else get_ipc_socket_path()
        self.pid_path = Path(pid_path) if pid_path is not None else get_daemon_pid_path()
        self.default_language = language

        self._started_at: float = time.monotonic()
        self._stop_event = threading.Event()
        self._cleaned_up: bool = False
        self._worker_ready = threading.Event()
        self._listening_enabled = threading.Event()
        self._listening_enabled.set()
        self._busy_event = threading.Event()  # set while agent is reasoning/speaking
        self._manual_start_event = threading.Event()
        self._manual_stop_event = threading.Event()

        # Live runtime preferences synced from SQLite `preferences` table
        self._settings_lock = threading.Lock()
        self._voice_style: str = "Calm"
        self._speaking_speed: int = 55
        self._volume: int = 70
        self._wake_word_event = threading.Event()
        self._wake_word_event.set()  # True = require wake word 'GENO', False = direct speech recording
        self._confirmation_sounds_event = threading.Event()
        self._confirmation_sounds_event.set()  # True = play start/stop chimes

        self._status_lock = threading.Lock()
        self._status: str = "waiting"  # waiting | listening | reasoning | speaking
        self._stage: str = ""  # optional sub-stage e.g. generating_voice | speaking

        self._log_lock = threading.Lock()
        self._recent_logs: deque[Dict[str, Any]] = deque(maxlen=200)

        self._command_queue: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue()
        self._controller_lock = threading.Lock()
        self._controller: Optional[Any] = None
        self._active_provider_name: str = "Groq"
        self._active_llm_config = config.llm
        self._ipc: Optional[GenoIPCServer] = None
        self._worker_thread: Optional[threading.Thread] = None
        self._listener_thread: Optional[threading.Thread] = None
        self._tray_proc: Optional[subprocess.Popen] = None
        self._log_bridge: Optional[_DaemonLogBridge] = None
        self._current_job_speak: bool = True
        self._current_user_text: str = ""

    # ------------------------------------------------------------------
    # State, structured logs & IPC broadcasting
    # ------------------------------------------------------------------

    def _on_gui_presence_change(self, gui_open: bool) -> None:
        self._broadcast({"event": "gui_state", "gui_open": bool(gui_open)})

    def _set_status(self, new_status: str, *, stage: str = "", detail: str = "") -> None:
        effective_stage = stage
        if new_status == "waiting" and not effective_stage and not self._listening_enabled.is_set():
            effective_stage = "paused"
        with self._status_lock:
            self._status = new_status
            self._stage = effective_stage
        if self._ipc is not None:
            payload: Dict[str, Any] = {
                "event": "status",
                "status": new_status,
                "stage": effective_stage,
                "listening_enabled": self._listening_enabled.is_set(),
                "gui_open": self._ipc.has_gui_connected(),
            }
            if detail:
                payload["detail"] = detail
            self._ipc.broadcast(payload)

    def _get_status(self) -> str:
        with self._status_lock:
            return self._status

    def _get_stage(self) -> str:
        with self._status_lock:
            return self._stage

    def _notify_gui_refresh(
        self,
        scope: Optional[List[str]] = None,
        *,
        reason: str = "update",
    ) -> None:
        """Push a refresh notification to all connected GUI processes."""
        self._broadcast(
            {
                "event": "refresh",
                "scope": scope or ["history", "profile"],
                "reason": reason,
            }
        )

    def _emit_log(self, level: str, message: str) -> None:
        entry = {
            "event": "log",
            "level": level.upper(),
            "message": str(message),
            "timestamp": time.strftime("%H:%M:%S"),
        }
        with self._log_lock:
            self._recent_logs.append(entry)
        self._broadcast(entry)

    def _get_recent_logs(self) -> List[Dict[str, Any]]:
        with self._log_lock:
            return list(self._recent_logs)

    def _broadcast(self, event: Dict[str, Any]) -> None:
        if self._ipc is not None:
            self._ipc.broadcast(event)

    # ------------------------------------------------------------------
    # TTS & controller result callback (runs on Agent Worker thread)
    # ------------------------------------------------------------------

    def _current_language(self) -> str:
        if self._controller is not None:
            lang = self._controller.current_language
            if lang in ("ar", "en"):
                return lang
        return self.default_language

    def _get_volume(self) -> int:
        with self._settings_lock:
            return self._volume

    def _load_preferences_from_db(self, *, explicit_override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Load validated system settings from SQLite `preferences` and apply live."""
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            prefs = UserPreferenceManager.get_all_system_settings()
        except Exception as exc:
            log.debug("Could not load system preferences from SQLite: %s", exc)
            return {}

        with self._settings_lock:
            self._voice_style = str(prefs.get("voice_style", "Calm"))
            self._speaking_speed = int(prefs.get("speaking_speed", 55))
            self._volume = int(prefs.get("volume", 70))
            self._process_offline = bool(prefs.get("process_offline", False))
            self._stt_language = str(prefs.get("stt_language", "auto") or "auto").strip().lower()

            if bool(prefs.get("wake_word", True)):
                self._wake_word_event.set()
            else:
                self._wake_word_event.clear()

            if bool(prefs.get("confirmation_sounds", True)):
                self._confirmation_sounds_event.set()
            else:
                self._confirmation_sounds_event.clear()

            # Honor explicit GUI toggle of `speak_responses` immediately; on initial boot
            # respect CLI `--no-tts` override if it was passed.
            if explicit_override and "speak_responses" in explicit_override:
                self._cli_disable_tts = False
                self.enable_tts = bool(prefs.get("speak_responses", True))
            elif not self._cli_disable_tts:
                self.enable_tts = bool(prefs.get("speak_responses", True))

        return prefs

    def _play_error_chime(self) -> None:
        """Play a short audible alert tone so errors are always heard even if TTS fails/offline."""
        try:
            from audio.player import Player
            from paths import get_asset_path

            sound_path = str(get_asset_path("sounds/stop_listening.mp3"))
            if os.path.isfile(sound_path):
                vol = max(45, self._get_volume())
                Player().play_file(sound_path, volume=vol)
        except Exception:
            pass

    def _speak(self, text: str, *, force: bool = False) -> bool:
        if not text or (not self.enable_tts and not force):
            return False

        with self._settings_lock:
            voice_style = self._voice_style
            speaking_speed = self._speaking_speed
            volume = self._volume

        if volume <= 0 and not force:
            return False
        effective_vol = volume if volume > 0 else 70

        from audio.audio_convert import delete_audio, sanitize_for_speech, say
        from audio.player import Player

        audio_path = None
        language = self._current_language()
        # Phase 1: Audio synthesis — notify GUI & Tray that voice is being generated (not speaking yet)
        self._set_status(
            "reasoning",
            stage="generating_voice",
            detail="Generating voice audio...",
        )
        self._emit_log("INFO", "Generating voice audio...")

        try:
            clean_text = sanitize_for_speech(text) or text.strip()
            for _attempt in range(2):
                if self._stop_event.is_set():
                    return False
                try:
                    audio_path = asyncio.run(
                        say(
                            clean_text,
                            language,
                            voice_style=voice_style,
                            speaking_speed=speaking_speed,
                        )
                    )
                    if audio_path:
                        break
                except Exception as exc:
                    log.warning("tts failed: %s: %s", type(exc).__name__, exc)
                time.sleep(0.5)

            if not audio_path:
                log.warning("TTS did not return an audio path.")
                return False

            # Phase 2: Actual audio playback — switch UI to "Speaking" right as playback begins
            self._set_status("speaking", stage="speaking", detail="Delivering your response.")
            self._emit_log("OK", "Speaking response...")
            player = Player()
            player.play_file(audio_path, volume=effective_vol)
            delete_audio(audio_path)
            return True
        except Exception as exc:
            log.exception("Audio playback error")
            self._emit_log("ERR", f"Audio playback error: {exc}")
            return False
        finally:
            if audio_path:
                try:
                    delete_audio(audio_path)
                except Exception:
                    log.exception("Audio deletion error")

    def _on_controller_result(
        self,
        intent,
        *,
        result=None,
        message=None,
        awaiting_confirmation: bool = False,
        cancelled: bool = False,
        error_code: Optional[str] = None,
    ) -> None:
        executed_tools: List[Dict[str, Any]] = []
        if isinstance(result, list):
            for rec in result:
                if isinstance(rec, dict):
                    executed_tools.append(rec)
                    tname = rec.get("tool") or rec.get("action") or "tool"
                    targs = rec.get("arguments") or {}
                    tstatus = str(rec.get("status", "success")).lower()
                    summary = f"{tname}({targs})" if targs else str(tname)
                    self._emit_log("CMD", summary)
                    if tstatus in ("failed", "error"):
                        self._emit_log("ERR", f"{tname} failed")
                    elif tstatus in ("rejected", "cancelled"):
                        self._emit_log("INFO", f"{tname} cancelled by user")
                    else:
                        self._emit_log("OK", f"{tname} completed")

        if not message:
            log.warning(
                "No LLM-generated response received for intent: %s",
                getattr(intent, "name", "unknown"),
            )
            self._emit_log("ERR", "No response generated by AI agent")
            return

        response = str(message).strip()
        if not response:
            return

        if error_code:
            print(f"\n[Geno Error:{error_code}] {response}", flush=True)
            self._emit_log("ERR", f"[{error_code}] {response}")
            self._broadcast(
                {
                    "event": "ai_error",
                    "code": error_code,
                    "message": response,
                }
            )
            self._broadcast(
                {
                    "event": "response",
                    "text": response,
                    "awaiting_confirmation": False,
                    "cancelled": True,
                    "error_code": error_code,
                }
            )
            # Play audible alert chime AND speak the error message aloud
            self._play_error_chime()
            if self._current_job_speak:
                self._speak(response, force=True)
            return

        print(f"\n[Geno] {response}", flush=True)
        self._emit_log("ANNOUNCED", response)

        self._broadcast(
            {
                "event": "response",
                "text": response,
                "awaiting_confirmation": awaiting_confirmation,
                "cancelled": cancelled,
            }
        )

        # Push completed interaction so GUI History updates in real time.
        if not awaiting_confirmation and self._current_user_text:
            status_label = "FAILED" if cancelled else "DONE"
            self._broadcast(
                {
                    "event": "turn_completed",
                    "user_request": self._current_user_text,
                    "ai_response": response,
                    "tools_used": executed_tools,
                    "model": self._active_llm_config.model,
                    "status": status_label,
                    "time": time.strftime("%H:%M"),
                }
            )

        if self._current_job_speak:
            self._speak(response)

    # ------------------------------------------------------------------
    # Thread 2: AI Agent & Tools Worker
    # ------------------------------------------------------------------

    def _init_controller(self) -> Any:
        # MUST import database.link_db_with_ai BEFORE GenoLangChainAgent so SQLite patch applies!
        import database.link_db_with_ai  # noqa: F401
        from agent.controller import GenoController
        from agent.langchain_agent import GenoLangChainAgent
        from agent.registry import build_default_registry
        from llm_providers import resolve_llm_config_from_preferences
        from nlu.parser import LLMIntentParser

        effective_llm, provider_name = resolve_llm_config_from_preferences(self.config.llm)
        self._active_llm_config = effective_llm
        self._active_provider_name = provider_name

        agent = GenoLangChainAgent(
            effective_llm,
            confirm_destructive=self.config.agent.confirm_destructive,
        )
        parser = LLMIntentParser(effective_llm, agent=agent)
        registry = build_default_registry()
        return GenoController(
            self.config,
            parser=parser,
            registry=registry,
            on_result=self._on_controller_result,
            language=self.default_language,
            agent=agent,
        )

    def _reload_controller_llm_if_changed(self) -> bool:
        """Hot-swap the LangChain agent if the active provider/model/key changed in Settings."""
        try:
            from llm_providers import resolve_llm_config_from_preferences

            new_llm, provider_name = resolve_llm_config_from_preferences(self.config.llm)
        except Exception:
            return False

        cur = self._active_llm_config
        if (
            cur.base_url == new_llm.base_url
            and cur.model == new_llm.model
            and cur.api_key == new_llm.api_key
        ):
            return False

        try:
            new_ctrl = self._init_controller()
            with self._controller_lock:
                self._controller = new_ctrl
            self._emit_log("OK", f"Switched AI provider -> {provider_name} ({new_llm.model})")
            return True
        except Exception as exc:
            log.exception("Failed to reload LLM provider")
            self._emit_log("ERR", f"Failed to switch AI provider: {exc}")
            return False

    def _agent_worker_loop(self) -> None:
        log.info("AI Agent & Tools worker thread started.")
        try:
            from database.db_manager import DatabaseManager
            from tools.reminder_tool import start_reminder_watcher

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            self._load_preferences_from_db()
            self._emit_log("OK", "SQLite database & preferences connected")

            def _bg_sync_backend_url() -> None:
                try:
                    from backend_client import sync_backend_production_url

                    ok_sync, new_url, changed = sync_backend_production_url(
                        timeout=8.0,
                        notify_daemon=False,
                    )
                    if ok_sync and changed:
                        log.info("Daemon synced updated GAS production_url: %s", new_url)
                        self._emit_log("OK", "Backend URL updated automatically from server")
                        self._reload_controller_llm_if_changed()
                except Exception as exc:
                    log.debug("Daemon backend URL sync skipped: %s", exc)

            threading.Thread(
                target=_bg_sync_backend_url,
                name="geno-backend-url-sync",
                daemon=True,
            ).start()

            start_reminder_watcher()
            self._controller = self._init_controller()
            self._emit_log("OK", f"AI Agent ready ({self._active_provider_name} · {self._active_llm_config.model})")
        except Exception as exc:
            log.exception("Failed to initialize AI Agent worker")
            self._emit_log("ERR", f"Agent initialization failed: {exc}")
            self._worker_ready.set()
            return

        self._worker_ready.set()

        while not self._stop_event.is_set():
            try:
                job = self._command_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job is None:
                break

            self._busy_event.set()
            try:
                job_type = job.get("type")
                self._current_job_speak = bool(job.get("speak", True))
                self._current_user_text = ""

                if job_type == "audio":
                    from audio.audio_convert import STTNotConfiguredError, delete_audio, sound_to_text

                    audio_path = Path(str(job.get("path", "")))
                    if not audio_path.is_file():
                        continue
                    self._set_status("reasoning")
                    with self._settings_lock:
                        use_offline_stt = bool(getattr(self, "_process_offline", False))
                        stt_lang = str(getattr(self, "_stt_language", "auto") or "auto").strip().lower()
                    lang_badge = stt_lang.upper() if stt_lang in ("ar", "en") else "Auto AR/EN"
                    self._emit_log(
                        "INFO",
                        f"Transcribing voice command offline (Whisper Turbo · {lang_badge})..."
                        if use_offline_stt
                        else f"Transcribing voice command via Whisper ({lang_badge})...",
                    )
                    try:
                        transcript = sound_to_text(
                            str(audio_path),
                            process_offline=use_offline_stt,
                            language=stt_lang,
                        )
                    except STTNotConfiguredError as exc:
                        err_msg = str(exc)
                        log.warning("STT not configured: %s", err_msg)
                        self._emit_log("ERR", err_msg)
                        self._broadcast({"event": "ai_error", "code": "stt_unconfigured", "message": err_msg})
                        self._play_error_chime()
                        if self._current_job_speak:
                            self._speak(err_msg, force=True)
                        continue
                    except Exception as exc:
                        log.exception("Whisper STT failed")
                        self._emit_log("ERR", f"Speech-to-text failed: {exc}")
                        continue
                    finally:
                        try:
                            delete_audio(str(audio_path))
                        except Exception:
                            log.exception("Audio deletion error")

                    if transcript and transcript.strip():
                        clean = transcript.strip()
                        self._current_user_text = clean
                        print(f"\n[You] {clean}", flush=True)
                        self._emit_log("HEARD", clean)
                        self._emit_log("INFO", f"Thinking ({self._active_provider_name} · {self._active_llm_config.model})...")
                        self._broadcast({"event": "transcript", "text": clean})
                        with self._controller_lock:
                            ctrl = self._controller
                        ctrl.handle_text(clean)
                    else:
                        self._emit_log("INFO", "No speech recognized in audio clip")

                elif job_type == "text":
                    text = str(job.get("text", "")).strip()
                    if text:
                        self._current_user_text = text
                        self._set_status("reasoning")
                        print(f"\n[You] {text}", flush=True)
                        self._emit_log("HEARD", text)
                        self._emit_log("INFO", f"Thinking ({self._active_provider_name} · {self._active_llm_config.model})...")
                        self._broadcast({"event": "transcript", "text": text})
                        with self._controller_lock:
                            ctrl = self._controller
                        ctrl.handle_text(text)

            except Exception as exc:
                log.exception("Error while processing job in agent worker")
                self._emit_log("ERR", f"Agent worker error: {exc}")
            finally:
                self._busy_event.clear()
                self._set_status("waiting")
                self._command_queue.task_done()

        log.info("AI Agent & Tools worker thread stopped.")

    # ------------------------------------------------------------------
    # Thread 1: Audio Listener Thread
    # ------------------------------------------------------------------

    def _on_audio_recorded(self, audio_path: str) -> None:
        """Called by Engine when a voice command WAV is saved; enqueues for Worker thread."""
        self._emit_log("OK", "Voice command captured; queued for AI Agent")
        self._command_queue.put({"type": "audio", "path": audio_path, "speak": True})

    def _audio_listener_loop(self) -> None:
        log.info("Audio listener thread started.")
        # Wait briefly until worker & DB are ready so first voice command never races.
        self._worker_ready.wait(timeout=15.0)
        if self._stop_event.is_set():
            return

        try:
            from audio.engine import Engine

            self._emit_log("INFO", "Initializing microphone & wake-word engine...")
            engine = Engine(
                self._on_audio_recorded,
                stop_event=self._stop_event,
                enabled_event=self._listening_enabled,
                busy_event=self._busy_event,
                manual_start_event=self._manual_start_event,
                manual_stop_event=self._manual_stop_event,
                wake_word_event=self._wake_word_event,
                confirmation_sounds_event=self._confirmation_sounds_event,
                volume_getter=self._get_volume,
                on_state_change=self._set_status,
            )
            mode_msg = (
                "Microphone ready — waiting for wake word 'Geno'"
                if self._wake_word_event.is_set()
                else "Microphone ready — direct voice mode (wake word off)"
            )
            self._emit_log("OK", mode_msg)
            engine.start_streaming()
        except Exception as exc:
            if not self._stop_event.is_set():
                log.exception("Audio listener thread exited with error")
                self._emit_log("ERR", f"Audio listener error: {exc}")
        log.info("Audio listener thread stopped.")

    # ------------------------------------------------------------------
    # Thread 3: IPC Command Handler
    # ------------------------------------------------------------------

    def _handle_ipc_command(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = str(request.get("cmd", "")).strip().lower()

        if cmd == "ping":
            return {"ok": True, "pid": os.getpid()}

        if cmd == "status":
            cur_status = self._get_status()
            cur_stage = self._get_stage()
            if cur_status == "waiting" and not cur_stage and not self._listening_enabled.is_set():
                cur_stage = "paused"
            return {
                "ok": True,
                "pid": os.getpid(),
                "status": cur_status,
                "stage": cur_stage,
                "listening_enabled": self._listening_enabled.is_set(),
                "voice_enabled": self.enable_voice,
                "gui_open": self._ipc.has_gui_connected() if self._ipc is not None else False,
                "uptime_seconds": round(time.monotonic() - self._started_at, 1),
            }

        if cmd == "get_logs":
            return {
                "ok": True,
                "logs": self._get_recent_logs(),
            }

        if cmd == "emit_log":
            lvl = str(request.get("level") or "INFO").upper()
            msg = str(request.get("message") or "").strip()
            if msg:
                self._emit_log(lvl, msg)
                if lvl == "ERR":
                    log.error("[GUI/Local] %s", msg)
                else:
                    log.info("[GUI/Local] %s", msg)
            return {"ok": True}

        if cmd == "send_text":
            text = str(request.get("text", "")).strip()
            if not text:
                return {"ok": False, "error": "empty_text"}
            speak_flag = bool(request.get("speak", True))
            self._emit_log("INFO", f"Queued command for LangChain Agent: {text}")
            self._command_queue.put({"type": "text", "text": text, "speak": speak_flag})
            return {"ok": True, "queued": True}

        if cmd == "toggle_recording":
            if self._busy_event.is_set():
                return {"ok": False, "error": "busy", "status": self._get_status()}
            if not self.enable_voice:
                return {"ok": False, "error": "voice_disabled", "status": self._get_status()}
            if self._get_status() == "listening":
                self._manual_start_event.clear()
                self._manual_stop_event.set()
                self._emit_log("INFO", "Manual recording stopped")
                return {"ok": True, "action": "stop_recording", "status": "waiting"}
            # Ensure wake-word engine stays enabled & trigger immediate recording
            self._listening_enabled.set()
            self._manual_stop_event.clear()
            self._manual_start_event.set()
            self._emit_log("OK", "Manual voice recording started")
            return {"ok": True, "action": "start_recording", "status": "listening"}

        if cmd == "set_listening":
            enabled = bool(request.get("enabled", True))
            if enabled:
                self._listening_enabled.set()
                self._emit_log("OK", "Wake-word listening resumed ('Geno')")
            else:
                self._listening_enabled.clear()
                self._manual_start_event.clear()
                self._manual_stop_event.set()
                self._emit_log("INFO", "Wake-word listening paused")
            self._broadcast({"event": "listening_toggled", "enabled": enabled})
            if not self._busy_event.is_set():
                self._set_status("waiting", stage="" if enabled else "paused")
            return {"ok": True, "listening_enabled": enabled}

        if cmd == "close_gui":
            self._broadcast({"event": "close_gui", "reason": "tray"})
            return {"ok": True}

        if cmd == "refresh_gui":
            raw_scope = request.get("scope")
            scope = raw_scope if isinstance(raw_scope, list) else ["history", "profile"]
            reason = str(request.get("reason") or "ipc")
            self._notify_gui_refresh(scope=scope, reason=reason)
            return {"ok": True}

        if cmd == "reload_settings":
            changed = request.get("changed")
            changed_dict = changed if isinstance(changed, dict) else None
            prefs = self._load_preferences_from_db(explicit_override=changed_dict)
            if changed_dict:
                summary = ", ".join(
                    f"{k}={'***' if 'key' in k else v}" for k, v in changed_dict.items()
                )
                self._emit_log("OK", f"Settings updated: {summary}")
            else:
                self._emit_log("OK", "Settings reloaded from preferences")
            if changed_dict and any(
                k in changed_dict
                for k in ("llm_reconfigure", "selected_provider", "llm_model", "llm_base_url", "llm_api_key", "backend_url")
            ):
                threading.Thread(
                    target=self._reload_controller_llm_if_changed,
                    name="geno-llm-reload",
                    daemon=True,
                ).start()
            return {"ok": True, "settings": prefs}

        if cmd == "shutdown":
            log.info("Shutdown requested via IPC.")
            # Close any open GUI process together with the daemon
            self._broadcast({"event": "close_gui", "reason": "shutdown"})
            self._stop_event.set()
            self._command_queue.put(None)
            return {"ok": True, "stopping": True}

        return {"ok": False, "error": f"unknown_command: {cmd}"}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _write_pid(self) -> None:
        self.pid_path.parent.mkdir(parents=True, exist_ok=True)
        self.pid_path.write_text(str(os.getpid()), encoding="utf-8")

    def _remove_pid(self) -> None:
        if self.pid_path.exists():
            try:
                self.pid_path.unlink()
            except OSError:
                pass

    def _start_tray_indicator(self) -> None:
        if not self.enable_tray:
            return
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            return
        tray_script = SRC_ROOT / "gui" / "tray.py"
        if not tray_script.is_file():
            return

        # Prefer system python3 (which ships PyGObject + AppIndicator3 on Ubuntu/GNOME),
        # falling back to sys.executable if /usr/bin/python3 is unavailable.
        tray_python = "/usr/bin/python3" if os.path.isfile("/usr/bin/python3") else sys.executable
        icon_path = get_app_icon_path()
        main_script = PROJECT_ROOT / "main.py"

        cmd = [
            tray_python,
            str(tray_script),
            "--socket",
            str(self.socket_path),
            "--icon",
            str(icon_path),
            "--app-python",
            sys.executable,
            "--main-script",
            str(main_script) if main_script.is_file() else "",
            "--src-root",
            str(SRC_ROOT),
            "--daemon-pid",
            str(os.getpid()),
        ]
        try:
            self._tray_proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            log.info("Ubuntu top bar tray indicator started (PID=%d).", self._tray_proc.pid)
        except OSError as exc:
            log.debug("Could not start system tray indicator: %s", exc)
            self._tray_proc = None

    def _stop_tray_indicator(self) -> None:
        proc = self._tray_proc
        self._tray_proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except OSError:
            pass

    def start(self, *, blocking: bool = True) -> None:
        self._stop_event.clear()
        self._cleaned_up = False
        self._write_pid()

        self._ipc = GenoIPCServer(
            self._handle_ipc_command,
            socket_path=self.socket_path,
            on_gui_presence_change=self._on_gui_presence_change,
        )
        self._ipc.start()

        self._log_bridge = _DaemonLogBridge(self._emit_log)
        logging.getLogger().addHandler(self._log_bridge)
        self._emit_log("INFO", f"GENO Background Service started (PID {os.getpid()})")

        self._start_tray_indicator()

        self._worker_thread = threading.Thread(
            target=self._agent_worker_loop,
            name="geno-agent-worker",
            daemon=True,
        )
        self._worker_thread.start()

        if self.enable_voice:
            self._listener_thread = threading.Thread(
                target=self._audio_listener_loop,
                name="geno-audio-listener",
                daemon=True,
            )
            self._listener_thread.start()

        log.info(
            "GENO Background Service running (PID=%d, voice=%s, socket=%s)",
            os.getpid(),
            self.enable_voice,
            self.socket_path,
        )

        if blocking:
            try:
                while not self._stop_event.is_set():
                    time.sleep(0.5)
            except KeyboardInterrupt:
                log.info("KeyboardInterrupt received; shutting down daemon.")
            finally:
                self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._command_queue.put(None)

        if self._log_bridge is not None:
            try:
                logging.getLogger().removeHandler(self._log_bridge)
            except Exception:
                pass
            self._log_bridge = None

        self._stop_tray_indicator()

        if self._ipc is not None:
            self._ipc.stop()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
        if self._listener_thread is not None and self._listener_thread.is_alive():
            self._listener_thread.join(timeout=2.0)

        try:
            from tools.reminder_tool import stop_reminder_watcher
            stop_reminder_watcher()
        except Exception:
            pass
        try:
            from database.db_manager import DatabaseManager
            if DatabaseManager.is_connected():
                DatabaseManager.close()
        except Exception:
            pass
        self._remove_pid()
        log.info("GENO Background Service stopped cleanly.")


def _configure_daemon_logging(level: str, *, log_file: Optional[Path] = None) -> None:
    setup_logging(level)
    # Only attach a FileHandler when stderr is an interactive terminal; when launched
    # detached by app.py, stderr is already redirected to daemon.log (avoids duplicate lines).
    if log_file is not None and sys.stderr.isatty():
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(
                logging.Formatter(
                    "%(asctime)s %(levelname)-7s %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            logging.getLogger().addHandler(fh)
        except OSError:
            pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="GENO Background Services Daemon")
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Run background agent & IPC without starting the microphone wake-word listener",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable text-to-speech playback in background service",
    )
    parser.add_argument(
        "--no-tray",
        action="store_true",
        help="Disable the Ubuntu Top Bar system tray indicator",
    )
    args = parser.parse_args(argv)

    config = load_config()
    _configure_daemon_logging(
        config.agent.log_level,
        log_file=get_cache_dir(create=True) / "daemon.log",
    )

    # Ignore SIGHUP so closing a terminal or parent GUI session never kills the daemon.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    # Single-instance guard
    client = GenoIPCClient()
    if client.is_daemon_running():
        status = client.get_status() or {}
        log.info(
            "GENO Background Service is already running (PID=%s).",
            status.get("pid", "?"),
        )
        return 0

    service = GenoBackgroundService(
        config,
        enable_voice=not args.no_voice,
        enable_tts=False if args.no_tts else config.agent.tts,
        enable_tray=not args.no_tray,
    )

    def _handle_signal(signum, _frame) -> None:
        log.info("Received signal %d; stopping GENO Background Service.", signum)
        service.stop()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    service.start(blocking=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
