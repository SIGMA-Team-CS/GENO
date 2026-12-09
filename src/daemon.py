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
import fcntl
import logging
import os
import queue
import re
import shutil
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

    _ALLOWED_PREFIXES = ("geno.agent", "geno.tools", "geno.audio", "geno.mcp")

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
        mcp_manager: Optional[Any] = None,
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
        self._audio_retry_wake = threading.Event()
        self._logged_tray_unavailable: bool = False
        self._logged_tray_deferred: bool = False
        self._cleaned_up: bool = False
        self._db_ready = threading.Event()
        self._desktop_unlocked_event = threading.Event()
        self._mcp_startup_synced = threading.Event()
        self._booted_on_gdm: bool = False
        self._wireplumber_postlogin_done = threading.Event()
        self._controller_init_started = threading.Event()
        self._worker_ready = threading.Event()
        self._tray_lock = threading.Lock()
        self._listening_enabled = threading.Event()
        self._listening_enabled.set()
        self._busy_event = threading.Event()  # set while agent is reasoning/speaking
        self._cancel_turn_event = threading.Event()  # set when user interrupts thinking/speaking
        self._active_player_lock = threading.Lock()
        self._active_player: Optional[Any] = None
        self._manual_start_event = threading.Event()
        self._manual_stop_event = threading.Event()

        # Live runtime preferences synced from SQLite `preferences` table
        self._settings_lock = threading.Lock()
        self._voice_style: str = "Calm"
        self._speaking_speed: int = 45
        self._volume: int = 70
        self._tts_provider: str = config.tts.provider
        self._tts_voice: str = config.tts.voice
        self._tts_fallback_to_edge: bool = config.tts.fallback_to_edge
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
        self._mcp_manager: Optional[Any] = mcp_manager
        self._mcp_sync_lock = threading.Lock()

    # ------------------------------------------------------------------
    # State, structured logs & IPC broadcasting
    # ------------------------------------------------------------------

    def _on_gui_presence_change(self, gui_open: bool) -> None:
        self._broadcast({"event": "gui_state", "gui_open": bool(gui_open)})
        if gui_open:
            self._desktop_unlocked_event.set()
            self._ensure_controller_init_started(reason="gui_connected")
        if gui_open and self.enable_tray:
            proc = self._tray_proc
            if proc is None or proc.poll() is not None:
                self._start_tray_indicator()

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
            self._speaking_speed = int(prefs.get("speaking_speed", 45))
            self._volume = int(prefs.get("volume", 70))
            if (explicit_override and "tts_provider" in explicit_override) or not (os.environ.get("GENO_TTS_PROVIDER") or "").strip():
                raw_tts_prov = str(prefs.get("tts_provider", self.config.tts.provider) or self.config.tts.provider).strip().lower()
                self._tts_provider = raw_tts_prov if raw_tts_prov in ("tiny_voca", "edge") else "tiny_voca"
            if (explicit_override and "tts_voice" in explicit_override) or not (os.environ.get("GENO_TINY_VOCA_VOICE") or "").strip():
                raw_tts_voice = str(prefs.get("tts_voice", self.config.tts.voice) or self.config.tts.voice).strip()
                self._tts_voice = raw_tts_voice if raw_tts_voice in ("arcs_male", "arcs_female") else "arcs_male"
            if (explicit_override and "tts_fallback_to_edge" in explicit_override) or "GENO_TTS_FALLBACK" not in os.environ:
                self._tts_fallback_to_edge = bool(prefs.get("tts_fallback_to_edge", self.config.tts.fallback_to_edge))
            self._process_offline = bool(prefs.get("process_offline", False))
            raw_stt_mode = str(prefs.get("stt_mode", "subscription") or "subscription").strip().lower()
            if raw_stt_mode not in ("subscription", "cloud", "local"):
                raw_stt_mode = "local" if self._process_offline else "subscription"
            self._stt_mode = raw_stt_mode
            self._stt_language = str(prefs.get("stt_language", "auto") or "auto").strip().lower()
            if self._stt_language in ("ar", "en"):
                self.default_language = self._stt_language
                if self._controller is not None:
                    self._controller.current_language = self._stt_language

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

    def _interrupt_current_turn(self) -> Dict[str, Any]:
        """Immediately stop ongoing TTS speech and cancel any in-flight thinking/response."""
        prev_status = self._get_status()
        self._cancel_turn_event.set()

        # Immediately abort any in-flight LLM HTTP request (stops local Ollama CPU/GPU
        # inference in <10 ms and unblocks remote Groq/Gemini/GAS requests cleanly).
        try:
            from agent.langchain_agent import abort_active_llm_requests

            abort_active_llm_requests()
        except Exception:
            pass

        # Stop active TTS playback right away
        with self._active_player_lock:
            player = self._active_player
        if player is not None:
            try:
                player.stop()
            except Exception:
                pass
        else:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass

        # Clear any pending destructive confirmation so interrupting a confirmation
        # prompt does not hijack the user's next command as a yes/no reply.
        try:
            with self._controller_lock:
                ctrl = self._controller
            if ctrl is not None:
                st = getattr(ctrl, "state", None)
                st_val = getattr(st, "value", str(st or "")).lower()
                if st_val == "confirming" or getattr(ctrl, "_pending_thread_id", None):
                    reset_fn = getattr(ctrl, "_reset", None)
                    if callable(reset_fn):
                        reset_fn()
        except Exception:
            pass

        # Drain any queued follow-up commands (preserve None shutdown sentinel if present)
        saw_shutdown = False
        while True:
            try:
                queued = self._command_queue.get_nowait()
            except queue.Empty:
                break
            if queued is None:
                saw_shutdown = True
            self._command_queue.task_done()
        if saw_shutdown:
            self._command_queue.put(None)

        # Give the worker thread a brief window to unwind TTS/playback and clear _busy_event
        # so immediate wake-word detection or Space/orb clicks work right after interrupting.
        wait_deadline = time.monotonic() + 0.5
        while self._busy_event.is_set() and time.monotonic() < wait_deadline:
            time.sleep(0.02)
        still_busy = self._busy_event.is_set()

        self._emit_log("INFO", f"Interrupted by user (was {prev_status})")
        detail_msg = "Stopping current request..." if still_busy else "Stopped."
        self._set_status("waiting", detail=detail_msg)
        return {
            "ok": True,
            "action": "interrupted",
            "previous_status": prev_status,
            "status": "waiting",
            "still_cancelling": still_busy,
        }

    def _speak(self, text: str, *, force: bool = False) -> bool:
        if not text or (not self.enable_tts and not force):
            return False
        if self._cancel_turn_event.is_set():
            return False

        with self._settings_lock:
            voice_style = self._voice_style
            speaking_speed = self._speaking_speed
            volume = self._volume
            tts_provider = self._tts_provider
            tts_voice = self._tts_voice
            tts_fallback = self._tts_fallback_to_edge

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

        def _say_cancellable_sync(clean: str) -> Optional[str]:
            """Run TTS synthesis in a detached daemon thread so interrupt returns in <50 ms.

            Using `asyncio.run(...)` with `asyncio.to_thread(...)` blocks inside
            `loop.shutdown_default_executor(wait=True)` even after task cancellation,
            which previously kept `_busy_event` set (and the mic muted) until synthesis finished.
            """
            done_ev = threading.Event()
            aborted = threading.Event()
            holder: Dict[str, Any] = {"path": None, "exc": None}

            def _worker() -> None:
                try:
                    res_path = asyncio.run(
                        say(
                            clean,
                            language,
                            voice_style=voice_style,
                            speaking_speed=speaking_speed,
                            provider=tts_provider,
                            voice=tts_voice,
                            allow_fallback=tts_fallback,
                        )
                    )
                    if aborted.is_set() or self._stop_event.is_set() or self._cancel_turn_event.is_set():
                        if res_path:
                            try:
                                delete_audio(res_path)
                            except Exception:
                                pass
                        return
                    holder["path"] = res_path
                except Exception as exc:
                    holder["exc"] = exc
                finally:
                    done_ev.set()

            threading.Thread(target=_worker, name="geno-tts-synth", daemon=True).start()
            while not done_ev.wait(timeout=0.05):
                if self._stop_event.is_set() or self._cancel_turn_event.is_set():
                    aborted.set()
                    return None
            if aborted.is_set() or self._stop_event.is_set() or self._cancel_turn_event.is_set():
                if holder["path"]:
                    try:
                        delete_audio(holder["path"])
                    except Exception:
                        pass
                return None
            if holder["exc"] is not None:
                raise holder["exc"]
            return holder["path"]

        try:
            clean_text = sanitize_for_speech(text) or text.strip()
            for _attempt in range(2):
                if self._stop_event.is_set() or self._cancel_turn_event.is_set():
                    return False
                try:
                    audio_path = _say_cancellable_sync(clean_text)
                    if audio_path:
                        break
                    if self._cancel_turn_event.is_set():
                        return False
                except Exception as exc:
                    log.warning("tts failed: %s: %s", type(exc).__name__, exc)
                if self._cancel_turn_event.wait(timeout=0.5):
                    return False

            if not audio_path or self._cancel_turn_event.is_set():
                if not audio_path and not self._cancel_turn_event.is_set():
                    log.warning("TTS did not return an audio path.")
                return False

            # Phase 2: Actual audio playback — switch UI to "Speaking" right as playback begins
            self._set_status("speaking", stage="speaking", detail="Delivering your response.")
            self._emit_log("OK", "Speaking response...")
            player = Player()
            with self._active_player_lock:
                self._active_player = player
            try:
                completed = player.play_file(
                    audio_path,
                    volume=effective_vol,
                    stop_event=self._cancel_turn_event,
                )
            finally:
                with self._active_player_lock:
                    if self._active_player is player:
                        self._active_player = None
            delete_audio(audio_path)
            return bool(completed)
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

    def _start_pending_history_entry(self, user_text: str) -> None:
        """Persist the user's transcribed/typed request immediately and tell GUI to refresh History (#1)."""
        clean = (user_text or "").strip()
        if not clean:
            return
        # Don't create a separate pending history row for short yes/no confirmation answers
        try:
            with self._controller_lock:
                ctrl = self._controller
            if ctrl is not None and getattr(ctrl, "_pending_confirmation", None) is not None:
                return
        except Exception:
            ctrl = None

        try:
            from database.db_manager import DatabaseManager
            from database.history import HistoryManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            row = HistoryManager.add_message(
                user_request=clean,
                tools_used=[],
                ai_response="",
            )
            msg_id = row.get("id") if isinstance(row, dict) else None
            self._pending_history_msg_id = msg_id
            if ctrl is not None and getattr(ctrl, "agent", None) is not None:
                ctrl.agent._pending_history_msg_id = msg_id
        except Exception as exc:
            log.debug("Could not create pending history message: %s", exc)
            self._pending_history_msg_id = None

        # Refresh #1: GUI immediately shows what the user asked BEFORE the AI starts thinking/running tools
        self._notify_gui_refresh(scope=["history"], reason="transcript")

    def _finalize_pending_history_entry(
        self,
        *,
        ai_response: str = "",
        tools_used: Optional[List[Dict[str, Any]]] = None,
        delete_if_empty: bool = False,
    ) -> None:
        """Ensure any pending SQLite history row is finalized (or cleaned up) and notify GUI (#2)."""
        pending_id = getattr(self, "_pending_history_msg_id", None)
        agent_pending_id = None
        try:
            with self._controller_lock:
                ctrl = self._controller
            if ctrl is not None and getattr(ctrl, "agent", None) is not None:
                agent_pending_id = getattr(ctrl.agent, "_pending_history_msg_id", None)
                ctrl.agent._pending_history_msg_id = None
        except Exception:
            pass
        self._pending_history_msg_id = None

        # Only touch SQLite if `link_db_with_ai._save_to_memory` hasn't already updated it
        if pending_id is not None and agent_pending_id == pending_id:
            try:
                from database.db_manager import DatabaseManager
                from database.history import HistoryManager

                if not DatabaseManager.is_connected():
                    DatabaseManager.connect()
                clean_reply = (ai_response or "").strip()
                if clean_reply:
                    HistoryManager.update_message(
                        int(pending_id),
                        tools_used=tools_used or [],
                        ai_response=clean_reply,
                    )
                elif delete_if_empty:
                    HistoryManager.delete_message(int(pending_id))
            except Exception as exc:
                log.debug("Could not finalize pending history row: %s", exc)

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
        if self._cancel_turn_event.is_set():
            log.info("Discarding controller result because turn was interrupted by user.")
            return

        executed_tools: List[Dict[str, Any]] = []
        if isinstance(result, list):
            for rec in result:
                if isinstance(rec, dict):
                    executed_tools.append(rec)
            any_tool_succeeded = any(
                str(r.get("status", "success")).lower() not in ("failed", "error", "rejected", "cancelled")
                for r in executed_tools
            )
            recovered_in_turn = (not error_code) and any_tool_succeeded
            for rec in executed_tools:
                tname = rec.get("tool") or rec.get("action") or "tool"
                targs = rec.get("arguments") or {}
                tstatus = str(rec.get("status", "success")).lower()
                summary = f"{tname}({targs})" if targs else str(tname)
                self._emit_log("CMD", summary)
                if tstatus in ("failed", "error"):
                    if recovered_in_turn:
                        self._emit_log("INFO", f"{tname} retried with another approach")
                    else:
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
            self._finalize_pending_history_entry(
                ai_response=response,
                tools_used=[{"tool": error_code, "status": "error", "result": response}],
            )
            self._notify_gui_refresh(scope=["history"], reason="error_response")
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

        # Refresh #2: Finalize pending row (if not already saved by `_save_to_memory`) and refresh GUI History!
        if not awaiting_confirmation:
            self._finalize_pending_history_entry(
                ai_response=response,
                tools_used=executed_tools,
            )
            self._notify_gui_refresh(scope=["history"], reason="response")

        if self._current_job_speak:
            self._speak(response)

    # ------------------------------------------------------------------
    # External MCP Client lifecycle & hot-reload
    # ------------------------------------------------------------------

    def _get_mcp_manager(self) -> Any:
        if self._mcp_manager is None:
            from mcp_client.manager import get_mcp_client_manager

            self._mcp_manager = get_mcp_client_manager()
        if getattr(self._mcp_manager, "_on_tools_changed", None) is None:
            self._mcp_manager._on_tools_changed = self._on_mcp_tools_changed
        return self._mcp_manager

    def _is_screen_locked_for_mcp(self) -> bool:
        try:
            from device_identity import is_screen_locked_or_gdm

            return bool(is_screen_locked_or_gdm())
        except Exception:
            return False

    def _refresh_agent_mcp_tools(self) -> None:
        with self._controller_lock:
            ctrl = self._controller
        agent = getattr(ctrl, "agent", None) if ctrl is not None else None
        refresh_fn = getattr(agent, "refresh_tools", None)
        if callable(refresh_fn):
            try:
                refresh_fn()
            except Exception as exc:
                log.debug("Could not refresh agent MCP tools: %s", exc)

    def _on_mcp_tools_changed(self) -> None:
        if self._stop_event.is_set():
            return
        self._refresh_agent_mcp_tools()
        self._notify_gui_refresh(scope=["mcp"], reason="mcp_tools_changed")

    def _sync_mcp_servers(self, *, reason: str = "startup") -> Dict[str, Any]:
        """Load persisted external MCP servers, sync live connections, and refresh agent tools."""
        if self._stop_event.is_set():
            return {}
        if self._is_screen_locked_for_mcp():
            log.info("Skipping external MCP sync (%s) because screen is locked.", reason)
            return {}

        with self._mcp_sync_lock:
            if self._stop_event.is_set():
                return {}
            try:
                from mcp_client.config_store import get_config_store
                from mcp_client.models import ConnectionState

                configs = get_config_store().load_configs()
                mgr = self._get_mcp_manager()
                statuses = mgr.sync_configs(configs)
                self._refresh_agent_mcp_tools()

                connected = sum(1 for s in statuses.values() if s.state == ConnectionState.CONNECTED)
                tool_total = sum(s.tool_count for s in statuses.values() if s.state == ConnectionState.CONNECTED)
                if configs or statuses:
                    self._emit_log(
                        "OK",
                        f"MCP Client synced ({reason}): {connected}/{len(configs)} connected, {tool_total} tool(s)",
                    )
                serialized = {sid: st.model_dump(mode="json") for sid, st in statuses.items()}
                self._broadcast({"event": "mcp_status", "servers": serialized, "tool_count": tool_total})
                self._notify_gui_refresh(scope=["mcp"], reason=reason)
                return serialized
            except Exception as exc:
                log.warning("External MCP sync (%s) failed: %s", reason, exc)
                if reason == "startup":
                    self._emit_log("INFO", f"MCP Client sync deferred: {exc}")
                else:
                    self._emit_log("ERR", f"MCP Client sync failed: {exc}")
                return {}

    def _shutdown_mcp(self) -> None:
        mgr = self._mcp_manager
        self._mcp_manager = None
        if mgr is not None:
            try:
                mgr.shutdown(timeout=4.0)
            except Exception as exc:
                log.debug("MCPClientManager shutdown error: %s", exc)

    def _handle_mcp_ipc(self, cmd: str, request: Dict[str, Any]) -> Dict[str, Any]:
        """Handle `mcp_*` IPC commands from GUI or CLI."""
        from mcp_client.config_store import get_config_store
        from mcp_client.models import ConnectionState, MCPServerConfig, MCPServerStatus
        from mcp_client.permissions import classify_tool_risk, get_permission_engine

        if self._is_screen_locked_for_mcp():
            return {"ok": False, "error": "screen_locked"}

        mgr = self._get_mcp_manager()

        if cmd == "mcp_status":
            configs = get_config_store().load_configs()
            live = mgr.get_all_statuses()
            servers_out: List[Dict[str, Any]] = []
            seen: set[str] = set()
            for cfg in configs:
                seen.add(cfg.id)
                st = live.get(cfg.id)
                if st is None:
                    st = MCPServerStatus(
                        server_id=cfg.id,
                        server_name=cfg.name,
                        transport=cfg.transport,
                        state=ConnectionState.DISABLED if not cfg.enabled else ConnectionState.DISCONNECTED,
                        enabled=cfg.enabled,
                    )
                servers_out.append(st.model_dump(mode="json"))
            for sid, st in live.items():
                if sid not in seen:
                    servers_out.append(st.model_dump(mode="json"))
            tool_total = sum(int(s.get("tool_count") or 0) for s in servers_out if s.get("state") == "connected")
            return {"ok": True, "servers": servers_out, "tool_count": tool_total}

        if cmd == "mcp_list_tools":
            filter_sid = str(request.get("server_id") or "").strip()
            perm_engine = get_permission_engine()
            descs = mgr.list_server_tools(filter_sid) if filter_sid else mgr.list_all_tools()
            tools_out: List[Dict[str, Any]] = []
            for d in descs:
                cfg = mgr.get_server_config(d.server_id)
                if cfg is not None and not perm_engine.is_tool_exposed(cfg, d):
                    continue
                risk_level, _ = classify_tool_risk(d)
                tools_out.append(
                    {
                        "server_id": d.server_id,
                        "server_name": d.server_name,
                        "remote_name": d.remote_name,
                        "qualified_name": d.qualified_name,
                        "description": d.description,
                        "risk_level": risk_level,
                        "annotations": d.annotations.model_dump(mode="json"),
                    }
                )
            return {"ok": True, "tools": tools_out}

        if cmd == "mcp_test_server":
            timeout_s = float(request.get("timeout") or 10.0)
            raw_srv = request.get("server")
            sid = str(request.get("server_id") or "").strip()
            cfg = MCPServerConfig.from_raw(raw_srv) if isinstance(raw_srv, dict) else None
            if cfg is None and sid:
                cfg = mgr.get_server_config(sid) or get_config_store().get_config(sid)
            if cfg is None:
                return {"ok": False, "error": "invalid_server_config", "detail": "Invalid MCP server configuration"}
            ok, detail, tools = mgr.test_server_connection(cfg, timeout=timeout_s)
            return {
                "ok": ok,
                "detail": detail,
                "tool_count": len(tools),
                "tools": [t.remote_name for t in tools],
            }

        if cmd == "mcp_reconnect":
            sid = str(request.get("server_id") or "").strip()
            if not sid:
                statuses = self._sync_mcp_servers(reason="ipc_reconnect")
                return {"ok": True, "servers": statuses}
            try:
                cfg = get_config_store().get_config(sid) or mgr.get_server_config(sid)
                if cfg is None:
                    return {"ok": False, "error": f"unknown_server: {sid}"}
                st = mgr.connect_server(cfg, force_reconnect=True)
                self._refresh_agent_mcp_tools()
                return {"ok": st.state == ConnectionState.CONNECTED, "status": st.model_dump(mode="json")}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        return {"ok": False, "error": f"unknown_mcp_command: {cmd}"}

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
            mcp_manager=self._get_mcp_manager(),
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

    def _refresh_wireplumber_audio(self, *, reason: str, only_if_degraded: bool = True) -> None:
        """Re-probe PipeWire/WirePlumber ALSA sinks after GDM releases `/dev/snd/*`.

        When `linger` boots `user@1000`'s WirePlumber while GDM briefly holds Analog/HDMI
        playback PCM devices (`EBUSY`), WirePlumber drops `Analog Stereo` from card profiles
        and leaves the system stuck on `Digital Stereo (IEC958)` or `Dummy Output` (no sound!).
        Restarting `wireplumber.service` once after GDM releases the card restores all outputs.
        """
        if sys.platform != "linux" or self._stop_event.is_set():
            return
        if not (shutil.which("wpctl") and shutil.which("systemctl")):
            return
        uid = getattr(os, "getuid", lambda: 1000)()
        env = os.environ.copy()
        rt_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
        env["XDG_RUNTIME_DIR"] = rt_dir
        bus_sock = os.path.join(rt_dir, "bus")
        if os.path.exists(bus_sock):
            env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus_sock}")

        def _parse_sinks() -> list[tuple[str, str, bool]]:
            try:
                res = subprocess.run(
                    ["wpctl", "status"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=3.0,
                    check=False,
                )
            except Exception:
                return []
            if res.returncode != 0:
                return []
            sinks: list[tuple[str, str, bool]] = []
            in_audio = False
            in_sinks = False
            for line in (res.stdout or "").splitlines():
                stripped = line.strip()
                if stripped == "Audio":
                    in_audio = True
                    continue
                if in_audio and stripped in ("Video", "Settings"):
                    break
                if in_audio and "Sinks:" in stripped:
                    in_sinks = True
                    continue
                if in_sinks:
                    if "Sources:" in stripped or "Filters:" in stripped or "Streams:" in stripped:
                        break
                    m = re.search(r"(\*)?\s*(\d+)\.\s+(.+?)(?:\s+\[vol:.*\])?$", line)
                    if m:
                        sinks.append((m.group(2), m.group(3).strip(), bool(m.group(1))))
            return sinks

        def _is_degraded(sinks: list[tuple[str, str, bool]]) -> bool:
            if not sinks:
                return True
            good = [
                s for s in sinks
                if not any(tok in s[1].lower() for tok in ("iec958", "spdif", "dummy", "auto_null"))
            ]
            return len(good) == 0

        try:
            before = _parse_sinks()
            if only_if_degraded and not _is_degraded(before):
                return
            log.info("Refreshing WirePlumber audio outputs (%s; sinks before=%s).", reason, [s[1] for s in before])
            subprocess.run(
                ["systemctl", "--user", "restart", "wireplumber.service"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
                check=False,
            )
            time.sleep(1.5)
            after = _parse_sinks()
            # If default sink is still IEC958/Dummy while a real Analog/HDMI sink now exists, switch default!
            default_sink = next((s for s in after if s[2]), None)
            preferred = next(
                (s for s in after if "analog" in s[1].lower() and "iec958" not in s[1].lower()),
                None,
            ) or next(
                (s for s in after if not any(tok in s[1].lower() for tok in ("iec958", "spdif", "dummy", "auto_null"))),
                None,
            )
            if preferred and (
                default_sink is None
                or any(tok in default_sink[1].lower() for tok in ("iec958", "spdif", "dummy", "auto_null"))
            ):
                subprocess.run(
                    ["wpctl", "set-default", preferred[0]],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
                log.info("Restored default PipeWire audio sink -> %s (%s).", preferred[1], preferred[0])
        except Exception as exc:
            log.debug("WirePlumber audio refresh (%s) skipped: %s", reason, exc)

    def _schedule_post_login_audio_check(self, *, reason: str) -> None:
        if not self._booted_on_gdm or self._wireplumber_postlogin_done.is_set():
            return
        self._wireplumber_postlogin_done.set()
        threading.Thread(
            target=self._refresh_wireplumber_audio,
            kwargs={"reason": reason, "only_if_degraded": True},
            name="geno-wireplumber-postlogin",
            daemon=True,
        ).start()

    def _ensure_controller_init_started(self, *, reason: str = "startup", delay_seconds: float = 0.0) -> None:
        """Initialize LangChain Agent + Reminders smoothly in the background.

        On cold boot (GDM), `delay_seconds` staggers heavy LangChain/Ollama loading so Ubuntu
        finishes booting smoothly first, then warms up LangChain & Ollama one-by-one while
        keeping external MCP servers deferred until the user actually logs into the desktop.
        """
        if self._controller_init_started.is_set() or self._stop_event.is_set():
            return
        self._controller_init_started.set()

        def _bg_init_controller() -> None:
            try:
                if delay_seconds > 0 and not self._stop_event.is_set():
                    # Wait gently for Ubuntu boot/GDM to settle; wake early if user logs in or sends a command!
                    self._desktop_unlocked_event.wait(timeout=delay_seconds)
                if self._stop_event.is_set():
                    return

                from tools.reminders import start_reminder_watcher

                log.info("Initializing AI Agent controller (%s)...", reason)
                ctrl = self._init_controller()
                with self._controller_lock:
                    self._controller = ctrl
                self._emit_log("OK", f"AI Agent ready ({self._active_provider_name} · {self._active_llm_config.model})")

                # Only sync external MCP servers once the desktop session is unlocked (never on GDM boot)
                if not self._is_screen_locked_for_mcp() and not self._mcp_startup_synced.is_set():
                    self._mcp_startup_synced.set()
                    threading.Thread(
                        target=self._sync_mcp_servers,
                        kwargs={"reason": reason},
                        name="geno-mcp-startup-sync",
                        daemon=True,
                    ).start()

                start_reminder_watcher(
                    on_due=self._on_reminders_due,
                    is_busy=self._is_busy_for_reminder,
                    post_busy_delay=3.0,
                    startup_delay=3.5,
                )
            except Exception as exc:
                log.exception("Failed to initialize AI Agent controller")
                self._emit_log("ERR", f"Agent initialization failed: {exc}")
            finally:
                self._worker_ready.set()

        threading.Thread(
            target=_bg_init_controller,
            name="geno-agent-init",
            daemon=True,
        ).start()

    def _agent_worker_loop(self) -> None:
        log.info("AI Agent & Tools worker thread started.")
        try:
            from database.db_manager import DatabaseManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            self._load_preferences_from_db()
            self._emit_log("OK", "SQLite database & preferences connected")
            # Wake audio listener IMMEDIATELY (~0.06s!) so pre-login GDM voice unlock works right away
            # without waiting for heavy LangChain / Ollama initialization!
            self._db_ready.set()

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
                        if self._controller is not None:
                            self._reload_controller_llm_if_changed()
                except Exception as exc:
                    log.debug("Daemon backend URL sync skipped: %s", exc)

            threading.Thread(
                target=_bg_sync_backend_url,
                name="geno-backend-url-sync",
                daemon=True,
            ).start()

            # Staged cold-boot startup ("one-by-one"):
            #   Stage 1 (0s): IPC + SQLite + Sherpa-ONNX mic listener start immediately (smooth Ubuntu boot).
            #   Stage 2 (+12s on GDM, or 0s if already logged in): LangChain + Ollama warm up gently in background.
            #   Stage 3 (on desktop login): Tray indicator + external MCP servers start after unlock.
            boot_locked = False
            try:
                from device_identity import is_screen_locked_or_gdm

                boot_locked = bool(is_screen_locked_or_gdm())
            except Exception:
                boot_locked = False

            if boot_locked:
                self._booted_on_gdm = True
                log.info("Booted on GDM: Sherpa-ONNX mic ready first; warming up LangChain/Ollama in 12s (MCP waits for login).")
                self._emit_log("INFO", "Pre-login mode active — warming up AI models gently after boot")
                self._ensure_controller_init_started(reason="staged_boot", delay_seconds=12.0)

                def _gdm_audio_check() -> None:
                    # GDM's WirePlumber auto-suspends ALSA playback after ~5s; re-probe at +8s if Analog was EBUSY
                    if not self._stop_event.wait(timeout=8.0):
                        self._refresh_wireplumber_audio(reason="gdm_settled", only_if_degraded=True)

                threading.Thread(
                    target=_gdm_audio_check,
                    name="geno-wireplumber-gdm-check",
                    daemon=True,
                ).start()
            else:
                self._desktop_unlocked_event.set()
                self._ensure_controller_init_started(reason="startup", delay_seconds=0.0)
        except Exception as exc:
            log.exception("Failed to initialize AI Agent worker")
            self._emit_log("ERR", f"Agent initialization failed: {exc}")
            self._db_ready.set()
            self._worker_ready.set()
            return

        while not self._stop_event.is_set():
            try:
                job = self._command_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if job is None:
                break

            self._cancel_turn_event.clear()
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
                        stt_mode = str(getattr(self, "_stt_mode", "subscription") or "subscription").strip().lower()
                        stt_lang = str(getattr(self, "_stt_language", "auto") or "auto").strip().lower()

                    locked_prelogin = False
                    try:
                        from device_identity import is_screen_locked_or_gdm

                        locked_prelogin = is_screen_locked_or_gdm()
                    except Exception:
                        locked_prelogin = False

                    lang_badge = stt_lang.upper() if stt_lang in ("ar", "en") else "Auto AR/EN"
                    if locked_prelogin:
                        stt_log_msg = f"Transcribing pre-login voice command (Local -> Membership fallback · {lang_badge})..."
                    elif stt_mode == "local" or use_offline_stt:
                        stt_log_msg = f"Transcribing voice command offline (Whisper Turbo · {lang_badge})..."
                    elif stt_mode == "subscription":
                        stt_log_msg = f"Transcribing voice command via GENO Membership ({lang_badge})..."
                    else:
                        stt_log_msg = f"Transcribing voice command via Cloud Whisper ({lang_badge})..."
                    self._emit_log("INFO", stt_log_msg)

                    stt_aborted = threading.Event()

                    def _transcribe_cancellable_sync() -> Optional[str]:
                        done_ev = threading.Event()
                        holder: Dict[str, Any] = {"text": None, "exc": None}

                        def _stt_worker() -> None:
                            try:
                                holder["text"] = sound_to_text(
                                    str(audio_path),
                                    process_offline=use_offline_stt,
                                    stt_mode=stt_mode,
                                    prelogin_mode=locked_prelogin,
                                    language=stt_lang,
                                )
                            except Exception as exc:
                                holder["exc"] = exc
                            finally:
                                done_ev.set()
                                if stt_aborted.is_set():
                                    try:
                                        delete_audio(str(audio_path))
                                    except Exception:
                                        pass

                        threading.Thread(target=_stt_worker, name="geno-stt-transcribe", daemon=True).start()
                        while not done_ev.wait(timeout=0.05):
                            if self._stop_event.is_set() or self._cancel_turn_event.is_set():
                                stt_aborted.set()
                                return None
                        if self._stop_event.is_set() or self._cancel_turn_event.is_set():
                            stt_aborted.set()
                            return None
                        if holder["exc"] is not None:
                            raise holder["exc"]
                        return holder["text"]

                    try:
                        transcript = _transcribe_cancellable_sync()
                    except STTNotConfiguredError as exc:
                        if self._cancel_turn_event.is_set():
                            continue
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
                        if not stt_aborted.is_set():
                            try:
                                delete_audio(str(audio_path))
                            except Exception:
                                log.exception("Audio deletion error")

                    if self._cancel_turn_event.is_set():
                        continue

                    if transcript and transcript.strip():
                        clean = transcript.strip()
                        # Locked-screen / GDM mode: ONLY the `system_login` keyboard tool is allowed!
                        # Uses Local Ollama FIRST (if installed) -> Pre-Login Membership LLM -> local regex fallback.
                        # Password is NEVER logged in plaintext and NEVER saved to chat history or memory!
                        if locked_prelogin:
                            from tools.voice_login import (
                                resolve_prelogin_voice_login,
                                send_system_login_password,
                            )

                            has_ar = any("\u0600" <= ch <= "\u06FF" for ch in clean)
                            lang_hint = "ar" if (has_ar or self._current_language() == "ar") else "en"
                            resolved = resolve_prelogin_voice_login(clean, language=lang_hint)
                            spoken_pw = str(resolved.get("password") or "")
                            is_login_cmd = bool(resolved.get("is_login")) and bool(spoken_pw)
                            src_tag = str(resolved.get("source") or "none")

                            if is_login_cmd:
                                self._emit_log(
                                    "OK",
                                    f"Voice system-login command extracted via {src_tag} (password redacted)",
                                )
                                ok_login, login_err = send_system_login_password(spoken_pw)
                                if ok_login:
                                    reply = (
                                        str(resolved.get("reply") or "").strip()
                                        or ("جَارِي تَسْجِيلُ الدُّخُولِ الْآنَ" if lang_hint == "ar" else "Signing you in now")
                                    )
                                    self._emit_log("OK", "Login keystrokes sent via geno-login-helper")
                                else:
                                    log.warning("Voice system login failed: %s", login_err)
                                    self._emit_log("ERR", f"System login helper unavailable: {login_err}")
                                    reply = (
                                        "خِدْمَةُ كِتَابَةِ كَلِمَةِ السِّرِّ غَيْرُ شَغَّالَةٍ حَالِيّاً"
                                        if lang_hint == "ar"
                                        else "The system login keyboard helper service is not running right now"
                                    )
                                if self._current_job_speak:
                                    self._speak(reply, force=True)
                                continue

                            # Screen is locked and command wasn't a login password
                            tier_err = str(resolved.get("error") or "").strip()
                            log.info(
                                "Locked-screen command did not yield a login password (source=%s%s)",
                                src_tag,
                                f", backend_err={tier_err}" if tier_err else "",
                            )
                            hint = (
                                str(resolved.get("reply") or "").strip()
                                or (
                                    "الْجِهَازُ مَقْفُولٌ حَالِيّاً قُلْ سَجِّلْ دُخُولَ بِكَلِمَةِ سِرِّ كَذَا لِفَتْحِهِ"
                                    if lang_hint == "ar"
                                    else "The device is locked say log in with password followed by your password"
                                )
                            )
                            self._emit_log("INFO", f"Device locked ({src_tag}) — awaiting voice login command")
                            if self._current_job_speak:
                                self._speak(hint, force=True)
                            continue

                        self._current_user_text = clean
                        print(f"\n[You] {clean}", flush=True)
                        self._emit_log("HEARD", clean)
                        self._broadcast({"event": "transcript", "text": clean})
                        self._start_pending_history_entry(clean)
                        self._desktop_unlocked_event.set()
                        self._ensure_controller_init_started(reason="first_voice_command")
                        if not self._worker_ready.is_set():
                            self._emit_log("INFO", "Finishing AI Agent startup...")
                            self._worker_ready.wait(timeout=45.0)
                        with self._controller_lock:
                            ctrl = self._controller
                        if ctrl is None:
                            self._emit_log("ERR", "AI Agent is not initialized yet")
                            continue
                        self._emit_log("INFO", f"Thinking ({self._active_provider_name} · {self._active_llm_config.model})...")
                        ctrl.handle_text(clean)
                    else:
                        self._emit_log("INFO", "No speech recognized in audio clip")

                elif job_type == "text":
                    text = str(job.get("text", "")).strip()
                    if text and not self._cancel_turn_event.is_set():
                        self._current_user_text = text
                        self._set_status("reasoning")
                        print(f"\n[You] {text}", flush=True)
                        self._emit_log("HEARD", text)
                        self._broadcast({"event": "transcript", "text": text})
                        self._start_pending_history_entry(text)
                        self._desktop_unlocked_event.set()
                        self._ensure_controller_init_started(reason="first_text_command")
                        if not self._worker_ready.is_set():
                            self._emit_log("INFO", "Finishing AI Agent startup...")
                            self._worker_ready.wait(timeout=45.0)
                        with self._controller_lock:
                            ctrl = self._controller
                        if ctrl is None:
                            self._emit_log("ERR", "AI Agent is not initialized yet")
                            continue
                        self._emit_log("INFO", f"Thinking ({self._active_provider_name} · {self._active_llm_config.model})...")
                        ctrl.handle_text(text, is_typed=True)

                elif job_type == "reminder":
                    self._deliver_reminders(job.get("reminders") or [])

            except Exception as exc:
                log.exception("Error while processing job in agent worker")
                self._emit_log("ERR", f"Agent worker error: {exc}")
            finally:
                # If turn was interrupted/aborted before producing any reply, clean up orphan pending row
                if getattr(self, "_pending_history_msg_id", None) is not None:
                    self._finalize_pending_history_entry(delete_if_empty=True)
                    self._notify_gui_refresh(scope=["history"], reason="cleanup")
                self._cancel_turn_event.clear()
                self._busy_event.clear()
                self._set_status("waiting")
                self._command_queue.task_done()

        log.info("AI Agent & Tools worker thread stopped.")

    def _is_busy_for_reminder(self) -> bool:
        """Return True while GENO is listening, thinking, speaking, or has queued user commands."""
        if self._busy_event.is_set():
            return True
        if self._get_status() in ("listening", "reasoning", "speaking"):
            return True
        try:
            if not self._command_queue.empty():
                return True
        except Exception:
            pass
        return False

    def _on_reminders_due(self, reminders: Any) -> None:
        """Enqueue due/missed reminder(s) for serialized delivery after active turns finish."""
        batch = reminders if isinstance(reminders, list) else [reminders]
        clean = [r for r in batch if isinstance(r, dict) and r.get("title")]
        if not clean or self._stop_event.is_set():
            return
        self._command_queue.put({"type": "reminder", "reminders": clean, "speak": True})

    def _deliver_reminders(self, reminders: List[Dict[str, Any]]) -> None:
        """Notify visually & audibly for live or missed-on-boot reminders, then mark them done."""
        if not reminders or self._stop_event.is_set():
            return
        from database.tasks import TaskManager
        from tools.reminders import notify_reminder

        for rem in reminders:
            notify_reminder(rem)

        titles = [str(r.get("title", "")).strip() for r in reminders if str(r.get("title", "")).strip()]
        if not titles:
            return
        any_missed = any(bool(r.get("_missed")) for r in reminders)
        has_arabic = any("\u0600" <= ch <= "\u06FF" for t in titles for ch in t)
        use_ar = has_arabic or self._current_language() == "ar"

        if use_ar:
            joined = "، وَ".join(titles)
            if any_missed:
                spoken = (
                    f"تَنْبِيهٌ، فَاتَكَ مَوْعِدُ {joined}"
                    if len(titles) == 1
                    else f"تَنْبِيهٌ، هُنَاكَ تَنْبِيهَاتٌ فَاتَ مَوْعِدُهَا: {joined}"
                )
            else:
                spoken = (
                    f"تَنْبِيهٌ، حَانَ مَوْعِدُ {joined}"
                    if len(titles) == 1
                    else f"تَنْبِيهٌ، حَانَ مَوْعِدُ التَّنْبِيهَاتِ التَّالِيَةِ: {joined}"
                )
        else:
            joined = ", and ".join(titles)
            if any_missed:
                spoken = f"Missed reminder: {joined}" if len(titles) == 1 else f"You have missed reminders: {joined}"
            else:
                spoken = f"Reminder: {joined}" if len(titles) == 1 else f"Reminders due now: {joined}"

        print(f"\n[Geno Reminder] {spoken}", flush=True)
        self._emit_log("ANNOUNCED", spoken)
        self._broadcast({"event": "reminder", "text": spoken, "missed": any_missed, "count": len(titles)})
        self._play_error_chime()
        self._speak(spoken, force=True)

        # Mark timed reminders completed once actually announced so they don't repeat forever on reboot
        for rem in reminders:
            rid = rem.get("id")
            if rid is not None:
                try:
                    TaskManager.mark_completed(int(rid), completed=True)
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Thread 1: Audio Listener Thread
    # ------------------------------------------------------------------

    def _on_audio_recorded(self, audio_path: str) -> None:
        """Called by Engine when a voice command WAV is saved; enqueues for Worker thread."""
        self._emit_log("OK", "Voice command captured; queued for AI Agent")
        self._command_queue.put({"type": "audio", "path": audio_path, "speak": True})

    def _audio_listener_loop(self) -> None:
        log.info("Audio listener thread started.")
        # Wait only for DB + preferences (~0.06s) so pre-login GDM wake-word detection starts IMMEDIATELY!
        self._db_ready.wait(timeout=4.0)
        if self._stop_event.is_set():
            return

        attempt = 0
        while not self._stop_event.is_set():
            attempt += 1
            try:
                from audio.portaudio_loader import ensure_portaudio_findable

                ensure_portaudio_findable()

                # Re-probe PortAudio devices on retries so daemons started early at device boot
                # pick up PipeWire / PulseAudio microphones as soon as the sound server comes up!
                if attempt > 1:
                    try:
                        import sounddevice as sd

                        sd._terminate()
                        sd._initialize()
                    except Exception:
                        pass

                from audio.engine import Engine

                if attempt == 1:
                    self._emit_log("INFO", "Initializing microphone & wake-word engine...")
                else:
                    self._emit_log("INFO", f"Retrying microphone initialization (attempt {attempt})...")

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
                # Clean normal return (stop_event was set)
                break
            except Exception as exc:
                if self._stop_event.is_set():
                    break
                # If PortAudio wasn't installed yet, clear any partial `sounddevice` cache so a
                # subsequent retry after installing `libportaudio2` re-runs discovery cleanly.
                if "portaudio" in str(exc).lower():
                    sys.modules.pop("sounddevice", None)
                retry_delay = min(10.0, 3.0 + (attempt - 1) * 2.0)
                if attempt <= 3:
                    log.warning("Audio listener error on attempt %d (retrying in %.0fs): %s", attempt, retry_delay, exc)
                    self._emit_log("INFO", f"Waiting for audio device — retrying in {int(retry_delay)}s...")
                else:
                    log.debug("Audio listener still waiting for audio device (attempt %d): %s", attempt, exc)
                    self._emit_log("ERR", f"Audio device not ready ({exc}) — retrying in {int(retry_delay)}s...")
                self._audio_retry_wake.clear()
                self._audio_retry_wake.wait(timeout=retry_delay)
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

        if cmd == "interrupt":
            return self._interrupt_current_turn()

        if cmd == "toggle_recording":
            if self._busy_event.is_set():
                if not self._cancel_turn_event.is_set() and self._get_status() in ("reasoning", "speaking"):
                    return self._interrupt_current_turn()
                if self._cancel_turn_event.is_set():
                    try:
                        from agent.langchain_agent import abort_active_llm_requests

                        abort_active_llm_requests()
                    except Exception:
                        pass
                    wait_deadline = time.monotonic() + 0.6
                    while self._busy_event.is_set() and time.monotonic() < wait_deadline:
                        time.sleep(0.02)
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
                for k in ("llm_reconfigure", "selected_provider", "llm_model", "llm_base_url", "llm_api_key", "backend_url", "subagent_model", "agent_mode")
            ):
                threading.Thread(
                    target=self._reload_controller_llm_if_changed,
                    name="geno-llm-reload",
                    daemon=True,
                ).start()
            if changed_dict and any(
                k in changed_dict for k in ("mcp_client_servers", "mcp_reconfigure")
            ):
                threading.Thread(
                    target=self._sync_mcp_servers,
                    kwargs={"reason": "settings_reload"},
                    name="geno-mcp-reload",
                    daemon=True,
                ).start()
            return {"ok": True, "settings": prefs}

        if cmd in ("mcp_status", "mcp_list_tools", "mcp_test_server", "mcp_reconnect"):
            return self._handle_mcp_ipc(cmd, request)

        if cmd == "revive_services":
            desktop_env = request.get("desktop_env")
            if isinstance(desktop_env, dict):
                for ek in (
                    "DISPLAY",
                    "WAYLAND_DISPLAY",
                    "DBUS_SESSION_BUS_ADDRESS",
                    "XDG_RUNTIME_DIR",
                    "XDG_CURRENT_DESKTOP",
                    "XDG_SESSION_TYPE",
                    "XAUTHORITY",
                ):
                    ev = str(desktop_env.get(ek) or "").strip()
                    if ev:
                        os.environ[ek] = ev
            self._logged_tray_unavailable = False
            self._desktop_unlocked_event.set()
            self._schedule_post_login_audio_check(reason="desktop_login")
            self._ensure_controller_init_started(reason="desktop_login")
            if self._worker_ready.is_set() and not self._mcp_startup_synced.is_set():
                self._mcp_startup_synced.set()
                threading.Thread(
                    target=self._sync_mcp_servers,
                    kwargs={"reason": "desktop_login"},
                    name="geno-mcp-login-sync",
                    daemon=True,
                ).start()
            if self.enable_tray:
                self._start_tray_indicator()
            self._audio_retry_wake.set()
            tray_ok = bool(self._tray_proc is not None and self._tray_proc.poll() is None)
            return {"ok": True, "tray_running": tray_ok}

        if cmd == "shutdown":
            log.info("Shutdown requested via IPC.")
            # Immediately abort any in-flight thinking/tools and active TTS playback
            self._cancel_turn_event.set()
            try:
                from agent.langchain_agent import abort_active_llm_requests

                abort_active_llm_requests()
            except Exception:
                pass
            with self._active_player_lock:
                player = self._active_player
            if player is not None:
                try:
                    player.stop()
                except Exception:
                    pass
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass
            # Close any open GUI process together with the daemon
            self._broadcast({"event": "close_gui", "reason": "shutdown"})
            self._stop_event.set()
            self._command_queue.put(None)

            def _ipc_shutdown_watchdog() -> None:
                time.sleep(5.0)
                try:
                    self._remove_pid()
                except Exception:
                    pass
                os._exit(0)

            threading.Thread(target=_ipc_shutdown_watchdog, name="geno-ipc-shutdown-watchdog", daemon=True).start()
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
        with self._tray_lock:
            if self._tray_proc is not None and self._tray_proc.poll() is None:
                return
            tray_script = SRC_ROOT / "gui" / "tray.py"
            if not tray_script.is_file():
                return

            # Build a clean desktop environment for system /usr/bin/python3 (so bundled .deb / AppImage
            # PYTHONHOME or LD_LIBRARY_PATH never crashes system PyGObject/AppIndicator3, and boot-started
            # daemons still discover the active Wayland/X11/D-Bus desktop session).
            tray_env = os.environ.copy()
            uid = getattr(os, "getuid", lambda: 1000)()
            rt_dir = tray_env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
            if os.path.isdir(rt_dir):
                tray_env.setdefault("XDG_RUNTIME_DIR", rt_dir)
                bus_sock = os.path.join(rt_dir, "bus")
                if os.path.exists(bus_sock):
                    tray_env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus_sock}")
                if not tray_env.get("WAYLAND_DISPLAY"):
                    for cand in ("wayland-0", "wayland-1"):
                        if os.path.exists(os.path.join(rt_dir, cand)):
                            tray_env["WAYLAND_DISPLAY"] = cand
                            break
            if not tray_env.get("DISPLAY"):
                for x_idx, x_sock in ((":0", "/tmp/.X11-unix/X0"), (":1", "/tmp/.X11-unix/X1")):
                    if os.path.exists(x_sock):
                        try:
                            # Ignore GDM's X11 socket at boot (owned by gdm, not our desktop UID)
                            if os.stat(x_sock).st_uid == uid:
                                tray_env["DISPLAY"] = x_idx
                                break
                        except OSError:
                            pass

            if not (tray_env.get("DISPLAY") or tray_env.get("WAYLAND_DISPLAY")):
                if not self._logged_tray_deferred:
                    self._logged_tray_deferred = True
                    log.info("Deferring tray indicator until a graphical session is available.")
                return
            self._logged_tray_deferred = False
            self._desktop_unlocked_event.set()
            self._schedule_post_login_audio_check(reason="desktop_session_detected")
            self._ensure_controller_init_started(reason="desktop_session_detected")
            if self._worker_ready.is_set() and not self._mcp_startup_synced.is_set():
                self._mcp_startup_synced.set()
                threading.Thread(
                    target=self._sync_mcp_servers,
                    kwargs={"reason": "desktop_session_detected"},
                    name="geno-mcp-login-sync",
                    daemon=True,
                ).start()

            # Prefer system python3 (which ships PyGObject + AppIndicator3 on Ubuntu/GNOME),
            # falling back to sys.executable if /usr/bin/python3 is unavailable.
            use_sys_python = os.path.isfile("/usr/bin/python3")
            tray_python = "/usr/bin/python3" if use_sys_python else sys.executable
            if use_sys_python:
                for k in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "TCL_LIBRARY", "TK_LIBRARY", "VIRTUAL_ENV"):
                    tray_env.pop(k, None)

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
            tray_log_fh = None
            try:
                tray_log_path = get_cache_dir(create=True) / "tray.log"
                tray_log_fh = open(tray_log_path, "ab")
            except OSError:
                tray_log_fh = None

            try:
                # NOTE: Never use `preexec_fn` with `ctypes` in a multi-threaded process (fork-unsafe!).
                # `tray.py` sets `PR_SET_PDEATHSIG` safely inside its own `main()` after `exec()`.
                self._tray_proc = subprocess.Popen(
                    cmd,
                    env=tray_env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=tray_log_fh if tray_log_fh is not None else subprocess.DEVNULL,
                    close_fds=True,
                )
                log.info("Ubuntu top bar tray indicator started (PID=%d).", self._tray_proc.pid)
            except OSError as exc:
                log.warning("Could not start system tray indicator: %s", exc)
                self._tray_proc = None
            finally:
                if tray_log_fh is not None:
                    try:
                        tray_log_fh.close()
                    except OSError:
                        pass

    def _stop_tray_indicator(self) -> None:
        with self._tray_lock:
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
        try:
            from agent.langchain_agent import set_turn_cancel_checker

            set_turn_cancel_checker(lambda: self._cancel_turn_event.is_set() or self._stop_event.is_set())
        except Exception:
            pass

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
            last_tray_check = time.monotonic()
            try:
                while not self._stop_event.is_set():
                    time.sleep(0.5)
                    # If daemon booted before the graphical desktop session existed (or tray exited),
                    # automatically launch the top-bar tray indicator once Wayland/X11 appears.
                    if self.enable_tray:
                        now = time.monotonic()
                        proc = self._tray_proc
                        exit_code = proc.poll() if proc is not None else None
                        if proc is not None and exit_code == 1 and not self._logged_tray_unavailable:
                            self._logged_tray_unavailable = True
                            self._emit_log(
                                "INFO",
                                "System tray requires AppIndicator3 — click 'Install Tools' in the header or Settings.",
                            )
                        tray_dead = proc is None or exit_code is not None
                        if tray_dead and (now - last_tray_check) >= 5.0:
                            last_tray_check = now
                            self._start_tray_indicator()
                            if self._tray_proc is not None:
                                # Back off a bit more if tray crashes repeatedly on a headless/unsupported DE
                                last_tray_check = now + 7.0
            except KeyboardInterrupt:
                log.info("KeyboardInterrupt received; shutting down daemon.")
            finally:
                self.stop()

    def stop(self) -> None:
        self._stop_event.set()
        self._audio_retry_wake.set()
        self._cancel_turn_event.set()
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._command_queue.put(None)

        # Notify any connected GUI process to close together with the daemon (even on SIGTERM/SIGINT)
        if self._ipc is not None:
            try:
                self._broadcast({"event": "close_gui", "reason": "daemon_stopped"})
                time.sleep(0.06)
            except Exception:
                pass

        # Immediately abort any active TTS player & PortAudio stream so worker/audio threads unblock fast
        with self._active_player_lock:
            player = self._active_player
        if player is not None:
            try:
                player.stop()
            except Exception:
                pass
        try:
            import sounddevice as sd
            sd.stop()
        except Exception:
            pass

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
            self._worker_thread.join(timeout=2.5)
        if self._listener_thread is not None and self._listener_thread.is_alive():
            self._listener_thread.join(timeout=1.5)

        try:
            from tools.reminders import stop_reminder_watcher
            stop_reminder_watcher()
        except Exception:
            pass
        self._shutdown_mcp()
        try:
            from database.db_manager import DatabaseManager
            if DatabaseManager.is_connected():
                DatabaseManager.close()
        except Exception:
            pass
        self._remove_pid()
        log.info("GENO Background Service stopped cleanly.")
        logging.shutdown()


def _configure_daemon_logging(level: str, *, log_file: Optional[Path] = None) -> None:
    setup_logging(level)
    # Attach a FileHandler whenever stderr is NOT already redirected to daemon.log
    # (e.g. systemd --user boot launches send stderr to journald, so attaching FileHandler
    # guarantees `geno --logs` ALWAYS shows pre-login boot logs as well!).
    if log_file is not None and os.environ.get("GENO_STDERR_IS_LOGFILE") != "1":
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

    # Atomic kernel-level single-instance lock so two daemons (e.g. systemd + autostart + GUI)
    # can NEVER race on startup or spawn duplicate tray icons / fight over the microphone!
    daemon_lock_fh = None
    already_locked = False
    try:
        lock_path = get_ipc_socket_path().parent / "daemon.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        daemon_lock_fh = open(lock_path, "a+", encoding="utf-8")
        fcntl.flock(daemon_lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        daemon_lock_fh.seek(0)
        daemon_lock_fh.truncate()
        daemon_lock_fh.write(f"{os.getpid()}\n")
        daemon_lock_fh.flush()
    except BlockingIOError:
        already_locked = True
        if daemon_lock_fh is not None:
            try:
                daemon_lock_fh.close()
            except OSError:
                pass
            daemon_lock_fh = None
    except OSError:
        pass

    # Single-instance guard: if daemon is already running (e.g. booted pre-login via systemd --user),
    # forward any newly available graphical desktop env so the top-bar tray icon starts immediately!
    client = GenoIPCClient()
    if already_locked or client.is_daemon_running():
        if already_locked and not client.is_daemon_running(timeout=0.25):
            # Wait briefly for the winning daemon instance to bind its IPC socket
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not client.is_daemon_running(timeout=0.2):
                time.sleep(0.15)
        desktop_env = {
            k: os.environ.get(k, "")
            for k in (
                "DISPLAY",
                "WAYLAND_DISPLAY",
                "DBUS_SESSION_BUS_ADDRESS",
                "XDG_RUNTIME_DIR",
                "XDG_CURRENT_DESKTOP",
                "XDG_SESSION_TYPE",
                "XAUTHORITY",
            )
            if os.environ.get(k)
        }
        if desktop_env:
            client.revive_services(desktop_env=desktop_env, timeout=1.5)
        status = client.get_status() or {}
        log.info(
            "GENO Background Service is already running (PID=%s).",
            status.get("pid", "?"),
        )
        if daemon_lock_fh is not None:
            try:
                daemon_lock_fh.close()
            except OSError:
                pass
        return 0

    service = GenoBackgroundService(
        config,
        enable_voice=not args.no_voice,
        enable_tts=False if args.no_tts else config.agent.tts,
        enable_tray=not args.no_tray,
    )

    def _handle_signal(signum, _frame) -> None:
        log.info("Received signal %d; stopping GENO Background Service.", signum)
        service._cancel_turn_event.set()
        service._stop_event.set()
        # Hard-exit safety net in case a blocking C call (PortAudio/Playwright/HTTP) stalls cleanup
        def _watchdog() -> None:
            time.sleep(5.0)
            try:
                service._remove_pid()
            except Exception:
                pass
            os._exit(0)
        threading.Thread(target=_watchdog, name="geno-shutdown-watchdog", daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    service.start(blocking=True)
    # Exit deterministically after full cleanup so lingering PortAudio/Playwright C-threads never hang exit
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
