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
    env["PYTHONUNBUFFERED"] = "1"
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(SRC_ROOT)
    if src_str not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str

    daemon_log_path = get_cache_dir(create=True) / "daemon.log"
    try:
        log_fh = open(daemon_log_path, "ab")
        env["GENO_STDERR_IS_LOGFILE"] = "1"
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
    from tools.reminders import start_reminder_watcher, stop_reminder_watcher

    if not DatabaseManager.is_connected():
        DatabaseManager.connect()
    start_reminder_watcher()

    controller_ref: list = []

    def _speak_response(response_text: str) -> None:
        if not enable_tts or not response_text:
            return
        from audio.audio_convert import delete_audio, sanitize_for_speech, say
        from audio.player import Player
        from database.user_preference import UserPreferenceManager

        lang = "ar"
        if controller_ref:
            cur = getattr(controller_ref[0], "current_language", None)
            if cur in ("ar", "en"):
                lang = cur

        try:
            prefs = UserPreferenceManager.get_all_system_settings()
            voice_style = str(prefs.get("voice_style", "Calm"))
            speaking_speed = int(prefs.get("speaking_speed", 45))
            volume = int(prefs.get("volume", 70))
            tts_provider = (
                config.tts.provider
                if (os.environ.get("GENO_TTS_PROVIDER") or "").strip()
                else str(prefs.get("tts_provider", config.tts.provider))
            )
            tts_voice = (
                config.tts.voice
                if (os.environ.get("GENO_TINY_VOCA_VOICE") or "").strip()
                else str(prefs.get("tts_voice", config.tts.voice))
            )
            tts_fallback = (
                config.tts.fallback_to_edge
                if "GENO_TTS_FALLBACK" in os.environ
                else bool(prefs.get("tts_fallback_to_edge", config.tts.fallback_to_edge))
            )
        except Exception:
            voice_style, speaking_speed, volume = "Calm", 45, 70
            tts_provider = config.tts.provider
            tts_voice = config.tts.voice
            tts_fallback = config.tts.fallback_to_edge

        if volume <= 0:
            return

        audio_path = None
        try:
            clean_text = sanitize_for_speech(response_text) or response_text.strip()
            for _ in range(2):
                try:
                    audio_path = asyncio.run(
                        say(
                            clean_text,
                            lang,
                            voice_style=voice_style,
                            speaking_speed=speaking_speed,
                            provider=tts_provider,
                            voice=tts_voice,
                            allow_fallback=tts_fallback,
                        )
                    )
                    if audio_path:
                        break
                except Exception:
                    time.sleep(0.5)
            if audio_path:
                Player().play_file(audio_path, volume=volume)
        except Exception as exc:
            log.warning("TTS playback failed in text mode: %s", exc)
        finally:
            if audio_path:
                try:
                    delete_audio(audio_path)
                except Exception:
                    pass

    def _print_result(_intent, *, message=None, error_code=None, **_kwargs):
        if message:
            text_out = str(message).strip()
            if error_code:
                print(f"\n[Geno Error:{error_code}] {text_out}", flush=True)
            else:
                print(f"\n[Geno] {text_out}", flush=True)
            _speak_response(text_out)

    from llm_providers import resolve_llm_config_from_preferences

    effective_llm, provider_name = resolve_llm_config_from_preferences(config.llm)
    agent = GenoLangChainAgent(
        effective_llm,
        confirm_destructive=config.agent.confirm_destructive,
    )
    parser = LLMIntentParser(effective_llm, agent=agent)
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
    print(f"[Geno] {mode_label} started ({provider_name} · {effective_llm.model}). Type 'exit' to quit.")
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


def _run_config_cli(argv: list[str]) -> int:
    """Headless / server CLI for inspecting and editing all GENO settings & AI providers.

    Usage:
        geno config list
        geno config get <key>
        geno config set <key> <value>
        geno config providers
        geno config provider <provider_name> [--model <model_id>] [--api-key <key>]
        geno config reset-provider
    """
    import json
    from database.db_manager import DatabaseManager
    from database.user_preference import (
        SYSTEM_PREFERENCE_SPECS,
        UserPreferenceManager,
    )
    from llm_providers import (
        PROVIDERS,
        PROVIDER_BY_NAME,
        PROVIDER_NAMES,
        STT_PROVIDERS,
        STT_PROVIDER_BY_NAME,
        STT_PROVIDER_NAMES,
    )
    from paths import apply_launch_at_startup

    parser = argparse.ArgumentParser(
        prog="geno config",
        description="Manage GENO system settings and AI providers from the terminal (headless/server friendly)",
    )
    sub = parser.add_subparsers(dest="action")

    sub.add_parser("list", help="List all GENO system settings and current values")

    p_get = sub.add_parser("get", help="Get the value of a setting")
    p_get.add_argument("key", help="Setting key (e.g. volume, speaking_speed, voice_style, wake_word)")

    p_set = sub.add_parser("set", help="Set and validate a system setting (live-reloads running daemon)")
    p_set.add_argument("key", help="Setting key")
    p_set.add_argument("value", help="New value (validated against system constraints)")

    sub.add_parser("providers", help="List all supported OpenAI-compatible AI providers and models")

    p_prov = sub.add_parser("provider", help="Configure and activate an AI provider (hot-swaps running daemon)")
    p_prov.add_argument("name", help=f"Provider name: {', '.join(PROVIDER_NAMES)}")
    p_prov.add_argument("--model", default="", help="Model ID (defaults to provider's primary model)")
    p_prov.add_argument("--api-key", dest="api_key", default="", help="API key for this provider")

    sub.add_parser("stt-providers", help="List all supported Cloud Speech-to-Text providers and models")

    p_stt = sub.add_parser("stt-provider", help="Configure Cloud Speech-to-Text provider, model, and API key")
    p_stt.add_argument("name", help=f"STT provider name: {', '.join(STT_PROVIDER_NAMES)}")
    p_stt.add_argument("--model", default="", help="STT model ID (defaults to provider's recommended model)")
    p_stt.add_argument("--api-key", dest="api_key", default="", help="API key for this STT provider")

    sub.add_parser("reset-provider", help="Clear saved DB provider override and fall back to .env")
    sub.add_parser("local-status", help="Show offline Whisper & local Ollama LLM status")
    sub.add_parser("install-whisper", help="Download or resume offline Faster-Whisper turbo voice model")
    p_inst_llm = sub.add_parser("install-local-llm", help="Install/start Ollama and download the best (or specified) local LLM")
    p_inst_llm.add_argument("--model", default="", help="Optional specific Ollama model tag (e.g. qwen3:4b, llama3.2:3b)")

    p_login = sub.add_parser("login", help="Sign in to a GENO account (email + password)")
    p_login.add_argument("--email", required=True, help="Account email")
    p_login.add_argument("--password", default="", help="Account password (prompts securely if omitted)")

    p_signup = sub.add_parser("signup", help="Create a new GENO account (email + password)")
    p_signup.add_argument("--fname", required=True, help="First name")
    p_signup.add_argument("--lname", default="", help="Last name")
    p_signup.add_argument("--email", required=True, help="Account email")
    p_signup.add_argument("--password", default="", help="Account password (prompts securely if omitted)")

    p_glogin = sub.add_parser("login-google", help="Sign in or sign up with Google (OAuth Loopback + PKCE)")
    p_glogin.add_argument("--no-browser", action="store_true", help="Print the auth URL instead of opening a browser")

    sub.add_parser("logout", help="Sign out of the active GENO account")
    sub.add_parser("whoami", help="Show currently signed-in GENO account")

    p_upg = sub.add_parser("upgrade", help="Upgrade to GENO Echo via Fawaterak checkout")
    p_upg.add_argument("--no-browser", action="store_true", help="Print the checkout URL instead of opening a browser")

    p_vpay = sub.add_parser("verify-payment", help="Verify a Fawaterak invoice ID and activate GENO Echo if paid")
    p_vpay.add_argument("invoice_id", help="Fawaterak invoice ID returned during checkout")

    sub.add_parser("sync-url", help="Fetch the latest GAS production_url and update local database if changed")

    p_deps = sub.add_parser("check-deps", help="Check optional Linux helper tools and optionally install missing ones")
    p_deps.add_argument("--install", action="store_true", help="Install missing system tools via sudo/pkexec")

    p_am = sub.add_parser("agent-mode", help="Get or set agent orchestration mode (solo | team)")
    p_am.add_argument("mode", nargs="?", choices=["solo", "team"], help="solo (single agent) or team (LangGraph Parent 120B + 20B sub-agents)")

    args = parser.parse_args(argv)
    if not args.action:
        parser.print_help()
        return 0

    if args.action == "providers":
        print("Supported OpenAI-Compatible AI Providers:")
        for idx, spec in enumerate(PROVIDERS, start=1):
            print(f"  {idx}. {spec.name}")
            print(f"     Base URL      : {spec.base_url}")
            print(f"     Default Model : {spec.default_model}")
        return 0

    if args.action == "stt-providers":
        print("Supported Cloud Speech-to-Text Providers:")
        for idx, spec in enumerate(STT_PROVIDERS, start=1):
            print(f"  {idx}. {spec.name}")
            print(f"     Endpoint      : {spec.base_url}")
            print(f"     Default Model : {spec.default_model}")
        return 0

    if not DatabaseManager.is_connected():
        DatabaseManager.connect()

    try:
        if args.action == "list":
            from secrets_store import KEYRING_SENTINEL, get_provider_api_key

            settings = UserPreferenceManager.get_all_system_settings()
            sel_prov = str(settings.get("selected_provider") or "Groq")
            for key, spec in SYSTEM_PREFERENCE_SPECS.items():
                if key in ("provider_configs", "stt_provider_configs"):
                    continue
                val = settings.get(key)
                if key == "llm_api_key":
                    if val == KEYRING_SENTINEL:
                        kr_val = get_provider_api_key(sel_prov)
                        val_disp = (
                            f"saved (****{kr_val[-4:]})" if len(kr_val) >= 4 else "saved"
                        )
                    elif val:
                        val_disp = "*" * 8 + str(val)[-4:]
                    else:
                        val_disp = "(using .env)"
                elif key == "stt_api_key":
                    from secrets_store import get_stt_api_key

                    sel_stt = str(settings.get("stt_provider") or "Groq")
                    if val == KEYRING_SENTINEL:
                        kr_val = get_stt_api_key(sel_stt)
                        val_disp = f"saved (****{kr_val[-4:]})" if len(kr_val) >= 4 else "saved"
                    elif val:
                        val_disp = "*" * 8 + str(val)[-4:]
                    else:
                        val_disp = "(not set)"
                elif key == "mcp_api_key":
                    val_disp = "saved" if val == KEYRING_SENTINEL else "(configured)"
                else:
                    val_disp = val
                constraint = ""
                if spec.kind == "int_range":
                    constraint = f" [{spec.min_value}..{spec.max_value}]"
                elif spec.kind == "bool":
                    constraint = " [true|false]"
                elif spec.kind == "enum" and spec.choices:
                    constraint = f" [{'|'.join(spec.choices)}]"
                print(f"  {key:<24} = {val_disp!r}{constraint}")
            return 0

        if args.action == "get":
            from secrets_store import KEYRING_SENTINEL, get_provider_api_key

            val = UserPreferenceManager.get_value(args.key)
            if val is None:
                print(f"Setting '{args.key}' is not set.")
                return 1
            if args.key == "llm_api_key":
                if val == KEYRING_SENTINEL:
                    sel_prov = UserPreferenceManager.get_value("selected_provider", "Groq") or "Groq"
                    kr_val = get_provider_api_key(sel_prov)
                    print(f"saved (****{kr_val[-4:]})" if len(kr_val) >= 4 else "saved")
                elif val:
                    print("*" * 8 + val[-4:])
                else:
                    print("(using .env)")
            else:
                print(val)
            return 0

        if args.action == "set":
            if args.key in ("llm_api_key", "stt_api_key", "mcp_api_key"):
                print(
                    "Use `geno config provider` or `geno config stt-provider` to save API keys securely.",
                    file=sys.stderr,
                )
                return 1
            if args.key == "process_offline" and str(args.value).strip().lower() in ("true", "1", "yes", "on"):
                from local_models import is_whisper_turbo_installed

                if not is_whisper_turbo_installed():
                    print(
                        "Error: Offline voice model (Whisper Turbo) is not downloaded yet. "
                        "Run `geno config install-whisper` first.",
                        file=sys.stderr,
                    )
                    return 1
            if args.key == "ai_mode" and str(args.value).strip().lower() == "local":
                from local_models import get_local_llm_status

                lstat = get_local_llm_status()
                if not lstat["can_use_local"]:
                    print(
                        "Error: Local mode requires Ollama installed with at least one downloaded model. "
                        "Run `geno config install-local-llm` first.",
                        file=sys.stderr,
                    )
                    return 1
            try:
                rec = UserPreferenceManager.update_preference(args.key, args.value)
            except (ValueError, PermissionError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 1
            if rec is None:
                print(f"Unknown preference key '{args.key}'. Use 'geno config list' to see system keys.", file=sys.stderr)
                return 1
            ckey = rec["key"]
            cval = rec["value"]
            if ckey == "launch_at_startup":
                apply_launch_at_startup(cval == "true", app_python=sys.executable)
            reload_payload = {ckey: cval}
            if ckey in ("ai_mode", "selected_provider", "llm_model", "llm_base_url", "plan"):
                reload_payload["llm_reconfigure"] = True
            GenoIPCClient().reload_settings(reload_payload)
            print(f"Updated {ckey} = {cval}")
            return 0

        if args.action == "provider":
            from secrets_store import (
                KEYRING_SENTINEL,
                get_provider_api_key,
                scrub_provider_configs_dict,
                set_provider_api_key,
            )

            # Case-insensitive match on provider name
            lower_map = {p.lower(): p for p in PROVIDER_NAMES}
            matched_name = lower_map.get(args.name.strip().lower())
            if not matched_name:
                print(
                    f"Unknown provider '{args.name}'. Available: {', '.join(PROVIDER_NAMES)}",
                    file=sys.stderr,
                )
                return 1
            spec = PROVIDER_BY_NAME[matched_name]
            model_id = (args.model or spec.default_model).strip()

            raw_map = UserPreferenceManager.get_value("provider_configs", "{}") or "{}"
            try:
                cfg_map = json.loads(raw_map)
                if not isinstance(cfg_map, dict):
                    cfg_map = {}
            except Exception:
                cfg_map = {}

            clean_new_key = (args.api_key or "").strip()
            if clean_new_key:
                try:
                    set_provider_api_key(spec.name, clean_new_key)
                except Exception as exc:
                    print(f"Could not save API key securely: {exc}", file=sys.stderr)
                    return 1
                has_key = True
            else:
                has_key = bool(get_provider_api_key(spec.name))

            cfg_map[spec.name] = {
                "model_name": model_id,
                "base_url": spec.base_url,
            }
            UserPreferenceManager.update_preference("ai_mode", "provider")
            UserPreferenceManager.update_preference("selected_provider", spec.name)
            UserPreferenceManager.update_preference("llm_model", model_id)
            UserPreferenceManager.update_preference("llm_base_url", spec.base_url)
            UserPreferenceManager.update_preference(
                "llm_api_key", KEYRING_SENTINEL if has_key else ""
            )
            UserPreferenceManager.update_preference(
                "provider_configs",
                json.dumps(scrub_provider_configs_dict(cfg_map), ensure_ascii=False),
            )
            GenoIPCClient().reload_settings(
                {
                    "ai_mode": "provider",
                    "llm_reconfigure": True,
                    "selected_provider": spec.name,
                    "llm_model": model_id,
                }
            )
            key_note = "saved" if has_key else "empty (will fall back to .env)"
            print(f"Active AI provider set to: {spec.name} | model={model_id} | api_key={key_note}")
            return 0

        if args.action == "stt-provider":
            from secrets_store import (
                KEYRING_SENTINEL,
                get_stt_api_key,
                scrub_provider_configs_dict,
                set_stt_api_key,
            )

            lower_map = {p.lower(): p for p in STT_PROVIDER_NAMES}
            matched_name = lower_map.get(args.name.strip().lower())
            if not matched_name:
                print(
                    f"Unknown STT provider '{args.name}'. Available: {', '.join(STT_PROVIDER_NAMES)}",
                    file=sys.stderr,
                )
                return 1
            spec = STT_PROVIDER_BY_NAME[matched_name]
            model_id = (args.model or spec.default_model).strip()

            raw_map = UserPreferenceManager.get_value("stt_provider_configs", "{}") or "{}"
            try:
                cfg_map = json.loads(raw_map)
                if not isinstance(cfg_map, dict):
                    cfg_map = {}
            except Exception:
                cfg_map = {}

            clean_new_key = (args.api_key or "").strip()
            if clean_new_key:
                try:
                    set_stt_api_key(spec.name, clean_new_key)
                except Exception as exc:
                    print(f"Could not save STT API key securely: {exc}", file=sys.stderr)
                    return 1
                has_key = True
            else:
                has_key = bool(get_stt_api_key(spec.name))

            cfg_map[spec.name] = {
                "model_name": model_id,
                "base_url": spec.base_url,
            }
            UserPreferenceManager.update_preference("stt_provider", spec.name)
            UserPreferenceManager.update_preference("stt_model", model_id)
            UserPreferenceManager.update_preference(
                "stt_api_key", KEYRING_SENTINEL if has_key else ""
            )
            UserPreferenceManager.update_preference(
                "stt_provider_configs",
                json.dumps(scrub_provider_configs_dict(cfg_map), ensure_ascii=False),
            )
            GenoIPCClient().reload_settings(
                {
                    "stt_provider": spec.name,
                    "stt_model": model_id,
                }
            )
            key_note = "saved" if has_key else "empty"
            print(f"Active Cloud STT provider set to: {spec.name} | model={model_id} | api_key={key_note}")
            return 0

        if args.action == "reset-provider":
            UserPreferenceManager.update_preference("llm_api_key", "")
            GenoIPCClient().reload_settings({"llm_reconfigure": True})
            print("Cleared saved provider override — GENO will now use .env / environment variables.")
            return 0

        if args.action == "local-status":
            from local_models import get_full_local_status

            info = get_full_local_status()
            print("GENO Local Models Status:")
            print(f"  Offline Voice (Whisper turbo) : {'Installed' if info['whisper_installed'] else 'Not installed'}")
            w_dl = info.get("whisper_download") or {}
            if not info["whisper_installed"] and w_dl.get("status") == "interrupted":
                print(f"    -> Download interrupted at {w_dl.get('percent', 0)}% (run `geno config install-whisper` to resume)")
            print(f"  Ollama installed              : {'Yes' if info['ollama_installed'] else 'No'}")
            print(f"  Ollama running                : {'Yes' if info['ollama_running'] else 'No'}")
            models_list = info.get("installed_models") or []
            print(f"  Downloaded Ollama models      : {', '.join(models_list) if models_list else 'None'}")
            print(f"  Active local LLM model        : {info.get('active_model') or '(none)'}")
            print(f"  Local mode ready (`use`)      : {'Yes' if info['can_use_local'] else 'No'}")
            l_dl = info.get("download") or {}
            if not info["can_use_local"] and l_dl.get("status") == "interrupted":
                print(f"    -> LLM download interrupted at {l_dl.get('percent', 0)}% (run `geno config install-local-llm` to resume)")
            return 0

        if args.action == "install-whisper":
            from local_models import download_whisper_turbo

            def _cb(pct, msg, _c, _t):
                print(f"\r  [{pct:5.1f}%] {msg[:76]:<76}", end="", flush=True)

            res = download_whisper_turbo(progress_callback=_cb)
            print()
            if res.get("success"):
                GenoIPCClient().reload_settings({"whisper_offline_installed": True})
                print("Offline Whisper Turbo voice model is ready. Enable with: geno config set process_offline true")
                return 0
            print(f"Whisper download failed: {res.get('error')}", file=sys.stderr)
            return 1

        if args.action == "install-local-llm":
            from local_models import download_best_local_llm

            def _cb(pct, msg, _c, _t):
                print(f"\r  [{pct:5.1f}%] {msg[:76]:<76}", end="", flush=True)

            res = download_best_local_llm(
                progress_callback=_cb,
                auto_install_ollama=True,
                target_model=(args.model or "").strip() or None,
            )
            print()
            if res.get("success"):
                sel = res.get("selected_model") or ""
                GenoIPCClient().reload_settings(
                    {"local_models_installed": True, "local_llm_model": sel, "llm_reconfigure": True}
                )
                print(f"Local LLM ready ({sel}). Activate with: geno config set ai_mode local")
                return 0
            print(f"Local LLM setup failed: {res.get('error')}", file=sys.stderr)
            return 1

        if args.action == "login":
            import getpass
            from backend_client import signin_user

            pwd = args.password or getpass.getpass("Password: ")
            ok, user, err = signin_user(args.email, pwd)
            if not ok:
                print(f"Login failed: {err}", file=sys.stderr)
                return 1
            print(f"Signed in as {user['display_name']} ({user['email']})")
            return 0

        if args.action == "signup":
            import getpass
            from backend_client import signup_user

            pwd = args.password or getpass.getpass("Password: ")
            ok, user, err = signup_user(args.fname, args.lname, args.email, pwd)
            if not ok:
                print(f"Signup failed: {err}", file=sys.stderr)
                return 1
            print(f"Account created and signed in as {user['display_name']} ({user['email']})")
            return 0

        if args.action == "login-google":
            from backend_client import authenticate_with_google

            def _print_url(u: str) -> None:
                print("Open this URL in your browser to sign in with Google:\n" + u, flush=True)

            ok, user, err = authenticate_with_google(
                open_browser=not args.no_browser,
                on_auth_url=_print_url,
            )
            if not ok:
                print(f"Google sign-in failed: {err}", file=sys.stderr)
                return 1
            print(f"Signed in with Google as {user['display_name']} ({user['email']})")
            return 0

        if args.action == "logout":
            from backend_client import clear_auth_session

            clear_auth_session()
            print("Signed out.")
            return 0

        if args.action == "whoami":
            from backend_client import get_auth_session

            sess = get_auth_session()
            if not sess:
                print("Not signed in.")
                return 0
            print(f"{sess['display_name']} <{sess['email']}>")
            return 0

        if args.action == "upgrade":
            from backend_client import run_fawaterak_checkout_flow

            def _print_checkout(url: str, inv_id: str) -> None:
                print(f"Fawaterak Checkout (Invoice #{inv_id}):\n{url}", flush=True)

            def _print_status(msg: str) -> None:
                print(f"  {msg}", flush=True)

            ok, info, err = run_fawaterak_checkout_flow(
                plan_name="echo",
                open_browser=not args.no_browser,
                on_checkout_url=_print_checkout,
                on_status=_print_status,
            )
            if not ok:
                print(f"Upgrade failed: {err}", file=sys.stderr)
                return 1
            print(f"GENO Echo activated! (Invoice #{info.get('invoice_id', '')})")
            return 0

        if args.action == "verify-payment":
            from backend_client import verify_fawaterak_payment

            ok, info, err = verify_fawaterak_payment(args.invoice_id)
            if not ok:
                print(f"Verification failed: {err}", file=sys.stderr)
                return 1
            if info.get("paid"):
                print(f"Payment verified (Invoice #{info['invoice_id']}) — GENO Echo is now active.")
                return 0
            print(f"Invoice #{info['invoice_id']} status: {info.get('status', 'pending')} (not paid yet).")
            raw_resp = info.get("raw")
            if raw_resp:
                print("Backend response:", json.dumps(raw_resp, ensure_ascii=False))
            return 1

        if args.action == "sync-url":
            from backend_client import sync_backend_production_url

            ok, active_url, changed = sync_backend_production_url()
            if not ok:
                if active_url:
                    print(f"Could not reach GAS server. Keeping current URL: {active_url}", file=sys.stderr)
                else:
                    print(
                        "No backend URL configured. Set DEFAULT_BACKEND_URL in src/backend_client.py "
                        "or run `geno config set backend_url <URL>`.",
                        file=sys.stderr,
                    )
                return 1
            if changed:
                print(f"Backend URL updated to: {active_url}")
            else:
                print(f"Backend URL is already up to date: {active_url}")
            return 0

        if args.action == "check-deps":
            from system_deps import get_system_deps_status, install_missing_system_deps

            st = get_system_deps_status()
            for item in st["installed"]:
                print(f"  [OK]      {item['label']:<18} — {item['feature']}")
            for item in st["missing"]:
                print(f"  [MISSING] {item['label']:<18} — {item['feature']} ({item['packages']})")
            if not st["missing"]:
                print("All Linux system tools are installed.")
                return 0
            if args.install:
                ok, msg = install_missing_system_deps(use_pkexec=False)
                print(msg, file=sys.stdout if ok else sys.stderr)
                return 0 if ok else 1
            print("\nRun `geno config check-deps --install` to install missing tools.")
            return 1

        if args.action == "agent-mode":
            if not args.mode:
                cur = (UserPreferenceManager.get_value("agent_mode", "solo") or "solo").strip().lower()
                desc = "Agent Team (Auto: 120B Parent + 20B Specialists)" if cur == "team" else "Solo Agent"
                print(f"Agent mode: {cur} — {desc}")
                return 0
            UserPreferenceManager.set_preference("agent_mode", args.mode)
            try:
                from ipc import GenoIPCClient

                GenoIPCClient().reload_settings({"agent_mode": args.mode})
            except Exception:
                pass
            desc = "Agent Team (Auto: 120B Parent + 20B Specialists)" if args.mode == "team" else "Solo Agent"
            print(f"Updated agent mode -> {args.mode} ({desc})")
            return 0
    finally:
        if DatabaseManager.is_connected():
            DatabaseManager.close()

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "config":
        return _run_config_cli(raw_argv[1:])

    arg_parser = argparse.ArgumentParser(
        description="GENO — Bilingual AI Desktop Voice Assistant",
        epilog="Headless settings CLI: run `geno config --help` to manage settings & AI providers without a GUI.",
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
        "--stop",
        dest="stop_daemon",
        action="store_true",
        help="Stop the running Background Services Process cleanly (with fallback kill if unresponsive)",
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
        import signal as _sig
        from paths import get_daemon_pid_path, get_ipc_socket_path

        stopped_any = False
        client = GenoIPCClient()
        reply = client.shutdown_daemon(timeout=1.5)
        if reply and reply.get("ok"):
            stopped_any = True

        # Wait up to 2.5s for graceful exit, then verify PID file + lingering daemon/tray processes
        pid_path = get_daemon_pid_path()
        sock_path = get_ipc_socket_path()
        deadline = time.monotonic() + (2.5 if stopped_any else 0.0)
        while time.monotonic() < deadline:
            if not client.is_daemon_running(timeout=0.15) and not pid_path.exists():
                break
            time.sleep(0.15)

        target_pids: set[int] = set()
        if pid_path.is_file():
            try:
                pid_val = int(pid_path.read_text(encoding="utf-8").strip())
                if pid_val > 1 and pid_val != os.getpid():
                    target_pids.add(pid_val)
            except Exception:
                pass

        try:
            import psutil

            my_uid = os.getuid() if hasattr(os, "getuid") else None
            for proc in psutil.process_iter(["pid", "uids", "cmdline"]):
                try:
                    pid = int(proc.info["pid"])
                    if pid == os.getpid():
                        continue
                    if my_uid is not None and proc.info.get("uids") and proc.info["uids"].real != my_uid:
                        continue
                    cmd = " ".join(proc.info.get("cmdline") or [])
                    if (
                        "src/daemon.py" in cmd
                        or "geno-daemon" in cmd
                        or ("main.py" in cmd and "--daemon" in cmd)
                        or "src/gui/tray.py" in cmd
                    ):
                        target_pids.add(pid)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except Exception:
            pass

        if target_pids:
            stopped_any = True
            for pid in list(target_pids):
                try:
                    os.kill(pid, _sig.SIGTERM)
                except OSError:
                    target_pids.discard(pid)
            term_deadline = time.monotonic() + 1.5
            while target_pids and time.monotonic() < term_deadline:
                for pid in list(target_pids):
                    try:
                        os.kill(pid, 0)
                    except OSError:
                        target_pids.discard(pid)
                if target_pids:
                    time.sleep(0.1)
            for pid in list(target_pids):
                try:
                    os.kill(pid, _sig.SIGKILL)
                except OSError:
                    pass

        for stale in (pid_path, sock_path):
            try:
                if stale.exists():
                    stale.unlink()
            except OSError:
                pass

        if stopped_any:
            print("GENO Background Service stopped.")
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
    # Keep XDG autostart / systemd unit synced with saved `launch_at_startup` preference
    # (e.g. if the user enabled startup earlier or upgraded from dev/AppImage to .deb).
    def _sync_startup_bg():
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager
            from paths import apply_launch_at_startup

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            if UserPreferenceManager.get_system_setting("launch_at_startup"):
                apply_launch_at_startup(True, app_python=sys.executable)
        except Exception:
            pass

    import threading as _th
    _th.Thread(target=_sync_startup_bg, name="geno-sync-startup", daemon=True).start()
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
