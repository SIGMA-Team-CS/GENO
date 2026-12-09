import json
import math
import os
import platform
import sys
import threading
import time
import tkinter as tk
from collections import deque
from typing import Optional

import customtkinter as ctk
from PIL import Image, ImageTk

# ضمان إيجاد upgrade_page.py والصور حتى لو تم عمل import من صفحة Home في فولدر أعلى
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)

try:
    from upgrade_page import UpgradePage
except ImportError as e:
    UpgradePage = None
    print(f"[GENO Warning] تعذر استيراد upgrade_page.py: {e}")

# ==============================================================================
#  PALETTE & DESIGN TOKENS
# ==============================================================================
BG_MAIN         = "#0B0B0D"
BG_CARD         = "#141416"
BG_CARD_ACTIVE  = "#1B1011"
BG_INPUT        = "#101012"
BG_DROPDOWN     = "#17171A"

BORDER_SUBTLE   = "#26262A"
BORDER_INPUT    = "#2A2A2F"
BORDER_ACTIVE   = "#FF5252"

ACCENT_RED      = "#FF5252"
ACCENT_RED_HOV  = "#FF6B6B"
ACCENT_RED_DIM  = "#783132"
ACCENT_RED_BG   = "#2B1415"

TEXT_PRIMARY    = "#F5F5F7"
TEXT_SECONDARY  = "#8E8E93"
TEXT_DARK       = "#0D0D0D"
TEXT_GREEN      = "#5CE08B"

FONT_FAMILY     = "Segoe UI" if platform.system() == "Windows" else "Noto Sans"
FONT_MONO       = "Consolas" if platform.system() == "Windows" else "DejaVu Sans Mono"

from llm_providers import (
    PROVIDERS,
    PROVIDER_BY_NAME,
    PROVIDER_NAMES,
    STT_PROVIDERS,
    STT_PROVIDER_BY_NAME,
    STT_PROVIDER_NAMES,
    get_provider,
    get_stt_provider,
)

AI_PROVIDER_DEFAULTS = {p.name: p.default_model for p in PROVIDERS}

# Voice tone presets: clicking Calm / Clear / Warm updates tone + recommended speed & volume
VOICE_STYLE_PRESETS = {
    "Calm": {"speaking_speed": 45, "volume": 70},
    "Clear": {"speaking_speed": 60, "volume": 85},
    "Warm": {"speaking_speed": 50, "volume": 75},
}


# ==============================================================================
#  BACKEND INTEGRATION LAYER (TEAM HOOKS: DB / LINUX / AI / VOICE)
# ==============================================================================
class GenoBackend:
    """
    طبقة الربط بين صفحة الإعدادات وجدول `preferences` في SQLite و الـ Background Daemon (IPC)
    وإعدادات تشغيل النظام (`Launch at startup`).
    """
    CONFIG_FILE = os.path.join(
        os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config"),
        "geno",
        "settings_state.json",
    )

    _DB_SYSTEM_KEYS = (
        "voice_style",
        "speaking_speed",
        "volume",
        "tts_provider",
        "tts_voice",
        "tts_fallback_to_edge",
        "wake_word",
        "speak_responses",
        "confirmation_sounds",
        "process_offline",
        "stt_mode",
        "stt_language",
        "whisper_offline_installed",
        "launch_at_startup",
        "agent_mode",
        "subagent_model",
        "ai_mode",
        "plan",
        "subscription_ends_at",
        "selected_provider",
        "llm_model",
        "llm_base_url",
        "llm_api_key",
        "provider_configs",
        "stt_provider",
        "stt_model",
        "stt_api_key",
        "stt_provider_configs",
        "local_models_installed",
        "local_llm_model",
        "mcp_base_url",
        "mcp_api_key",
    )

    def __init__(self):
        self._debounce_timers: dict[str, threading.Timer] = {}
        self._pending_debounced: dict[str, object] = {}
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()
        self.state = self.load_settings()

    def load_settings(self) -> dict:
        from secrets_store import (
            KEYRING_SENTINEL,
            get_mcp_api_key,
            get_provider_api_key,
            get_stt_api_key,
            migrate_plaintext_keys_to_keyring,
        )

        # Move any legacy plaintext keys out of SQLite/JSON into OS Keyring automatically
        migrate_plaintext_keys_to_keyring(self.CONFIG_FILE)

        default_provider = PROVIDERS[0]
        default_stt_provider = STT_PROVIDERS[0]
        default_state = {
            "voice_style": "Calm",          # Calm | Clear | Warm
            "speaking_speed": 45,           # 0 - 100
            "volume": 70,                   # 0 - 100
            "tts_provider": "tiny_voca",    # tiny_voca (local) | edge (cloud fallback)
            "tts_voice": "arcs_male",       # arcs_male | arcs_female (Tiny-Voca voices)
            "tts_fallback_to_edge": True,   # Fall back to Edge TTS on Tiny-Voca failure
            "wake_word": True,              # True: require "GENO", False: record directly on speech
            "speak_responses": True,        # Enable/disable TTS playback
            "confirmation_sounds": True,    # Start/stop listening chimes
            "process_offline": False,
            "stt_mode": "subscription",     # subscription (Membership) | cloud | local
            "stt_language": "auto",         # auto | en | ar
            "whisper_offline_installed": False,
            "launch_at_startup": False,     # Auto-start GENO on boot/login
            "agent_mode": "solo",           # solo | team (LangGraph Parent 120B + 20B sub-agents)
            "subagent_model": "",           # Optional override (defaults to openai/gpt-oss-20b on Groq)
            "ai_mode": "subscription",      # subscription (Membership) | provider | local
            "plan": "free_plan",            # free_plan | echo_plan
            "subscription_ends_at": "",
            "selected_provider": default_provider.name,
            "llm_model": default_provider.default_model,
            "llm_base_url": default_provider.base_url,
            "llm_api_key": "",
            "provider_configs": {
                p.name: {"model_name": p.default_model, "api_key": "", "base_url": p.base_url}
                for p in PROVIDERS
            },
            "stt_provider": default_stt_provider.name,
            "stt_model": default_stt_provider.default_model,
            "stt_api_key": "",
            "stt_provider_configs": {
                p.name: {"model_name": p.default_model, "api_key": "", "base_url": p.base_url}
                for p in STT_PROVIDERS
            },
            "local_models_installed": False,
            "local_llm_model": "",
            "ollama_installed": False,
            "installed_ollama_models": [],
            "can_use_local": False,
            "whisper_download": {},
            "llm_download": {},
            "mcp_base_url": "http://127.0.0.1:7421/mcp",
            "mcp_api_key": "geno_mcp_7f3a91c2d84e5b06",
        }

        # 1. Load optional non-secret JSON fallback
        if os.path.exists(self.CONFIG_FILE):
            try:
                with open(self.CONFIG_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                    if isinstance(saved, dict):
                        if "launch_at_login" in saved and "launch_at_startup" not in saved:
                            saved["launch_at_startup"] = saved.pop("launch_at_login")
                        if isinstance(saved.get("provider_configs"), dict):
                            for pname, pcfg in saved["provider_configs"].items():
                                if pname in PROVIDER_BY_NAME and isinstance(pcfg, dict):
                                    clean_pcfg = {k: v for k, v in pcfg.items() if k != "api_key"}
                                    default_state["provider_configs"][pname].update(clean_pcfg)
                        if isinstance(saved.get("stt_provider_configs"), dict):
                            for pname, pcfg in saved["stt_provider_configs"].items():
                                if pname in STT_PROVIDER_BY_NAME and isinstance(pcfg, dict):
                                    clean_pcfg = {k: v for k, v in pcfg.items() if k != "api_key"}
                                    default_state["stt_provider_configs"][pname].update(clean_pcfg)
                        for k, v in saved.items():
                            if k not in ("provider_configs", "stt_provider_configs", "llm_api_key", "stt_api_key", "mcp_api_key"):
                                default_state[k] = v
            except Exception:
                pass

        # 2. Override with canonical SQLite `preferences` table values
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            db_settings = UserPreferenceManager.get_all_system_settings()
            for k in self._DB_SYSTEM_KEYS:
                if k not in db_settings:
                    continue
                if k == "provider_configs":
                    try:
                        parsed_map = json.loads(str(db_settings[k] or "{}"))
                        if isinstance(parsed_map, dict):
                            for pname, pcfg in parsed_map.items():
                                if pname in PROVIDER_BY_NAME and isinstance(pcfg, dict):
                                    clean_pcfg = {pk: pv for pk, pv in pcfg.items() if pk != "api_key"}
                                    default_state["provider_configs"][pname].update(clean_pcfg)
                    except Exception:
                        pass
                elif k == "stt_provider_configs":
                    try:
                        parsed_map = json.loads(str(db_settings[k] or "{}"))
                        if isinstance(parsed_map, dict):
                            for pname, pcfg in parsed_map.items():
                                if pname in STT_PROVIDER_BY_NAME and isinstance(pcfg, dict):
                                    clean_pcfg = {pk: pv for pk, pv in pcfg.items() if pk != "api_key"}
                                    default_state["stt_provider_configs"][pname].update(clean_pcfg)
                    except Exception:
                        pass
                elif k in ("llm_api_key", "stt_api_key", "mcp_api_key"):
                    # Never trust plaintext from SQLite when Keyring sentinel is stored
                    val = str(db_settings[k] or "")
                    if val and val != KEYRING_SENTINEL:
                        default_state[k] = val
                else:
                    default_state[k] = db_settings[k]
        except Exception:
            pass

        # Mirror actual OS boot-service state if systemd/autostart is enabled
        try:
            from paths import is_launch_at_startup_enabled

            if is_launch_at_startup_enabled():
                default_state["launch_at_startup"] = True
        except Exception:
            pass

        if default_state.get("selected_provider") not in PROVIDER_BY_NAME:
            default_state["selected_provider"] = default_provider.name
        if default_state.get("stt_provider") not in STT_PROVIDER_BY_NAME:
            default_state["stt_provider"] = default_stt_provider.name
        raw_vs = str(default_state.get("voice_style") or "Calm").strip().title()
        default_state["voice_style"] = raw_vs if raw_vs in ("Calm", "Clear", "Warm") else "Calm"
        try:
            default_state["speaking_speed"] = max(0, min(100, int(round(float(default_state.get("speaking_speed", 45))))))
        except (TypeError, ValueError):
            default_state["speaking_speed"] = 45
        try:
            default_state["volume"] = max(0, min(100, int(round(float(default_state.get("volume", 70))))))
        except (TypeError, ValueError):
            default_state["volume"] = 70
        raw_tts_prov = str(default_state.get("tts_provider") or "tiny_voca").strip().lower()
        default_state["tts_provider"] = raw_tts_prov if raw_tts_prov in ("tiny_voca", "edge") else "tiny_voca"
        raw_tts_voice = str(default_state.get("tts_voice") or "arcs_male").strip()
        default_state["tts_voice"] = raw_tts_voice if raw_tts_voice in ("arcs_male", "arcs_female") else "arcs_male"
        default_state["tts_fallback_to_edge"] = bool(default_state.get("tts_fallback_to_edge", True))
        if default_state.get("ai_mode") not in ("provider", "subscription", "local"):
            default_state["ai_mode"] = "subscription"
        if default_state.get("stt_mode") not in ("subscription", "cloud", "local"):
            default_state["stt_mode"] = (
                "local"
                if (default_state.get("process_offline") and default_state.get("whisper_offline_installed"))
                else "subscription"
            )

        # 3. Hydrate API keys strictly from OS Keyring into in-memory state only
        for p in PROVIDERS:
            kr_key = get_provider_api_key(p.name)
            if kr_key:
                default_state["provider_configs"][p.name]["api_key"] = kr_key
        active_prov = default_state["selected_provider"]
        default_state["llm_api_key"] = default_state["provider_configs"][active_prov].get("api_key", "")

        for sp in STT_PROVIDERS:
            stt_kr = get_stt_api_key(sp.name, fallback_to_llm=True)
            if stt_kr:
                default_state["stt_provider_configs"][sp.name]["api_key"] = stt_kr
        active_stt = default_state["stt_provider"]
        default_state["stt_api_key"] = default_state["stt_provider_configs"][active_stt].get("api_key", "")

        mcp_kr = get_mcp_api_key()
        if mcp_kr:
            default_state["mcp_api_key"] = mcp_kr

        return default_state

    def _persist_json(self):
        """Write ONLY non-secret UI preferences to JSON (never API keys!)."""
        with self._io_lock:
            try:
                from secrets_store import scrub_provider_configs_dict

                os.makedirs(os.path.dirname(self.CONFIG_FILE), exist_ok=True)
                safe_state = {
                    k: v for k, v in dict(self.state).items()
                    if k not in ("llm_api_key", "stt_api_key", "mcp_api_key", "provider_configs", "stt_provider_configs")
                }
                safe_state["provider_configs"] = scrub_provider_configs_dict(
                    self.state.get("provider_configs", {})
                )
                safe_state["stt_provider_configs"] = scrub_provider_configs_dict(
                    self.state.get("stt_provider_configs", {})
                )
                tmp_path = f"{self.CONFIG_FILE}.tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(safe_state, f, indent=2)
                os.replace(tmp_path, self.CONFIG_FILE)
            except Exception:
                pass

    def _commit_settings_batch_worker(self, updates: dict) -> None:
        """Persist one or more validated system settings cleanly to SQLite, JSON, and daemon IPC."""
        if not updates:
            return
        with self._io_lock:
            try:
                from database.db_manager import DatabaseManager
                from database.user_preference import UserPreferenceManager

                if not DatabaseManager.is_connected():
                    DatabaseManager.connect()
                for key, value in updates.items():
                    UserPreferenceManager.update_preference(key, value)
                    if key == "plan":
                        plan_display = "Echo" if value == "echo_plan" else "Free"
                        UserPreferenceManager.update_preference("subscription_plan", plan_display)
            except Exception:
                pass

        if "launch_at_startup" in updates:
            try:
                from paths import apply_launch_at_startup
                apply_launch_at_startup(bool(updates["launch_at_startup"]), app_python=sys.executable)
            except Exception:
                pass

        try:
            from ipc import GenoIPCClient
            GenoIPCClient().reload_settings(dict(updates))
        except Exception:
            pass

        self._persist_json()

    def _commit_setting_worker(self, key: str, value) -> None:
        """Persist validated system setting to SQLite `preferences`, apply OS hook, and notify daemon."""
        with self._lock:
            self._pending_debounced.pop(key, None)
        self._commit_settings_batch_worker({key: value})

    def update_settings_batch(self, updates: dict, *, sync: bool = False) -> None:
        """Update and persist multiple related settings together (zero concurrent DB lock races)."""
        normalized: dict = {}
        for k, v in (updates or {}).items():
            ck = "launch_at_startup" if k == "launch_at_login" else k
            self.state[ck] = v
            normalized[ck] = v
        if not normalized:
            return
        with self._lock:
            for ck in normalized:
                old = self._debounce_timers.pop(ck, None)
                if old is not None:
                    old.cancel()
                self._pending_debounced.pop(ck, None)
        if sync:
            self._commit_settings_batch_worker(normalized)
        else:
            threading.Thread(
                target=self._commit_settings_batch_worker,
                args=(normalized,),
                name="geno-settings-batch",
                daemon=True,
            ).start()

    def flush_pending(self) -> None:
        """Synchronously commit any pending debounced slider values (e.g. on page close/exit)."""
        with self._lock:
            for t in self._debounce_timers.values():
                t.cancel()
            self._debounce_timers.clear()
            pending = dict(self._pending_debounced)
            self._pending_debounced.clear()
        if pending:
            self._commit_settings_batch_worker(pending)

    def update_setting(self, key: str, value, *, immediate: bool = False):
        if key == "launch_at_login":
            key = "launch_at_startup"
        self.state[key] = value

        # Debounce rapid slider drags so SQLite & IPC aren't flooded (flushed on mouse release & close)
        if key in ("speaking_speed", "volume") and not immediate:
            with self._lock:
                old = self._debounce_timers.get(key)
                if old is not None:
                    old.cancel()
                self._pending_debounced[key] = value
                t = threading.Timer(0.15, self._commit_setting_worker, args=(key, value))
                t.daemon = True
                self._debounce_timers[key] = t
                t.start()
        else:
            with self._lock:
                old = self._debounce_timers.pop(key, None)
                if old is not None:
                    old.cancel()
                self._pending_debounced.pop(key, None)
            threading.Thread(
                target=self._commit_setting_worker,
                args=(key, value),
                name=f"geno-setting-{key}",
                daemon=True,
            ).start()

    def set_ai_mode(self, mode: str):
        """Persist chosen AI execution mode (`provider` | `subscription` | `local`)."""
        clean = (mode or "provider").strip().lower()
        if clean not in ("provider", "subscription", "local"):
            return
        self.state["ai_mode"] = clean

        def _worker():
            try:
                from database.db_manager import DatabaseManager
                from database.user_preference import UserPreferenceManager

                if not DatabaseManager.is_connected():
                    DatabaseManager.connect()
                UserPreferenceManager.update_preference("ai_mode", clean)
            except Exception:
                pass
            try:
                from ipc import GenoIPCClient
                GenoIPCClient().reload_settings({"ai_mode": clean, "llm_reconfigure": True})
            except Exception:
                pass
            self._persist_json()

        threading.Thread(target=_worker, name="geno-set-ai-mode", daemon=True).start()

    def save_api_key(self, provider: str, model_name: str, api_key: str) -> tuple[bool, str]:
        """Store API key strictly in OS Keyring; store only non-secret provider metadata in SQLite."""
        from secrets_store import (
            KEYRING_SENTINEL,
            scrub_provider_configs_dict,
            set_provider_api_key,
        )

        spec = get_provider(provider)
        base_url = spec.base_url
        clean_model = (model_name or spec.default_model).strip()
        clean_key = (api_key or "").strip()

        # Store secret strictly in OS Keyring (never plaintext in SQLite or JSON)
        try:
            set_provider_api_key(spec.name, clean_key)
        except Exception as exc:
            return False, str(exc)

        if "provider_configs" not in self.state or not isinstance(self.state["provider_configs"], dict):
            self.state["provider_configs"] = {}
        self.state["ai_mode"] = "provider"
        self.state["selected_provider"] = spec.name
        self.state["llm_model"] = clean_model
        self.state["llm_base_url"] = base_url
        self.state["llm_api_key"] = clean_key
        self.state["provider_configs"][spec.name] = {
            "model_name": clean_model,
            "api_key": clean_key,
            "base_url": base_url,
        }

        safe_cfg_json = json.dumps(
            scrub_provider_configs_dict(self.state["provider_configs"]),
            ensure_ascii=False,
        )
        key_marker = KEYRING_SENTINEL if clean_key else ""

        def _worker():
            try:
                from database.db_manager import DatabaseManager
                from database.user_preference import UserPreferenceManager

                if not DatabaseManager.is_connected():
                    DatabaseManager.connect()
                UserPreferenceManager.update_preference("ai_mode", "provider")
                UserPreferenceManager.update_preference("selected_provider", spec.name)
                UserPreferenceManager.update_preference("llm_model", clean_model)
                UserPreferenceManager.update_preference("llm_base_url", base_url)
                UserPreferenceManager.update_preference("llm_api_key", key_marker)
                UserPreferenceManager.update_preference("provider_configs", safe_cfg_json)
            except Exception:
                pass
            try:
                from ipc import GenoIPCClient
                GenoIPCClient().reload_settings(
                    {
                        "ai_mode": "provider",
                        "llm_reconfigure": True,
                        "selected_provider": spec.name,
                        "llm_model": clean_model,
                    }
                )
            except Exception:
                pass
            self._persist_json()

        threading.Thread(target=_worker, name="geno-save-provider", daemon=True).start()
        return True, ""

    def save_stt_api_key(self, provider: str, model_name: str, api_key: str) -> tuple[bool, str]:
        """Store Cloud STT API key strictly in OS Keyring; store metadata in SQLite."""
        from secrets_store import (
            KEYRING_SENTINEL,
            scrub_provider_configs_dict,
            set_stt_api_key,
        )

        spec = get_stt_provider(provider)
        clean_model = (model_name or spec.default_model).strip()
        clean_key = (api_key or "").strip()

        try:
            set_stt_api_key(spec.name, clean_key)
        except Exception as exc:
            return False, str(exc)

        if "stt_provider_configs" not in self.state or not isinstance(self.state["stt_provider_configs"], dict):
            self.state["stt_provider_configs"] = {}
        self.state["stt_mode"] = "cloud"
        self.state["process_offline"] = False
        self.state["stt_provider"] = spec.name
        self.state["stt_model"] = clean_model
        self.state["stt_api_key"] = clean_key
        self.state["stt_provider_configs"][spec.name] = {
            "model_name": clean_model,
            "api_key": clean_key,
            "base_url": spec.base_url,
        }

        safe_cfg_json = json.dumps(
            scrub_provider_configs_dict(self.state["stt_provider_configs"]),
            ensure_ascii=False,
        )
        key_marker = KEYRING_SENTINEL if clean_key else ""

        def _worker():
            try:
                from database.db_manager import DatabaseManager
                from database.user_preference import UserPreferenceManager

                if not DatabaseManager.is_connected():
                    DatabaseManager.connect()
                UserPreferenceManager.update_preference("stt_mode", "cloud")
                UserPreferenceManager.update_preference("process_offline", False)
                UserPreferenceManager.update_preference("stt_provider", spec.name)
                UserPreferenceManager.update_preference("stt_model", clean_model)
                UserPreferenceManager.update_preference("stt_api_key", key_marker)
                UserPreferenceManager.update_preference("stt_provider_configs", safe_cfg_json)
            except Exception:
                pass
            try:
                from ipc import GenoIPCClient

                GenoIPCClient().reload_settings(
                    {
                        "stt_mode": "cloud",
                        "process_offline": False,
                        "stt_provider": spec.name,
                        "stt_model": clean_model,
                    }
                )
            except Exception:
                pass
            self._persist_json()

        threading.Thread(target=_worker, name="geno-save-stt-provider", daemon=True).start()
        return True, ""

    def set_plan(self, plan_id: str, ends_at: Optional[str] = None):
        self.state["plan"] = plan_id
        self.update_setting("plan", plan_id)
        if ends_at is not None:
            self.state["subscription_ends_at"] = str(ends_at)
            self.update_setting("subscription_ends_at", str(ends_at))
        elif plan_id != "echo_plan":
            self.state["subscription_ends_at"] = ""
            self.update_setting("subscription_ends_at", "")

    def refresh_local_status(self) -> dict:
        """Inspect real Whisper + Ollama local state on disk (safe to call off the GUI thread)."""
        from local_models import get_full_local_status

        prev_whisper = bool(self.state.get("whisper_offline_installed", False))
        prev_can_local = bool(self.state.get("can_use_local", False))
        prev_model = str(self.state.get("local_llm_model") or "")

        info = get_full_local_status()
        new_whisper = bool(info.get("whisper_installed", False))
        new_can_local = bool(info.get("can_use_local", False))
        new_model = str(info.get("active_model") or "")

        self.state["whisper_offline_installed"] = new_whisper
        self.state["ollama_installed"] = bool(info.get("ollama_installed", False))
        self.state["installed_ollama_models"] = list(info.get("installed_models") or [])
        self.state["can_use_local"] = new_can_local
        self.state["local_models_installed"] = new_can_local
        self.state["local_llm_model"] = new_model
        self.state["whisper_download"] = dict(info.get("whisper_download") or {})
        self.state["llm_download"] = dict(info.get("download") or {})

        changed_ipc: dict = {}
        # Never allow `process_offline` to stay ON if Whisper Turbo was deleted from disk
        if not new_whisper and self.state.get("process_offline"):
            self.state["process_offline"] = False
            changed_ipc["process_offline"] = False
            changed_ipc["whisper_offline_installed"] = False
        elif prev_whisper != new_whisper:
            changed_ipc["whisper_offline_installed"] = new_whisper

        # If Ollama or all local models were removed, sync daemon so preflight alerts accurately
        if prev_can_local != new_can_local or prev_model != new_model:
            changed_ipc["local_models_installed"] = new_can_local
            changed_ipc["local_llm_model"] = new_model
            changed_ipc["llm_reconfigure"] = True

        if changed_ipc:
            try:
                from ipc import GenoIPCClient
                GenoIPCClient().reload_settings(changed_ipc)
            except Exception:
                pass
            self._persist_json()

        return info

    def start_whisper_download(self, on_progress, on_complete, cancel_event=None):
        """Download or resume Faster-Whisper `turbo` (`device='cpu'`, `compute_type='int8'`)."""
        from local_models import download_whisper_turbo

        def worker():
            res = download_whisper_turbo(
                progress_callback=on_progress,
                cancel_event=cancel_event,
            )
            self.refresh_local_status()
            if res.get("success"):
                try:
                    from ipc import GenoIPCClient
                    GenoIPCClient().reload_settings({"whisper_offline_installed": True})
                except Exception:
                    pass
            on_complete(res)

        threading.Thread(target=worker, name="geno-dl-whisper", daemon=True).start()

    def start_local_llm_download(self, on_progress, on_complete, cancel_event=None, target_model=None):
        """Install/start Ollama if needed and pull+validate a local LLM."""
        from local_models import download_best_local_llm

        def worker():
            res = download_best_local_llm(
                progress_callback=on_progress,
                cancel_event=cancel_event,
                auto_install_ollama=True,
                target_model=target_model,
            )
            self.refresh_local_status()
            if res.get("success"):
                try:
                    from ipc import GenoIPCClient
                    GenoIPCClient().reload_settings(
                        {
                            "local_models_installed": True,
                            "local_llm_model": self.state.get("local_llm_model", ""),
                            "llm_reconfigure": True,
                        }
                    )
                except Exception:
                    pass
            on_complete(res)

        threading.Thread(target=worker, name="geno-dl-local-llm", daemon=True).start()

    def set_local_llm_model(self, model_name: str):
        clean = (model_name or "").strip()
        if not clean:
            return
        self.state["local_llm_model"] = clean

        def _worker():
            try:
                from database.db_manager import DatabaseManager
                from database.user_preference import UserPreferenceManager

                if not DatabaseManager.is_connected():
                    DatabaseManager.connect()
                UserPreferenceManager.update_preference("local_llm_model", clean)
            except Exception:
                pass
            try:
                from ipc import GenoIPCClient
                GenoIPCClient().reload_settings({"local_llm_model": clean, "llm_reconfigure": True})
            except Exception:
                pass

        threading.Thread(target=_worker, name="geno-set-local-model", daemon=True).start()


# ==============================================================================
#  HELPER: LOAD PULSING LOGO FRAMES (pic2a.png)
# ==============================================================================
def load_geno_logo_frames(path="pic2a", base_size=90, steps=20, min_scale=0.92, max_scale=1.07, master=None):
    """
    يحمّل pic2a.png من نفس فولدر الملف ويجهّز فريمات النبض مرة واحدة
    لأنيميشن ناعم بدون استهلاك CPU.
    """
    stem = os.path.splitext(path)[0]
    candidates = [
        f"{stem}.png", f"{stem}.PNG",
        path,
        f"{stem}.jpeg", f"{stem}.jpg", f"{stem}.JPEG", f"{stem}.JPG",
    ]

    img_path = None
    try:
        from paths import get_asset_path as _get_asset_path
    except Exception:
        _get_asset_path = None

    for name in candidates:
        if os.path.isabs(name):
            if os.path.exists(name):
                img_path = name
                break
            continue
        if _get_asset_path is not None:
            asset_cand = str(_get_asset_path(name))
            if os.path.exists(asset_cand):
                img_path = asset_cand
                break
        full = os.path.join(_CURRENT_DIR, name)
        if os.path.exists(full):
            img_path = full
            break

    if not img_path:
        print(f"[GENO Logo Error] لم يتم العثور على الصورة pic2a.png في: {_CURRENT_DIR}")
        return []

    try:
        resample = getattr(Image, "Resampling", Image).LANCZOS
        img = Image.open(img_path).convert("RGBA")
        bbox = img.getbbox()
        if bbox:
            img = img.crop(bbox)

        orig_w, orig_h = img.size
        scale_base = base_size / max(orig_w, orig_h)

        frames = []
        for i in range(steps):
            t = i / max(1, steps - 1)
            sc = min_scale + (max_scale - min_scale) * t
            nw = max(1, int(round(orig_w * scale_base * sc)))
            nh = max(1, int(round(orig_h * scale_base * sc)))
            resized = img.resize((nw, nh), resample)
            frames.append(ImageTk.PhotoImage(resized, master=master))
        return frames
    except Exception as e:
        print(f"[GENO Logo Error] فشل تحميل الصورة ({img_path}): {e}")
        return []


# ==============================================================================
#  CUSTOM WIDGET: SEGMENTED VOICE SELECTOR (Calm | Clear | Warm)
# ==============================================================================
class VoiceSegmentedControl(ctk.CTkFrame):
    def __init__(self, master, values, initial, command=None, **kwargs):
        super().__init__(
            master,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            corner_radius=10,
            **kwargs,
        )
        self.command = command
        self.selected = initial
        self.buttons = {}

        for idx, val in enumerate(values):
            self.grid_columnconfigure(idx, weight=1, uniform="voice_seg")
            btn = ctk.CTkButton(
                self,
                text=val,
                width=10,
                height=34,
                corner_radius=8,
                font=(FONT_FAMILY, 12, "bold"),
                command=lambda v=val: self.select(v),
            )
            btn.grid(row=0, column=idx, padx=3, pady=4, sticky="ew")
            self.buttons[val] = btn

        self._refresh_styles()

    def select(self, value, trigger=True):
        self.selected = value
        self._refresh_styles()
        if trigger and self.command and value is not None:
            self.command(value)

    def _refresh_styles(self):
        for val, btn in self.buttons.items():
            if val == self.selected:
                btn.configure(
                    fg_color=ACCENT_RED,
                    hover_color=ACCENT_RED_HOV,
                    text_color=TEXT_DARK,
                )
            else:
                btn.configure(
                    fg_color="transparent",
                    hover_color="#1D1D22",
                    text_color=TEXT_PRIMARY,
                )


# ==============================================================================
#  CUSTOM WIDGET: SLEEK DARK DROPDOWN MENU
# ==============================================================================
class ModernDropdown(ctk.CTkFrame):
    """Scrollable dark dropdown whose popup tracks its trigger button live during scroll/resize."""

    def __init__(self, master, root_window, options, initial, on_change=None, max_height=240, height=40, font_size=12, **kwargs):
        super().__init__(master, fg_color="transparent", **kwargs)
        self.root_window = root_window
        self.options = list(options)
        self.selected = initial
        self.on_change = on_change
        self.max_height = max_height
        self.popup = None
        self._popup_canvas = None
        self._popup_h = 0
        self._track_job = None
        self._global_bound = False

        self.trigger = ctk.CTkButton(
            self,
            text=f"  {self.selected}",
            anchor="w",
            width=10,
            height=height,
            corner_radius=10,
            fg_color=BG_INPUT,
            hover_color="#18181D",
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, font_size, "bold"),
            command=self.toggle_menu,
        )
        self.trigger.pack(fill="x")

        self.arrow_lbl = ctk.CTkLabel(
            self.trigger,
            text="▾",
            text_color=TEXT_SECONDARY,
            font=(FONT_FAMILY, 12),
            fg_color="transparent",
        )
        self.arrow_lbl.place(relx=0.94, rely=0.5, anchor="center")
        self.arrow_lbl.bind("<Button-1>", lambda _e: self.toggle_menu())

    def set_options(self, options, selected=None):
        self.options = list(options)
        if selected is not None:
            self.selected = selected
        elif self.options and self.selected not in self.options:
            self.selected = self.options[0]
        self.trigger.configure(text=f"  {self.selected}")
        self.close_menu()

    def toggle_menu(self):
        if self.popup and self.popup.winfo_exists():
            self.close_menu()
        else:
            self.open_menu()

    def _compute_popup_coords(self):
        rx = self.root_window.winfo_rootx()
        ry = self.root_window.winfo_rooty()
        rw = self.root_window.winfo_width()
        rh = self.root_window.winfo_height()

        tx = self.trigger.winfo_rootx() - rx
        ty = self.trigger.winfo_rooty() - ry
        tw = max(120, self.trigger.winfo_width())
        th = self.trigger.winfo_height()

        # Auto-close if trigger scrolled out of the visible window bounds
        if ty + th < 40 or ty > rh - 20 or not self.trigger.winfo_ismapped():
            return None

        # Open below the button when space permits, otherwise flip cleanly above
        space_below = rh - (ty + th + 10)
        if space_below >= min(self._popup_h, 140) or space_below >= ty:
            py = ty + th + 4
        else:
            py = max(8, ty - self._popup_h - 4)

        px = max(8, min(tx, max(8, rw - tw - 8)))
        return px, py, tw

    def _track_popup_position(self):
        if not self.popup or not self.popup.winfo_exists() or not self.winfo_exists():
            self._track_job = None
            return
        coords = self._compute_popup_coords()
        if coords is None:
            self.close_menu()
            return
        px, py, tw = coords
        try:
            self.popup.configure(width=tw)
            self.popup.place(x=px, y=py)
            self.popup.lift()
        except Exception:
            pass
        self._track_job = self.after(20, self._track_popup_position)

    def open_menu(self):
        self.close_menu()
        if not self.options:
            return
        self.root_window.update_idletasks()
        row_h = 34
        content_h = len(self.options) * (row_h + 2) + 12
        self._popup_h = min(self.max_height, content_h)
        coords = self._compute_popup_coords()
        if coords is None:
            return
        px, py, tw = coords

        self.popup = tk.Frame(
            self.root_window,
            width=tw,
            height=self._popup_h,
            bg=BG_DROPDOWN,
            highlightbackground="#383842",
            highlightcolor="#383842",
            highlightthickness=1,
            bd=0,
        )
        self.popup.pack_propagate(False)
        self.popup.place(x=px, y=py)
        self.popup.lift()

        canvas = tk.Canvas(
            self.popup,
            bg=BG_DROPDOWN,
            bd=0,
            highlightthickness=0,
        )
        self._popup_canvas = canvas
        inner = tk.Frame(canvas, bg=BG_DROPDOWN, bd=0, highlightthickness=0)
        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")

        if content_h > self.max_height:
            sb = ctk.CTkScrollbar(
                self.popup,
                orientation="vertical",
                command=canvas.yview,
                width=10,
                fg_color="transparent",
                button_color="#3A3A44",
                button_hover_color="#555562",
            )
            canvas.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y", padx=(0, 2), pady=4)

        canvas.pack(side="left", fill="both", expand=True, padx=4, pady=4)
        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(win_id, width=e.width))

        def _scroll_popup(ev):
            if not canvas.winfo_exists():
                return "break"
            if getattr(ev, "num", None) == 4:
                canvas.yview_scroll(-2, "units")
            elif getattr(ev, "num", None) == 5:
                canvas.yview_scroll(2, "units")
            elif getattr(ev, "delta", 0):
                canvas.yview_scroll(-2 if ev.delta > 0 else 2, "units")
            return "break"

        for opt in self.options:
            is_sel = opt == self.selected
            bg = ACCENT_RED_BG if is_sel else BG_DROPDOWN
            hov = "#2A1718" if is_sel else "#22222A"
            fg = ACCENT_RED if is_sel else TEXT_PRIMARY
            lbl = tk.Label(
                inner,
                text=f"  {opt}",
                anchor="w",
                bg=bg,
                fg=fg,
                font=(FONT_FAMILY, 10, "bold" if is_sel else "normal"),
                padx=8,
                pady=7,
                bd=0,
                highlightthickness=0,
                cursor="hand2",
            )
            lbl.pack(fill="x", padx=2, pady=1)
            lbl.bind("<Enter>", lambda _e, w=lbl, h=hov: w.configure(bg=h))
            lbl.bind("<Leave>", lambda _e, w=lbl, b=bg: w.configure(bg=b))
            lbl.bind("<Button-1>", lambda _e, o=opt: self._choose(o))
            lbl.bind("<Button-4>", _scroll_popup)
            lbl.bind("<Button-5>", _scroll_popup)
            lbl.bind("<MouseWheel>", _scroll_popup)

        canvas.bind("<Button-4>", _scroll_popup)
        canvas.bind("<Button-5>", _scroll_popup)
        canvas.bind("<MouseWheel>", _scroll_popup)

        if not self._global_bound:
            self.root_window.bind("<Button-1>", self._on_global_click, add="+")
            self._global_bound = True

        self._track_job = self.after(20, self._track_popup_position)

    def _on_global_click(self, event):
        if not self.winfo_exists():
            return
        if not self.popup or not self.popup.winfo_exists():
            return
        curr = event.widget
        while curr:
            if curr in (self.popup, self.trigger, self.arrow_lbl):
                return
            curr = getattr(curr, "master", None)
        self.close_menu()

    def _choose(self, option):
        self.selected = option
        self.trigger.configure(text=f"  {option}")
        self.close_menu()
        if self.on_change:
            self.on_change(option)

    def close_menu(self):
        if self._track_job is not None:
            try:
                self.after_cancel(self._track_job)
            except Exception:
                pass
            self._track_job = None
        if self.popup and self.popup.winfo_exists():
            self.popup.destroy()
        self.popup = None
        self._popup_canvas = None

    def destroy(self):
        self.close_menu()
        super().destroy()


# ==============================================================================
#  ANIMATED CANVAS: GENO PULSING ORB + ORBITING DOT + SIGNAL RAYS
# ==============================================================================
class GenoOrbCanvas(tk.Canvas):
    def __init__(self, master, plan_text="free_plan", on_click=None, logo_path="icons/logo.png"):
        super().__init__(
            master,
            width=236,
            height=312,
            bg=BG_MAIN,
            highlightthickness=0,
            bd=0,
        )
        self.plan_text = plan_text
        self.on_click = on_click
        self.expanded = False
        self.active_index = None
        self.angle = 2.6
        self.pulse_t = 0.0
        self.breathe_t = 0.0
        self.hovering = False
        self.paused = False
        self._alive = True
        self._anim_job = None

        self.cx, self.cy = 104, 156
        self.r_outer = 88
        self.r_inner = 78
        self.node_x = 224
        self.node_ys = [54, 156, 258]

        self.logo_frames = load_geno_logo_frames(
            logo_path, base_size=96, steps=20, min_scale=0.92, max_scale=1.07, master=self
        )

        self.bind("<Motion>", self._on_motion)
        self.bind("<Button-1>", self._on_click)
        self.bind("<Leave>", self._on_leave)

        self._animate()

    def set_plan_text(self, text: str):
        self.plan_text = text

    def set_state(self, expanded: bool, active_index=None):
        self.expanded = expanded
        self.active_index = active_index

    def set_paused(self, paused: bool):
        self.paused = paused

    def destroy(self):
        self._alive = False
        if self._anim_job:
            try:
                self.after_cancel(self._anim_job)
            except Exception:
                pass
        super().destroy()

    def _in_orb(self, x, y):
        return math.hypot(x - self.cx, y - self.cy) <= self.r_outer + 6

    def _on_motion(self, event):
        inside = self._in_orb(event.x, event.y)
        self.hovering = inside
        self.configure(cursor="hand2" if inside else "")

    def _on_leave(self, _event):
        self.hovering = False
        self.configure(cursor="")

    def _on_click(self, event):
        if self._in_orb(event.x, event.y) and self.on_click:
            self.on_click()

    def _draw_rounded_pill(self, x1, y1, x2, y2, r, fill, outline=""):
        pts = [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
        ]
        self.create_polygon(pts, smooth=True, fill=fill, outline=outline)

    def _draw_fallback_logo(self):
        cx, cy = self.cx, self.cy - 14
        self.create_arc(
            cx - 32, cy - 32, cx + 32, cy + 32,
            start=40, extent=290, style="arc", outline="#E0E0E5", width=11,
        )
        for dx, h in [(-14, 8), (-7, 16), (0, 24), (7, 16), (14, 8)]:
            self.create_line(
                cx + dx, cy - h // 2, cx + dx, cy + h // 2,
                fill=ACCENT_RED, width=3, capstyle=tk.ROUND,
            )

    def _animate(self):
        if not self._alive or not self.winfo_exists():
            return

        # إيقاف مؤقت تلقائي لو الصفحة مخفية في Home أو صفحة Upgrade مفتوحة
        if self.paused or not self.winfo_ismapped():
            self._anim_job = self.after(120, self._animate)
            return

        self.delete("all")
        cx, cy = self.cx, self.cy

        # 1) Soft Radial Glow Aura
        glow_layers = [
            (self.r_outer + 16, "#140809"),
            (self.r_outer + 9,  "#1A0A0B"),
            (self.r_outer + 2,  "#220C0D"),
            (self.r_inner,      "#17090A"),
        ]
        for rad, col in glow_layers:
            self.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill=col, outline="")

        ring_col = "#6E2A2B" if self.hovering else "#421B1C"
        self.create_oval(
            cx - self.r_inner, cy - self.r_inner,
            cx + self.r_inner, cy + self.r_inner,
            fill="#150809", outline=ring_col, width=1.4,
        )

        # 2) Outer Dashed Ring
        self.create_oval(
            cx - self.r_outer, cy - self.r_outer,
            cx + self.r_outer, cy + self.r_outer,
            outline="#6B2828", width=1.2, dash=(3, 4),
        )

        # 3) Animated Rays & 3 Target Node Circles
        ray_angles = [-0.52, 0.0, 0.52]
        for i, ny in enumerate(self.node_ys):
            ang = ray_angles[i]
            sx = cx + (self.r_outer + 3) * math.cos(ang)
            sy = cy + (self.r_outer + 3) * math.sin(ang)
            ex, ey = self.node_x - 8, ny

            is_active = self.expanded and (self.active_index == i)
            seg_len = 0.24 if self.expanded else 0.14
            t0 = (self.pulse_t + i * 0.22) % 1.0
            t1 = min(1.0, t0 + seg_len)

            px0 = sx + (ex - sx) * t0
            py0 = sy + (ey - sy) * t0
            px1 = sx + (ex - sx) * t1
            py1 = sy + (ey - sy) * t1

            ray_col = ACCENT_RED if is_active else ("#B84444" if self.expanded else "#6B2929")
            self.create_line(
                px0, py0, px1, py1,
                fill=ray_col, width=1.6 if is_active else 1.2, capstyle=tk.ROUND,
            )

            if self.expanded:
                ax = sx + (ex - sx) * 0.16
                ay = sy + (ey - sy) * 0.16
                self.create_line(sx, sy, ax, ay, fill="#D94B4B", width=1.4, capstyle=tk.ROUND)
                self.create_line(ex - 11, ey, ex, ey, fill=ACCENT_RED if is_active else "#8C3333", width=1.4)

            nr = 6
            if is_active:
                self.create_oval(
                    self.node_x - nr - 4, ny - nr - 4,
                    self.node_x + nr + 4, ny + nr + 4,
                    fill="#2D1212", outline="",
                )
            self.create_oval(
                self.node_x - nr, ny - nr,
                self.node_x + nr, ny + nr,
                fill=BG_MAIN,
                outline=ACCENT_RED if is_active else "#6E2A2A",
                width=1.6,
            )

        # 4) Center Pulsing GENO Logo
        breathe = 0.5 + 0.5 * math.sin(self.breathe_t)
        if self.logo_frames:
            glow_r = 38 + breathe * 11
            self.create_oval(
                cx - glow_r, (cy - 14) - glow_r,
                cx + glow_r, (cy - 14) + glow_r,
                fill="#220B0C", outline="",
            )
            idx = int(round(breathe * (len(self.logo_frames) - 1)))
            self.create_image(cx, cy - 14, image=self.logo_frames[idx])
        else:
            self._draw_fallback_logo()

        # 5) Plan Pill Badge inside Orb ("free_plan" / "echo_plan")
        self._draw_rounded_pill(cx - 46, cy + 43, cx + 46, cy + 65, 9, fill="#2A1213")
        self.create_text(
            cx, cy + 54,
            text=self.plan_text,
            fill="#FF5E5E",
            font=(FONT_MONO, 9, "bold"),
        )

        # 6) Glowing Orbiting Red Sphere
        ox = cx + self.r_outer * math.cos(self.angle)
        oy = cy + self.r_outer * math.sin(self.angle)
        self.create_oval(ox - 10, oy - 10, ox + 10, oy + 10, fill="#3D1415", outline="")
        self.create_oval(ox - 6,  oy - 6,  ox + 6,  oy + 6,  fill="#A83232", outline="")
        self.create_oval(ox - 3.5, oy - 3.5, ox + 3.5, oy + 3.5, fill="#FF6666", outline="")

        # Advance counters (20 FPS active / 12.5 FPS idle to keep XWayland & GNOME Shell light)
        dt_ms = 50 if (self.hovering or self.expanded) else 80
        scale = dt_ms / 25.0
        self.angle = (self.angle + 0.038 * scale) % (2 * math.pi)
        self.pulse_t = (self.pulse_t + 0.018 * scale) % 1.0
        self.breathe_t = (self.breathe_t + (0.11 if self.hovering else 0.065) * scale) % (2 * math.pi)

        self._anim_job = self.after(dt_ms, self._animate)


# ==============================================================================
#  ANIMATED CANVAS: GLOWING BEZIER CONNECTOR (CARD -> DETAIL PANEL)
# ==============================================================================
class BezierConnectorCanvas(tk.Canvas):
    def __init__(self, master):
        super().__init__(
            master,
            width=30,
            height=312,
            bg=BG_MAIN,
            highlightthickness=0,
            bd=0,
        )
        self.source_ys = [54, 156, 258]
        self.target_y = 156
        self.active_idx = None
        self.progress = 0.0
        self._job = None

    def connect(self, index):
        self.active_idx = index
        self.progress = 0.0
        if self._job:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
            self._job = None
        if index is None:
            self.delete("all")
            return
        self._step_draw()

    def _cubic_bezier(self, p0, p1, p2, p3, t):
        u = 1 - t
        x = (u**3) * p0[0] + 3 * (u**2) * t * p1[0] + 3 * u * (t**2) * p2[0] + (t**3) * p3[0]
        y = (u**3) * p0[1] + 3 * (u**2) * t * p1[1] + 3 * u * (t**2) * p2[1] + (t**3) * p3[1]
        return x, y

    def _step_draw(self):
        if not self.winfo_exists() or self.active_idx is None:
            return
        self.delete("all")
        self.progress = min(1.0, self.progress + 0.14)

        y0 = self.source_ys[self.active_idx]
        y1 = self.target_y
        p0 = (0, y0)
        p1 = (13, y0)
        p2 = (17, y1)
        p3 = (30, y1)

        steps = max(2, int(28 * self.progress))
        coords = []
        for s in range(steps + 1):
            t = s / 28.0
            x, y = self._cubic_bezier(p0, p1, p2, p3, t)
            coords.extend([x, y])

        if len(coords) >= 4:
            self.create_line(*coords, fill="#4D191A", width=5, smooth=True, capstyle=tk.ROUND)
            self.create_line(*coords, fill=ACCENT_RED, width=1.8, smooth=True, capstyle=tk.ROUND)

        if self.progress < 1.0:
            self._job = self.after(18, self._step_draw)

    def destroy(self):
        if self._job:
            try:
                self.after_cancel(self._job)
            except Exception:
                pass
        super().destroy()


# ==============================================================================
#  MAIN SETTINGS PAGE (EMBEDDABLE CTkFrame FOR TEAMMATE'S HOME APP)
# ==============================================================================
class GenoSettingsPage(ctk.CTkFrame):
    """
    صفحة الإعدادات الكاملة كـ CTkFrame جاهز للتركيب جوه صفحة Home.
    - master: الفريم الأوسط بين الـ Header والـ Sidebar والـ Footer.
    - backend: (اختياري) كائن الداتابيز المشترك من التيم.
    - on_plan_changed: (اختياري) Callback يتنادى لما اليوزر يغير الخطة ("free_plan" | "echo_plan").
    """
    def __init__(
        self,
        master,
        backend=None,
        on_plan_changed=None,
        on_require_login=None,
        on_start_echo_checkout=None,
        on_sys_deps_changed=None,
        **kwargs,
    ):
        super().__init__(master, fg_color=BG_MAIN, corner_radius=0, **kwargs)

        self.backend = backend or GenoBackend()
        self.on_plan_changed = on_plan_changed
        self.on_require_login = on_require_login
        self.on_start_echo_checkout = on_start_echo_checkout
        self.on_sys_deps_changed = on_sys_deps_changed
        self._checkout_cancel_event = None

        self.hub_expanded = False
        self.active_hub_idx = None
        self.hub_cards = []
        self.copy_timers = {}
        self.toast_frame = None
        self.toast_timer = None
        self.installing_now = False
        self.whisper_downloading = False
        self.llm_downloading = False
        self._whisper_cancel_event = None
        self._llm_cancel_event = None
        self._local_watchdog_job = None
        self._local_refresh_inflight = False
        self._last_local_refresh_ts = 0.0
        self._last_whisper_ui_sig = None
        self._last_llm_ui_sig = None
        self.upgrade_overlay = None
        self.toggle_vars = {}
        self.toggle_switches = {}
        self.slider_controls = {}
        self._toggle_wrap_labels = []
        self.mcp_inner_entries = set()
        self._mcp_click_bound = False
        self._hub_in_use_badges = {}
        self._speech_editing = False
        self._speech_cards_refs = None
        self._speech_detail_slot = None
        self._speech_detail_sig = None
        self._subagent_tracks_model = True
        init_stt_mode = str(self.backend.state.get("stt_mode") or "subscription").strip().lower()
        if init_stt_mode not in ("subscription", "cloud", "local"):
            init_stt_mode = (
                "local"
                if (
                    self.backend.state.get("process_offline", False)
                    and self.backend.state.get("whisper_offline_installed", False)
                )
                else "subscription"
            )
        self._speech_mode = init_stt_mode
        self._wiz_step = 0
        cur_p = self.backend.state.get("selected_provider", PROVIDER_NAMES[0])
        has_saved_llm = bool((self.backend.state.get("provider_configs", {}).get(cur_p) or {}).get("api_key"))
        self._wiz_view = "summary" if has_saved_llm else "steps"

        # Responsive Scrollable Area
        self.scroll = ctk.CTkScrollableFrame(
            self,
            fg_color=BG_MAIN,
            scrollbar_button_color="#3A3A40",
            scrollbar_button_hover_color="#55555E",
            corner_radius=0,
        )
        self.scroll.pack(fill="both", expand=True)
        self._bind_linux_scroll()

        self.content = ctk.CTkFrame(self.scroll, fg_color="transparent")
        self.content.pack(fill="both", expand=True, padx=20, pady=18)

        self._build_header()
        self._build_speech_processing_card()
        self._build_top_cards()
        self._build_interactive_hub()
        self._build_mcp_client_section()
        self._build_mcp_section()
        self._last_whisper_ui_sig = self._current_whisper_ui_sig()
        self._refresh_local_status_async(force_redraw=False)
        self._schedule_local_status_watchdog()
        self.bind("<Map>", lambda _e: self._refresh_local_status_async(), add="+")
        try:
            self.winfo_toplevel().bind("<FocusIn>", self._on_window_focus_refresh_local, add="+")
        except Exception:
            pass

    # --- Public API for Teammate's Home Header / Sidebar ---
    def open_upgrade(self):
        """يمكن لصاحبك ربط زرار Upgrade اللي في الـ Header بهذه الدالة مباشرة."""
        self._open_upgrade_modal()

    def _format_expiry_caption(self) -> tuple[str, str]:
        raw = str(self.backend.state.get("subscription_ends_at") or "").strip()
        try:
            from backend_client import format_subscription_expiry, get_subscription_expiry_state
            st = get_subscription_expiry_state(raw)
            formatted = format_subscription_expiry(raw)
        except Exception:
            st = {"has_date": bool(raw), "expired": False, "expiring_soon": False}
            formatted = f"Expires {raw[:10]}" if len(raw) >= 10 else ""

        if self.backend.state.get("plan") == "echo_plan":
            if st.get("expired"):
                # Auto-downgrade stale local Echo state when expiry date has passed
                self.backend.set_plan("free_plan", ends_at=raw)
                return (f"Echo {formatted}" if formatted else "Echo subscription expired"), "#F59E0B"
            if formatted:
                return formatted, ("#F59E0B" if st.get("expiring_soon") else TEXT_GREEN)
            return "Active subscription", TEXT_GREEN

        if st.get("expired") and formatted:
            return f"Echo {formatted} · Renew anytime", "#F59E0B"
        return "Free forever", TEXT_SECONDARY

    def _upgrade_btn_state(self) -> tuple[bool, str]:
        """Return `(should_show, button_label)` for the Membership Upgrade/Renew button."""
        is_echo = self.backend.state.get("plan") == "echo_plan"
        raw = str(self.backend.state.get("subscription_ends_at") or "").strip()
        if not is_echo:
            try:
                from backend_client import get_subscription_expiry_state
                if get_subscription_expiry_state(raw).get("expired"):
                    return True, "Renew"
            except Exception:
                pass
            return True, "Upgrade"
        try:
            from backend_client import get_subscription_expiry_state
            st = get_subscription_expiry_state(raw)
            if st.get("expired") or st.get("expiring_soon"):
                return True, "Renew"
        except Exception:
            pass
        return False, "Upgrade"

    def sync_plan_ui(self, plan_id: str, ends_at: Optional[str] = None):
        """تحديث الخطة وتاريخ الانتهاء وإخفاء/إظهار زرار Upgrade/Renew في الصفحة."""
        self.backend.set_plan(plan_id, ends_at=ends_at)
        exp_txt, exp_col = self._format_expiry_caption()
        is_echo = self.backend.state.get("plan") == "echo_plan"
        show_upg, upg_label = self._upgrade_btn_state()
        if hasattr(self, "orb_canvas") and self.orb_canvas.winfo_exists():
            self.orb_canvas.set_plan_text(self.backend.state.get("plan", plan_id))
        if hasattr(self, "plan_name_lbl") and self.plan_name_lbl.winfo_exists():
            self.plan_name_lbl.configure(
                text="GENO Echo" if is_echo else "GENO Free"
            )
        if hasattr(self, "plan_expiry_lbl") and self.plan_expiry_lbl.winfo_exists():
            self.plan_expiry_lbl.configure(text=exp_txt, text_color=exp_col)
        if hasattr(self, "membership_upgrade_btn") and self.membership_upgrade_btn is not None and self.membership_upgrade_btn.winfo_exists():
            self.membership_upgrade_btn.configure(text=upg_label)
            if not show_upg:
                self.membership_upgrade_btn.pack_forget()
            elif not self.membership_upgrade_btn.winfo_ismapped():
                self.membership_upgrade_btn.pack(side="left")
        if hasattr(self, "_speech_detail_slot"):
            self._render_offline_voice_row(force=True)

    def destroy(self):
        # Flush any pending debounced voice slider saves immediately before closing
        try:
            if hasattr(self, "backend") and hasattr(self.backend, "flush_pending"):
                self.backend.flush_pending()
        except Exception:
            pass
        # Signal any active local model download to pause cleanly (resumable on next launch)
        if getattr(self, "_whisper_cancel_event", None) is not None:
            self._whisper_cancel_event.set()
        if getattr(self, "_llm_cancel_event", None) is not None:
            self._llm_cancel_event.set()
        if getattr(self, "_checkout_cancel_event", None) is not None:
            self._checkout_cancel_event.set()
        # تنظيف كل المؤقتات قبل إغلاق أو تبديل الصفحة
        if getattr(self, "_local_watchdog_job", None):
            try:
                self.after_cancel(self._local_watchdog_job)
            except Exception:
                pass
            self._local_watchdog_job = None
        if self.toast_timer:
            try:
                self.after_cancel(self.toast_timer)
            except Exception:
                pass
        for job in list(self.copy_timers.values()):
            if job:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
        self._close_upgrade_overlay()
        super().destroy()

    # --- Smooth cross-platform scrolling (Linux safe inside Home) ---
    def _bind_linux_scroll(self):
        if platform.system() == "Linux":
            def _scroll(units):
                if self.winfo_exists() and self.winfo_ismapped():
                    if not (self.upgrade_overlay and self.upgrade_overlay.winfo_exists()):
                        self.scroll._parent_canvas.yview_scroll(units, "units")

            top = self.winfo_toplevel()
            top.bind("<Button-4>", lambda _e: _scroll(-3), add="+")
            top.bind("<Button-5>", lambda _e: _scroll(3), add="+")

    # ==========================================================================
    #  SECTION 1: HEADER & TOP 3 CARDS
    # ==========================================================================
    def _build_header(self):
        hdr = ctk.CTkFrame(self.content, fg_color="transparent")
        hdr.pack(fill="x", pady=(0, 20))

        tk.Frame(hdr, width=78, height=1, bg="#5A5A64", bd=0, highlightthickness=0).pack(anchor="w", pady=(0, 6))
        ctk.CTkLabel(
            hdr,
            text="P R E F E R E N C E S",
            font=(FONT_FAMILY, 9, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")
        ctk.CTkLabel(
            hdr,
            text="Settings",
            font=(FONT_FAMILY, 28, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", pady=(4, 2))
        ctk.CTkLabel(
            hdr,
            text="Tune how GENO listens, speaks, and starts.",
            font=(FONT_FAMILY, 13),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")

    # ==========================================================================
    #  REUSABLE RADIO CHOICE CARD (matches `.choice` / `.choice.on` design)
    # ==========================================================================
    def _make_choice_card(self, parent, *, icon_char: str, title: str, desc: str, hint: str, selected: bool, on_click):
        card = ctk.CTkFrame(
            parent,
            fg_color="#1A0F0F" if selected else "#0D0E10",
            border_width=1.2 if selected else 1,
            border_color=ACCENT_RED if selected else BORDER_SUBTLE,
            corner_radius=12,
            cursor="hand2",
        )
        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=14, pady=12)
        inner.grid_columnconfigure(0, weight=0)
        inner.grid_columnconfigure(1, weight=1)
        inner.grid_columnconfigure(2, weight=0)

        ico_lbl = ctk.CTkLabel(
            inner,
            text=icon_char,
            font=(FONT_FAMILY, 16),
            text_color="#FF6A63" if selected else TEXT_SECONDARY,
            width=26,
        )
        ico_lbl.grid(row=0, column=0, sticky="nw", padx=(0, 10), pady=(1, 0))

        txt = ctk.CTkFrame(inner, fg_color="transparent")
        txt.grid(row=0, column=1, sticky="ew")
        t_lbl = ctk.CTkLabel(
            txt,
            text=title,
            font=(FONT_FAMILY, 13, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        )
        t_lbl.pack(anchor="w")
        d_lbl = ctk.CTkLabel(
            txt,
            text=desc,
            font=(FONT_FAMILY, 11),
            text_color=TEXT_SECONDARY,
            anchor="w",
            justify="left",
            wraplength=170,
        )
        d_lbl.pack(anchor="w", pady=(2, 4))
        h_lbl = ctk.CTkLabel(
            txt,
            text=hint,
            font=(FONT_FAMILY, 10),
            text_color="#777780",
            anchor="w",
            justify="left",
            wraplength=170,
        )
        h_lbl.pack(anchor="w")

        dot = ctk.CTkFrame(
            inner,
            width=20,
            height=20,
            corner_radius=10,
            fg_color="#102117" if selected else "transparent",
            border_width=1.5,
            border_color=TEXT_GREEN if selected else "#5A5B62",
        )
        dot.grid(row=0, column=2, sticky="ne", padx=(10, 0), pady=(2, 0))
        dot.pack_propagate(False)
        dot_lbl = ctk.CTkLabel(
            dot,
            text="✓" if selected else "",
            font=(FONT_FAMILY, 10, "bold"),
            text_color=TEXT_GREEN,
        )
        dot_lbl.place(relx=0.5, rely=0.5, anchor="center")

        state = {"selected": bool(selected)}

        def _set_selected(is_sel: bool):
            state["selected"] = bool(is_sel)
            try:
                card.configure(
                    fg_color="#1A0F0F" if state["selected"] else "#0D0E10",
                    border_width=1.2 if state["selected"] else 1,
                    border_color=ACCENT_RED if state["selected"] else BORDER_SUBTLE,
                )
                ico_lbl.configure(text_color="#FF6A63" if state["selected"] else TEXT_SECONDARY)
                dot.configure(
                    fg_color="#102117" if state["selected"] else "transparent",
                    border_color=TEXT_GREEN if state["selected"] else "#5A5B62",
                )
                dot_lbl.configure(text="✓" if state["selected"] else "")
            except Exception:
                pass

        card.set_selected = _set_selected

        _last_wrap = {"w": 0}

        def _sync_wrap(ev, dl=d_lbl, hl=h_lbl):
            w = max(140, ev.width - 102)
            # Guard against <Configure> -> wraplength -> <Configure> infinite geometry storm!
            if abs(w - _last_wrap["w"]) < 8:
                return
            _last_wrap["w"] = w
            try:
                dl.configure(wraplength=w)
                hl.configure(wraplength=w)
            except Exception:
                pass

        card.bind("<Configure>", _sync_wrap, add="+")

        def _handle_click(_e=None):
            on_click()

        def _on_enter(_e=None):
            if not state["selected"]:
                card.configure(border_color="#5A3A39")

        def _on_leave(_e=None):
            if not state["selected"]:
                card.configure(border_color=BORDER_SUBTLE)

        for w in (card, inner, ico_lbl, txt, t_lbl, d_lbl, h_lbl, dot, dot_lbl):
            w.bind("<Button-1>", _handle_click)
            w.bind("<Enter>", _on_enter)
            w.bind("<Leave>", _on_leave)

        return card

    # ==========================================================================
    #  SECTION 1A: VOICE PROCESSING CARD (Membership vs Cloud vs On this device)
    # ==========================================================================
    def _build_speech_processing_card(self):
        self._speech_card = self._make_card(self.content)
        self._speech_card.pack(fill="x", pady=(0, 16))
        self._card_section_label(self._speech_card, "V O I C E   P R O C E S S I N G")

        ctk.CTkLabel(
            self._speech_card,
            text="How would you like to process your voice?",
            font=(FONT_FAMILY, 12),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).pack(anchor="w", padx=18, pady=(0, 10))

        self._offline_voice_slot = ctk.CTkFrame(self._speech_card, fg_color="transparent")
        self._offline_voice_slot.pack(fill="x", padx=16, pady=(0, 16))

        # Build the 3 persistent radio choice cards ONCE (updated in-place, never destroyed on click!)
        choices = ctk.CTkFrame(self._offline_voice_slot, fg_color="transparent")
        choices.pack(fill="x")
        choices.grid_columnconfigure(0, weight=1, uniform="speech_ch")
        choices.grid_columnconfigure(1, weight=1, uniform="speech_ch")
        choices.grid_columnconfigure(2, weight=1, uniform="speech_ch")

        cur_mode = self._speech_mode
        c_member = self._make_choice_card(
            choices,
            icon_char="👑",
            title="Membership",
            desc="Use your GENO plan for accurate cloud speech recognition.",
            hint="Included with GENO Free & Echo. No API key needed.",
            selected=(cur_mode == "subscription"),
            on_click=lambda: self._select_speech_mode("subscription"),
        )
        c_member.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        c_cloud = self._make_choice_card(
            choices,
            icon_char="☁",
            title="In the cloud",
            desc="Connect your own speech provider (Groq, OpenAI, Deepgram).",
            hint="Fast and accurate. Needs internet and an API key.",
            selected=(cur_mode == "cloud"),
            on_click=lambda: self._select_speech_mode("cloud"),
        )
        c_cloud.grid(row=0, column=1, sticky="nsew", padx=6)

        c_local = self._make_choice_card(
            choices,
            icon_char="🔒",
            title="On this device",
            desc="Your voice becomes text locally. Nothing leaves this device.",
            hint="Private and works without internet.",
            selected=(cur_mode == "local"),
            on_click=lambda: self._select_speech_mode("local"),
        )
        c_local.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
        self._speech_cards_refs = {
            "subscription": c_member,
            "cloud": c_cloud,
            "local": c_local,
        }

        tk.Frame(self._offline_voice_slot, height=1, bg="#2A2A30", bd=0, highlightthickness=0).pack(
            fill="x", pady=(12, 10)
        )
        self._speech_detail_slot = ctk.CTkFrame(self._offline_voice_slot, fg_color="transparent")
        self._speech_detail_slot.pack(fill="x")
        self._speech_detail_sig = None
        self._render_offline_voice_row(force=True)

    def _select_speech_mode(self, mode: str):
        clean = (mode or "subscription").strip().lower()
        if clean not in ("subscription", "cloud", "local"):
            clean = "subscription"
        if clean == self._speech_mode and self.backend.state.get("stt_mode") == clean:
            return
        self._speech_mode = clean
        whisper_ok = bool(self.backend.state.get("whisper_offline_installed", False))
        self.backend.update_setting("stt_mode", clean)
        if clean == "local":
            if whisper_ok:
                self.backend.update_setting("process_offline", True)
                self.show_toast("Voice processing: On this device (Whisper Turbo)", accent=TEXT_GREEN, duration_ms=2200)
            else:
                self.backend.update_setting("process_offline", False)
        elif clean == "subscription":
            self.backend.update_setting("process_offline", False)
            plan_lbl = "GENO Echo" if self.backend.state.get("plan") == "echo_plan" else "GENO Free"
            self.show_toast(f"Voice processing: Membership ({plan_lbl})", accent=TEXT_GREEN, duration_ms=2200)
        else:
            self.backend.update_setting("process_offline", False)
            self.show_toast("Voice processing: In the cloud", accent=TEXT_GREEN, duration_ms=2200)
        self._render_offline_voice_row(force=True)

    def _build_top_cards(self):
        # 3-column balanced row: VOICE | LISTENING | SYSTEM (zero wasted vertical space)
        grid = ctk.CTkFrame(self.content, fg_color="transparent")
        grid.pack(fill="x", pady=(0, 20))
        for col in range(3):
            grid.grid_columnconfigure(col, weight=1, uniform="top3")

        # --- CARD 1: VOICE ---
        voice_card = self._make_card(grid)
        voice_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self._card_section_label(voice_card, "V O I C E")

        cur_style = str(self.backend.state.get("voice_style") or "Calm").strip().title()
        if cur_style not in ("Calm", "Clear", "Warm"):
            cur_style = "Calm"
        cur_preset = VOICE_STYLE_PRESETS.get(cur_style)
        cur_speed = int(self.backend.state.get("speaking_speed", 45))
        cur_vol = int(self.backend.state.get("volume", 70))
        init_voice_seg = (
            cur_style
            if (cur_preset and cur_speed == int(cur_preset["speaking_speed"]) and cur_vol == int(cur_preset["volume"]))
            else self._matching_voice_preset(cur_speed, cur_vol)
        )

        self.voice_seg = VoiceSegmentedControl(
            voice_card,
            values=["Calm", "Clear", "Warm"],
            initial=init_voice_seg,
            command=self._on_voice_style_selected,
        )
        self.voice_seg.pack(fill="x", padx=14, pady=(10, 18))

        self._make_slider_row(
            voice_card,
            label="Speaking speed",
            key="speaking_speed",
            initial=self.backend.state["speaking_speed"],
            bottom_pad=18,
        )
        self._make_slider_row(
            voice_card,
            label="Volume",
            key="volume",
            initial=self.backend.state["volume"],
            bottom_pad=12,
        )

        # TTS Provider selector: Tiny-Voca (local default) | Edge TTS (optional fallback)
        tts_hdr = ctk.CTkFrame(voice_card, fg_color="transparent")
        tts_hdr.pack(fill="x", padx=16, pady=(4, 4))
        ctk.CTkLabel(
            tts_hdr,
            text="Speech engine",
            font=(FONT_FAMILY, 11.5, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).pack(side="left")

        _tts_to_lbl = {"tiny_voca": "Tiny-Voca", "edge": "Edge TTS"}
        _lbl_to_tts = {"Tiny-Voca": "tiny_voca", "Edge TTS": "edge"}
        cur_tts_prov = str(self.backend.state.get("tts_provider") or "tiny_voca").strip().lower()
        init_tts_lbl = _tts_to_lbl.get(cur_tts_prov, "Tiny-Voca")

        def _on_tts_provider_change(lbl_val: str):
            code = _lbl_to_tts.get(lbl_val, "tiny_voca")
            self.backend.update_setting("tts_provider", code, immediate=True)
            self.show_toast(
                f"Speech engine: {lbl_val}",
                accent=TEXT_GREEN,
                duration_ms=2200,
            )

        self.tts_provider_seg = VoiceSegmentedControl(
            voice_card,
            values=["Tiny-Voca", "Edge TTS"],
            initial=init_tts_lbl,
            command=_on_tts_provider_change,
        )
        self.tts_provider_seg.pack(fill="x", padx=14, pady=(2, 8))

        _voice_to_lbl = {"arcs_male": "Male", "arcs_female": "Female"}
        _lbl_to_voice = {"Male": "arcs_male", "Female": "arcs_female"}
        cur_tts_voice = str(self.backend.state.get("tts_voice") or "arcs_male").strip()
        init_voice_lbl = _voice_to_lbl.get(cur_tts_voice, "Male")

        def _on_tts_voice_change(lbl_val: str):
            code = _lbl_to_voice.get(lbl_val, "arcs_male")
            self.backend.update_setting("tts_voice", code, immediate=True)
            self.show_toast(f"Tiny-Voca voice: {lbl_val}", accent=TEXT_GREEN, duration_ms=2000)

        self.tts_voice_seg = VoiceSegmentedControl(
            voice_card,
            values=["Male", "Female"],
            initial=init_voice_lbl,
            command=_on_tts_voice_change,
        )
        self.tts_voice_seg.pack(fill="x", padx=14, pady=(0, 14))

        # --- CARD 2: LISTENING ---
        listen_card = self._make_card(grid)
        listen_card.grid(row=0, column=1, sticky="nsew", padx=6)
        self._card_section_label(listen_card, "L I S T E N I N G")

        self._make_toggle_row(
            listen_card,
            title='Wake word “GENO”',
            subtitle="Off: record directly as soon as you speak",
            key="wake_word",
            divider=True,
        )
        self._make_toggle_row(
            listen_card,
            title="Speak responses",
            subtitle="Read every result aloud",
            key="speak_responses",
            divider=True,
        )
        self._make_toggle_row(
            listen_card,
            title="Confirmation sounds",
            subtitle="Start & stop listening chime tones",
            key="confirmation_sounds",
            divider=False,
        )

        # --- CARD 3: SYSTEM ---
        sys_card = self._make_card(grid)
        sys_card.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
        self._card_section_label(sys_card, "S Y S T E M")

        self._make_toggle_row(
            sys_card,
            title="Launch at startup",
            subtitle="Start GENO background service & tray on boot",
            key="launch_at_startup",
            divider=True,
        )

        # Voice recognition language switch: Auto | EN | AR with live dynamic hint
        lang_hdr = ctk.CTkFrame(sys_card, fg_color="transparent")
        lang_hdr.pack(fill="x", padx=16, pady=(10, 4))
        ctk.CTkLabel(
            lang_hdr,
            text="Voice language",
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")

        _lang_to_label = {"auto": "Auto", "en": "EN", "ar": "AR"}
        _label_to_lang = {"Auto": "auto", "EN": "en", "AR": "ar"}
        _lang_hints = {
            "Auto": "Auto detects Arabic & English",
            "EN": "Listens for English",
            "AR": "Listens for Arabic",
        }
        cur_stt_lang = str(self.backend.state.get("stt_language") or "auto").strip().lower()
        init_lang_lbl = _lang_to_label.get(cur_stt_lang, "Auto")

        self._lang_hint_lbl = ctk.CTkLabel(
            lang_hdr,
            text=_lang_hints.get(init_lang_lbl, "Auto detects Arabic & English"),
            font=(FONT_FAMILY, 10.5),
            text_color=TEXT_SECONDARY,
            anchor="w",
        )
        self._lang_hint_lbl.pack(anchor="w", pady=(1, 4))

        def _on_stt_lang_change(lbl_val: str):
            code = _label_to_lang.get(lbl_val, "auto")
            self.backend.update_setting("stt_language", code)
            if self._lang_hint_lbl.winfo_exists():
                self._lang_hint_lbl.configure(text=_lang_hints.get(lbl_val, ""))
            self.show_toast(f"Voice language: {_lang_hints.get(lbl_val, lbl_val)}", accent=TEXT_GREEN, duration_ms=2200)

        self.stt_lang_seg = VoiceSegmentedControl(
            sys_card,
            values=["Auto", "EN", "AR"],
            initial=init_lang_lbl,
            command=_on_stt_lang_change,
        )
        self.stt_lang_seg.pack(fill="x", padx=14, pady=(4, 14))

        self._sys_deps_slot = ctk.CTkFrame(sys_card, fg_color="transparent", height=0)
        self._sys_deps_installing = False
        self._render_system_deps_row()

    def _render_system_deps_row(self):
        """Show a compact 1-click `Install` row in Card 3 ONLY when Linux helper tools are missing."""
        slot = getattr(self, "_sys_deps_slot", None)
        if slot is None or not slot.winfo_exists():
            return
        for w in slot.winfo_children():
            w.destroy()
        try:
            from system_deps import get_system_deps_status

            st = get_system_deps_status()
            missing = st.get("missing") or []
        except Exception:
            missing = []
        if not missing:
            # Unpack completely so an empty CTkFrame never reserves its 200px default height!
            slot.pack_forget()
            return
        if not slot.winfo_manager():
            slot.pack(fill="x")

        tk.Frame(slot, height=1, bg="#2A2A30", bd=0, highlightthickness=0).pack(fill="x", padx=16, pady=2)
        row = ctk.CTkFrame(slot, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(10, 14))
        row.grid_columnconfigure(0, weight=1)
        row.grid_columnconfigure(1, weight=0)

        names = ", ".join(m["label"] for m in missing[:3])
        if len(missing) > 3:
            names += f" +{len(missing) - 3}"

        txt = ctk.CTkFrame(row, fg_color="transparent")
        txt.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        ctk.CTkLabel(
            txt,
            text=f"System tools ({len(missing)} missing)",
            font=(FONT_FAMILY, 11.5, "bold"),
            text_color="#F59E0B",
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            txt,
            text=names,
            font=(FONT_FAMILY, 10),
            text_color=TEXT_SECONDARY,
            anchor="w",
            wraplength=150,
            justify="left",
        ).pack(anchor="w", pady=(1, 0))

        btn_txt = "Installing..." if self._sys_deps_installing else "Install"
        btn = ctk.CTkButton(
            row,
            text=btn_txt,
            width=76,
            height=30,
            corner_radius=12,
            fg_color="#2A1F0D" if not self._sys_deps_installing else "#26262C",
            hover_color="#3B2B11",
            border_width=1,
            border_color="#F59E0B",
            text_color="#FBBF24",
            font=(FONT_FAMILY, 11, "bold"),
            state="disabled" if self._sys_deps_installing else "normal",
            command=self._install_missing_sys_deps,
        )
        btn.grid(row=0, column=1, sticky="e")

    def _install_missing_sys_deps(self):
        if self._sys_deps_installing:
            return
        self._sys_deps_installing = True
        self._render_system_deps_row()
        self.show_toast("Installing missing Linux tools (enter password if prompted)...", accent="#F59E0B", duration_ms=6000)

        def _worker():
            from system_deps import install_missing_system_deps

            ok, msg = install_missing_system_deps(use_pkexec=True)
            if ok:
                try:
                    from ipc import GenoIPCClient

                    GenoIPCClient().revive_services()
                except Exception:
                    pass

            def _done():
                self._sys_deps_installing = False
                if not self.winfo_exists():
                    return
                self._render_system_deps_row()
                if callable(self.on_sys_deps_changed):
                    try:
                        self.on_sys_deps_changed()
                    except Exception:
                        pass
                toast_acc = (
                    TEXT_GREEN
                    if ok
                    else ("#F59E0B" if "cancelled" in str(msg).lower() else ACCENT_RED)
                )
                self.show_toast(msg, accent=toast_acc, duration_ms=5500)

            if self.winfo_exists():
                self.after(0, _done)

        threading.Thread(target=_worker, name="geno-install-sysdeps", daemon=True).start()

    def _make_card(self, master):
        return ctk.CTkFrame(
            master,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
        )

    def _card_section_label(self, card, text):
        ctk.CTkLabel(
            card,
            text=text,
            font=(FONT_FAMILY, 10, "bold"),
            text_color=ACCENT_RED,
        ).pack(anchor="w", padx=18, pady=(16, 4))

    def _matching_voice_preset(self, speed: int, volume: int):
        """Return the matching Calm/Clear/Warm preset name iff both sliders match it, else None."""
        for name, preset in VOICE_STYLE_PRESETS.items():
            if int(preset["speaking_speed"]) == int(speed) and int(preset["volume"]) == int(volume):
                return name
        return None

    def _sync_voice_seg_with_sliders(self, changed_key: str, changed_val: int):
        """Clear Calm/Clear/Warm highlight when speed or volume diverges from the active preset."""
        if changed_key not in ("speaking_speed", "volume"):
            return
        seg = getattr(self, "voice_seg", None)
        if seg is None:
            return
        speed = int(changed_val) if changed_key == "speaking_speed" else int(self.backend.state.get("speaking_speed", 45))
        vol = int(changed_val) if changed_key == "volume" else int(self.backend.state.get("volume", 70))
        matched = self._matching_voice_preset(speed, vol)
        if seg.selected != matched:
            seg.select(matched, trigger=False)

    def _on_voice_style_selected(self, style: str):
        """Selecting Calm / Clear / Warm persists tone + applies its preset speed & volume atomically."""
        updates = {"voice_style": style}
        preset = VOICE_STYLE_PRESETS.get(style)
        if preset:
            for key in ("speaking_speed", "volume"):
                val = int(preset[key])
                ctrl = self.slider_controls.get(key)
                if ctrl is not None:
                    slider, val_lbl = ctrl
                    try:
                        slider.set(val)
                        val_lbl.configure(text=f"{val}%")
                    except Exception:
                        pass
                updates[key] = val
        self.backend.update_settings_batch(updates)

    def _make_slider_row(self, card, label, key, initial, bottom_pad=12):
        hdr = ctk.CTkFrame(card, fg_color="transparent")
        hdr.pack(fill="x", padx=16, pady=(6, 4))
        ctk.CTkLabel(hdr, text=label, font=(FONT_FAMILY, 12), text_color=TEXT_SECONDARY).pack(side="left")
        val_lbl = ctk.CTkLabel(hdr, text=f"{int(initial)}%", font=(FONT_FAMILY, 12, "bold"), text_color=TEXT_PRIMARY)
        val_lbl.pack(side="right")

        def on_slide(v):
            iv = int(round(v))
            val_lbl.configure(text=f"{iv}%")
            self._sync_voice_seg_with_sliders(key, iv)
            self.backend.update_setting(key, iv)

        def on_release(_e=None):
            try:
                iv = int(round(slider.get()))
                val_lbl.configure(text=f"{iv}%")
                self._sync_voice_seg_with_sliders(key, iv)
                self.backend.update_setting(key, iv, immediate=True)
            except Exception:
                pass

        slider = ctk.CTkSlider(
            card,
            from_=0,
            to=100,
            number_of_steps=100,
            progress_color=ACCENT_RED,
            fg_color="#35353B",
            button_color=ACCENT_RED,
            button_hover_color=ACCENT_RED_HOV,
            height=16,
            command=on_slide,
        )
        slider.set(initial)
        slider.bind("<ButtonRelease-1>", on_release, add="+")
        slider.pack(fill="x", padx=14, pady=(0, bottom_pad))
        self.slider_controls[key] = (slider, val_lbl)

    def _render_offline_voice_row(self, force: bool = False):
        """Update the Voice Processing card in-place without flickering the three radio cards.

        - Choice cards (`Membership` / `In the cloud` / `On this device`) stay mounted and update styling in-place.
        - Only the contextual bottom bar (`_speech_detail_slot`) re-renders when its state actually changes.
        """
        detail_slot = getattr(self, "_speech_detail_slot", None)
        if detail_slot is None or not detail_slot.winfo_exists():
            return

        whisper_ok = bool(self.backend.state.get("whisper_offline_installed", False))
        w_dl = self.backend.state.get("whisper_download") or {}
        w_interrupted = (not whisper_ok) and (w_dl.get("status") == "interrupted")

        if self.whisper_downloading:
            self._speech_mode = "local"
        elif whisper_ok and bool(self.backend.state.get("process_offline", False)) and self.backend.state.get("stt_mode") == "local":
            self._speech_mode = "local"

        active_mode = self._speech_mode if self._speech_mode in ("subscription", "cloud", "local") else "subscription"

        # Keep the watchdog signature synced so user clicks never trigger a delayed redundant redraw
        self._last_whisper_ui_sig = self._current_whisper_ui_sig()

        # 1) Update the 3 persistent choice cards in-place (zero destroy/rebuild flicker!)
        refs = getattr(self, "_speech_cards_refs", None)
        if isinstance(refs, dict):
            for mode_key, card_ref in refs.items():
                if hasattr(card_ref, "set_selected"):
                    card_ref.set_selected(mode_key == active_mode)

        cur_stt = self.backend.state.get("stt_provider", STT_PROVIDER_NAMES[0])
        if cur_stt not in STT_PROVIDER_BY_NAME:
            cur_stt = STT_PROVIDER_NAMES[0]
        stt_spec = get_stt_provider(cur_stt)
        stt_cfg = self.backend.state.get("stt_provider_configs", {}).get(
            cur_stt, {"model_name": stt_spec.default_model, "api_key": ""}
        )
        saved_stt_model = (stt_cfg.get("model_name") or stt_spec.default_model).strip()
        has_saved_key = bool((stt_cfg.get("api_key") or "").strip())

        signed_in = False
        if active_mode == "subscription":
            try:
                from backend_client import get_auth_session

                signed_in = bool(get_auth_session())
            except Exception:
                signed_in = False
        plan_id = str(self.backend.state.get("plan") or "free_plan")

        detail_sig = (
            active_mode,
            plan_id,
            signed_in,
            whisper_ok,
            bool(self.whisper_downloading),
            w_interrupted,
            round(float(w_dl.get("percent") or 0.0), 0),
            cur_stt,
            saved_stt_model,
            has_saved_key,
            bool(self._speech_editing),
        )
        if not force and detail_sig == self._speech_detail_sig:
            return
        self._speech_detail_sig = detail_sig

        for w in list(detail_slot.winfo_children()):
            try:
                w.destroy()
            except Exception:
                pass

        self.whisper_status_lbl = None
        self.whisper_dl_btn = None
        self.whisper_progress = None

        if active_mode == "subscription":
            bar = ctk.CTkFrame(
                detail_slot,
                fg_color="#0D0E10",
                border_width=1,
                border_color="#2A5B3E" if signed_in else BORDER_SUBTLE,
                corner_radius=10,
            )
            bar.pack(fill="x")
            row = ctk.CTkFrame(bar, fg_color="transparent")
            row.pack(fill="x", padx=14, pady=10)
            left = ctk.CTkFrame(row, fg_color="transparent")
            left.pack(side="left", fill="x", expand=True)
            ctk.CTkLabel(
                left,
                text="GENO MEMBERSHIP VOICE",
                font=(FONT_FAMILY, 9, "bold"),
                text_color=TEXT_SECONDARY,
                anchor="w",
            ).pack(anchor="w")
            plan_name = "GENO Echo" if plan_id == "echo_plan" else "GENO Free"
            status_txt = "Active ✓" if signed_in else "Sign in under Account to activate"
            status_col = TEXT_GREEN if signed_in else "#F59E0B"
            info_line = ctk.CTkFrame(left, fg_color="transparent")
            info_line.pack(anchor="w", pady=(2, 0))
            ctk.CTkLabel(
                info_line,
                text=f"{plan_name}  ·  Managed Speech-to-Text",
                font=(FONT_FAMILY, 12.5, "bold"),
                text_color=TEXT_PRIMARY,
            ).pack(side="left")
            ctk.CTkLabel(
                info_line,
                text=f"  {status_txt}",
                font=(FONT_FAMILY, 10.5, "bold"),
                text_color=status_col,
            ).pack(side="left", padx=(6, 0))

            ctk.CTkButton(
                row,
                text="Manage Plan",
                width=98,
                height=32,
                corner_radius=16,
                fg_color="transparent",
                hover_color="#23232A",
                border_width=1,
                border_color=BORDER_INPUT,
                text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 11, "bold"),
                command=self._open_upgrade_modal,
            ).pack(side="right")
        elif active_mode == "local":
            box = ctk.CTkFrame(
                detail_slot,
                fg_color="#0D0E10",
                border_width=1,
                border_color="#2A5B3E" if whisper_ok else BORDER_SUBTLE,
                corner_radius=10,
            )
            box.pack(fill="x")
            top_row = ctk.CTkFrame(box, fg_color="transparent")
            top_row.pack(fill="x", padx=14, pady=10)
            top_row.grid_columnconfigure(0, weight=1)
            top_row.grid_columnconfigure(1, weight=0)

            txt = ctk.CTkFrame(top_row, fg_color="transparent")
            txt.grid(row=0, column=0, sticky="ew", padx=(0, 10))

            if whisper_ok:
                st_title = "Whisper Turbo ready on this device"
                st_sub = "Voice stays private and works offline."
                st_col = TEXT_GREEN
            elif self.whisper_downloading:
                st_title = "Downloading Whisper Turbo..."
                st_sub = "Preparing local speech model..."
                st_col = TEXT_PRIMARY
            elif w_interrupted:
                w_pct = float(w_dl.get("percent") or 0.0)
                st_title = f"Download paused at {w_pct:.0f}%"
                st_sub = "Click Resume to finish installing Whisper Turbo."
                st_col = "#F59E0B"
            else:
                st_title = "Whisper Turbo not downloaded yet"
                st_sub = "Download once (~1.6 GB) to transcribe voice 100% locally."
                st_col = TEXT_PRIMARY

            ctk.CTkLabel(
                txt,
                text=st_title,
                font=(FONT_FAMILY, 12, "bold"),
                text_color=st_col,
                anchor="w",
            ).pack(anchor="w")
            self.whisper_status_lbl = ctk.CTkLabel(
                txt,
                text=st_sub,
                font=(FONT_FAMILY, 10.5),
                text_color=TEXT_SECONDARY,
                anchor="w",
            )
            self.whisper_status_lbl.pack(anchor="w", pady=(1, 0))

            if not whisper_ok:
                btn_label = "Cancel" if self.whisper_downloading else ("Resume" if w_interrupted else "Download")
                self.whisper_dl_btn = ctk.CTkButton(
                    top_row,
                    text=btn_label,
                    width=92,
                    height=32,
                    corner_radius=16,
                    fg_color="#2A1718" if self.whisper_downloading else ACCENT_RED,
                    hover_color="#3B1D1F" if self.whisper_downloading else ACCENT_RED_HOV,
                    text_color=ACCENT_RED if self.whisper_downloading else TEXT_DARK,
                    font=(FONT_FAMILY, 11, "bold"),
                    command=self._trigger_whisper_download,
                )
                self.whisper_dl_btn.grid(row=0, column=1, sticky="e")

                self.whisper_progress = ctk.CTkProgressBar(
                    box,
                    height=5,
                    corner_radius=3,
                    fg_color="#2D2D33",
                    progress_color=ACCENT_RED,
                )
                self.whisper_progress.set((float(w_dl.get("percent") or 0.0) / 100.0) if w_interrupted else 0.0)
                if w_interrupted or self.whisper_downloading:
                    self.whisper_progress.pack(fill="x", padx=14, pady=(0, 10))
            else:
                pill = ctk.CTkFrame(top_row, fg_color="#102117", border_width=1, border_color="#2A5B3E", corner_radius=12)
                pill.grid(row=0, column=1, sticky="e")
                ctk.CTkLabel(pill, text="Active ✓", font=(FONT_FAMILY, 10.5, "bold"), text_color=TEXT_GREEN).pack(padx=10, pady=4)
        else:
            # Cloud Speech-to-Text setup (saved summary view OR inline 4-column form)
            if has_saved_key and not self._speech_editing:
                bar = ctk.CTkFrame(
                    detail_slot,
                    fg_color="#0D0E10",
                    border_width=1,
                    border_color=BORDER_SUBTLE,
                    corner_radius=10,
                )
                bar.pack(fill="x")
                row = ctk.CTkFrame(bar, fg_color="transparent")
                row.pack(fill="x", padx=14, pady=10)
                left = ctk.CTkFrame(row, fg_color="transparent")
                left.pack(side="left", fill="x", expand=True)
                ctk.CTkLabel(
                    left,
                    text="SPEECH TO TEXT",
                    font=(FONT_FAMILY, 9, "bold"),
                    text_color=TEXT_SECONDARY,
                    anchor="w",
                ).pack(anchor="w")
                info_line = ctk.CTkFrame(left, fg_color="transparent")
                info_line.pack(anchor="w", pady=(2, 0))
                ctk.CTkLabel(
                    info_line,
                    text=f"{cur_stt}  ·  {saved_stt_model}",
                    font=(FONT_FAMILY, 12.5, "bold"),
                    text_color=TEXT_PRIMARY,
                ).pack(side="left")
                ctk.CTkLabel(
                    info_line,
                    text="  key saved",
                    font=(FONT_FAMILY, 10.5, "bold"),
                    text_color=TEXT_GREEN,
                ).pack(side="left", padx=(6, 0))

                def _open_edit():
                    self._speech_editing = True
                    self._render_offline_voice_row(force=True)

                ctk.CTkButton(
                    row,
                    text="Edit",
                    width=68,
                    height=32,
                    corner_radius=16,
                    fg_color="transparent",
                    hover_color="#23232A",
                    border_width=1,
                    border_color=BORDER_INPUT,
                    text_color=TEXT_PRIMARY,
                    font=(FONT_FAMILY, 11, "bold"),
                    command=_open_edit,
                ).pack(side="right")
            else:
                form = ctk.CTkFrame(detail_slot, fg_color="transparent")
                form.pack(fill="x")
                form.grid_columnconfigure(0, weight=1, uniform="sttf")
                form.grid_columnconfigure(1, weight=1, uniform="sttf")
                form.grid_columnconfigure(2, weight=2)
                form.grid_columnconfigure(3, weight=0)

                # Col 0: Provider dropdown
                f0 = ctk.CTkFrame(form, fg_color="transparent")
                f0.grid(row=0, column=0, sticky="ew", padx=(0, 8))
                ctk.CTkLabel(f0, text="SELECT PROVIDER", font=(FONT_FAMILY, 8.5, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 4))
                self.stt_provider_dd = ModernDropdown(
                    f0,
                    root_window=self.winfo_toplevel(),
                    options=list(STT_PROVIDER_NAMES),
                    initial=cur_stt,
                    on_change=self._on_stt_provider_changed,
                    height=36,
                    font_size=11,
                )
                self.stt_provider_dd.pack(fill="x")

                # Col 1: Model name
                f1 = ctk.CTkFrame(form, fg_color="transparent")
                f1.grid(row=0, column=1, sticky="ew", padx=(0, 8))
                ctk.CTkLabel(f1, text="MODEL NAME", font=(FONT_FAMILY, 8.5, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 4))
                self.stt_model_entry = ctk.CTkEntry(
                    f1,
                    height=36,
                    corner_radius=10,
                    fg_color=BG_INPUT,
                    border_width=1,
                    border_color=BORDER_INPUT,
                    text_color=TEXT_PRIMARY,
                    placeholder_text=stt_spec.default_model,
                    placeholder_text_color="#6E6E74",
                    font=(FONT_MONO, 10.5),
                )
                self.stt_model_entry.insert(0, saved_stt_model)
                self.stt_model_entry.pack(fill="x")
                self.stt_model_entry.bind("<FocusIn>", lambda _e: self.stt_model_entry.configure(border_color=ACCENT_RED))
                self.stt_model_entry.bind("<FocusOut>", lambda _e: self.stt_model_entry.configure(border_color=BORDER_INPUT))

                # Col 2: API key
                f2 = ctk.CTkFrame(form, fg_color="transparent")
                f2.grid(row=0, column=2, sticky="ew", padx=(0, 8))
                ctk.CTkLabel(f2, text="API KEY", font=(FONT_FAMILY, 8.5, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 4))
                self.stt_api_key_entry = ctk.CTkEntry(
                    f2,
                    height=36,
                    corner_radius=10,
                    fg_color=BG_INPUT,
                    border_width=1,
                    border_color=BORDER_INPUT,
                    text_color=TEXT_PRIMARY,
                    placeholder_text="Saved. Paste new key to replace" if has_saved_key else "Paste your API key",
                    placeholder_text_color="#6E6E74",
                    show="•",
                    font=(FONT_FAMILY, 11),
                )
                if has_saved_key:
                    self.stt_api_key_entry.insert(0, stt_cfg["api_key"])
                    self.stt_api_key_entry._entry.configure(show="•")
                self.stt_api_key_entry.pack(fill="x")

                def _on_stt_in(_e):
                    self.stt_api_key_entry._entry.configure(show="•")
                    self._sync_save_stt_key_button()

                self.stt_api_key_entry.bind("<FocusIn>", lambda _e: self.stt_api_key_entry.configure(border_color=ACCENT_RED), add="+")
                self.stt_api_key_entry.bind("<FocusOut>", lambda _e: self.stt_api_key_entry.configure(border_color=BORDER_INPUT), add="+")
                self.stt_api_key_entry.bind("<KeyPress>", lambda _e: self.stt_api_key_entry._entry.configure(show="•"), add="+")
                self.stt_api_key_entry.bind("<KeyRelease>", _on_stt_in, add="+")
                self.stt_api_key_entry._entry.bind("<<GenoAfterPaste>>", _on_stt_in, add="+")

                # Col 3: Save button
                f3 = ctk.CTkFrame(form, fg_color="transparent")
                f3.grid(row=0, column=3, sticky="se")
                self.save_stt_key_btn = ctk.CTkButton(
                    f3,
                    text="Save",
                    width=74,
                    height=36,
                    corner_radius=18,
                    font=(FONT_FAMILY, 11.5, "bold"),
                    text_color=TEXT_DARK,
                    command=self._save_stt_provider_key,
                )
                self.save_stt_key_btn.pack(pady=(18, 0))
                self._sync_save_stt_key_button()

    def _make_toggle_row(self, card, title, subtitle, key, divider=True):
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=12)
        row.grid_columnconfigure(0, weight=1)
        row.grid_columnconfigure(1, weight=0)

        txt = ctk.CTkFrame(row, fg_color="transparent")
        txt.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        t_lbl = ctk.CTkLabel(
            txt,
            text=title,
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_PRIMARY,
            justify="left",
            anchor="w",
            wraplength=170,
        )
        t_lbl.pack(anchor="w", fill="x")
        s_lbl = ctk.CTkLabel(
            txt,
            text=subtitle,
            font=(FONT_FAMILY, 10.5),
            text_color=TEXT_SECONDARY,
            justify="left",
            anchor="w",
            wraplength=170,
        )
        s_lbl.pack(anchor="w", fill="x", pady=(2, 0))

        _last_wrap = {"w": 0}

        def _sync_wrap(ev, tl=t_lbl, sl=s_lbl):
            w = max(110, ev.width - 70)
            # Guard against <Configure> -> wraplength -> <Configure> infinite geometry storm!
            if abs(w - _last_wrap["w"]) < 8:
                return
            _last_wrap["w"] = w
            try:
                tl.configure(wraplength=w)
                sl.configure(wraplength=w)
            except Exception:
                pass

        row.bind("<Configure>", _sync_wrap, add="+")

        is_on = bool(self.backend.state[key])
        if key == "process_offline" and not self.backend.state.get("whisper_offline_installed"):
            is_on = False
        var = ctk.BooleanVar(value=is_on)
        self.toggle_vars[key] = var

        def _on_toggle(k=key, v=var):
            if k == "process_offline":
                if not self.backend.state.get("whisper_offline_installed"):
                    v.set(False)
                    sw_ref = self.toggle_switches.get(k)
                    if sw_ref is not None and sw_ref.winfo_exists():
                        sw_ref.deselect()
                    self._guide_to_whisper_download()
                    return
            val = v.get()
            self.backend.update_setting(k, val)
            if k == "launch_at_startup":
                self.show_toast(
                    "Launch at startup enabled — GENO background service starts on boot (before login)"
                    if val
                    else "Launch at startup disabled — won't auto-start on next boot",
                    accent=TEXT_GREEN if val else TEXT_SECONDARY,
                    duration_ms=3000,
                )

        sw = ctk.CTkSwitch(
            row,
            text="",
            width=44,
            switch_width=42,
            switch_height=22,
            fg_color="#2D2D33",
            progress_color=ACCENT_RED,
            button_color="#FFFFFF",
            button_hover_color="#F0F0F5",
            variable=var,
            command=_on_toggle,
        )
        self.toggle_switches[key] = sw
        if is_on:
            sw.select()
        else:
            sw.deselect()
        sw.grid(row=0, column=1, sticky="e")

        if divider:
            tk.Frame(card, height=1, bg="#2A2A30", bd=0, highlightthickness=0).pack(fill="x", padx=16, pady=2)

    # ==========================================================================
    #  SECTION 2: INTERACTIVE ORB + 3 HUB CARDS + DETAIL PANEL
    # ==========================================================================
    def _build_interactive_hub(self):
        self.hub_wrap = ctk.CTkFrame(self.content, fg_color="transparent")
        self.hub_wrap.pack(fill="x", pady=(4, 34))
        self.hub_wrap.grid_columnconfigure(3, weight=1)

        # Col 0: Glowing Pulsing Orb Canvas
        self.orb_canvas = GenoOrbCanvas(
            self.hub_wrap,
            plan_text=self.backend.state["plan"],
            on_click=self._toggle_hub_cards,
            logo_path="icons/logo.png",
        )
        self.orb_canvas.grid(row=0, column=0, sticky="nw")

        # Col 1: 3 Staggered Hub Cards
        self.cards_col = ctk.CTkFrame(self.hub_wrap, fg_color="transparent", width=220, height=312)
        self.cards_col.grid(row=0, column=1, sticky="nw", padx=(2, 0))
        self.cards_col.grid_propagate(False)

        hub_specs = [
            ("👑", "Membership", "Upgrade your plan, manage billing\nand unlock features."),
            ("☍", "AI Providers", "Choose Solo or Agent Team and\nconnect with your API key."),
            ("▦", "Local Models", "Download, manage and run AI\nmodels directly on your device."),
        ]

        for idx, (icon, title, desc) in enumerate(hub_specs):
            card = self._create_hub_card(self.cards_col, idx, icon, title, desc)
            self.hub_cards.append(card)
        self._refresh_hub_in_use_badges()

        # Col 2: Animated Bezier Connector
        self.bezier_canvas = BezierConnectorCanvas(self.hub_wrap)
        self.bezier_canvas.grid(row=0, column=2, sticky="nw")

        # Col 3: Right Detail Panel Container
        self.detail_container = ctk.CTkFrame(self.hub_wrap, fg_color="transparent")
        self.detail_container.grid(row=0, column=3, sticky="nsew", padx=(0, 4))

    def _create_hub_card(self, parent, idx, icon_char, title, desc):
        card = ctk.CTkFrame(
            parent,
            width=214,
            height=92,
            fg_color=BG_CARD,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
            cursor="hand2",
        )
        card.pack_propagate(False)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=11, pady=12)

        icon_box = ctk.CTkFrame(inner, width=38, height=38, fg_color=ACCENT_RED_BG, corner_radius=10)
        icon_box.pack(side="left", padx=(0, 10))
        icon_box.pack_propagate(False)
        icon_lbl = ctk.CTkLabel(icon_box, text=icon_char, font=(FONT_FAMILY, 16), text_color=ACCENT_RED)
        icon_lbl.place(relx=0.5, rely=0.5, anchor="center")

        txt = ctk.CTkFrame(inner, fg_color="transparent")
        txt.pack(side="left", fill="both", expand=True)

        title_row = ctk.CTkFrame(txt, fg_color="transparent")
        title_row.pack(anchor="w", fill="x")
        t_lbl = ctk.CTkLabel(title_row, text=title, font=(FONT_FAMILY, 12.5, "bold"), text_color=TEXT_PRIMARY, anchor="w")
        t_lbl.pack(side="left")
        badge = ctk.CTkLabel(
            title_row,
            text="in use",
            font=(FONT_FAMILY, 9, "bold"),
            fg_color="#102117",
            text_color=TEXT_GREEN,
            corner_radius=8,
            padx=6,
            pady=1,
        )
        self._hub_in_use_badges[idx] = badge

        d_lbl = ctk.CTkLabel(txt, text=desc, font=(FONT_FAMILY, 10), text_color=TEXT_SECONDARY, justify="left", anchor="w")
        d_lbl.pack(anchor="w", pady=(2, 0))

        def on_click(_e):
            self._select_hub_card(idx)

        def on_enter(_e):
            if self.active_hub_idx != idx:
                card.configure(border_color="#4A2627")

        def on_leave(_e):
            if self.active_hub_idx != idx:
                card.configure(border_color=BORDER_SUBTLE)

        for widget in (card, inner, icon_box, icon_lbl, txt, title_row, t_lbl, badge, d_lbl):
            widget.bind("<Button-1>", on_click)
            widget.bind("<Enter>", on_enter)
            widget.bind("<Leave>", on_leave)

        return card

    def _refresh_hub_in_use_badges(self):
        cur_mode = str(self.backend.state.get("ai_mode") or "subscription").strip().lower()
        mode_to_idx = {"subscription": 0, "provider": 1, "local": 2}
        active_idx = mode_to_idx.get(cur_mode, 0)
        for idx, badge in self._hub_in_use_badges.items():
            try:
                if not badge.winfo_exists():
                    continue
                if idx == active_idx:
                    badge.pack(side="left", padx=(6, 0))
                else:
                    badge.pack_forget()
            except Exception:
                pass

    def _toggle_hub_cards(self):
        self.hub_expanded = not self.hub_expanded
        if self.hub_expanded:
            self.orb_canvas.set_state(True, self.active_hub_idx)
            y_positions = [8, 110, 212]
            for i, card in enumerate(self.hub_cards):
                self.after(i * 95, lambda c=card, y=y_positions[i]: self._slide_in_card(c, y))
        else:
            self.active_hub_idx = None
            self.orb_canvas.set_state(False, None)
            self.bezier_canvas.connect(None)
            self._clear_detail_panel()
            for c in self.hub_cards:
                c.configure(fg_color=BG_CARD, border_color=BORDER_SUBTLE)
                c.place_forget()

    def _slide_in_card(self, card, target_y):
        if not self.hub_expanded or not card.winfo_exists():
            return

        def step(x):
            if not self.hub_expanded or not card.winfo_exists():
                return
            card.place(x=x, y=target_y)
            if x < 0:
                self.after(14, lambda: step(min(0, x + 4)))

        step(-16)

    def _select_hub_card(self, idx):
        self.active_hub_idx = idx
        self.orb_canvas.set_state(True, idx)
        self.bezier_canvas.connect(idx)

        for i, card in enumerate(self.hub_cards):
            if i == idx:
                card.configure(fg_color=BG_CARD_ACTIVE, border_color=BORDER_ACTIVE)
            else:
                card.configure(fg_color=BG_CARD, border_color=BORDER_SUBTLE)

        self._clear_detail_panel()
        if idx == 0:
            self._render_membership_panel()
        elif idx == 1:
            self._render_ai_providers_panel()
        elif idx == 2:
            self._render_local_models_panel()

    def _clear_detail_panel(self):
        for w in list(self.detail_container.winfo_children()):
            try:
                w.destroy()
            except Exception:
                try:
                    w.pack_forget()
                except Exception:
                    pass

    # --- DETAIL PANEL 0: MEMBERSHIP ---
    def _render_membership_panel(self):
        panel = ctk.CTkFrame(
            self.detail_container,
            fg_color=BG_CARD,
            border_width=1.2,
            border_color=BORDER_ACTIVE,
            corner_radius=16,
            height=112,
        )
        panel.pack(fill="x", pady=(96, 0))
        panel.pack_propagate(False)

        left = ctk.CTkFrame(panel, fg_color="transparent")
        left.pack(side="left", padx=22, pady=16)

        exp_txt, exp_col = self._format_expiry_caption()
        is_echo = self.backend.state["plan"] == "echo_plan"
        show_upg, upg_label = self._upgrade_btn_state()
        ctk.CTkLabel(left, text="YOUR PLAN", font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w")
        plan_display = "GENO Echo" if is_echo else "GENO Free"
        self.plan_name_lbl = ctk.CTkLabel(left, text=plan_display, font=(FONT_FAMILY, 18, "bold"), text_color=TEXT_PRIMARY)
        self.plan_name_lbl.pack(anchor="w", pady=(2, 0))

        self.plan_expiry_lbl = ctk.CTkLabel(left, text=exp_txt, font=(FONT_FAMILY, 11), text_color=exp_col)
        self.plan_expiry_lbl.pack(anchor="w", pady=(2, 0))

        right_btns = ctk.CTkFrame(panel, fg_color="transparent")
        right_btns.pack(side="right", padx=18)

        is_active = self.backend.state.get("ai_mode") == "subscription"
        self.sub_mode_btn = ctk.CTkButton(
            right_btns,
            text="Active ✓" if is_active else "Use plan",
            width=92,
            height=38,
            corner_radius=19,
            fg_color=ACCENT_RED_BG if is_active else BG_INPUT,
            hover_color="#2A1718" if is_active else "#202026",
            border_width=1,
            border_color=ACCENT_RED if is_active else BORDER_INPUT,
            text_color=ACCENT_RED if is_active else TEXT_PRIMARY,
            font=(FONT_FAMILY, 12, "bold"),
            command=self._activate_subscription_mode,
        )
        self.sub_mode_btn.pack(side="left", padx=(0, 8 if show_upg else 0))

        self.membership_upgrade_btn = ctk.CTkButton(
            right_btns,
            text=upg_label,
            width=98,
            height=38,
            corner_radius=19,
            fg_color=ACCENT_RED,
            hover_color=ACCENT_RED_HOV,
            text_color=TEXT_DARK,
            font=(FONT_FAMILY, 13, "bold"),
            command=self._open_upgrade_modal,
        )
        if show_upg:
            self.membership_upgrade_btn.pack(side="left")

    def _activate_subscription_mode(self):
        self.backend.set_ai_mode("subscription")
        self._refresh_hub_in_use_badges()
        if hasattr(self, "sub_mode_btn") and self.sub_mode_btn.winfo_exists():
            self.sub_mode_btn.configure(
                text="Active ✓",
                fg_color=ACCENT_RED_BG,
                border_color=ACCENT_RED,
                text_color=ACCENT_RED,
            )
        plan_title = "GENO Echo" if self.backend.state["plan"] == "echo_plan" else "GENO Free"
        self.show_toast(f"AI mode set to Subscription ({plan_title})", accent=TEXT_GREEN)

    def _open_upgrade_modal(self):
        if UpgradePage is None:
            self.show_toast("upgrade_page.py not found!", accent=ACCENT_RED)
            return
        if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
            return

        top = self.winfo_toplevel()
        self.orb_canvas.set_paused(True)
        self.upgrade_overlay = UpgradePage(
            top,
            on_close=self._close_upgrade_overlay,
            on_select=self._on_upgrade_selected,
        )
        self.upgrade_overlay.place(x=0, y=0, relwidth=1, relheight=1)
        self.upgrade_overlay.lift()
        top.bind("<Escape>", self._on_escape_upgrade, add="+")

    def _on_escape_upgrade(self, _event=None):
        if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
            self._close_upgrade_overlay()

    def _close_upgrade_overlay(self):
        if self.upgrade_overlay and self.upgrade_overlay.winfo_exists():
            self.upgrade_overlay.destroy()
        self.upgrade_overlay = None
        if hasattr(self, "orb_canvas") and self.orb_canvas.winfo_exists():
            self.orb_canvas.set_paused(False)

    def _on_upgrade_selected(self, plan_key: str):
        self._close_upgrade_overlay()
        if plan_key == "echo":
            self._start_echo_checkout()
            return
        self._handle_plan_change("free_plan")

    def _start_echo_checkout(self):
        if callable(self.on_start_echo_checkout):
            self.on_start_echo_checkout()
            return

        from backend_client import get_auth_session, start_fawaterak_checkout_session

        if not get_auth_session():
            self.show_toast("Please sign in first to upgrade to GENO Echo.", accent="#F59E0B", duration_ms=4500)
            if callable(self.on_require_login):
                self.on_require_login()
            return

        self.show_toast("Checking subscription & opening Fawaterak checkout...", accent="#F59E0B", duration_ms=6500)

        def _worker():
            ok, info, err = start_fawaterak_checkout_session(plan_name="echo", open_browser=True)

            def _finish():
                if not self.winfo_exists():
                    return
                if not ok:
                    self.show_toast(err or "Could not start checkout.", accent=ACCENT_RED, duration_ms=6000)
                elif info.get("already_active"):
                    self._handle_plan_change("echo_plan", ends_at=info.get("ends_at") or "")
                else:
                    inv = info.get("invoice_id") or ""
                    self.show_toast(f"Checkout opened (Invoice #{inv}) — complete payment in browser.", accent="#F59E0B", duration_ms=7000)

            if self.winfo_exists():
                self.after(0, _finish)

        threading.Thread(target=_worker, name="geno-settings-fawaterak", daemon=True).start()

    def _handle_plan_change(self, new_plan_id: str, ends_at: Optional[str] = None):
        self.sync_plan_ui(new_plan_id, ends_at=ends_at)
        self.backend.set_ai_mode("subscription")
        if hasattr(self, "sub_mode_btn") and self.sub_mode_btn.winfo_exists():
            self.sub_mode_btn.configure(
                text="Active ✓",
                fg_color=ACCENT_RED_BG,
                border_color=ACCENT_RED,
                text_color=ACCENT_RED,
            )
        if self.on_plan_changed:
            self.on_plan_changed(new_plan_id)
        plan_title = "GENO Echo" if new_plan_id == "echo_plan" else "GENO Free"
        self.show_toast(f"Active plan updated to {plan_title}", accent=TEXT_GREEN)

    # --- DETAIL PANEL 1: AI PROVIDERS — 2-STEP WIZARD (Tasks -> Model API -> Summary) ---
    def _on_process_offline_toggled(self, enabled: bool):
        self.backend.update_setting("process_offline", bool(enabled))
        self._render_offline_voice_row(force=True)

    def _get_subagent_model_value(self, coordinator_model: str) -> str:
        saved = str(self.backend.state.get("subagent_model") or "").strip()
        return saved if saved else (coordinator_model or "").strip()

    def _render_ai_providers_panel(self):
        panel = ctk.CTkFrame(
            self.detail_container,
            fg_color=BG_CARD,
            border_width=1.2,
            border_color="#5A2A28",
            corner_radius=16,
        )
        panel.pack(fill="x", pady=(6, 0))

        inner = ctk.CTkFrame(panel, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=18, pady=16)

        is_summary = (self._wiz_view == "summary")
        step_idx = 0 if self._wiz_step <= 0 else 1

        # 1) Interactive 2-step Stepper: (1) Tasks ---- (2) Model API
        stepper = ctk.CTkFrame(inner, fg_color="transparent")
        stepper.pack(fill="x", pady=(0, 14))
        stepper.grid_columnconfigure(0, weight=0)
        stepper.grid_columnconfigure(1, weight=1)
        stepper.grid_columnconfigure(2, weight=0)

        def _go_step(n: int):
            self._wiz_view = "steps"
            self._wiz_step = n
            self._clear_detail_panel()
            self._render_ai_providers_panel()

        def _make_step_node(col_parent, num: int, label: str, state_kind: str, target_idx: int):
            box = ctk.CTkFrame(col_parent, fg_color="transparent", cursor="hand2")
            is_now = (state_kind == "now")
            is_past = (state_kind == "past")
            circle = ctk.CTkFrame(
                box,
                width=28,
                height=28,
                corner_radius=14,
                fg_color=ACCENT_RED if is_now else "#121316",
                border_width=1.5,
                border_color=ACCENT_RED if (is_now or is_past) else "#4A4B52",
            )
            circle.pack()
            circle.pack_propagate(False)
            c_lbl = ctk.CTkLabel(
                circle,
                text="✓" if is_past else str(num),
                font=(FONT_FAMILY, 11, "bold"),
                text_color=TEXT_DARK if is_now else (ACCENT_RED if is_past else TEXT_SECONDARY),
            )
            c_lbl.place(relx=0.5, rely=0.5, anchor="center")
            s_lbl = ctk.CTkLabel(
                box,
                text=label,
                font=(FONT_FAMILY, 10, "bold" if is_now else "normal"),
                text_color=TEXT_PRIMARY if is_now else TEXT_SECONDARY,
            )
            s_lbl.pack(pady=(4, 0))
            for w in (box, circle, c_lbl, s_lbl):
                w.bind("<Button-1>", lambda _e, t=target_idx: _go_step(t))
            return box

        s1_state = "past" if (is_summary or step_idx > 0) else "now"
        s2_state = "past" if is_summary else ("now" if step_idx == 1 else "future")

        n1 = _make_step_node(stepper, 1, "Tasks", s1_state, 0)
        n1.grid(row=0, column=0, padx=(18, 8))

        line_col = ACCENT_RED if (is_summary or step_idx >= 1) else "#2E2E34"
        tk.Frame(stepper, height=2, bg=line_col, bd=0, highlightthickness=0).grid(
            row=0, column=1, sticky="ew", pady=(0, 18)
        )

        n2 = _make_step_node(stepper, 2, "Model API", s2_state, 1)
        n2.grid(row=0, column=2, padx=(8, 18))

        cur_mode = str(self.backend.state.get("agent_mode") or "solo").strip().lower()
        cur_prov = self.backend.state.get("selected_provider", PROVIDER_NAMES[0])
        if cur_prov not in PROVIDER_BY_NAME:
            cur_prov = PROVIDER_NAMES[0]
        spec = get_provider(cur_prov)
        prov_cfg = self.backend.state.get("provider_configs", {}).get(
            cur_prov, {"model_name": spec.default_model, "api_key": ""}
        )
        saved_model_id = (prov_cfg.get("model_name") or spec.default_model).strip()
        has_llm_key = bool((prov_cfg.get("api_key") or "").strip())
        sub_val = self._get_subagent_model_value(saved_model_id)

        # 2) WIZARD BODY
        if is_summary:
            # --- SUMMARY VIEW ---
            is_in_use = (self.backend.state.get("ai_mode") == "provider")
            shdr = ctk.CTkFrame(inner, fg_color="transparent")
            shdr.pack(fill="x", pady=(0, 10))
            ctk.CTkLabel(shdr, text="Your setup", font=(FONT_FAMILY, 14, "bold"), text_color=TEXT_PRIMARY).pack(side="left")
            if is_in_use:
                ctk.CTkLabel(
                    shdr,
                    text="in use",
                    font=(FONT_FAMILY, 9.5, "bold"),
                    fg_color="#102117",
                    text_color=TEXT_GREEN,
                    corner_radius=8,
                    padx=8,
                    pady=2,
                ).pack(side="left", padx=(8, 0))

            def _sum_row(label: str, val_txt: str, status_txt: str = "", ok_col: bool = True):
                r = ctk.CTkFrame(inner, fg_color="#0D0E10", border_width=1, border_color=BORDER_SUBTLE, corner_radius=10)
                r.pack(fill="x", pady=4)
                r.grid_columnconfigure(0, weight=0)
                r.grid_columnconfigure(1, weight=1)
                r.grid_columnconfigure(2, weight=0)
                ctk.CTkLabel(
                    r,
                    text=label.upper(),
                    font=(FONT_FAMILY, 9.5, "bold"),
                    text_color=TEXT_SECONDARY,
                    width=92,
                    anchor="w",
                ).grid(row=0, column=0, padx=(12, 8), pady=9, sticky="w")
                ctk.CTkLabel(
                    r,
                    text=val_txt,
                    font=(FONT_FAMILY, 12, "bold"),
                    text_color=TEXT_PRIMARY,
                    anchor="w",
                ).grid(row=0, column=1, pady=9, sticky="ew")
                if status_txt:
                    ctk.CTkLabel(
                        r,
                        text=status_txt,
                        font=(FONT_FAMILY, 10.5, "bold"),
                        text_color=TEXT_GREEN if ok_col else "#FF8A80",
                    ).grid(row=0, column=2, padx=(8, 12), pady=9, sticky="e")

            _sum_row("Tasks", "Agent Team" if cur_mode == "team" else "Solo")
            _sum_row(
                "Coordinator" if cur_mode == "team" else "Model",
                f"{cur_prov}  ·  {saved_model_id}",
                "key saved" if has_llm_key else "no key yet",
                ok_col=has_llm_key,
            )
            if cur_mode == "team":
                _sum_row("Subagents", sub_val, "auto routing", ok_col=True)

            # Footer: Edit | Use this method / In use ✓
            tk.Frame(inner, height=1, bg="#2A2A30", bd=0, highlightthickness=0).pack(fill="x", pady=(14, 10))
            foot = ctk.CTkFrame(inner, fg_color="transparent")
            foot.pack(fill="x")
            ctk.CTkButton(
                foot,
                text="Edit",
                width=74,
                height=34,
                corner_radius=17,
                fg_color="transparent",
                hover_color="#23232A",
                border_width=1,
                border_color=BORDER_INPUT,
                text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 11.5, "bold"),
                command=lambda: _go_step(0),
            ).pack(side="left")

            def _use_cloud_method():
                self.backend.set_ai_mode("provider")
                self._refresh_hub_in_use_badges()
                self.show_toast(
                    f"AI Providers active ({'Agent Team' if cur_mode == 'team' else 'Solo'} · {cur_prov})",
                    accent=TEXT_GREEN,
                )
                self._clear_detail_panel()
                self._render_ai_providers_panel()

            ctk.CTkButton(
                foot,
                text="In use ✓" if is_in_use else "Use this method",
                width=132,
                height=34,
                corner_radius=17,
                fg_color=ACCENT_RED_DIM if is_in_use else ACCENT_RED,
                hover_color=ACCENT_RED_DIM if is_in_use else ACCENT_RED_HOV,
                text_color=TEXT_DARK,
                font=(FONT_FAMILY, 11.5, "bold"),
                state="disabled" if is_in_use else "normal",
                command=_use_cloud_method,
            ).pack(side="right")
            return

        if step_idx == 0:
            # --- STEP 1: TASKS (Solo vs Agent Team) ---
            ctk.CTkLabel(
                inner,
                text="How should GENO handle your tasks?",
                font=(FONT_FAMILY, 14, "bold"),
                text_color=TEXT_PRIMARY,
                anchor="w",
            ).pack(anchor="w", pady=(0, 10))

            def _pick_mode(new_m: str):
                self.backend.update_setting("agent_mode", new_m)
                self._clear_detail_panel()
                self._render_ai_providers_panel()

            c_solo = self._make_choice_card(
                inner,
                icon_char="👤",
                title="Solo",
                desc="One agent handles your task from start to finish.",
                hint="Best for simple tasks and quick responses.",
                selected=(cur_mode == "solo"),
                on_click=lambda: _pick_mode("solo"),
            )
            c_solo.pack(fill="x", pady=(0, 8))

            c_team = self._make_choice_card(
                inner,
                icon_char="👥",
                title="Agent Team",
                desc="A coordinator delegates work to specialized agents and combines their results.",
                hint="Best for complex tasks — simple tasks still run directly to save tokens.",
                selected=(cur_mode == "team"),
                on_click=lambda: _pick_mode("team"),
            )
            c_team.pack(fill="x")

            tk.Frame(inner, height=1, bg="#2A2A30", bd=0, highlightthickness=0).pack(fill="x", pady=(14, 10))
            foot = ctk.CTkFrame(inner, fg_color="transparent")
            foot.pack(fill="x")
            ctk.CTkButton(
                foot,
                text="Back",
                width=64,
                height=32,
                fg_color="transparent",
                hover_color=BG_CARD,
                text_color="#4E4E56",
                font=(FONT_FAMILY, 11.5),
                state="disabled",
            ).pack(side="left")
            ctk.CTkButton(
                foot,
                text="Continue",
                width=104,
                height=34,
                corner_radius=17,
                fg_color=ACCENT_RED,
                hover_color=ACCENT_RED_HOV,
                text_color=TEXT_DARK,
                font=(FONT_FAMILY, 11.5, "bold"),
                command=lambda: _go_step(1),
            ).pack(side="right")
            return

        # --- STEP 2: MODEL API (+ Subagent model pipe when Team) ---
        ctk.CTkLabel(
            inner,
            text="Connect the coordinator" if cur_mode == "team" else "Connect your model",
            font=(FONT_FAMILY, 14, "bold"),
            text_color=TEXT_PRIMARY,
            anchor="w",
        ).pack(anchor="w")
        ctk.CTkLabel(
            inner,
            text=(
                "The coordinator plans complex work and hands it to fast subagents."
                if cur_mode == "team"
                else "One model handles each task from start to finish."
            ),
            font=(FONT_FAMILY, 11),
            text_color=TEXT_SECONDARY,
            anchor="w",
        ).pack(anchor="w", pady=(2, 12))

        # Provider + Model name side-by-side (`pf-row`)
        pf_row = ctk.CTkFrame(inner, fg_color="transparent")
        pf_row.pack(fill="x", pady=(0, 10))
        pf_row.grid_columnconfigure(0, weight=1, uniform="pf2")
        pf_row.grid_columnconfigure(1, weight=1, uniform="pf2")

        p_col = ctk.CTkFrame(pf_row, fg_color="transparent")
        p_col.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ctk.CTkLabel(p_col, text="PROVIDER", font=(FONT_FAMILY, 8.5, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 4))
        self.provider_dd = ModernDropdown(
            p_col,
            root_window=self.winfo_toplevel(),
            options=list(PROVIDER_NAMES),
            initial=cur_prov,
            on_change=self._on_provider_changed,
            height=36,
            font_size=11,
        )
        self.provider_dd.pack(fill="x")

        m_col = ctk.CTkFrame(pf_row, fg_color="transparent")
        m_col.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        ctk.CTkLabel(m_col, text="MODEL NAME", font=(FONT_FAMILY, 8.5, "bold"), text_color=TEXT_SECONDARY).pack(anchor="w", pady=(0, 4))
        self.model_entry = ctk.CTkEntry(
            m_col,
            height=36,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            placeholder_text=spec.default_model,
            placeholder_text_color="#6E6E74",
            font=(FONT_MONO, 10.5),
        )
        self.model_entry.insert(0, saved_model_id)
        self.model_entry.pack(fill="x")
        self.model_entry.bind("<FocusIn>", lambda _e: self.model_entry.configure(border_color=ACCENT_RED))
        self.model_entry.bind("<FocusOut>", lambda _e: self.model_entry.configure(border_color=BORDER_INPUT))

        def _sync_subagent_from_model(_e=None):
            if not getattr(self, "_subagent_tracks_model", False):
                return
            sub_e = getattr(self, "subagent_entry", None)
            if sub_e is None or not sub_e.winfo_exists():
                return
            m_txt = (self.model_entry.get() or "").strip()
            sub_e.delete(0, "end")
            if m_txt:
                sub_e.insert(0, m_txt)
            sub_e.configure(placeholder_text=m_txt or spec.default_model)

        self.model_entry.bind("<KeyRelease>", _sync_subagent_from_model, add="+")
        self.model_entry._entry.bind("<<GenoAfterPaste>>", _sync_subagent_from_model, add="+")

        # API Key row
        k_hdr = ctk.CTkFrame(inner, fg_color="transparent")
        k_hdr.pack(fill="x", pady=(0, 4))
        ctk.CTkLabel(k_hdr, text="API KEY", font=(FONT_FAMILY, 8.5, "bold"), text_color=TEXT_SECONDARY).pack(side="left")
        if has_llm_key:
            ctk.CTkLabel(k_hdr, text="saved", font=(FONT_FAMILY, 9.5, "bold"), text_color=TEXT_GREEN).pack(side="left", padx=(6, 0))

        key_row = ctk.CTkFrame(inner, fg_color="transparent")
        key_row.pack(fill="x")
        key_row.grid_columnconfigure(0, weight=1)
        key_row.grid_columnconfigure(1, weight=0)

        self.api_key_entry = ctk.CTkEntry(
            key_row,
            height=36,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            placeholder_text="Paste your API key",
            placeholder_text_color="#6E6E74",
            show="•",
            font=(FONT_FAMILY, 11),
        )
        if prov_cfg.get("api_key"):
            self.api_key_entry.insert(0, prov_cfg["api_key"])
            self.api_key_entry._entry.configure(show="•")
        self.api_key_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        def _on_key_input(_e):
            self.api_key_entry._entry.configure(show="•")
            self._sync_save_key_button()

        self.api_key_entry.bind("<FocusIn>", lambda _e: self.api_key_entry.configure(border_color=ACCENT_RED), add="+")
        self.api_key_entry.bind("<FocusOut>", lambda _e: self.api_key_entry.configure(border_color=BORDER_INPUT), add="+")
        self.api_key_entry.bind("<KeyPress>", lambda _e: self.api_key_entry._entry.configure(show="•"), add="+")
        self.api_key_entry.bind("<KeyRelease>", _on_key_input, add="+")
        self.api_key_entry._entry.bind("<<GenoAfterPaste>>", _on_key_input, add="+")

        self.save_key_btn = ctk.CTkButton(
            key_row,
            text="Save",
            width=64,
            height=36,
            corner_radius=18,
            font=(FONT_FAMILY, 11, "bold"),
            text_color=TEXT_DARK,
            command=self._save_provider_key,
        )
        self.save_key_btn.grid(row=0, column=1, sticky="e")
        self._sync_save_key_button()

        # Subagent model section (`↓ DELEGATES` -> crimson sub-box) when Agent Team is selected
        self.subagent_entry = None
        self.subagent_hdr_lbl = None
        if cur_mode == "team":
            self._subagent_tracks_model = (sub_val == saved_model_id)
            pipe = ctk.CTkFrame(inner, fg_color="transparent")
            pipe.pack(fill="x", pady=(6, 4))
            ctk.CTkLabel(
                pipe,
                text="│  ↓  D E L E G A T E S",
                font=(FONT_FAMILY, 9.5, "bold"),
                text_color=ACCENT_RED,
            ).pack(anchor="center")

            sub_box = ctk.CTkFrame(
                inner,
                fg_color="#140B0B",
                border_width=1,
                border_color="#4A2523",
                corner_radius=12,
            )
            sub_box.pack(fill="x")
            sub_in = ctk.CTkFrame(sub_box, fg_color="transparent")
            sub_in.pack(fill="x", padx=12, pady=10)

            self.subagent_hdr_lbl = ctk.CTkLabel(
                sub_in,
                text=f"SUBAGENT MODEL  ·  {cur_prov.upper()}",
                font=(FONT_FAMILY, 8.5, "bold"),
                text_color=TEXT_SECONDARY,
            )
            self.subagent_hdr_lbl.pack(anchor="w", pady=(0, 4))

            self.subagent_entry = ctk.CTkEntry(
                sub_in,
                height=36,
                corner_radius=10,
                fg_color=BG_INPUT,
                border_width=1,
                border_color=BORDER_INPUT,
                text_color=TEXT_PRIMARY,
                placeholder_text=saved_model_id,
                placeholder_text_color="#6E6E74",
                font=(FONT_MONO, 10.5),
            )
            self.subagent_entry.insert(0, sub_val)
            self.subagent_entry.pack(fill="x")

            def _on_subagent_edit(_e=None):
                s_txt = (self.subagent_entry.get() or "").strip()
                m_txt = (self.model_entry.get() or "").strip()
                self._subagent_tracks_model = (not s_txt) or (s_txt == m_txt)

            self.subagent_entry.bind("<FocusIn>", lambda _e: self.subagent_entry.configure(border_color=ACCENT_RED), add="+")
            self.subagent_entry.bind("<FocusOut>", lambda _e: self.subagent_entry.configure(border_color=BORDER_INPUT), add="+")
            self.subagent_entry.bind("<KeyRelease>", _on_subagent_edit, add="+")
            self.subagent_entry._entry.bind("<<GenoAfterPaste>>", _on_subagent_edit, add="+")

            note_row = ctk.CTkFrame(sub_in, fg_color="transparent")
            note_row.pack(fill="x", pady=(8, 0))
            ctk.CTkLabel(
                note_row,
                text="auto",
                font=(FONT_FAMILY, 9, "bold"),
                fg_color="#102117",
                text_color=TEXT_GREEN,
                corner_radius=8,
                padx=7,
                pady=1,
            ).pack(side="left", padx=(0, 6))
            ctk.CTkLabel(
                note_row,
                text="Defaults to Model name. Type a faster model if you want cheaper subagents.",
                font=(FONT_FAMILY, 10),
                text_color=TEXT_SECONDARY,
                anchor="w",
            ).pack(side="left", fill="x", expand=True)

        # Wizard Footer: Back | Finish
        tk.Frame(inner, height=1, bg="#2A2A30", bd=0, highlightthickness=0).pack(fill="x", pady=(14, 10))
        foot = ctk.CTkFrame(inner, fg_color="transparent")
        foot.pack(fill="x")
        ctk.CTkButton(
            foot,
            text="Back",
            width=64,
            height=32,
            fg_color="transparent",
            hover_color="#23232A",
            text_color=TEXT_SECONDARY,
            font=(FONT_FAMILY, 11.5),
            command=lambda: _go_step(0),
        ).pack(side="left")

        def _finish_wizard():
            # Persist edited model name & subagent model seamlessly even if key was already saved
            prov_now = self.provider_dd.selected
            spec_now = get_provider(prov_now)
            m_now = (self.model_entry.get() or "").strip() or spec_now.default_model
            k_now = (self.api_key_entry.get() or "").strip()
            if k_now:
                self.backend.save_api_key(spec_now.name, m_now, k_now)
            else:
                self.backend.update_setting("selected_provider", spec_now.name)
                self.backend.update_setting("llm_model", m_now)
            if cur_mode == "team" and self.subagent_entry is not None and self.subagent_entry.winfo_exists():
                sub_now = (self.subagent_entry.get() or "").strip() or m_now
                self.backend.update_setting("subagent_model", sub_now)
            self._wiz_view = "summary"
            self._refresh_hub_in_use_badges()
            self._clear_detail_panel()
            self._render_ai_providers_panel()

        ctk.CTkButton(
            foot,
            text="Finish",
            width=96,
            height=34,
            corner_radius=17,
            fg_color=ACCENT_RED,
            hover_color=ACCENT_RED_HOV,
            text_color=TEXT_DARK,
            font=(FONT_FAMILY, 11.5, "bold"),
            command=_finish_wizard,
        ).pack(side="right")

    def _on_stt_provider_changed(self, provider: str):
        spec = get_stt_provider(provider)
        cfg = self.backend.state.get("stt_provider_configs", {}).get(
            spec.name, {"model_name": spec.default_model, "api_key": ""}
        )
        saved_model_id = (cfg.get("model_name") or spec.default_model).strip()
        self.stt_model_entry.delete(0, "end")
        self.stt_model_entry.configure(placeholder_text=spec.default_model)
        self.stt_model_entry.insert(0, saved_model_id)

        self.stt_api_key_entry.delete(0, "end")
        if cfg.get("api_key"):
            self.stt_api_key_entry.insert(0, cfg["api_key"])
            self.stt_api_key_entry._entry.configure(show="•")
        self._sync_save_stt_key_button()

    def _sync_save_stt_key_button(self):
        if not hasattr(self, "save_stt_key_btn") or not self.save_stt_key_btn.winfo_exists():
            return
        has_key = len(self.stt_api_key_entry.get().strip()) > 0
        if has_key:
            self.save_stt_key_btn.configure(fg_color=ACCENT_RED, hover_color=ACCENT_RED_HOV, state="normal")
        else:
            self.save_stt_key_btn.configure(fg_color=ACCENT_RED_DIM, hover_color=ACCENT_RED_DIM, state="disabled")

    def _save_stt_provider_key(self):
        provider = self.stt_provider_dd.selected
        spec = get_stt_provider(provider)
        model_name = (self.stt_model_entry.get() or "").strip() or spec.default_model
        api_key = self.stt_api_key_entry.get().strip()
        if not api_key:
            return
        ok, _err_msg = self.backend.save_stt_api_key(spec.name, model_name, api_key)
        if not ok:
            self.show_toast("Could not save Speech-to-Text API key securely on this system.", accent=ACCENT_RED, duration_ms=5000)
            return
        self._speech_mode = "cloud"
        self._speech_editing = False
        self._render_offline_voice_row(force=True)
        self.show_toast(f"Speech-to-Text saved: {spec.name} ({model_name})", accent=TEXT_GREEN)

    def _on_provider_changed(self, provider: str):
        spec = get_provider(provider)
        self.backend.state["selected_provider"] = spec.name
        cfg = self.backend.state.get("provider_configs", {}).get(
            spec.name, {"model_name": spec.default_model, "api_key": ""}
        )
        saved_model_id = (cfg.get("model_name") or spec.default_model).strip()
        # Reset subagent model override so it defaults to the new provider's Model name in-place
        self.backend.state["subagent_model"] = ""
        self._subagent_tracks_model = True
        self.model_entry.delete(0, "end")
        self.model_entry.configure(placeholder_text=spec.default_model)
        self.model_entry.insert(0, saved_model_id)

        sub_e = getattr(self, "subagent_entry", None)
        if sub_e is not None and sub_e.winfo_exists():
            sub_e.delete(0, "end")
            sub_e.configure(placeholder_text=saved_model_id)
            sub_e.insert(0, saved_model_id)
        sub_hdr = getattr(self, "subagent_hdr_lbl", None)
        if sub_hdr is not None and sub_hdr.winfo_exists():
            sub_hdr.configure(text=f"SUBAGENT MODEL  ·  {spec.name.upper()}")

        self.api_key_entry.delete(0, "end")
        if cfg.get("api_key"):
            self.api_key_entry.insert(0, cfg["api_key"])
            self.api_key_entry._entry.configure(show="•")
        self._sync_save_key_button()

    def _sync_save_key_button(self):
        has_key = len(self.api_key_entry.get().strip()) > 0
        if has_key:
            self.save_key_btn.configure(fg_color=ACCENT_RED, hover_color=ACCENT_RED_HOV, state="normal")
        else:
            self.save_key_btn.configure(fg_color=ACCENT_RED_DIM, hover_color=ACCENT_RED_DIM, state="disabled")

    def _save_provider_key(self):
        provider = self.provider_dd.selected
        spec = get_provider(provider)
        model_name = (self.model_entry.get() or "").strip() or spec.default_model
        api_key = self.api_key_entry.get().strip()
        if not api_key:
            return
        ok, _err_msg = self.backend.save_api_key(spec.name, model_name, api_key)
        if not ok:
            self.show_toast("Could not save API key securely on this system.", accent=ACCENT_RED, duration_ms=5000)
            return
        sub_e = getattr(self, "subagent_entry", None)
        if sub_e is not None and sub_e.winfo_exists():
            sub_now = (sub_e.get() or "").strip() or model_name
            self.backend.update_setting("subagent_model", sub_now)
        self._refresh_hub_in_use_badges()
        # If provider doesn't include Whisper STT (e.g. DeepSeek/Gemini) and user has no STT configured yet,
        # surface a helpful amber tip instead of letting the mic fail silently later.
        needs_stt_tip = False
        if spec.name not in ("Groq", "OpenAI"):
            try:
                from audio.audio_convert import has_any_stt_backend

                needs_stt_tip = not has_any_stt_backend()
            except Exception:
                needs_stt_tip = False
        if needs_stt_tip:
            self.show_toast(
                f"Saved {spec.name} ({model_name}) · Tip: add a Groq key or download Offline Whisper for voice.",
                accent="#F59E0B",
                duration_ms=6500,
            )
        else:
            self.show_toast(f"API key saved for {spec.name} ({model_name})", accent=TEXT_GREEN)

    # --- DETAIL PANEL 2: LOCAL MODELS (OLLAMA LLM ONLY) ---
    def _current_whisper_ui_sig(self):
        w_dl = self.backend.state.get("whisper_download") or {}
        return (
            bool(self.backend.state.get("whisper_offline_installed", False)),
            bool(self.backend.state.get("process_offline", False)),
            str(self.backend.state.get("stt_mode") or "subscription"),
            str(w_dl.get("status") or ""),
            round(float(w_dl.get("percent") or 0.0), 1),
        )

    def _current_llm_ui_sig(self):
        l_dl = self.backend.state.get("llm_download") or {}
        return (
            bool(self.backend.state.get("ollama_installed", False)),
            bool(self.backend.state.get("can_use_local", False)),
            tuple(self.backend.state.get("installed_ollama_models") or []),
            str(self.backend.state.get("local_llm_model") or ""),
            str(self.backend.state.get("ai_mode") or ""),
            str(l_dl.get("status") or ""),
            round(float(l_dl.get("percent") or 0.0), 1),
        )

    def _on_window_focus_refresh_local(self, event=None):
        # Ignore child-widget <FocusIn> events (Tk propagates <FocusIn> to the toplevel for every click!)
        if event is not None:
            try:
                if event.widget is not self.winfo_toplevel():
                    return
            except Exception:
                return
        if not self.winfo_exists() or not self.winfo_ismapped():
            return
        if self.whisper_downloading or self.llm_downloading:
            return
        self._refresh_local_status_async()

    def _schedule_local_status_watchdog(self):
        """Periodically verify Whisper & Ollama presence on disk without spamming refreshes."""
        if not self.winfo_exists():
            return

        def _tick():
            self._local_watchdog_job = None
            if not self.winfo_exists():
                return
            if self.winfo_ismapped() and not (self.whisper_downloading or self.llm_downloading):
                self._refresh_local_status_async()
            self._schedule_local_status_watchdog()

        self._local_watchdog_job = self.after(20000, _tick)

    def _refresh_local_status_async(self, force_redraw: bool = False):
        """Check real Whisper + Ollama installation status off the GUI thread (throttled)."""
        if self._local_refresh_inflight:
            return
        now = time.monotonic()
        if not force_redraw and (now - self._last_local_refresh_ts) < 10.0:
            return
        self._last_local_refresh_ts = now
        self._local_refresh_inflight = True

        def _worker():
            try:
                self.backend.refresh_local_status()
            except Exception:
                self._local_refresh_inflight = False
                return
            self._local_refresh_inflight = False
            if self.winfo_exists():
                self.after(0, lambda f=force_redraw: self._apply_refreshed_local_ui(force_redraw=f))

        threading.Thread(target=_worker, name="geno-local-status", daemon=True).start()

    def _apply_refreshed_local_ui(self, force_redraw: bool = False):
        if not self.winfo_exists():
            return
        # Update Voice Processing ONLY on real Whisper install/download state change,
        # and NEVER clobber an active Cloud STT edit form.
        if not self.whisper_downloading and not self._speech_editing:
            w_sig = self._current_whisper_ui_sig()
            if force_redraw or w_sig != self._last_whisper_ui_sig:
                self._last_whisper_ui_sig = w_sig
                self._render_offline_voice_row(force=False)

        if (
            self.active_hub_idx == 2
            and hasattr(self, "local_inner")
            and self.local_inner.winfo_exists()
            and not self.llm_downloading
        ):
            l_sig = self._current_llm_ui_sig()
            # Avoid closing the "Download another model" drawer unless installed state actually changed
            if force_redraw or l_sig != self._last_llm_ui_sig:
                self._last_llm_ui_sig = l_sig
                self._draw_local_models_state()

    def _render_local_models_panel(self):
        panel = ctk.CTkFrame(
            self.detail_container,
            fg_color=BG_CARD,
            border_width=1.2,
            border_color=BORDER_ACTIVE,
            corner_radius=16,
        )
        panel.pack(fill="x", pady=(48, 0))

        self.local_inner = ctk.CTkFrame(panel, fg_color="transparent")
        self.local_inner.pack(fill="both", expand=True, padx=22, pady=20)
        self._last_llm_ui_sig = self._current_llm_ui_sig()
        self._draw_local_models_state()
        self._refresh_local_status_async()

    def _draw_local_models_state(self):
        for w in self.local_inner.winfo_children():
            w.destroy()

        ollama_ok = bool(self.backend.state.get("ollama_installed", False))
        can_use_local = bool(self.backend.state.get("can_use_local", False))
        active_local_model = str(self.backend.state.get("local_llm_model") or "").strip()
        installed_list = self.backend.state.get("installed_ollama_models") or []
        l_dl = self.backend.state.get("llm_download") or {}
        l_interrupted = (not can_use_local) and (l_dl.get("status") == "interrupted")

        ctk.CTkLabel(
            self.local_inner,
            text="LOCAL AI MODEL · OLLAMA",
            font=(FONT_FAMILY, 10, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w")

        if can_use_local:
            headline = f"Ready · {active_local_model}" if active_local_model else "Installed and ready"
            head_col = TEXT_GREEN
            count_note = f" ({len(installed_list)} installed)" if len(installed_list) > 1 else ""
            sub_msg = f"Ollama is installed and ready on this device{count_note}."
            sub_col = TEXT_SECONDARY
        elif l_interrupted:
            l_pct = float(l_dl.get("percent") or 0.0)
            headline = f"Interrupted ({l_pct:.0f}%)"
            head_col = "#F59E0B"
            sub_msg = str(l_dl.get("message") or "Download interrupted — click Resume to continue.")
            sub_col = "#F59E0B"
        elif ollama_ok:
            headline = "No local model downloaded"
            head_col = ACCENT_RED
            sub_msg = "Ollama detected — download the best compatible LLM for your hardware."
            sub_col = TEXT_SECONDARY
        else:
            headline = "Not installed"
            head_col = ACCENT_RED
            sub_msg = "Installs Ollama and downloads the best compatible LLM for your device."
            sub_col = TEXT_SECONDARY

        ctk.CTkLabel(
            self.local_inner,
            text=headline,
            font=(FONT_FAMILY, 17, "bold"),
            text_color=head_col,
        ).pack(anchor="w", pady=(4, 4))

        self.llm_status_lbl = ctk.CTkLabel(
            self.local_inner,
            text=sub_msg,
            font=(FONT_FAMILY, 11.5),
            text_color=sub_col,
            justify="left",
            anchor="w",
            wraplength=390,
        )
        self.llm_status_lbl.pack(anchor="w", pady=(0, 12))

        self.llm_progress = ctk.CTkProgressBar(
            self.local_inner,
            height=6,
            corner_radius=3,
            fg_color="#2D2D33",
            progress_color=ACCENT_RED,
        )
        self.llm_progress.set((float(l_dl.get("percent") or 0.0) / 100.0) if l_interrupted else (1.0 if can_use_local else 0.0))
        if l_interrupted or self.llm_downloading:
            self.llm_progress.pack(fill="x", pady=(0, 12))

        self._llm_btn_row = ctk.CTkFrame(self.local_inner, fg_color="transparent")
        self._llm_btn_row.pack(fill="x")

        if can_use_local:
            # If user has multiple downloaded Ollama models, allow switching active local model
            if len(installed_list) > 1:
                sel_row = ctk.CTkFrame(self.local_inner, fg_color="transparent")
                sel_row.pack(fill="x", pady=(0, 12), before=self._llm_btn_row)
                ctk.CTkLabel(
                    sel_row,
                    text="INSTALLED MODELS",
                    font=(FONT_FAMILY, 9.5, "bold"),
                    text_color=TEXT_SECONDARY,
                ).pack(anchor="w", pady=(0, 5))
                cur_sel = active_local_model if active_local_model in installed_list else installed_list[0]
                self.local_model_dd = ModernDropdown(
                    sel_row,
                    root_window=self.winfo_toplevel(),
                    options=list(installed_list),
                    initial=cur_sel,
                    on_change=self._on_local_model_selected,
                )
                self.local_model_dd.pack(fill="x")

            # Model(s) downloaded -> show `Use model` + `Download another model` side by side
            is_local_active = self.backend.state.get("ai_mode") == "local"
            self.local_mode_btn = ctk.CTkButton(
                self._llm_btn_row,
                text="Active ✓" if is_local_active else "Use model",
                width=120,
                height=38,
                corner_radius=19,
                fg_color=ACCENT_RED_BG if is_local_active else ACCENT_RED,
                hover_color="#2A1718" if is_local_active else ACCENT_RED_HOV,
                border_width=1 if is_local_active else 0,
                border_color=ACCENT_RED if is_local_active else ACCENT_RED,
                text_color=ACCENT_RED if is_local_active else TEXT_DARK,
                font=(FONT_FAMILY, 12, "bold"),
                command=self._activate_local_mode,
            )
            self.local_mode_btn.pack(side="left", padx=(0, 10))

            self.llm_dl_btn = ctk.CTkButton(
                self._llm_btn_row,
                text="Cancel" if self.llm_downloading else "Download another model",
                width=172,
                height=38,
                corner_radius=19,
                fg_color="#2A1718" if self.llm_downloading else BG_INPUT,
                hover_color="#3B1D1F" if self.llm_downloading else "#202026",
                border_width=1,
                border_color=ACCENT_RED if self.llm_downloading else BORDER_INPUT,
                text_color=ACCENT_RED if self.llm_downloading else TEXT_PRIMARY,
                font=(FONT_FAMILY, 12, "bold"),
                command=self._toggle_download_another_row,
            )
            self.llm_dl_btn.pack(side="left")

            # Hidden-by-default inline drawer to enter/pick another model tag to download
            self._another_model_row = ctk.CTkFrame(self.local_inner, fg_color="transparent")
        else:
            # No local model installed yet -> show ONLY Download LLM / Resume / Cancel (hide Use model until ready)
            self.local_mode_btn = None
            self._another_model_row = None
            l_btn_text = (
                "Cancel" if self.llm_downloading
                else ("Resume" if l_interrupted else "Download LLM")
            )
            self.llm_dl_btn = ctk.CTkButton(
                self._llm_btn_row,
                text=l_btn_text,
                width=136,
                height=38,
                corner_radius=19,
                fg_color="#2A1718" if self.llm_downloading else ACCENT_RED,
                hover_color="#3B1D1F" if self.llm_downloading else ACCENT_RED_HOV,
                text_color=ACCENT_RED if self.llm_downloading else TEXT_DARK,
                font=(FONT_FAMILY, 12, "bold"),
                command=self._trigger_local_llm_download,
            )
            self.llm_dl_btn.pack(side="left")

    def _on_local_model_selected(self, model_name: str):
        self.backend.set_local_llm_model(model_name)
        self.show_toast(f"Selected local model: {model_name}", accent=TEXT_GREEN)

    def _toggle_download_another_row(self):
        if self.llm_downloading:
            if self._llm_cancel_event is not None:
                self._llm_cancel_event.set()
            return
        row = getattr(self, "_another_model_row", None)
        if row is None or not row.winfo_exists():
            self._trigger_local_llm_download()
            return
        if row.winfo_ismapped():
            row.pack_forget()
            return

        for w in row.winfo_children():
            w.destroy()

        from local_models import get_suggested_additional_models

        installed = self.backend.state.get("installed_ollama_models") or []
        suggested = get_suggested_additional_models(exclude_models=installed)
        default_next = suggested[0] if suggested else "llama3.2:3b"

        row.pack(fill="x", pady=(12, 0))
        ctk.CTkLabel(
            row,
            text="MODEL TAG (OLLAMA)",
            font=(FONT_FAMILY, 9.5, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(anchor="w", pady=(0, 5))

        input_row = ctk.CTkFrame(row, fg_color="transparent")
        input_row.pack(fill="x")
        input_row.grid_columnconfigure(0, weight=1)

        self._another_model_entry = ctk.CTkEntry(
            input_row,
            height=38,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            placeholder_text="e.g. qwen3:4b, gemma3:4b, llama3.2:3b",
            placeholder_text_color="#6E6E74",
            font=(FONT_MONO, 12),
        )
        self._another_model_entry.insert(0, default_next)
        self._another_model_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self._another_model_entry.bind("<FocusIn>", lambda _e: self._another_model_entry.configure(border_color=ACCENT_RED), add="+")
        self._another_model_entry.bind("<FocusOut>", lambda _e: self._another_model_entry.configure(border_color=BORDER_INPUT), add="+")

        ctk.CTkButton(
            input_row,
            text="Download",
            width=96,
            height=38,
            corner_radius=19,
            fg_color=ACCENT_RED,
            hover_color=ACCENT_RED_HOV,
            text_color=TEXT_DARK,
            font=(FONT_FAMILY, 12, "bold"),
            command=lambda: self._trigger_local_llm_download(
                target_model=(self._another_model_entry.get() or "").strip() or default_next
            ),
        ).grid(row=0, column=1, sticky="e")

    def _activate_local_mode(self):
        # Live re-verify on disk in case user just removed Ollama or the model externally
        try:
            self.backend.refresh_local_status()
        except Exception:
            pass
        if not self.backend.state.get("can_use_local", False):
            self._last_llm_ui_sig = self._current_llm_ui_sig()
            if hasattr(self, "local_inner") and self.local_inner.winfo_exists():
                self._draw_local_models_state()
            self.show_toast("Local model or Ollama was removed — download it again first.", accent=ACCENT_RED)
            return
        self.backend.set_ai_mode("local")
        self._refresh_hub_in_use_badges()
        if getattr(self, "local_mode_btn", None) is not None and self.local_mode_btn.winfo_exists():
            self.local_mode_btn.configure(
                text="Active ✓",
                fg_color=ACCENT_RED_BG,
                border_width=1,
                border_color=ACCENT_RED,
                text_color=ACCENT_RED,
            )
        model_name = self.backend.state.get("local_llm_model") or "Ollama"
        self.show_toast(f"Local mode active ({model_name})", accent=TEXT_GREEN)

    def _trigger_whisper_download(self):
        if self.whisper_downloading:
            if self._whisper_cancel_event is not None:
                self._whisper_cancel_event.set()
            return
        self.whisper_downloading = True
        self._whisper_cancel_event = threading.Event()
        self._render_offline_voice_row()

        def on_progress(pct, status_txt, _comp, _tot):
            if self.winfo_exists():
                self.after(0, lambda p=pct, s=status_txt: self._update_whisper_progress_ui(p, s))

        def on_done(res):
            if self.winfo_exists():
                self.after(0, lambda r=res: self._finish_whisper_download_ui(r))

        self.backend.start_whisper_download(on_progress, on_done, cancel_event=self._whisper_cancel_event)

    def _update_whisper_progress_ui(self, pct: float, status_txt: str):
        prog = getattr(self, "whisper_progress", None)
        if prog is not None and prog.winfo_exists():
            prog.set(max(0.0, min(1.0, float(pct) / 100.0)))
        lbl = getattr(self, "whisper_status_lbl", None)
        if lbl is not None and lbl.winfo_exists():
            lbl.configure(text=status_txt, text_color=TEXT_PRIMARY)

    def _finish_whisper_download_ui(self, res: dict):
        self.whisper_downloading = False
        self._whisper_cancel_event = None
        self._render_offline_voice_row()
        if res.get("success"):
            self.show_toast("Offline voice model ready — you can enable Process voice offline now.", accent=TEXT_GREEN)
        elif res.get("cancelled"):
            self.show_toast("Voice model download paused — click Resume anytime.", accent="#F59E0B")
        else:
            err = str(res.get("error") or "Download interrupted")[:80]
            self.show_toast(f"Voice model download failed: {err}", accent=ACCENT_RED, duration_ms=4500)

    def _trigger_local_llm_download(self, target_model=None):
        if self.llm_downloading:
            if self._llm_cancel_event is not None:
                self._llm_cancel_event.set()
            return
        self.llm_downloading = True
        self._llm_cancel_event = threading.Event()

        another_row = getattr(self, "_another_model_row", None)
        if another_row is not None and another_row.winfo_exists() and another_row.winfo_ismapped():
            another_row.pack_forget()

        if hasattr(self, "llm_progress") and self.llm_progress.winfo_exists():
            self.llm_progress.pack(fill="x", pady=(0, 12), before=self._llm_btn_row)
            self.llm_progress.set(0.02)
        if hasattr(self, "llm_dl_btn") and self.llm_dl_btn.winfo_exists():
            self.llm_dl_btn.configure(
                text="Cancel",
                fg_color="#2A1718",
                hover_color="#3B1D1F",
                text_color=ACCENT_RED,
            )
        if hasattr(self, "llm_status_lbl") and self.llm_status_lbl.winfo_exists():
            init_txt = f"Preparing {target_model}..." if target_model else "Checking Ollama & device hardware..."
            self.llm_status_lbl.configure(text=init_txt, text_color=TEXT_PRIMARY)

        def on_progress(pct, status_txt, _comp, _tot):
            if self.winfo_exists():
                self.after(0, lambda p=pct, s=status_txt: self._update_llm_progress_ui(p, s))

        def on_done(res):
            if self.winfo_exists():
                self.after(0, lambda r=res: self._finish_local_llm_download_ui(r))

        self.backend.start_local_llm_download(
            on_progress,
            on_done,
            cancel_event=self._llm_cancel_event,
            target_model=target_model,
        )

    def _update_llm_progress_ui(self, pct: float, status_txt: str):
        if hasattr(self, "llm_progress") and self.llm_progress.winfo_exists():
            self.llm_progress.set(max(0.0, min(1.0, float(pct) / 100.0)))
        if hasattr(self, "llm_status_lbl") and self.llm_status_lbl.winfo_exists():
            self.llm_status_lbl.configure(text=status_txt, text_color=TEXT_PRIMARY)

    def _finish_local_llm_download_ui(self, res: dict):
        self.llm_downloading = False
        self._llm_cancel_event = None
        if hasattr(self, "local_inner") and self.local_inner.winfo_exists():
            self._draw_local_models_state()
        if res.get("success"):
            model_name = res.get("selected_model") or self.backend.state.get("local_llm_model") or "Local LLM"
            self.show_toast(f"Local LLM ready ({model_name}) — click Use local mode to activate.", accent=TEXT_GREEN)
        elif res.get("cancelled"):
            self.show_toast("Local LLM download paused — click Resume anytime.", accent="#F59E0B")
        else:
            err = str(res.get("error") or "Download interrupted")[:90]
            self.show_toast(f"Local LLM stopped: {err} (see Logs)", accent=ACCENT_RED, duration_ms=5500)

    # ==========================================================================
    #  SECTION 3: MCP CLIENT + CONNECT AS MCP (SERVER)
    # ==========================================================================
    def _build_mcp_section(self):
        card = self._make_card(self.content)
        card.pack(fill="x", pady=(0, 24))

        self._card_section_label(card, "C O N N E C T   A S   M C P")

        self._make_mcp_row(card, "BASE URL", self.backend.state["mcp_base_url"], row_key="url")
        self._make_mcp_row(card, "API KEY", self.backend.state["mcp_api_key"], row_key="key", bottom_pad=18)

        if not self._mcp_click_bound:
            self.winfo_toplevel().bind("<Button-1>", self._on_mcp_outside_click, add="+")
            self._mcp_click_bound = True

    def _build_mcp_client_section(self):
        """MCP Client card: HTTP/stdio Add form, Connected apps (Live Status/OAuth/Test/Edit/Toggle/Delete), and App Catalog."""
        from mcp_registry import load_mcp_servers

        self._mcp_client_servers = load_mcp_servers()
        self._mcp_client_adding = False
        self._mcp_client_add_transport = "HTTP"
        self._mcp_client_add_auth = "API Key"
        self._mcp_client_add_perm = "Ask Writes"
        self._mcp_client_add_error = ""
        self._mcp_client_editing_id = None
        self._mcp_client_edit_perm = "Ask Writes"
        self._mcp_client_edit_error = ""
        self._mcp_client_confirm_delete_id = None
        self._mcp_client_tests: dict[str, tuple[str, str]] = {}  # id -> ("testing"|"ok"|"err"|"oauth", detail)
        self._mcp_client_live_status: dict[str, dict] = {}  # id -> daemon mcp_status entry

        self._mcp_client_card = self._make_card(self.content)
        self._mcp_client_card.pack(fill="x", pady=(0, 14))
        self._render_mcp_client_card()
        self._mcp_client_refresh_live_status()

    @staticmethod
    def _mcp_perm_label_to_mode(label: str) -> str:
        return {
            "Ask Writes": "ask_write",
            "Ask All": "ask",
            "Allow All": "allow",
            "Deny": "deny",
        }.get((label or "").strip(), "ask_write")

    @staticmethod
    def _mcp_perm_mode_to_label(mode: str) -> str:
        return {
            "ask_write": "Ask Writes",
            "ask": "Ask All",
            "allow": "Allow All",
            "deny": "Deny",
        }.get((mode or "ask_write").strip().lower(), "Ask Writes")

    @staticmethod
    def _mcp_parse_env_pairs(raw: str) -> dict[str, str]:
        out: dict[str, str] = {}
        for chunk in (raw or "").replace("\n", ",").split(","):
            item = chunk.strip()
            if not item or "=" not in item:
                continue
            k, _, v = item.partition("=")
            ck = k.strip()
            cv = v.strip()
            if ck and cv:
                out[ck] = cv
        return out

    @staticmethod
    def _mcp_format_endpoint(srv: dict) -> str:
        if str(srv.get("transport") or "streamable_http").lower() == "stdio":
            cmd = str(srv.get("command") or "").strip()
            args = srv.get("args") or []
            arg_str = " ".join(str(a) for a in args).strip()
            return f"stdio://{cmd} {arg_str}".strip()
        return str(srv.get("url") or "").strip()

    def _mcp_client_refresh_live_status(self):
        def _worker():
            try:
                from ipc import GenoIPCClient

                reply = GenoIPCClient().get_mcp_status(timeout=1.5)
                if not reply or not reply.get("ok"):
                    return
                live_map = {
                    str(item.get("server_id") or ""): item
                    for item in (reply.get("servers") or [])
                    if isinstance(item, dict) and item.get("server_id")
                }

                def _apply():
                    if not self.winfo_exists():
                        return
                    self._mcp_client_live_status = live_map
                    self._render_mcp_client_card()

                if self.winfo_exists():
                    self.after(0, _apply)
            except Exception:
                pass

        threading.Thread(target=_worker, name="geno-mcp-status", daemon=True).start()

    def _render_mcp_client_card(self):
        card = getattr(self, "_mcp_client_card", None)
        if card is None or not card.winfo_exists():
            return
        for child in card.winfo_children():
            child.destroy()

        from mcp_registry import MCP_APP_CATALOG

        # --- Header row: "M C P   C L I E N T" + Refresh & Add buttons ---
        head = ctk.CTkFrame(card, fg_color="transparent")
        head.pack(fill="x", padx=18, pady=(16, 10))
        ctk.CTkLabel(
            head,
            text="M C P   C L I E N T",
            font=(FONT_FAMILY, 10, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(side="left")

        head_actions = ctk.CTkFrame(head, fg_color="transparent")
        head_actions.pack(side="right")
        ctk.CTkButton(
            head_actions,
            text="Refresh",
            width=70,
            height=30,
            corner_radius=15,
            fg_color=BG_CARD,
            hover_color="#232329",
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 11, "bold"),
            command=self._mcp_client_refresh_live_status,
        ).pack(side="left", padx=(0, 8))

        if not self._mcp_client_adding:
            ctk.CTkButton(
                head_actions,
                text="Add",
                width=66,
                height=30,
                corner_radius=15,
                fg_color=ACCENT_RED,
                hover_color=ACCENT_RED_HOV,
                text_color=TEXT_DARK,
                font=(FONT_FAMILY, 12, "bold"),
                command=self._mcp_client_open_add_form,
            ).pack(side="left")

        # --- Collapsible Add Server Form ---
        if self._mcp_client_adding:
            form = ctk.CTkFrame(card, fg_color="transparent")
            form.pack(fill="x", padx=18, pady=(4, 6))

            # Row 0: Transport switcher (HTTP | Local (stdio))
            r_tr = ctk.CTkFrame(form, fg_color="transparent")
            r_tr.pack(fill="x", pady=(0, 8))
            r_tr.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(
                r_tr, text="TRANSPORT", width=84, anchor="w",
                font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
            ).grid(row=0, column=0, sticky="w", padx=(0, 12))
            tr_holder = ctk.CTkFrame(r_tr, fg_color="transparent")
            tr_holder.grid(row=0, column=1, sticky="w")
            VoiceSegmentedControl(
                tr_holder,
                values=["HTTP", "Local (stdio)"],
                initial=self._mcp_client_add_transport,
                command=self._mcp_client_on_transport_change,
            ).pack(side="left")

            # Row 1: Name
            r_name = ctk.CTkFrame(form, fg_color="transparent")
            r_name.pack(fill="x", pady=(0, 8))
            r_name.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(
                r_name, text="NAME", width=84, anchor="w",
                font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
            ).grid(row=0, column=0, sticky="w", padx=(0, 12))
            self._mcp_add_name_entry = ctk.CTkEntry(
                r_name, height=38, corner_radius=10,
                fg_color=BG_INPUT, border_width=1, border_color=BORDER_INPUT,
                font=(FONT_FAMILY, 12), text_color=TEXT_PRIMARY,
                placeholder_text="e.g. GitHub, Slack, Files",
                placeholder_text_color="#5A5A63",
            )
            self._mcp_add_name_entry.grid(row=0, column=1, sticky="ew")

            is_stdio = self._mcp_client_add_transport == "Local (stdio)"
            self._mcp_add_url_entry = None
            self._mcp_add_key_entry = None
            self._mcp_add_cmd_entry = None
            self._mcp_add_args_entry = None
            self._mcp_add_env_entry = None

            if not is_stdio:
                # Row 2 (HTTP): Base URL
                r_url = ctk.CTkFrame(form, fg_color="transparent")
                r_url.pack(fill="x", pady=(0, 8))
                r_url.grid_columnconfigure(1, weight=1)
                ctk.CTkLabel(
                    r_url, text="BASE URL", width=84, anchor="w",
                    font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
                ).grid(row=0, column=0, sticky="w", padx=(0, 12))
                self._mcp_add_url_entry = ctk.CTkEntry(
                    r_url, height=38, corner_radius=10,
                    fg_color=BG_INPUT, border_width=1,
                    border_color=ACCENT_RED if self._mcp_client_add_error else BORDER_INPUT,
                    font=(FONT_MONO, 12), text_color=TEXT_PRIMARY,
                    placeholder_text="https://mcp.example.com/mcp",
                    placeholder_text_color="#5A5A63",
                )
                self._mcp_add_url_entry.grid(row=0, column=1, sticky="ew")

                # Row 3 (HTTP): Auth method switcher (API Key | OAuth | None)
                r_auth = ctk.CTkFrame(form, fg_color="transparent")
                r_auth.pack(fill="x", pady=(0, 8))
                r_auth.grid_columnconfigure(1, weight=1)
                ctk.CTkLabel(
                    r_auth, text="AUTH", width=84, anchor="w",
                    font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
                ).grid(row=0, column=0, sticky="w", padx=(0, 12))
                auth_holder = ctk.CTkFrame(r_auth, fg_color="transparent")
                auth_holder.grid(row=0, column=1, sticky="w")
                VoiceSegmentedControl(
                    auth_holder,
                    values=["API Key", "OAuth", "None"],
                    initial=self._mcp_client_add_auth,
                    command=self._mcp_client_on_auth_mode_change,
                ).pack(side="left")

                # Row 4 (HTTP): API Key or OAuth hint
                if self._mcp_client_add_auth == "API Key":
                    r_key = ctk.CTkFrame(form, fg_color="transparent")
                    r_key.pack(fill="x", pady=(0, 8))
                    r_key.grid_columnconfigure(1, weight=1)
                    ctk.CTkLabel(
                        r_key, text="API KEY", width=84, anchor="w",
                        font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
                    ).grid(row=0, column=0, sticky="w", padx=(0, 12))
                    self._mcp_add_key_entry = ctk.CTkEntry(
                        r_key, height=38, corner_radius=10, show="•",
                        fg_color=BG_INPUT, border_width=1, border_color=BORDER_INPUT,
                        font=(FONT_MONO, 12), text_color=TEXT_PRIMARY,
                        placeholder_text="Stored strictly in OS Keyring (optional)",
                        placeholder_text_color="#5A5A63",
                    )
                    self._mcp_add_key_entry.grid(row=0, column=1, sticky="ew")
                elif self._mcp_client_add_auth == "OAuth":
                    r_oa = ctk.CTkFrame(form, fg_color="transparent")
                    r_oa.pack(fill="x", pady=(0, 8))
                    r_oa.grid_columnconfigure(1, weight=1)
                    ctk.CTkLabel(
                        r_oa, text="OAUTH 2.0", width=84, anchor="w",
                        font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
                    ).grid(row=0, column=0, sticky="w", padx=(0, 12))
                    ctk.CTkLabel(
                        r_oa,
                        text="Browser OAuth 2.0 PKCE sign-in available via 'Sign In' after adding.",
                        anchor="w",
                        font=(FONT_FAMILY, 11),
                        text_color=TEXT_SECONDARY,
                    ).grid(row=0, column=1, sticky="w")
            else:
                # Row 2 (stdio): Command
                r_cmd = ctk.CTkFrame(form, fg_color="transparent")
                r_cmd.pack(fill="x", pady=(0, 8))
                r_cmd.grid_columnconfigure(1, weight=1)
                ctk.CTkLabel(
                    r_cmd, text="COMMAND", width=84, anchor="w",
                    font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
                ).grid(row=0, column=0, sticky="w", padx=(0, 12))
                self._mcp_add_cmd_entry = ctk.CTkEntry(
                    r_cmd, height=38, corner_radius=10,
                    fg_color=BG_INPUT, border_width=1,
                    border_color=ACCENT_RED if self._mcp_client_add_error else BORDER_INPUT,
                    font=(FONT_MONO, 12), text_color=TEXT_PRIMARY,
                    placeholder_text="e.g. npx, uvx, python3",
                    placeholder_text_color="#5A5A63",
                )
                self._mcp_add_cmd_entry.grid(row=0, column=1, sticky="ew")

                # Row 3 (stdio): Args
                r_args = ctk.CTkFrame(form, fg_color="transparent")
                r_args.pack(fill="x", pady=(0, 8))
                r_args.grid_columnconfigure(1, weight=1)
                ctk.CTkLabel(
                    r_args, text="ARGS", width=84, anchor="w",
                    font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
                ).grid(row=0, column=0, sticky="w", padx=(0, 12))
                self._mcp_add_args_entry = ctk.CTkEntry(
                    r_args, height=38, corner_radius=10,
                    fg_color=BG_INPUT, border_width=1, border_color=BORDER_INPUT,
                    font=(FONT_MONO, 12), text_color=TEXT_PRIMARY,
                    placeholder_text="e.g. -y @modelcontextprotocol/server-github",
                    placeholder_text_color="#5A5A63",
                )
                self._mcp_add_args_entry.grid(row=0, column=1, sticky="ew")

                # Row 4 (stdio): Env vars (sensitive keys auto-stored in Keyring)
                r_env = ctk.CTkFrame(form, fg_color="transparent")
                r_env.pack(fill="x", pady=(0, 8))
                r_env.grid_columnconfigure(1, weight=1)
                ctk.CTkLabel(
                    r_env, text="ENV VARS", width=84, anchor="w",
                    font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
                ).grid(row=0, column=0, sticky="w", padx=(0, 12))
                self._mcp_add_env_entry = ctk.CTkEntry(
                    r_env, height=38, corner_radius=10,
                    fg_color=BG_INPUT, border_width=1, border_color=BORDER_INPUT,
                    font=(FONT_MONO, 12), text_color=TEXT_PRIMARY,
                    placeholder_text="Optional: KEY=VALUE, TOKEN=... (secrets saved to Keyring)",
                    placeholder_text_color="#5A5A63",
                )
                self._mcp_add_env_entry.grid(row=0, column=1, sticky="ew")

            # Row 5: Permission policy + Connect / Cancel buttons
            r_perm = ctk.CTkFrame(form, fg_color="transparent")
            r_perm.pack(fill="x", pady=(0, 4))
            r_perm.grid_columnconfigure(1, weight=1)
            ctk.CTkLabel(
                r_perm, text="SAFETY", width=84, anchor="w",
                font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
            ).grid(row=0, column=0, sticky="w", padx=(0, 12))
            perm_holder = ctk.CTkFrame(r_perm, fg_color="transparent")
            perm_holder.grid(row=0, column=1, sticky="w")
            VoiceSegmentedControl(
                perm_holder,
                values=["Ask Writes", "Ask All", "Allow All"],
                initial=self._mcp_client_add_perm,
                command=lambda v: setattr(self, "_mcp_client_add_perm", v),
            ).pack(side="left")

            btn_box = ctk.CTkFrame(r_perm, fg_color="transparent")
            btn_box.grid(row=0, column=2, sticky="e")
            ctk.CTkButton(
                btn_box, text="Connect", width=86, height=36, corner_radius=18,
                fg_color=ACCENT_RED, hover_color=ACCENT_RED_HOV, text_color=TEXT_DARK,
                font=(FONT_FAMILY, 12, "bold"),
                command=self._mcp_client_submit_add_form,
            ).pack(side="left", padx=(0, 8))
            ctk.CTkButton(
                btn_box, text="Cancel", width=76, height=36, corner_radius=18,
                fg_color=BG_CARD, hover_color="#232329",
                border_width=1, border_color=BORDER_INPUT, text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 12, "bold"),
                command=self._mcp_client_close_add_form,
            ).pack(side="left")

            if self._mcp_client_add_error:
                ctk.CTkLabel(
                    form, text=self._mcp_client_add_error, anchor="w",
                    font=(FONT_FAMILY, 11, "bold"), text_color=ACCENT_RED,
                ).pack(fill="x", pady=(6, 0))

            self.after(20, lambda: self._mcp_add_name_entry.focus_set() if self._mcp_add_name_entry.winfo_exists() else None)

        # --- Divider ---
        tk.Frame(card, height=1, bg=BORDER_SUBTLE, bd=0, highlightthickness=0).pack(
            fill="x", padx=18, pady=(8, 12)
        )

        # --- Connected Apps Section ---
        ctk.CTkLabel(
            card, text="CONNECTED APPS", anchor="w",
            font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
        ).pack(fill="x", padx=18, pady=(0, 8))

        if not self._mcp_client_servers:
            ctk.CTkLabel(
                card,
                text="Nothing connected yet. Pick an app below or add a server above.",
                anchor="w",
                font=(FONT_FAMILY, 12),
                text_color="#6E6E77",
            ).pack(fill="x", padx=18, pady=(0, 14))
        else:
            list_wrap = ctk.CTkFrame(card, fg_color="transparent")
            list_wrap.pack(fill="x", padx=18, pady=(0, 14))
            for srv in self._mcp_client_servers:
                self._render_mcp_connected_row(list_wrap, srv)

        # --- Add an App (2-column catalog grid) ---
        connected_ids = {s["id"] for s in self._mcp_client_servers}
        available = [a for a in MCP_APP_CATALOG if a["id"] not in connected_ids]
        if available:
            ctk.CTkLabel(
                card, text="ADD AN APP", anchor="w",
                font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
            ).pack(fill="x", padx=18, pady=(4, 8))

            grid_wrap = ctk.CTkFrame(card, fg_color="transparent")
            grid_wrap.pack(fill="x", padx=18, pady=(0, 18))
            grid_wrap.grid_columnconfigure(0, weight=1, uniform="mcp_cat")
            grid_wrap.grid_columnconfigure(1, weight=1, uniform="mcp_cat")

            for idx, app_item in enumerate(available):
                row_i, col_i = divmod(idx, 2)
                tile = ctk.CTkFrame(
                    grid_wrap,
                    fg_color=BG_INPUT,
                    border_width=1,
                    border_color=BORDER_SUBTLE,
                    corner_radius=10,
                )
                tile.grid(
                    row=row_i,
                    column=col_i,
                    sticky="ew",
                    padx=(0, 5) if col_i == 0 else (5, 0),
                    pady=4,
                )
                tile.grid_columnconfigure(0, weight=1)

                info_box = ctk.CTkFrame(tile, fg_color="transparent")
                info_box.grid(row=0, column=0, sticky="ew", padx=(12, 8), pady=10)
                ctk.CTkLabel(
                    info_box, text=app_item["name"], anchor="w",
                    font=(FONT_FAMILY, 13, "bold"), text_color=TEXT_PRIMARY,
                ).pack(anchor="w")
                ctk.CTkLabel(
                    info_box, text=app_item["hint"], anchor="w",
                    font=(FONT_FAMILY, 11), text_color=TEXT_SECONDARY,
                ).pack(anchor="w")

                ctk.CTkButton(
                    tile,
                    text="Connect",
                    width=78,
                    height=30,
                    corner_radius=15,
                    fg_color=BG_CARD,
                    hover_color="#232329",
                    border_width=1,
                    border_color=BORDER_INPUT,
                    text_color=TEXT_PRIMARY,
                    font=(FONT_FAMILY, 11, "bold"),
                    command=lambda item=app_item: self._mcp_client_connect_catalog_app(item),
                ).grid(row=0, column=1, sticky="e", padx=(0, 10), pady=10)
        else:
            ctk.CTkFrame(card, fg_color="transparent", height=6).pack()

    def _render_mcp_connected_row(self, parent, srv: dict):
        sid = srv["id"]
        is_editing = self._mcp_client_editing_id == sid
        is_confirming = self._mcp_client_confirm_delete_id == sid
        is_stdio = str(srv.get("transport") or "streamable_http").lower() == "stdio"
        is_enabled = bool(srv.get("enabled", True))

        row_card = ctk.CTkFrame(
            parent,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=ACCENT_RED if is_editing else BORDER_SUBTLE,
            corner_radius=10,
        )
        row_card.pack(fill="x", pady=4)

        if is_editing:
            edit_wrap = ctk.CTkFrame(row_card, fg_color="transparent")
            edit_wrap.pack(fill="x", padx=12, pady=10)

            edit_row = ctk.CTkFrame(edit_wrap, fg_color="transparent")
            edit_row.pack(fill="x", pady=(0, 8))
            edit_row.grid_columnconfigure(0, weight=1)
            edit_row.grid_columnconfigure(1, weight=2)

            name_ent = ctk.CTkEntry(
                edit_row, height=34, corner_radius=9,
                fg_color="#0B0B0D", border_width=1, border_color=BORDER_INPUT,
                font=(FONT_FAMILY, 12), text_color=TEXT_PRIMARY,
            )
            name_ent.insert(0, srv["name"])
            name_ent.grid(row=0, column=0, sticky="ew", padx=(0, 8))

            if is_stdio:
                cmd_ent = ctk.CTkEntry(
                    edit_row, height=34, corner_radius=9,
                    fg_color="#0B0B0D", border_width=1, border_color=BORDER_INPUT,
                    font=(FONT_MONO, 11), text_color=TEXT_PRIMARY,
                    placeholder_text="command args...",
                )
                cur_cmd_line = " ".join([str(srv.get("command") or ""), *[str(a) for a in (srv.get("args") or [])]]).strip()
                cmd_ent.insert(0, cur_cmd_line)
                cmd_ent.grid(row=0, column=1, sticky="ew", padx=(0, 10))
                target_ent = cmd_ent
            else:
                url_ent = ctk.CTkEntry(
                    edit_row, height=34, corner_radius=9,
                    fg_color="#0B0B0D", border_width=1, border_color=BORDER_INPUT,
                    font=(FONT_MONO, 11), text_color=TEXT_PRIMARY,
                )
                url_ent.insert(0, srv.get("url", ""))
                url_ent.grid(row=0, column=1, sticky="ew", padx=(0, 10))
                target_ent = url_ent

            act_box = ctk.CTkFrame(edit_row, fg_color="transparent")
            act_box.grid(row=0, column=2, sticky="e")
            ctk.CTkButton(
                act_box, text="Save", width=62, height=32, corner_radius=16,
                fg_color=ACCENT_RED, hover_color=ACCENT_RED_HOV, text_color=TEXT_DARK,
                font=(FONT_FAMILY, 11, "bold"),
                command=lambda s=srv, ne=name_ent, te=target_ent: self._mcp_client_save_edit(s, ne.get(), te.get()),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkButton(
                act_box, text="Cancel", width=66, height=32, corner_radius=16,
                fg_color=BG_CARD, hover_color="#232329",
                border_width=1, border_color=BORDER_INPUT, text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 11, "bold"),
                command=self._mcp_client_cancel_edit,
            ).pack(side="left")

            perm_row = ctk.CTkFrame(edit_wrap, fg_color="transparent")
            perm_row.pack(fill="x")
            ctk.CTkLabel(
                perm_row, text="SAFETY", width=60, anchor="w",
                font=(FONT_FAMILY, 10, "bold"), text_color=TEXT_SECONDARY,
            ).pack(side="left", padx=(0, 8))
            VoiceSegmentedControl(
                perm_row,
                values=["Ask Writes", "Ask All", "Allow All", "Deny"],
                initial=self._mcp_client_edit_perm,
                command=lambda v: setattr(self, "_mcp_client_edit_perm", v),
            ).pack(side="left")

            if self._mcp_client_edit_error:
                ctk.CTkLabel(
                    row_card, text=self._mcp_client_edit_error, anchor="w",
                    font=(FONT_FAMILY, 11, "bold"), text_color=ACCENT_RED,
                ).pack(fill="x", padx=12, pady=(0, 8))
            return

        row_card.grid_columnconfigure(0, weight=1)

        info_box = ctk.CTkFrame(row_card, fg_color="transparent")
        info_box.grid(row=0, column=0, sticky="ew", padx=(12, 10), pady=9)

        tr_tag = "stdio" if is_stdio else "HTTP"
        auth_tag = {"oauth": "OAuth", "api_key": "API Key", "bearer": "Bearer", "none": "Open"}.get(
            str(srv.get("auth_type", "api_key")).lower(), "MCP"
        )
        perm_tag = self._mcp_perm_mode_to_label(str(srv.get("permission_mode", "ask_write")))
        meta_parts = [srv["name"], tr_tag] if is_stdio else [srv["name"], tr_tag, auth_tag]
        meta_parts.append(perm_tag)
        ctk.CTkLabel(
            info_box, text="  ·  ".join(meta_parts), anchor="w",
            font=(FONT_FAMILY, 13, "bold"), text_color=TEXT_PRIMARY if is_enabled else TEXT_SECONDARY,
        ).pack(anchor="w")
        ctk.CTkLabel(
            info_box, text=self._mcp_format_endpoint(srv), anchor="w",
            font=(FONT_MONO, 11), text_color=TEXT_SECONDARY,
        ).pack(anchor="w")

        # Status badge (transient action > live daemon status > fallback)
        test_state = self._mcp_client_tests.get(sid)
        live_st = self._mcp_client_live_status.get(sid)
        if not is_enabled:
            st_txt, st_col = "DISABLED", TEXT_SECONDARY
        elif srv.get("status") == "connecting":
            st_txt, st_col = "CONNECTING…", TEXT_SECONDARY
        elif test_state and test_state[0] == "testing":
            st_txt, st_col = "TESTING…", TEXT_SECONDARY
        elif test_state and test_state[0] == "oauth":
            st_txt, st_col = "SIGNING IN…", TEXT_SECONDARY
        elif test_state and test_state[0] == "ok":
            st_txt, st_col = "TEST PASSED", TEXT_GREEN
        elif test_state and test_state[0] == "err":
            st_txt, st_col = "TEST FAILED", ACCENT_RED
        elif live_st:
            lstate = str(live_st.get("state") or "").lower()
            tcount = int(live_st.get("tool_count") or 0)
            if lstate == "connected":
                st_txt, st_col = f"CONNECTED · {tcount} TOOLS", TEXT_GREEN
            elif lstate == "connecting":
                st_txt, st_col = "CONNECTING…", TEXT_SECONDARY
            elif lstate == "error":
                st_txt, st_col = "ERROR", ACCENT_RED
            elif lstate == "disabled":
                st_txt, st_col = "DISABLED", TEXT_SECONDARY
            else:
                st_txt, st_col = "READY", TEXT_SECONDARY
        else:
            st_txt, st_col = "SAVED", TEXT_SECONDARY

        ctk.CTkLabel(
            row_card, text=st_txt,
            font=(FONT_FAMILY, 10, "bold"), text_color=st_col,
        ).grid(row=0, column=1, sticky="e", padx=(4, 10))

        actions = ctk.CTkFrame(row_card, fg_color="transparent")
        actions.grid(row=0, column=2, sticky="e", padx=(0, 10), pady=8)

        if is_confirming:
            ctk.CTkButton(
                actions, text=f"Delete {srv['name']}", height=30, corner_radius=15,
                fg_color=ACCENT_RED_BG, hover_color="#3D1A1C",
                border_width=1, border_color=ACCENT_RED, text_color=ACCENT_RED,
                font=(FONT_FAMILY, 11, "bold"),
                command=lambda s_id=sid, s_name=srv["name"]: self._mcp_client_confirm_delete(s_id, s_name),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkButton(
                actions, text="Keep", width=58, height=30, corner_radius=15,
                fg_color=BG_CARD, hover_color="#232329",
                border_width=1, border_color=BORDER_INPUT, text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 11, "bold"),
                command=self._mcp_client_cancel_delete,
            ).pack(side="left")
        else:
            busy = srv.get("status") == "connecting" or bool(test_state and test_state[0] in ("testing", "oauth"))
            if not is_stdio and str(srv.get("auth_type") or "").lower() == "oauth":
                ctk.CTkButton(
                    actions, text="Sign In", width=62, height=30, corner_radius=15,
                    fg_color=ACCENT_RED_BG, hover_color="#3D1A1C",
                    border_width=1, border_color=ACCENT_RED, text_color=ACCENT_RED,
                    font=(FONT_FAMILY, 11, "bold"),
                    state="disabled" if busy else "normal",
                    command=lambda s=srv: self._mcp_client_start_oauth(s),
                ).pack(side="left", padx=(0, 6))

            ctk.CTkButton(
                actions, text="On" if is_enabled else "Off", width=44, height=30, corner_radius=15,
                fg_color=BG_CARD, hover_color="#232329",
                border_width=1, border_color=TEXT_GREEN if is_enabled else BORDER_INPUT,
                text_color=TEXT_GREEN if is_enabled else TEXT_SECONDARY,
                font=(FONT_FAMILY, 11, "bold"),
                command=lambda s=srv: self._mcp_client_toggle_enabled(s),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkButton(
                actions, text="Test", width=52, height=30, corner_radius=15,
                fg_color=BG_CARD, hover_color="#232329",
                border_width=1, border_color=BORDER_INPUT, text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 11, "bold"),
                state="disabled" if busy else "normal",
                command=lambda s=srv: self._mcp_client_test_server(s),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkButton(
                actions, text="Edit", width=50, height=30, corner_radius=15,
                fg_color=BG_CARD, hover_color="#232329",
                border_width=1, border_color=BORDER_INPUT, text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 11, "bold"),
                command=lambda s_id=sid: self._mcp_client_start_edit(s_id),
            ).pack(side="left", padx=(0, 6))
            ctk.CTkButton(
                actions, text="Delete", width=60, height=30, corner_radius=15,
                fg_color=BG_CARD, hover_color="#232329",
                border_width=1, border_color=BORDER_INPUT, text_color=TEXT_PRIMARY,
                font=(FONT_FAMILY, 11, "bold"),
                command=lambda s_id=sid: self._mcp_client_ask_delete(s_id),
            ).pack(side="left")

    # --- MCP Client UI Actions ---
    def _mcp_client_open_add_form(self):
        self._mcp_client_adding = True
        self._mcp_client_add_error = ""
        self._mcp_client_editing_id = None
        self._mcp_client_confirm_delete_id = None
        self._render_mcp_client_card()

    def _mcp_client_close_add_form(self):
        self._mcp_client_adding = False
        self._mcp_client_add_error = ""
        self._render_mcp_client_card()

    def _mcp_client_on_transport_change(self, val: str):
        cur_name = self._mcp_add_name_entry.get() if getattr(self, "_mcp_add_name_entry", None) and self._mcp_add_name_entry.winfo_exists() else ""
        self._mcp_client_add_transport = val
        self._mcp_client_add_error = ""
        self._render_mcp_client_card()
        if getattr(self, "_mcp_add_name_entry", None) and self._mcp_add_name_entry.winfo_exists() and cur_name:
            self._mcp_add_name_entry.insert(0, cur_name)

    def _mcp_client_on_auth_mode_change(self, val: str):
        cur_name = self._mcp_add_name_entry.get() if getattr(self, "_mcp_add_name_entry", None) and self._mcp_add_name_entry.winfo_exists() else ""
        cur_url = self._mcp_add_url_entry.get() if getattr(self, "_mcp_add_url_entry", None) and self._mcp_add_url_entry.winfo_exists() else ""
        self._mcp_client_add_auth = val
        self._render_mcp_client_card()
        if getattr(self, "_mcp_add_name_entry", None) and self._mcp_add_name_entry.winfo_exists() and cur_name:
            self._mcp_add_name_entry.insert(0, cur_name)
        if getattr(self, "_mcp_add_url_entry", None) and self._mcp_add_url_entry.winfo_exists() and cur_url:
            self._mcp_add_url_entry.insert(0, cur_url)

    def _mcp_client_submit_add_form(self):
        import shlex
        from mcp_client.models import validate_stdio_command
        from mcp_registry import derive_mcp_name, is_valid_mcp_url, upsert_mcp_server

        raw_name = self._mcp_add_name_entry.get().strip() if getattr(self, "_mcp_add_name_entry", None) else ""
        perm_mode = self._mcp_perm_label_to_mode(self._mcp_client_add_perm)
        is_stdio = self._mcp_client_add_transport == "Local (stdio)"
        sid = f"custom-{int(time.time() * 1000)}"

        if is_stdio:
            raw_cmd = self._mcp_add_cmd_entry.get().strip() if getattr(self, "_mcp_add_cmd_entry", None) else ""
            raw_args = self._mcp_add_args_entry.get().strip() if getattr(self, "_mcp_add_args_entry", None) else ""
            raw_env = self._mcp_add_env_entry.get().strip() if getattr(self, "_mcp_add_env_entry", None) else ""
            if not validate_stdio_command(raw_cmd):
                self._mcp_client_add_error = "Enter a valid executable command (e.g. npx, uvx, python3)"
                self._render_mcp_client_card()
                return
            try:
                parsed_args = shlex.split(raw_args) if raw_args else []
            except ValueError as exc:
                self._mcp_client_add_error = f"Invalid arguments: {exc}"
                self._render_mcp_client_card()
                return
            parsed_env = self._mcp_parse_env_pairs(raw_env)
            label = derive_mcp_name(raw_name, "", raw_cmd)

            self._mcp_client_adding = False
            self._mcp_client_add_error = ""
            pending = {
                "id": sid,
                "name": label,
                "transport": "stdio",
                "url": "",
                "command": raw_cmd,
                "args": parsed_args,
                "auth_type": "none",
                "permission_mode": perm_mode,
                "custom": True,
                "enabled": True,
                "has_secret": bool(parsed_env),
                "status": "connecting",
            }
            self._mcp_client_servers.append(pending)
            self._render_mcp_client_card()

            def _persist_stdio():
                upsert_mcp_server(
                    name=label,
                    server_id=sid,
                    transport="stdio",
                    command=raw_cmd,
                    args=parsed_args,
                    env=parsed_env or None,
                    auth_type="none",
                    permission_mode=perm_mode,
                    custom=True,
                )

            threading.Thread(target=_persist_stdio, name="geno-mcp-save", daemon=True).start()
            self.after(900, lambda s_id=sid: self._mcp_client_finish_connecting(s_id))
            return

        raw_url = self._mcp_add_url_entry.get().strip() if getattr(self, "_mcp_add_url_entry", None) else ""
        raw_key = self._mcp_add_key_entry.get().strip() if getattr(self, "_mcp_add_key_entry", None) else ""

        if not is_valid_mcp_url(raw_url):
            self._mcp_client_add_error = "Enter a Base URL starting with http:// or https://"
            self._render_mcp_client_card()
            if getattr(self, "_mcp_add_name_entry", None) and self._mcp_add_name_entry.winfo_exists() and raw_name:
                self._mcp_add_name_entry.insert(0, raw_name)
            if getattr(self, "_mcp_add_url_entry", None) and self._mcp_add_url_entry.winfo_exists() and raw_url:
                self._mcp_add_url_entry.insert(0, raw_url)
            return

        auth_map = {"API Key": "api_key", "OAuth": "oauth", "None": "none"}
        auth_type = auth_map.get(self._mcp_client_add_auth, "api_key")
        label = derive_mcp_name(raw_name, raw_url)

        self._mcp_client_adding = False
        self._mcp_client_add_error = ""
        pending = {
            "id": sid,
            "name": label,
            "transport": "streamable_http",
            "url": raw_url,
            "auth_type": auth_type,
            "permission_mode": perm_mode,
            "custom": True,
            "enabled": True,
            "has_secret": bool(raw_key),
            "status": "connecting",
        }
        self._mcp_client_servers.append(pending)
        self._render_mcp_client_card()

        def _persist_http():
            upsert_mcp_server(
                name=label,
                url=raw_url,
                server_id=sid,
                transport="streamable_http",
                auth_type=auth_type,
                api_key=raw_key if auth_type == "api_key" else None,
                permission_mode=perm_mode,
                custom=True,
            )

        threading.Thread(target=_persist_http, name="geno-mcp-save", daemon=True).start()
        self.after(900, lambda s_id=sid: self._mcp_client_finish_connecting(s_id))

    def _mcp_client_connect_catalog_app(self, item: dict):
        from mcp_registry import upsert_mcp_server

        sid = item["id"]
        if any(s["id"] == sid for s in self._mcp_client_servers):
            return
        transport = str(item.get("transport") or "streamable_http")
        perm_mode = str(item.get("permission_mode") or "ask_write")
        auth_type = str(item.get("auth_type") or "oauth")
        pending = {
            "id": sid,
            "name": item["name"],
            "transport": transport,
            "url": item["url"],
            "auth_type": auth_type,
            "permission_mode": perm_mode,
            "custom": False,
            "enabled": True,
            "has_secret": False,
            "status": "connecting",
        }
        self._mcp_client_servers.append(pending)
        self._render_mcp_client_card()

        def _persist():
            upsert_mcp_server(
                name=item["name"],
                url=item["url"],
                server_id=sid,
                transport=transport,
                auth_type=auth_type,
                permission_mode=perm_mode,
                custom=False,
            )

        threading.Thread(target=_persist, name="geno-mcp-save", daemon=True).start()
        if auth_type == "oauth":
            self.show_toast(
                f"Added {item['name']} — click Sign In to authorize via OAuth 2.0.",
                accent=TEXT_SECONDARY,
                duration_ms=3500,
            )
        self.after(900, lambda s_id=sid: self._mcp_client_finish_connecting(s_id))

    def _mcp_client_finish_connecting(self, server_id: str):
        for s in self._mcp_client_servers:
            if s["id"] == server_id:
                s["status"] = "connected"
                break
        if self.winfo_exists():
            self._render_mcp_client_card()
            self._mcp_client_refresh_live_status()

    def _mcp_client_toggle_enabled(self, srv: dict):
        from mcp_registry import set_mcp_server_enabled

        sid = srv["id"]
        new_val = not bool(srv.get("enabled", True))
        srv["enabled"] = new_val
        self._mcp_client_tests.pop(sid, None)
        self._render_mcp_client_card()

        def _worker():
            set_mcp_server_enabled(sid, new_val)
            self._mcp_client_refresh_live_status()

        threading.Thread(target=_worker, name="geno-mcp-toggle", daemon=True).start()

    def _mcp_client_start_oauth(self, srv: dict):
        sid = srv["id"]
        self._mcp_client_tests[sid] = ("oauth", "")
        self._render_mcp_client_card()

        def _worker():
            from mcp_registry import start_mcp_oauth_flow

            ok, detail = start_mcp_oauth_flow(srv)
            if ok:
                try:
                    from ipc import GenoIPCClient

                    GenoIPCClient().reconnect_mcp_server(server_id=sid, timeout=12.0)
                except Exception:
                    pass

            def _done():
                if not self.winfo_exists():
                    return
                self._mcp_client_tests[sid] = ("ok" if ok else "err", detail)
                self._render_mcp_client_card()
                self._mcp_client_refresh_live_status()
                self.show_toast(
                    f"{srv['name']} OAuth: {detail}",
                    accent=TEXT_GREEN if ok else ACCENT_RED,
                    duration_ms=4200,
                )

            if self.winfo_exists():
                self.after(0, _done)

        threading.Thread(target=_worker, name="geno-mcp-oauth", daemon=True).start()

    def _mcp_client_test_server(self, srv: dict):
        sid = srv["id"]
        self._mcp_client_tests[sid] = ("testing", "")
        self._render_mcp_client_card()

        def _worker():
            ok = False
            detail = ""
            try:
                from ipc import GenoIPCClient

                ipc_res = GenoIPCClient().test_mcp_server(server=srv, server_id=sid, timeout=10.0)
                if ipc_res is not None and "detail" in ipc_res:
                    ok = bool(ipc_res.get("ok"))
                    detail = str(ipc_res.get("detail") or ("Test passed" if ok else "Test failed"))
                else:
                    from mcp_registry import test_mcp_server_connection

                    ok, detail = test_mcp_server_connection(srv, timeout=10.0)
            except Exception:
                from mcp_registry import test_mcp_server_connection

                ok, detail = test_mcp_server_connection(srv, timeout=10.0)

            def _done():
                if not self.winfo_exists():
                    return
                self._mcp_client_tests[sid] = ("ok" if ok else "err", detail)
                self._render_mcp_client_card()
                self._mcp_client_refresh_live_status()
                self.show_toast(
                    f"{srv['name']}: {detail}",
                    accent=TEXT_GREEN if ok else ACCENT_RED,
                    duration_ms=3500,
                )

            if self.winfo_exists():
                self.after(0, _done)

        threading.Thread(target=_worker, name="geno-mcp-test", daemon=True).start()

    def _mcp_client_start_edit(self, server_id: str):
        self._mcp_client_editing_id = server_id
        self._mcp_client_confirm_delete_id = None
        self._mcp_client_edit_error = ""
        srv = next((s for s in self._mcp_client_servers if s["id"] == server_id), None)
        self._mcp_client_edit_perm = self._mcp_perm_mode_to_label(
            str((srv or {}).get("permission_mode") or "ask_write")
        )
        self._render_mcp_client_card()

    def _mcp_client_cancel_edit(self):
        self._mcp_client_editing_id = None
        self._mcp_client_edit_error = ""
        self._render_mcp_client_card()

    def _mcp_client_save_edit(self, srv: dict, new_name: str, new_target: str):
        import shlex
        from mcp_client.models import validate_stdio_command
        from mcp_registry import is_valid_mcp_url, upsert_mcp_server

        clean_name = (new_name or "").strip()
        clean_target = (new_target or "").strip()
        is_stdio = str(srv.get("transport") or "streamable_http").lower() == "stdio"
        perm_mode = self._mcp_perm_label_to_mode(self._mcp_client_edit_perm)

        sid = srv["id"]
        if is_stdio:
            try:
                parts = shlex.split(clean_target) if clean_target else []
            except ValueError as exc:
                self._mcp_client_edit_error = f"Invalid command line: {exc}"
                self._render_mcp_client_card()
                return
            if not clean_name or not parts or not validate_stdio_command(parts[0]):
                self._mcp_client_edit_error = "Add a name and a valid stdio command"
                self._render_mcp_client_card()
                return
            new_cmd, new_args = parts[0], parts[1:]
            srv["name"] = clean_name
            srv["command"] = new_cmd
            srv["args"] = new_args
            srv["permission_mode"] = perm_mode
            self._mcp_client_tests.pop(sid, None)
            self._mcp_client_editing_id = None
            self._mcp_client_edit_error = ""
            self._render_mcp_client_card()

            def _persist_stdio():
                upsert_mcp_server(
                    name=clean_name,
                    server_id=sid,
                    transport="stdio",
                    command=new_cmd,
                    args=new_args,
                    auth_type="none",
                    permission_mode=perm_mode,
                    custom=bool(srv.get("custom", True)),
                    enabled=bool(srv.get("enabled", True)),
                )
                self._mcp_client_refresh_live_status()

            threading.Thread(target=_persist_stdio, name="geno-mcp-edit", daemon=True).start()
            return

        if not clean_name or not is_valid_mcp_url(clean_target):
            self._mcp_client_edit_error = "Add a name and a Base URL starting with http:// or https://"
            self._render_mcp_client_card()
            return

        srv["name"] = clean_name
        srv["url"] = clean_target
        srv["permission_mode"] = perm_mode
        self._mcp_client_tests.pop(sid, None)
        self._mcp_client_editing_id = None
        self._mcp_client_edit_error = ""
        self._render_mcp_client_card()

        def _persist_http():
            upsert_mcp_server(
                name=clean_name,
                url=clean_target,
                server_id=sid,
                transport="streamable_http",
                auth_type=srv.get("auth_type", "api_key"),
                permission_mode=perm_mode,
                custom=bool(srv.get("custom", True)),
                enabled=bool(srv.get("enabled", True)),
            )
            self._mcp_client_refresh_live_status()

        threading.Thread(target=_persist_http, name="geno-mcp-edit", daemon=True).start()

    def _mcp_client_ask_delete(self, server_id: str):
        self._mcp_client_confirm_delete_id = server_id
        self._mcp_client_editing_id = None
        self._render_mcp_client_card()

    def _mcp_client_cancel_delete(self):
        self._mcp_client_confirm_delete_id = None
        self._render_mcp_client_card()

    def _mcp_client_confirm_delete(self, server_id: str, server_name: str):
        from mcp_registry import remove_mcp_server

        self._mcp_client_servers = [s for s in self._mcp_client_servers if s["id"] != server_id]
        self._mcp_client_tests.pop(server_id, None)
        self._mcp_client_live_status.pop(server_id, None)
        self._mcp_client_confirm_delete_id = None
        self._render_mcp_client_card()
        threading.Thread(
            target=lambda: (remove_mcp_server(server_id), self._mcp_client_refresh_live_status()),
            name="geno-mcp-del",
            daemon=True,
        ).start()
        self.show_toast(f"Removed {server_name} from MCP Client.", accent=TEXT_SECONDARY, duration_ms=2600)

    def _on_mcp_outside_click(self, event):
        if not self.winfo_exists():
            return
        # لو داس على أي خانة كتابة تانية متسحبش منها الفوكس
        if isinstance(event.widget, tk.Entry):
            return
        if self.focus_get() in self.mcp_inner_entries:
            self.focus_set()

    def _make_mcp_row(self, card, label_text, value_text, row_key, bottom_pad=10):
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=18, pady=(8, bottom_pad))
        row.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            row,
            text=label_text,
            width=84,
            anchor="w",
            font=(FONT_FAMILY, 10, "bold"),
            text_color=TEXT_SECONDARY,
        ).grid(row=0, column=0, sticky="w", padx=(0, 12))

        # فريم خارجي شفاف بيعمل هالة حمراء ناعمة وقت الضغط
        halo = ctk.CTkFrame(
            row,
            fg_color=BG_CARD,
            corner_radius=12,
        )
        halo.grid(row=0, column=1, sticky="ew", padx=(0, 12))

        val_entry = ctk.CTkEntry(
            halo,
            height=40,
            fg_color=BG_INPUT,
            border_width=1,
            border_color=BORDER_INPUT,
            corner_radius=10,
            font=(FONT_MONO, 12),
            text_color=TEXT_PRIMARY,
        )
        val_entry.pack(fill="both", expand=True, padx=2, pady=2)
        val_entry.insert(0, value_text)
        val_entry.configure(state="readonly")

        # تظبيط لون التحديد الأزرق والخلفية الداخلية
        inner = val_entry._entry
        inner.configure(
            readonlybackground=BG_INPUT,
            selectbackground="#2563EB",
            selectforeground="#FFFFFF",
            cursor="xterm",
        )
        self.mcp_inner_entries.add(inner)

        def select_all(_e=None):
            if val_entry.winfo_exists():
                inner.select_range(0, "end")
                inner.icursor("end")

        def on_focus_in(_e=None):
            if val_entry.winfo_exists():
                halo.configure(fg_color="#3B1516")
                val_entry.configure(border_width=1, border_color=ACCENT_RED)
                self.after(10, select_all)

        def on_focus_out(_e=None):
            if val_entry.winfo_exists():
                halo.configure(fg_color=BG_CARD)
                val_entry.configure(border_color=BORDER_INPUT)
                inner.select_clear()

        inner.bind("<FocusIn>", on_focus_in, add="+")
        inner.bind("<FocusOut>", on_focus_out, add="+")
        inner.bind("<Button-1>", lambda _e: self.after(10, select_all), add="+")

        copy_btn = ctk.CTkButton(
            row,
            text="Copy",
            width=76,
            height=40,
            corner_radius=20,
            fg_color=BG_CARD,
            hover_color="#232329",
            border_width=1,
            border_color=BORDER_INPUT,
            text_color=TEXT_PRIMARY,
            font=(FONT_FAMILY, 12, "bold"),
        )
        copy_btn.configure(
            command=lambda: self._copy_mcp_value(row_key, value_text, copy_btn, val_entry, halo)
        )
        copy_btn.grid(row=0, column=2, sticky="e")

    def _copy_mcp_value(self, row_key, text, btn, entry, halo):
        top = self.winfo_toplevel()
        top.clipboard_clear()
        top.clipboard_append(text)
        top.update()

        if row_key in self.copy_timers and self.copy_timers[row_key]:
            self.after_cancel(self.copy_timers[row_key])

        btn.configure(text="Copied", border_color=ACCENT_RED, text_color=ACCENT_RED)
        halo.configure(fg_color=BG_CARD)
        entry.configure(border_width=0)

        def reset():
            if btn.winfo_exists():
                btn.configure(text="Copy", border_color=BORDER_INPUT, text_color=TEXT_PRIMARY)
            if entry.winfo_exists():
                is_focused = (self.focus_get() == entry._entry)
                halo.configure(fg_color="#3B1516" if is_focused else BG_CARD)
                entry.configure(
                    border_width=1,
                    border_color=ACCENT_RED if is_focused else BORDER_INPUT,
                )
            self.copy_timers[row_key] = None

        self.copy_timers[row_key] = self.after(3000, reset)

    # ==========================================================================
    #  BOTTOM-LEFT TOAST NOTIFICATION
    # ==========================================================================
    def show_toast(self, message: str, accent=TEXT_SECONDARY, duration_ms=3000):
        if self.toast_timer:
            self.after_cancel(self.toast_timer)
        if self.toast_frame and self.toast_frame.winfo_exists():
            self.toast_frame.destroy()

        self.toast_frame = ctk.CTkFrame(
            self,
            fg_color="#18181D",
            border_width=1,
            border_color=accent,
            corner_radius=12,
        )
        ctk.CTkLabel(self.toast_frame, text="●", text_color=accent, font=(FONT_FAMILY, 11)).pack(side="left", padx=(14, 6), pady=10)
        ctk.CTkLabel(self.toast_frame, text=message, text_color=TEXT_PRIMARY, font=(FONT_FAMILY, 12, "bold")).pack(side="left", padx=(0, 16), pady=10)

        def slide(rely_val):
            if not self.toast_frame or not self.toast_frame.winfo_exists():
                return
            self.toast_frame.place(relx=0.02, rely=rely_val, anchor="sw")
            self.toast_frame.lift()
            if rely_val > 0.96:
                self.after(14, lambda: slide(round(rely_val - 0.01, 3)))

        slide(1.02)

        def dismiss():
            if self.toast_frame and self.toast_frame.winfo_exists():
                self.toast_frame.destroy()
            self.toast_timer = None

        self.toast_timer = self.after(duration_ms, dismiss)


# ==============================================================================
#  STANDALONE TEST RUNNER (للتجربة لوحدك قبل الدمج مع Home)
# ==============================================================================
if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    root = ctk.CTk()
    root.title("GENO — Preferences & Settings")
    root.geometry("1020x660")
    root