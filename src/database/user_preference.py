"""Static CRUD operations for user settings and facts (`preferences`) table.

`created_at` and `updated_at` are maintained automatically by SQLite defaults
and the `trg_preferences_updated_at` trigger.

Reserved System Settings
------------------------
GENO's core settings (voice style, speaking speed, volume, wake-word mode,
speak responses, confirmation sounds, offline processing, launch at startup,
etc.) live in the same `preferences` table as general user facts. Because the
AI Agent can also read/write this table:

1. `SYSTEM_PREFERENCE_SPECS` registers every reserved system key together with
   its strict type, allowed values/range, and default.
2. `create_preference()` blocks creating a reserved system key unless
   `allow_system=True` is explicitly passed (preventing the AI Agent from
   accidentally overwriting or colliding with system keys).
3. `set_preference()` and `update_preference()` ALWAYS validate values for
   reserved system keys against their spec (e.g., `speaking_speed` and `volume`
   must be integers in `0..100`, booleans accept only `true`/`false`,
   `voice_style` must be `Calm` | `Clear` | `Warm`).
4. `delete_preference()` blocks deleting reserved system keys unless
   `allow_system=True`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

try:
    from .db_manager import DatabaseManager
except ImportError:
    from db_manager import DatabaseManager  # type: ignore[no-redef]


_SELECT_COLUMNS = "key, value, created_at, updated_at"


@dataclass(frozen=True)
class SystemPreferenceSpec:
    """Validation specification for a reserved GENO system preference key."""

    key: str
    kind: str  # "bool" | "int_range" | "enum" | "str"
    default: Any
    min_value: Optional[int] = None
    max_value: Optional[int] = None
    choices: Optional[Tuple[str, ...]] = None
    description: str = ""


# Canonical registry of ALL reserved system preference keys used by GENO.
SYSTEM_PREFERENCE_SPECS: dict[str, SystemPreferenceSpec] = {
    "voice_style": SystemPreferenceSpec(
        key="voice_style",
        kind="enum",
        default="Calm",
        choices=("Calm", "Clear", "Warm"),
        description="TTS speaking tone/style (Calm, Clear, Warm).",
    ),
    "speaking_speed": SystemPreferenceSpec(
        key="speaking_speed",
        kind="int_range",
        default=45,
        min_value=0,
        max_value=100,
        description="TTS speaking speed percentage (0..100).",
    ),
    "volume": SystemPreferenceSpec(
        key="volume",
        kind="int_range",
        default=70,
        min_value=0,
        max_value=100,
        description="GENO playback volume percentage (0..100).",
    ),
    "wake_word": SystemPreferenceSpec(
        key="wake_word",
        kind="bool",
        default=True,
        description="When true, require wake word 'GENO' before recording; when false, record on speech directly.",
    ),
    "speak_responses": SystemPreferenceSpec(
        key="speak_responses",
        kind="bool",
        default=True,
        description="Enable or disable TTS voice responses.",
    ),
    "tts_provider": SystemPreferenceSpec(
        key="tts_provider",
        kind="enum",
        default="tiny_voca",
        choices=("tiny_voca", "edge"),
        description="Active Text-to-Speech provider (tiny_voca = local PyTorch AR/EN code-switching, edge = Microsoft Edge TTS).",
    ),
    "tts_voice": SystemPreferenceSpec(
        key="tts_voice",
        kind="enum",
        default="arcs_female",
        choices=("arcs_female", "arcs_male"),
        description="Tiny-Voca speaker voice (arcs_female or arcs_male).",
    ),
    "tts_fallback_to_edge": SystemPreferenceSpec(
        key="tts_fallback_to_edge",
        kind="bool",
        default=True,
        description="Automatically fall back to Edge TTS if local Tiny-Voca synthesis fails.",
    ),
    "confirmation_sounds": SystemPreferenceSpec(
        key="confirmation_sounds",
        kind="bool",
        default=True,
        description="Play start/stop listening confirmation chimes.",
    ),
    "process_offline": SystemPreferenceSpec(
        key="process_offline",
        kind="bool",
        default=False,
        description="Prefer local offline Whisper voice processing when downloaded.",
    ),
    "stt_mode": SystemPreferenceSpec(
        key="stt_mode",
        kind="enum",
        default="subscription",
        choices=("subscription", "cloud", "local"),
        description="Active voice-to-text backend mode (subscription = GENO Membership, cloud = API key, local = Offline Whisper).",
    ),
    "stt_language": SystemPreferenceSpec(
        key="stt_language",
        kind="enum",
        default="auto",
        choices=("auto", "en", "ar"),
        description="Speech recognition language mode (auto = Arabic & English, en = English only, ar = Arabic only).",
    ),
    "whisper_offline_installed": SystemPreferenceSpec(
        key="whisper_offline_installed",
        kind="bool",
        default=False,
        description="Whether offline Faster-Whisper turbo voice model is installed locally.",
    ),
    "launch_at_startup": SystemPreferenceSpec(
        key="launch_at_startup",
        kind="bool",
        default=False,
        description="Auto-start GENO background service & tray at device boot (including before login).",
    ),
    "plan": SystemPreferenceSpec(
        key="plan",
        kind="enum",
        default="free_plan",
        choices=("free_plan", "echo_plan"),
        description="Active subscription plan identifier.",
    ),
    "subscription_plan": SystemPreferenceSpec(
        key="subscription_plan",
        kind="enum",
        default="Free",
        choices=("Free", "Echo"),
        description="Display label for active subscription plan.",
    ),
    "subscription_ends_at": SystemPreferenceSpec(
        key="subscription_ends_at",
        kind="str",
        default="",
        description="ISO timestamp when the active paid subscription expires.",
    ),
    "pending_payment_invoice_id": SystemPreferenceSpec(
        key="pending_payment_invoice_id",
        kind="str",
        default="",
        description="Most recent pending Fawaterak invoice/intent ID awaiting async payment (e.g. Fawry).",
    ),
    "prelogin_jwt": SystemPreferenceSpec(
        key="prelogin_jwt",
        kind="str",
        default="",
        description="Low-limit, device-bound JWT used ONLY for pre-login voice STT before OS Keyring unlocks.",
    ),
    "local_models_installed": SystemPreferenceSpec(
        key="local_models_installed",
        kind="bool",
        default=False,
        description="Whether a local Ollama LLM model is installed and ready.",
    ),
    "local_llm_model": SystemPreferenceSpec(
        key="local_llm_model",
        kind="str",
        default="",
        description="Selected local Ollama LLM model identifier.",
    ),
    "ai_mode": SystemPreferenceSpec(
        key="ai_mode",
        kind="enum",
        default="subscription",
        choices=("provider", "subscription", "local"),
        description="Active AI execution backend mode (provider, subscription, local).",
    ),
    "agent_mode": SystemPreferenceSpec(
        key="agent_mode",
        kind="enum",
        default="solo",
        choices=("solo", "team"),
        description="Agent orchestration mode: 'solo' (single agent) or 'team' (LangGraph Parent 120B + auto-routed 20B sub-agents).",
    ),
    "subagent_model": SystemPreferenceSpec(
        key="subagent_model",
        kind="str",
        default="",
        description="Optional sub-agent model override when agent_mode is 'team' (defaults to openai/gpt-oss-20b on Groq).",
    ),
    "selected_provider": SystemPreferenceSpec(
        key="selected_provider",
        kind="enum",
        default="Groq",
        choices=(
            "Groq",
            "DeepSeek",
            "Google Gemini",
            "Mistral",
            "Together AI",
            "Fireworks AI",
            "OpenAI",
            "Grok (xAI)",
            "Moonshot AI (Kimi)",
            "Alibaba Cloud (Qwen)",
        ),
        description="Active OpenAI-compatible AI provider name.",
    ),
    "stt_provider": SystemPreferenceSpec(
        key="stt_provider",
        kind="enum",
        default="Groq",
        choices=("Groq", "OpenAI", "Deepgram"),
        description="Active Cloud Speech-to-Text provider when offline Whisper is disabled.",
    ),
    "stt_model": SystemPreferenceSpec(
        key="stt_model",
        kind="str",
        default="whisper-large-v3-turbo",
        description="Active Cloud Speech-to-Text model identifier.",
    ),
    "stt_api_key": SystemPreferenceSpec(
        key="stt_api_key",
        kind="str",
        default="",
        description="Keyring marker for the active Cloud Speech-to-Text provider API key.",
    ),
    "stt_provider_configs": SystemPreferenceSpec(
        key="stt_provider_configs",
        kind="str",
        default="{}",
        description="JSON map of saved per-STT-provider model names (no secrets).",
    ),
    "llm_model": SystemPreferenceSpec(
        key="llm_model",
        kind="str",
        default="openai/gpt-oss-120b",
        description="Active LLM model identifier for the selected provider.",
    ),
    "llm_base_url": SystemPreferenceSpec(
        key="llm_base_url",
        kind="str",
        default="https://api.groq.com/openai/v1",
        description="OpenAI-compatible base URL for the selected provider.",
    ),
    "llm_api_key": SystemPreferenceSpec(
        key="llm_api_key",
        kind="str",
        default="",
        description="API key for the active LLM provider.",
    ),
    "provider_configs": SystemPreferenceSpec(
        key="provider_configs",
        kind="str",
        default="{}",
        description="JSON map of saved per-provider model names and API keys.",
    ),
    "mcp_base_url": SystemPreferenceSpec(
        key="mcp_base_url",
        kind="str",
        default="http://127.0.0.1:7421/mcp",
        description="Local MCP server base URL.",
    ),
    "mcp_api_key": SystemPreferenceSpec(
        key="mcp_api_key",
        kind="str",
        default="geno_mcp_7f3a91c2d84e5b06",
        description="Local MCP server API key.",
    ),
    "mcp_client_servers": SystemPreferenceSpec(
        key="mcp_client_servers",
        kind="str",
        default="[]",
        description="JSON array of configured external MCP client servers (non-secret metadata only).",
    ),
    "name": SystemPreferenceSpec(
        key="name",
        kind="str",
        default="Visionary",
        description="User display name shown in the GENO GUI header.",
    ),
    "avatar_path": SystemPreferenceSpec(
        key="avatar_path",
        kind="str",
        default="",
        description="Filesystem path to the user's profile avatar image.",
    ),
    "backend_url": SystemPreferenceSpec(
        key="backend_url",
        kind="str",
        default="",
        description="Google Apps Script Web App /exec URL for GENO auth and cloud services.",
    ),
    "wayland_rd_restore_token": SystemPreferenceSpec(
        key="wayland_rd_restore_token",
        kind="str",
        default="",
        description="Persistent XDG Desktop Portal RemoteDesktop restore token for Wayland mouse/keyboard control.",
    ),
    "auth_logged_in": SystemPreferenceSpec(
        key="auth_logged_in",
        kind="bool",
        default=False,
        description="Whether a GENO account is currently signed in.",
    ),
    "auth_email": SystemPreferenceSpec(
        key="auth_email",
        kind="str",
        default="",
        description="Email address of the currently signed-in GENO account.",
    ),
    "auth_fname": SystemPreferenceSpec(
        key="auth_fname",
        kind="str",
        default="",
        description="First name of the currently signed-in GENO account.",
    ),
    "auth_lname": SystemPreferenceSpec(
        key="auth_lname",
        kind="str",
        default="",
        description="Last name of the currently signed-in GENO account.",
    ),
}

# Legacy alias support (e.g. old JSON/code referring to launch_at_login)
_KEY_ALIASES: dict[str, str] = {
    "launch_at_login": "launch_at_startup",
}

SYSTEM_PREFERENCE_KEYS: frozenset[str] = frozenset(SYSTEM_PREFERENCE_SPECS.keys())


def _canonical_key(key: str) -> str:
    cleaned = key.strip()
    return _KEY_ALIASES.get(cleaned, cleaned)


def _parse_bool_strict(key: str, value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    raise ValueError(f"System preference '{key}' only accepts boolean true or false (got {value!r}).")


def _parse_int_range_strict(key: str, value: Any, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"System preference '{key}' must be an integer between {lo} and {hi} (not bool).")
    try:
        if isinstance(value, float):
            if not value.is_integer():
                raise ValueError
            num = int(value)
        elif isinstance(value, int):
            num = value
        elif isinstance(value, str):
            raw = value.strip()
            if not raw or (raw[0] in "+-" and not raw[1:].isdigit()) or (raw[0] not in "+-" and not raw.isdigit()):
                raise ValueError
            num = int(raw)
        else:
            raise ValueError
    except ValueError:
        raise ValueError(f"System preference '{key}' must be an integer between {lo} and {hi} (got {value!r}).") from None

    if num < lo or num > hi:
        raise ValueError(f"System preference '{key}' must be between {lo} and {hi} (got {num}).")
    return num


def _parse_enum_strict(key: str, value: Any, choices: Tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise ValueError(f"System preference '{key}' must be one of {list(choices)} (got {value!r}).")
    cleaned = value.strip()
    lower_map = {c.lower(): c for c in choices}
    matched = lower_map.get(cleaned.lower())
    if matched is None:
        raise ValueError(f"System preference '{key}' must be one of {list(choices)} (got {value!r}).")
    return matched


def validate_system_preference(key: str, value: Any) -> tuple[str, str]:
    """Validate and normalize `(key, value)` if `key` is a registered system preference.

    Returns `(canonical_key, normalized_str_value)`.
    Raises `ValueError` if a system key is given an out-of-range or invalid value.
    """
    ckey = _canonical_key(key)
    spec = SYSTEM_PREFERENCE_SPECS.get(ckey)
    if spec is None:
        return ckey, str(value)

    if spec.kind == "bool":
        parsed = _parse_bool_strict(ckey, value)
        return ckey, ("true" if parsed else "false")

    if spec.kind == "int_range":
        assert spec.min_value is not None and spec.max_value is not None
        parsed_int = _parse_int_range_strict(ckey, value, spec.min_value, spec.max_value)
        return ckey, str(parsed_int)

    if spec.kind == "enum":
        assert spec.choices is not None
        parsed_enum = _parse_enum_strict(ckey, value, spec.choices)
        return ckey, parsed_enum

    if spec.kind == "str":
        if value is None:
            return ckey, ""
        return ckey, str(value)

    return ckey, str(value)


def _deserialize_system_value(spec: SystemPreferenceSpec, raw: Optional[str]) -> Any:
    if raw is None:
        return spec.default
    try:
        if spec.kind == "bool":
            return _parse_bool_strict(spec.key, raw)
        if spec.kind == "int_range":
            assert spec.min_value is not None and spec.max_value is not None
            return _parse_int_range_strict(spec.key, raw, spec.min_value, spec.max_value)
        if spec.kind == "enum":
            assert spec.choices is not None
            return _parse_enum_strict(spec.key, raw, spec.choices)
        return str(raw)
    except ValueError:
        return spec.default


class UserPreferenceManager:
    """Static key-value CRUD interface for the `preferences` table with system-key protection."""

    @staticmethod
    def is_system_key(key: str) -> bool:
        return _canonical_key(key) in SYSTEM_PREFERENCE_KEYS

    @staticmethod
    def get_system_keys() -> list[str]:
        return sorted(SYSTEM_PREFERENCE_KEYS)

    @staticmethod
    def ensure_system_defaults() -> None:
        """Seed missing reserved system settings into the `preferences` table with valid defaults."""
        default_backend_url = ""
        try:
            from backend_client import get_default_backend_url

            default_backend_url = get_default_backend_url()
        except Exception:
            pass

        with DatabaseManager.get_connection() as conn:
            for ckey, spec in SYSTEM_PREFERENCE_SPECS.items():
                val_to_seed = default_backend_url if (ckey == "backend_url" and default_backend_url) else spec.default
                _, norm_val = validate_system_preference(ckey, val_to_seed)
                conn.execute(
                    """
                    INSERT OR IGNORE INTO preferences (key, value)
                    VALUES (?, ?)
                    """,
                    (ckey, norm_val),
                )
            if default_backend_url:
                conn.execute(
                    """
                    UPDATE preferences
                    SET value = ?
                    WHERE key = 'backend_url' AND TRIM(COALESCE(value, '')) = ''
                    """,
                    (default_backend_url,),
                )

    @staticmethod
    def get_system_setting(key: str) -> Any:
        """Return a typed Python value (bool/int/str) for a registered system setting."""
        ckey = _canonical_key(key)
        spec = SYSTEM_PREFERENCE_SPECS.get(ckey)
        if spec is None:
            raise KeyError(f"'{key}' is not a registered system preference key.")
        raw = UserPreferenceManager.get_value(ckey, None)
        return _deserialize_system_value(spec, raw)

    @staticmethod
    def get_all_system_settings() -> dict[str, Any]:
        """Return all registered system settings as typed Python values (with defaults)."""
        UserPreferenceManager.ensure_system_defaults()
        stored = UserPreferenceManager.get_preferences_map()
        return {
            ckey: _deserialize_system_value(spec, stored.get(ckey))
            for ckey, spec in SYSTEM_PREFERENCE_SPECS.items()
        }

    # ------------------------------------------------------------------
    # Create / Upsert
    # ------------------------------------------------------------------
    @staticmethod
    def create_preference(
        key: str,
        value: Any,
        *,
        allow_system: bool = False,
    ) -> dict[str, Any]:
        """Insert a new preference key-value pair.

        Blocks inserting reserved system keys unless `allow_system=True` so external
        callers / the AI Agent cannot register conflicting system settings.
        Raises `sqlite3.IntegrityError` if a non-system `key` already exists.
        """
        cleaned_key = key.strip()
        if not cleaned_key:
            raise ValueError("key must be a non-empty string.")

        ckey = _canonical_key(cleaned_key)
        if ckey in SYSTEM_PREFERENCE_KEYS and not allow_system:
            raise PermissionError(
                f"Key '{ckey}' is a reserved GENO system preference and cannot be created. "
                f"Use update_preference('{ckey}', valid_value) to update it."
            )

        ckey, stored_value = validate_system_preference(ckey, value)
        with DatabaseManager.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value)
                VALUES (?, ?)
                """,
                (ckey, stored_value),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (ckey,),
            ).fetchone()
        return row  # type: ignore[return-value]

    @staticmethod
    def set_preference(
        key: str,
        value: Any,
        *,
        allow_system: bool = True,
    ) -> dict[str, Any]:
        """Create a preference or update it if the key already exists (upsert).

        Always validates values for reserved system keys against `SYSTEM_PREFERENCE_SPECS`.
        Pass `allow_system=False` for untrusted/AI-inferred preference creation.
        """
        cleaned_key = key.strip()
        if not cleaned_key:
            raise ValueError("key must be a non-empty string.")

        ckey = _canonical_key(cleaned_key)
        if ckey in SYSTEM_PREFERENCE_KEYS and not allow_system:
            raise PermissionError(
                f"Key '{ckey}' is a reserved GENO system preference and cannot be created here. "
                f"Use update_preference('{ckey}', valid_value) with a valid value."
            )

        ckey, stored_value = validate_system_preference(ckey, value)
        with DatabaseManager.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value
                """,
                (ckey, stored_value),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (ckey,),
            ).fetchone()
        return row  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    @staticmethod
    def get_preference(key: str) -> Optional[dict[str, Any]]:
        """Retrieve a preference record (`key`, `value`, `created_at`, `updated_at`) or None."""
        ckey = _canonical_key(key)
        with DatabaseManager.get_connection() as conn:
            return conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (ckey,),
            ).fetchone()

    @staticmethod
    def get_value(key: str, default: Optional[str] = None) -> Optional[str]:
        """Retrieve only the stored value for `key`, or `default` if missing."""
        record = UserPreferenceManager.get_preference(key)
        return record["value"] if record is not None else default

    @staticmethod
    def get_all_preferences() -> list[dict[str, Any]]:
        """Return all preference records ordered alphabetically by key."""
        with DatabaseManager.get_connection() as conn:
            return conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences ORDER BY key ASC"
            ).fetchall()

    @staticmethod
    def get_preferences_map() -> dict[str, str]:
        """Return all preferences as a simple `{key: value}` dictionary."""
        return {
            row["key"]: row["value"]
            for row in UserPreferenceManager.get_all_preferences()
        }

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    @staticmethod
    def update_preference(key: str, value: Any) -> Optional[dict[str, Any]]:
        """Update an existing preference's value after strict validation for system keys.

        SQLite auto-updates `updated_at`.
        """
        ckey, stored_value = validate_system_preference(key, value)
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE preferences
                SET value = ?
                WHERE key = ?
                """,
                (stored_value, ckey),
            )
            if cursor.rowcount == 0:
                if ckey in SYSTEM_PREFERENCE_KEYS:
                    # Seed on-demand if a reserved system key wasn't seeded yet
                    conn.execute(
                        "INSERT INTO preferences (key, value) VALUES (?, ?)",
                        (ckey, stored_value),
                    )
                else:
                    return None
            return conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (ckey,),
            ).fetchone()

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------
    @staticmethod
    def delete_preference(key: str, *, allow_system: bool = False) -> bool:
        """Delete a preference by key. Blocks deleting reserved system keys unless `allow_system=True`."""
        ckey = _canonical_key(key)
        if ckey in SYSTEM_PREFERENCE_KEYS and not allow_system:
            raise PermissionError(
                f"Key '{ckey}' is a reserved GENO system preference and cannot be deleted."
            )
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM preferences WHERE key = ?",
                (ckey,),
            )
            return cursor.rowcount > 0

    @staticmethod
    def clear_preferences(*, include_system: bool = False) -> int:
        """Delete user preferences (preserving reserved system keys unless `include_system=True`)."""
        with DatabaseManager.get_connection() as conn:
            if include_system:
                cursor = conn.execute("DELETE FROM preferences")
            else:
                placeholders = ",".join("?" for _ in SYSTEM_PREFERENCE_KEYS)
                cursor = conn.execute(
                    f"DELETE FROM preferences WHERE key NOT IN ({placeholders})",
                    tuple(SYSTEM_PREFERENCE_KEYS),
                )
            return cursor.rowcount


# Direct module-level function aliases
create_preference = UserPreferenceManager.create_preference
set_preference = UserPreferenceManager.set_preference
get_preference = UserPreferenceManager.get_preference
get_value = UserPreferenceManager.get_value
get_all_preferences = UserPreferenceManager.get_all_preferences
get_preferences_map = UserPreferenceManager.get_preferences_map
update_preference = UserPreferenceManager.update_preference
delete_preference = UserPreferenceManager.delete_preference
clear_preferences = UserPreferenceManager.clear_preferences
get_system_setting = UserPreferenceManager.get_system_setting
get_all_system_settings = UserPreferenceManager.get_all_system_settings
ensure_system_defaults = UserPreferenceManager.ensure_system_defaults
is_system_key = UserPreferenceManager.is_system_key
