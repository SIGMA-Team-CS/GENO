"""OS Keyring secret storage for GENO API keys (zero plaintext secrets on disk).

Stores provider API keys and MCP API keys in the operating system's secure
credential manager (GNOME Keyring / KWallet via SecretService on Linux,
Windows Credential Manager, or macOS Keychain).

Also provides one-time migration from legacy plaintext SQLite/JSON entries
into the OS Keyring, scrubbing any plaintext copies left behind.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

log = logging.getLogger(__name__)

SERVICE_NAME = "geno-assistant"
KEYRING_SENTINEL = "keyring"


def _provider_account(provider_name: str) -> str:
    clean = (provider_name or "").strip().lower().replace(" ", "_")
    return f"provider_api_key:{clean}"


def _stt_provider_account(provider_name: str) -> str:
    clean = (provider_name or "").strip().lower().replace(" ", "_")
    return f"stt_api_key:{clean}"


def is_keyring_available() -> bool:
    """Return True when a real persistent OS Keyring backend is active."""
    try:
        import keyring
        from keyring.backends import fail, null

        backend = keyring.get_keyring()
        if isinstance(backend, (fail.Keyring, null.Keyring)):
            return False
        return True
    except Exception:
        return False


def get_keyring_backend_name() -> str:
    try:
        import keyring

        backend = keyring.get_keyring()
        return f"{type(backend).__module__}.{type(backend).__name__}"
    except Exception as exc:
        return f"unavailable ({exc})"


def get_provider_api_key(provider_name: str) -> str:
    """Read a provider API key from OS Keyring; returns '' if absent or unavailable."""
    if not provider_name:
        return ""
    try:
        import keyring

        if not is_keyring_available():
            return ""
        val = keyring.get_password(SERVICE_NAME, _provider_account(provider_name))
        return (val or "").strip()
    except Exception as exc:
        log.debug("Keyring read failed for %s: %s", provider_name, exc)
        return ""


def set_provider_api_key(provider_name: str, api_key: str) -> None:
    """Save or delete a provider API key in OS Keyring.

    Raises RuntimeError if no real OS Keyring backend is available so callers
    never silently fall back to writing plaintext secrets to disk.
    """
    import keyring

    if not is_keyring_available():
        raise RuntimeError(
            "System Keyring is unavailable on this session "
            f"({get_keyring_backend_name()}). "
            "On desktop Linux, unlock GNOME Keyring / Secret Service; "
            "on headless servers, set GENO_LLM_API_KEY via environment variable."
        )

    account = _provider_account(provider_name)
    clean_key = (api_key or "").strip()
    if clean_key:
        keyring.set_password(SERVICE_NAME, account, clean_key)
    else:
        delete_provider_api_key(provider_name)


def delete_provider_api_key(provider_name: str) -> None:
    """Delete a provider API key from OS Keyring (no-op if not present)."""
    if not provider_name or not is_keyring_available():
        return
    try:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(SERVICE_NAME, _provider_account(provider_name))
        except PasswordDeleteError:
            pass
    except Exception as exc:
        log.debug("Keyring delete failed for %s: %s", provider_name, exc)


def get_stt_api_key(provider_name: str, *, fallback_to_llm: bool = True) -> str:
    """Read a Cloud STT provider API key from OS Keyring (with optional fallback to LLM key)."""
    if not provider_name:
        return ""
    try:
        import keyring

        if is_keyring_available():
            val = keyring.get_password(SERVICE_NAME, _stt_provider_account(provider_name))
            clean = (val or "").strip()
            if clean:
                return clean
    except Exception as exc:
        log.debug("Keyring STT read failed for %s: %s", provider_name, exc)
    if fallback_to_llm:
        return get_provider_api_key(provider_name)
    return ""


def set_stt_api_key(provider_name: str, api_key: str) -> None:
    """Save or delete a Cloud STT provider API key strictly in OS Keyring."""
    import keyring

    if not is_keyring_available():
        raise RuntimeError(
            "System Keyring is unavailable on this session "
            f"({get_keyring_backend_name()}). "
            "On desktop Linux, unlock GNOME Keyring / Secret Service."
        )

    account = _stt_provider_account(provider_name)
    clean_key = (api_key or "").strip()
    if clean_key:
        keyring.set_password(SERVICE_NAME, account, clean_key)
    else:
        delete_stt_api_key(provider_name)


def delete_stt_api_key(provider_name: str) -> None:
    """Delete a Cloud STT provider API key from OS Keyring (no-op if not present)."""
    if not provider_name or not is_keyring_available():
        return
    try:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(SERVICE_NAME, _stt_provider_account(provider_name))
        except PasswordDeleteError:
            pass
    except Exception as exc:
        log.debug("Keyring STT delete failed for %s: %s", provider_name, exc)


def get_mcp_api_key() -> str:
    try:
        import keyring

        if not is_keyring_available():
            return ""
        val = keyring.get_password(SERVICE_NAME, "mcp_api_key")
        return (val or "").strip()
    except Exception:
        return ""


def set_mcp_api_key(api_key: str) -> bool:
    if not is_keyring_available():
        return False
    try:
        import keyring

        clean = (api_key or "").strip()
        if clean:
            keyring.set_password(SERVICE_NAME, "mcp_api_key", clean)
        return True
    except Exception:
        return False


def _mcp_client_account(server_id: str) -> str:
    clean = (server_id or "").strip().lower()
    return f"mcp_client::{clean}"


def _mcp_client_bundle_account(server_id: str) -> str:
    clean = (server_id or "").strip().lower()
    return f"mcp_client_bundle::{clean}"


def get_mcp_client_secret(server_id: str) -> str:
    """Read an external MCP server API key / OAuth token from OS Keyring."""
    if not server_id or not is_keyring_available():
        return ""
    try:
        import keyring

        val = keyring.get_password(SERVICE_NAME, _mcp_client_account(server_id))
        return (val or "").strip()
    except Exception:
        return ""


def set_mcp_client_secret(server_id: str, secret: str) -> bool:
    """Store (or clear) an external MCP server secret strictly in OS Keyring."""
    if not server_id or not is_keyring_available():
        return False
    try:
        import keyring

        clean = (secret or "").strip()
        if clean:
            keyring.set_password(SERVICE_NAME, _mcp_client_account(server_id), clean)
        else:
            from keyring.errors import PasswordDeleteError

            try:
                keyring.delete_password(SERVICE_NAME, _mcp_client_account(server_id))
            except PasswordDeleteError:
                pass
        return True
    except Exception:
        return False


def get_mcp_client_secret_bundle(server_id: str) -> dict:
    """Read a structured secret bundle (OAuth tokens, headers, env vars) from OS Keyring."""
    if not server_id or not is_keyring_available():
        return {}
    try:
        import keyring

        raw = keyring.get_password(SERVICE_NAME, _mcp_client_bundle_account(server_id))
        if not raw:
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception as exc:
        log.debug("Keyring MCP secret bundle read failed for %s: %s", server_id, exc)
        return {}


def set_mcp_client_secret_bundle(server_id: str, bundle: dict) -> bool:
    """Store (or delete if empty) a structured MCP secret bundle strictly in OS Keyring."""
    if not server_id or not is_keyring_available():
        return False
    if not isinstance(bundle, dict):
        return False
    try:
        import keyring

        if not bundle:
            delete_mcp_client_secret_bundle(server_id)
            return True
        payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
        keyring.set_password(SERVICE_NAME, _mcp_client_bundle_account(server_id), payload)
        return True
    except Exception as exc:
        log.debug("Keyring MCP secret bundle write failed for %s: %s", server_id, exc)
        return False


def delete_mcp_client_secret_bundle(server_id: str) -> None:
    """Delete an external MCP server secret bundle from OS Keyring (no-op if absent)."""
    if not server_id or not is_keyring_available():
        return
    try:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(SERVICE_NAME, _mcp_client_bundle_account(server_id))
        except PasswordDeleteError:
            pass
    except Exception:
        pass


def delete_mcp_client_secret(server_id: str) -> None:
    """Delete all external MCP server secrets (API key & structured bundle) from OS Keyring."""
    if not server_id or not is_keyring_available():
        return
    try:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(SERVICE_NAME, _mcp_client_account(server_id))
        except PasswordDeleteError:
            pass
    except Exception:
        pass
    delete_mcp_client_secret_bundle(server_id)


def get_auth_token() -> str:
    """Read the signed session JWT from OS Keyring (never stored in SQLite or JSON)."""
    if not is_keyring_available():
        return ""
    try:
        import keyring

        val = keyring.get_password(SERVICE_NAME, "auth_jwt")
        return (val or "").strip()
    except Exception as exc:
        log.debug("Keyring read failed for auth_jwt: %s", exc)
        return ""


def set_auth_token(token: str) -> None:
    """Save the signed session JWT strictly in OS Keyring (deletes if empty)."""
    import keyring

    clean = (token or "").strip()
    if not clean:
        delete_auth_token()
        return
    if not is_keyring_available():
        raise RuntimeError(
            "System Keyring is unavailable on this session "
            f"({get_keyring_backend_name()})."
        )
    keyring.set_password(SERVICE_NAME, "auth_jwt", clean)


def delete_auth_token() -> None:
    """Remove the session JWT from OS Keyring."""
    if not is_keyring_available():
        return
    try:
        import keyring
        from keyring.errors import PasswordDeleteError

        try:
            keyring.delete_password(SERVICE_NAME, "auth_jwt")
        except PasswordDeleteError:
            pass
    except Exception as exc:
        log.debug("Keyring delete failed for auth_jwt: %s", exc)


def scrub_provider_configs_dict(cfg_map: dict) -> dict:
    """Return a copy of `provider_configs` with all `api_key` values stripped."""
    cleaned: dict = {}
    if not isinstance(cfg_map, dict):
        return cleaned
    for pname, entry in cfg_map.items():
        if isinstance(entry, dict):
            cleaned[pname] = {
                k: v for k, v in entry.items() if k != "api_key"
            }
    return cleaned


def migrate_plaintext_keys_to_keyring(config_json_path: Optional[str] = None) -> int:
    """Migrate any legacy plaintext API keys from SQLite or JSON into OS Keyring and scrub them.

    Returns the number of secrets migrated.
    """
    if not is_keyring_available():
        return 0

    migrated = 0
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()

        selected_provider = (UserPreferenceManager.get_value("selected_provider", "Groq") or "Groq").strip()
        raw_llm_key = (UserPreferenceManager.get_value("llm_api_key", "") or "").strip()
        if raw_llm_key and raw_llm_key != KEYRING_SENTINEL:
            set_provider_api_key(selected_provider, raw_llm_key)
            UserPreferenceManager.update_preference("llm_api_key", KEYRING_SENTINEL)
            migrated += 1

        raw_map = (UserPreferenceManager.get_value("provider_configs", "") or "").strip()
        if raw_map:
            try:
                cfg_map = json.loads(raw_map)
                if isinstance(cfg_map, dict):
                    dirty = False
                    for pname, entry in cfg_map.items():
                        if isinstance(entry, dict) and entry.get("api_key"):
                            secret = str(entry.get("api_key") or "").strip()
                            if secret and secret != KEYRING_SENTINEL:
                                set_provider_api_key(pname, secret)
                                migrated += 1
                            entry.pop("api_key", None)
                            dirty = True
                    if dirty:
                        UserPreferenceManager.update_preference(
                            "provider_configs",
                            json.dumps(scrub_provider_configs_dict(cfg_map), ensure_ascii=False),
                        )
            except Exception:
                pass

        raw_mcp = (UserPreferenceManager.get_value("mcp_api_key", "") or "").strip()
        if raw_mcp and raw_mcp != KEYRING_SENTINEL:
            if set_mcp_api_key(raw_mcp):
                UserPreferenceManager.update_preference("mcp_api_key", KEYRING_SENTINEL)
                migrated += 1
    except Exception as exc:
        log.debug("SQLite keyring migration skipped: %s", exc)

    # Also scrub legacy plaintext keys from settings_state.json if present
    if config_json_path and os.path.isfile(config_json_path):
        try:
            with open(config_json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                dirty = False
                sel = str(data.get("selected_provider") or "Groq").strip()
                k = str(data.get("llm_api_key") or "").strip()
                if k and k != KEYRING_SENTINEL:
                    set_provider_api_key(sel, k)
                    migrated += 1
                    dirty = True
                if "llm_api_key" in data:
                    data.pop("llm_api_key", None)
                    dirty = True
                if "mcp_api_key" in data:
                    mk = str(data.pop("mcp_api_key") or "").strip()
                    if mk and mk != KEYRING_SENTINEL:
                        set_mcp_api_key(mk)
                        migrated += 1
                    dirty = True
                if isinstance(data.get("provider_configs"), dict):
                    for pname, entry in data["provider_configs"].items():
                        if isinstance(entry, dict) and "api_key" in entry:
                            pk = str(entry.pop("api_key") or "").strip()
                            if pk and pk != KEYRING_SENTINEL:
                                set_provider_api_key(pname, pk)
                                migrated += 1
                            dirty = True
                if dirty:
                    with open(config_json_path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2)
        except Exception as exc:
            log.debug("JSON keyring migration skipped: %s", exc)

    return migrated
