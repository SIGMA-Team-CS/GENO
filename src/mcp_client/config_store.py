"""SQLite-backed configuration store & external MCP app catalog for GENO.

Persists ONLY non-secret server metadata in SQLite (`preferences.mcp_client_servers`).
All API keys, OAuth tokens, secret HTTP headers, and secret `stdio` environment
variables are routed strictly to `MCPCredentialStore` (OS Keyring).
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mcp_client.credentials import (
    MCPCredentialStore,
    get_credential_store,
    is_sensitive_key_name,
)
from mcp_client.models import (
    AuthType,
    MCPServerConfig,
    PermissionMode,
    TransportType,
    derive_mcp_name,
    is_valid_mcp_url,
    sanitize_identifier,
    validate_stdio_command,
)

log = logging.getLogger("geno.mcp.config")

MCP_SERVERS_PREF_KEY = "mcp_client_servers"

# Keys that must NEVER be serialized to SQLite preferences.
_FORBIDDEN_STORAGE_KEYS = frozenset(
    {
        "api_key",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "client_secret",
        "password",
        "secret_headers",
        "secret_env",
    }
)

# Curated catalog of popular external MCP apps shown in Settings -> MCP Client -> "Add an app".
# Each entry preserves (`id`, `name`, `hint`, `url`, `auth_type`) for GUI backwards compatibility
# while providing transport & stdio preset hints for real-world external app setup.
MCP_APP_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "id": "gmail",
        "name": "Gmail",
        "hint": "Read, search and dictate email",
        "transport": "streamable_http",
        "url": "https://gmail.mcp.claude.com/mcp",
        "auth_type": "oauth",
        "permission_mode": "ask_write",
        "stdio_preset": {
            "command": "npx",
            "args": ["-y", "@gongrzhe/server-gmail-autoauth-mcp"],
        },
    },
    {
        "id": "figma",
        "name": "Figma",
        "hint": "Browse files and describe designs aloud",
        "transport": "streamable_http",
        "url": "https://mcp.figma.com/mcp",
        "auth_type": "oauth",
        "permission_mode": "ask_write",
    },
    {
        "id": "calendar",
        "name": "Google Calendar",
        "hint": "Hear and create events",
        "transport": "streamable_http",
        "url": "https://gcal.mcp.claude.com/mcp",
        "auth_type": "oauth",
        "permission_mode": "ask_write",
        "stdio_preset": {
            "command": "npx",
            "args": ["-y", "@cocal/google-calendar-mcp"],
        },
    },
    {
        "id": "slack",
        "name": "Slack",
        "hint": "Listen to and send messages",
        "transport": "streamable_http",
        "url": "https://mcp.slack.com/mcp",
        "auth_type": "oauth",
        "permission_mode": "ask_write",
        "stdio_preset": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-slack"],
            "secret_env_keys": ["SLACK_BOT_TOKEN", "SLACK_TEAM_ID"],
        },
    },
    {
        "id": "github",
        "name": "GitHub",
        "hint": "Issues, pull requests and notifications",
        "transport": "streamable_http",
        "url": "https://api.githubcopilot.com/mcp/",
        "auth_type": "oauth",
        "permission_mode": "ask_write",
        "stdio_preset": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "secret_env_keys": ["GITHUB_PERSONAL_ACCESS_TOKEN"],
        },
    },
    {
        "id": "notion",
        "name": "Notion",
        "hint": "Open and edit pages by voice",
        "transport": "streamable_http",
        "url": "https://mcp.notion.com/mcp",
        "auth_type": "oauth",
        "permission_mode": "ask_write",
    },
)


def _scrub_storage_entry(data: Dict[str, Any]) -> Dict[str, Any]:
    """Defensive scrub ensuring no raw secret key or sensitive header/env value reaches SQLite."""
    out = {k: v for k, v in data.items() if k.lower() not in _FORBIDDEN_STORAGE_KEYS}
    if isinstance(out.get("headers"), dict):
        out["headers"] = {
            k: v for k, v in out["headers"].items() if not is_sensitive_key_name(str(k))
        }
        if not out["headers"]:
            out.pop("headers", None)
    if isinstance(out.get("env"), dict):
        out["env"] = {
            k: v for k, v in out["env"].items() if not is_sensitive_key_name(str(k))
        }
        if not out["env"]:
            out.pop("env", None)
    return out


class MCPConfigStore:
    """Manages persistence of external MCP server configs in SQLite + secrets in OS Keyring."""

    def __init__(self, credential_store: Optional[MCPCredentialStore] = None) -> None:
        self._creds = credential_store or get_credential_store()

    def load_configs(self) -> List[MCPServerConfig]:
        """Load and validate all persisted external MCP server configs from SQLite."""
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            raw_val = UserPreferenceManager.get_value(MCP_SERVERS_PREF_KEY, "")
            if not raw_val:
                return []
            parsed = json.loads(raw_val)
            if not isinstance(parsed, list):
                return []
            configs: List[MCPServerConfig] = []
            seen: set[str] = set()
            for item in parsed:
                cfg = MCPServerConfig.from_raw(item)
                if cfg is not None and cfg.id not in seen:
                    seen.add(cfg.id)
                    configs.append(cfg)
            return configs
        except Exception as exc:
            log.debug("Could not load MCP client server configs from SQLite: %s", exc)
            return []

    def get_config(self, server_id: str) -> Optional[MCPServerConfig]:
        sid = (server_id or "").strip()
        if not sid:
            return None
        return next((cfg for cfg in self.load_configs() if cfg.id == sid), None)

    def save_configs(
        self,
        configs: Sequence[MCPServerConfig | Dict[str, Any]],
        *,
        notify_daemon: bool = True,
    ) -> bool:
        """Persist non-secret MCP server metadata to SQLite and optionally notify the daemon."""
        clean_list: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for item in configs or []:
            cfg = MCPServerConfig.from_raw(item)
            if cfg is None or cfg.id in seen:
                continue
            seen.add(cfg.id)
            clean_list.append(_scrub_storage_entry(cfg.to_storage_dict()))

        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            UserPreferenceManager.set_preference(
                MCP_SERVERS_PREF_KEY,
                json.dumps(clean_list, ensure_ascii=False),
                allow_system=True,
            )
        except Exception as exc:
            log.warning("Could not save MCP client servers to SQLite: %s", exc)
            return False

        if notify_daemon:
            try:
                from ipc import GenoIPCClient

                GenoIPCClient().reload_settings({"mcp_client_servers": len(clean_list)})
            except Exception:
                pass
        return True

    def upsert_server(
        self,
        *,
        name: str = "",
        transport: str = "streamable_http",
        url: str = "",
        command: str = "",
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        secret_env: Optional[Dict[str, str]] = None,
        cwd: str = "",
        headers: Optional[Dict[str, str]] = None,
        secret_headers: Optional[Dict[str, str]] = None,
        server_id: Optional[str] = None,
        auth_type: str = "api_key",
        api_key: Optional[str] = None,
        oauth_scopes: Optional[List[str]] = None,
        permission_mode: str = "ask_write",
        allowed_tools: Optional[List[str]] = None,
        denied_tools: Optional[List[str]] = None,
        confirm_tools: Optional[List[str]] = None,
        tool_prefix: str = "",
        connect_timeout: float = 15.0,
        call_timeout: float = 30.0,
        max_retries: int = 2,
        custom: bool = True,
        enabled: bool = True,
        notify_daemon: bool = True,
    ) -> Tuple[bool, Optional[MCPServerConfig], str]:
        """Validate config, isolate all secrets into OS Keyring, and persist to SQLite."""
        raw_transport = (transport or "streamable_http").strip().lower().replace("-", "_")
        if raw_transport in ("http", "https", "streamable_http", "streamablehttp"):
            eff_transport = TransportType.STREAMABLE_HTTP
            clean_url = (url or "").strip()
            if not is_valid_mcp_url(clean_url):
                return False, None, "Enter a Base URL starting with http:// or https://"
        elif raw_transport == "stdio":
            eff_transport = TransportType.STDIO
            clean_url = ""
            if not validate_stdio_command(command):
                return False, None, "Enter a valid executable command for stdio transport"
        else:
            return False, None, f"Unsupported transport '{transport}'. Use 'streamable_http' or 'stdio'."

        sid = (server_id or "").strip() or f"custom-{int(time.time() * 1000)}"
        clean_name = derive_mcp_name(name, clean_url, command)

        existing_list = self.load_configs()
        existing = next((c for c in existing_list if c.id == sid), None)
        has_secret = bool(existing.has_secret) if existing else False

        # Separate any accidentally passed sensitive headers/env into Keyring automatically
        non_secret_headers: Dict[str, str] = {}
        merged_secret_headers: Dict[str, str] = dict(secret_headers or {})
        for hk, hv in (headers or {}).items():
            if is_sensitive_key_name(hk):
                merged_secret_headers[hk] = str(hv)
            else:
                non_secret_headers[hk] = str(hv)

        non_secret_env: Dict[str, str] = {}
        merged_secret_env: Dict[str, str] = dict(secret_env or {})
        for ek, ev in (env or {}).items():
            if is_sensitive_key_name(ek):
                merged_secret_env[ek] = str(ev)
            else:
                non_secret_env[ek] = str(ev)

        if api_key is not None:
            clean_key = api_key.strip()
            if clean_key:
                if self._creds.set_api_key(sid, clean_key):
                    has_secret = True
            elif (auth_type or "").strip().lower() == AuthType.NONE.value:
                self._creds.set_api_key(sid, "")
                has_secret = self._creds.has_any_secret(sid)

        if merged_secret_headers:
            if self._creds.set_secret_headers(sid, merged_secret_headers):
                has_secret = True

        secret_env_keys: List[str] = list(existing.secret_env_keys) if existing else []
        if merged_secret_env:
            if self._creds.set_secret_env(sid, merged_secret_env):
                has_secret = True
            for k in merged_secret_env:
                if k not in secret_env_keys:
                    secret_env_keys.append(k)

        try:
            cfg = MCPServerConfig(
                id=sid,
                name=clean_name,
                transport=eff_transport,
                url=clean_url,
                headers=non_secret_headers if headers is not None else (existing.headers if existing else {}),
                command=(command or "").strip(),
                args=args if args is not None else (existing.args if existing else []),
                env=non_secret_env if env is not None else (existing.env if existing else {}),
                secret_env_keys=secret_env_keys,
                cwd=(cwd or "").strip() if cwd else (existing.cwd if existing else ""),
                auth_type=auth_type,
                oauth_scopes=oauth_scopes if oauth_scopes is not None else (existing.oauth_scopes if existing else []),
                permission_mode=permission_mode,
                allowed_tools=allowed_tools if allowed_tools is not None else (existing.allowed_tools if existing else []),
                denied_tools=denied_tools if denied_tools is not None else (existing.denied_tools if existing else []),
                confirm_tools=confirm_tools if confirm_tools is not None else (existing.confirm_tools if existing else []),
                tool_prefix=tool_prefix or (existing.tool_prefix if existing else ""),
                connect_timeout=connect_timeout,
                call_timeout=call_timeout,
                max_retries=max_retries,
                custom=bool(custom if existing is None else existing.custom),
                enabled=bool(enabled),
                has_secret=has_secret,
            )
        except Exception as exc:
            return False, None, str(exc)

        updated = [cfg if c.id == cfg.id else c for c in existing_list]
        if existing is None:
            updated.append(cfg)

        if not self.save_configs(updated, notify_daemon=notify_daemon):
            return False, None, "Failed to persist MCP server configuration."
        return True, cfg, ""

    def remove_server(self, server_id: str, *, notify_daemon: bool = True) -> bool:
        """Delete an external MCP server config from SQLite and purge all Keyring secrets."""
        sid = (server_id or "").strip()
        if not sid:
            return False
        self._creds.delete_credentials(sid)
        remaining = [c for c in self.load_configs() if c.id != sid]
        return self.save_configs(remaining, notify_daemon=notify_daemon)

    def set_enabled(self, server_id: str, enabled: bool, *, notify_daemon: bool = True) -> bool:
        """Enable or disable a configured external MCP server without removing it."""
        sid = (server_id or "").strip()
        if not sid:
            return False
        configs = self.load_configs()
        found = False
        updated: List[MCPServerConfig] = []
        for cfg in configs:
            if cfg.id == sid:
                found = True
                updated.append(cfg.model_copy(update={"enabled": bool(enabled)}))
            else:
                updated.append(cfg)
        if not found:
            return False
        return self.save_configs(updated, notify_daemon=notify_daemon)

    def import_mcp_json(
        self,
        payload: Dict[str, Any],
        *,
        merge: bool = True,
        notify_daemon: bool = True,
    ) -> Tuple[int, List[str]]:
        """Import standard `{"mcpServers": {...}}` JSON config (auto-routing secrets to Keyring)."""
        errors: List[str] = []
        raw_map = payload.get("mcpServers") if isinstance(payload, dict) else None
        if not isinstance(raw_map, dict):
            return 0, ["Expected a JSON object with a top-level 'mcpServers' mapping."]

        if not merge:
            for existing in self.load_configs():
                self._creds.delete_credentials(existing.id)
            self.save_configs([], notify_daemon=False)

        imported = 0
        for raw_name, spec in raw_map.items():
            if not isinstance(spec, dict):
                errors.append(f"Skipped '{raw_name}': entry must be an object.")
                continue
            sid = sanitize_identifier(str(raw_name), fallback=f"srv_{imported + 1}").lower()
            has_url = bool(str(spec.get("url") or "").strip())
            has_cmd = bool(str(spec.get("command") or "").strip())
            if not has_url and not has_cmd:
                errors.append(f"Skipped '{raw_name}': requires either 'url' or 'command'.")
                continue

            transport = str(spec.get("transport") or ("streamable_http" if has_url else "stdio"))
            ok, _cfg, err = self.upsert_server(
                name=str(spec.get("name") or raw_name),
                server_id=sid,
                transport=transport,
                url=str(spec.get("url") or ""),
                command=str(spec.get("command") or ""),
                args=spec.get("args"),
                env=spec.get("env") if isinstance(spec.get("env"), dict) else None,
                headers=spec.get("headers") if isinstance(spec.get("headers"), dict) else None,
                cwd=str(spec.get("cwd") or ""),
                auth_type=str(spec.get("auth_type") or ("none" if not has_url else "api_key")),
                permission_mode=str(spec.get("permission_mode") or PermissionMode.ASK_WRITE.value),
                allowed_tools=spec.get("allowed_tools"),
                denied_tools=spec.get("denied_tools"),
                confirm_tools=spec.get("confirm_tools"),
                enabled=bool(spec.get("enabled", True)),
                custom=True,
                notify_daemon=False,
            )
            if ok:
                imported += 1
            else:
                errors.append(f"Skipped '{raw_name}': {err}")

        if imported > 0 and notify_daemon:
            try:
                from ipc import GenoIPCClient

                GenoIPCClient().reload_settings({"mcp_client_servers": len(self.load_configs())})
            except Exception:
                pass
        return imported, errors

    def export_mcp_json(self) -> Dict[str, Any]:
        """Export configured servers in standard `mcpServers` JSON format (strictly secret-free)."""
        servers_map: Dict[str, Any] = {}
        for cfg in self.load_configs():
            entry: Dict[str, Any] = {
                "transport": cfg.transport.value,
                "enabled": cfg.enabled,
                "permission_mode": cfg.permission_mode.value,
            }
            if cfg.transport == TransportType.STREAMABLE_HTTP:
                entry["url"] = cfg.url
                entry["auth_type"] = cfg.auth_type.value
                if cfg.headers:
                    entry["headers"] = dict(cfg.headers)
            else:
                entry["command"] = cfg.command
                entry["args"] = list(cfg.args)
                if cfg.env:
                    entry["env"] = dict(cfg.env)
                if cfg.cwd:
                    entry["cwd"] = cfg.cwd
            servers_map[cfg.id] = entry
        return {"mcpServers": servers_map}


_DEFAULT_CONFIG_STORE = MCPConfigStore()


def get_config_store() -> MCPConfigStore:
    """Return the shared SQLite-backed MCP configuration store."""
    return _DEFAULT_CONFIG_STORE
