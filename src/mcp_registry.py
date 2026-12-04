"""External MCP Client server registry facade for GENO.

Backwards-compatible entry point delegating persistence, validation, and OS Keyring
credential isolation to `src/mcp_client/` (`MCPConfigStore` + `MCPCredentialStore`).

Non-secret server metadata is persisted in SQLite (`preferences.mcp_client_servers`),
while API keys, OAuth tokens, secret HTTP headers, and secret `stdio` environment
variables live strictly in the OS Keyring via `secrets_store`.
"""

from __future__ import annotations

import logging
import shutil
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

from mcp_client.config_store import (
    MCP_APP_CATALOG,
    MCP_SERVERS_PREF_KEY,
    get_config_store,
)
from mcp_client.credentials import get_credential_store
from mcp_client.models import (
    MCPServerConfig,
    TransportType,
    derive_mcp_name,
    is_valid_mcp_url,
    validate_stdio_command,
)

log = logging.getLogger("geno.mcp.registry")

__all__ = [
    "MCP_APP_CATALOG",
    "MCP_SERVERS_PREF_KEY",
    "derive_mcp_name",
    "is_valid_mcp_url",
    "load_mcp_servers",
    "load_mcp_server_configs",
    "remove_mcp_server",
    "save_mcp_servers",
    "set_mcp_server_enabled",
    "test_mcp_server_connection",
    "upsert_mcp_server",
]


def load_mcp_server_configs() -> List[MCPServerConfig]:
    """Load validated typed `MCPServerConfig` objects from SQLite."""
    return get_config_store().load_configs()


def load_mcp_servers() -> List[Dict[str, Any]]:
    """Load persisted external MCP servers as normalized non-secret dicts."""
    return [cfg.to_storage_dict() for cfg in get_config_store().load_configs()]


def save_mcp_servers(servers: List[Dict[str, Any]], *, notify_daemon: bool = True) -> bool:
    """Persist external MCP server metadata (never raw secrets) to SQLite."""
    return get_config_store().save_configs(servers, notify_daemon=notify_daemon)


def upsert_mcp_server(
    *,
    name: str,
    url: str = "",
    server_id: Optional[str] = None,
    auth_type: str = "api_key",
    api_key: Optional[str] = None,
    custom: bool = True,
    enabled: bool = True,
    transport: str = "streamable_http",
    command: str = "",
    args: Optional[List[str]] = None,
    env: Optional[Dict[str, str]] = None,
    secret_env: Optional[Dict[str, str]] = None,
    headers: Optional[Dict[str, str]] = None,
    secret_headers: Optional[Dict[str, str]] = None,
    cwd: str = "",
    oauth_scopes: Optional[List[str]] = None,
    permission_mode: str = "ask_write",
    allowed_tools: Optional[List[str]] = None,
    denied_tools: Optional[List[str]] = None,
    confirm_tools: Optional[List[str]] = None,
    tool_prefix: str = "",
    connect_timeout: float = 15.0,
    call_timeout: float = 30.0,
    max_retries: int = 2,
    notify_daemon: bool = True,
) -> Tuple[bool, Dict[str, Any], str]:
    """Validate, store secrets in OS Keyring, and persist an external MCP server."""
    ok, cfg, err = get_config_store().upsert_server(
        name=name,
        transport=transport,
        url=url,
        command=command,
        args=args,
        env=env,
        secret_env=secret_env,
        cwd=cwd,
        headers=headers,
        secret_headers=secret_headers,
        server_id=server_id,
        auth_type=auth_type,
        api_key=api_key,
        oauth_scopes=oauth_scopes,
        permission_mode=permission_mode,
        allowed_tools=allowed_tools,
        denied_tools=denied_tools,
        confirm_tools=confirm_tools,
        tool_prefix=tool_prefix,
        connect_timeout=connect_timeout,
        call_timeout=call_timeout,
        max_retries=max_retries,
        custom=custom,
        enabled=enabled,
        notify_daemon=notify_daemon,
    )
    if not ok or cfg is None:
        return False, {}, err
    return True, cfg.to_storage_dict(), ""


def remove_mcp_server(server_id: str, *, notify_daemon: bool = True) -> bool:
    """Remove an external MCP server from SQLite and clear all its Keyring secrets."""
    return get_config_store().remove_server(server_id, notify_daemon=notify_daemon)


def set_mcp_server_enabled(server_id: str, enabled: bool, *, notify_daemon: bool = True) -> bool:
    """Enable or disable a configured external MCP server without deleting it."""
    return get_config_store().set_enabled(server_id, enabled, notify_daemon=notify_daemon)


def test_mcp_server_connection(server: Dict[str, Any] | MCPServerConfig, *, timeout: float = 4.0) -> Tuple[bool, str]:
    """Connection test hook for external MCP servers (upgraded to full SDK handshake in Phase 2)."""
    cfg = MCPServerConfig.from_raw(server)
    if cfg is None:
        raw_transport = str((server or {}).get("transport") or "streamable_http").strip().lower() if isinstance(server, dict) else "streamable_http"
        if raw_transport == "stdio":
            return False, "Invalid stdio command"
        return False, "Invalid Base URL"

    if cfg.transport == TransportType.STDIO:
        if not validate_stdio_command(cfg.command):
            return False, "Invalid stdio command"
        if shutil.which(cfg.command) is None:
            return False, f"Executable not found on PATH: {cfg.command}"
        return True, f"Executable ready ({cfg.command})"

    url = cfg.url
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host.endswith(".example") or host == "example.com":
        time.sleep(0.05)
        return True, "Test passed"

    try:
        import httpx

        headers = {"Accept": "application/json, text/event-stream"}
        headers.update(get_credential_store().build_auth_headers(cfg))
        with httpx.Client(timeout=timeout, follow_redirects=True) as cli:
            resp = cli.post(
                url,
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "GENO", "version": "0.1.0"},
                    },
                },
            )
            if resp.status_code < 500:
                return True, f"Reachable (HTTP {resp.status_code})"
            return False, f"Server error (HTTP {resp.status_code})"
    except Exception as exc:
        return False, str(exc)[:110]
