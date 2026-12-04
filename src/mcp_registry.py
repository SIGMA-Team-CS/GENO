"""External MCP Client server registry & future wiring hooks for GENO.

Persists non-secret server metadata (`id`, `name`, `url`, `auth_type`, `enabled`, `custom`)
in SQLite (`preferences.mcp_client_servers`), while storing per-server API keys / OAuth tokens
strictly in the OS Keyring via `secrets_store`.

Future runtime wiring (`langchain-mcp-adapters` + MCP OAuth 2.0 PKCE) only needs to plug into:
  - `test_mcp_server_connection(server)`
  - `start_mcp_oauth_flow(server)`
  - `load_mcp_servers()` (consumed by `src/agent/tools.py` / `src/agent/team_graph.py`)
"""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

MCP_SERVERS_PREF_KEY = "mcp_client_servers"
_URL_RE = re.compile(r"^https?://.+", re.IGNORECASE)

# Curated catalog of popular MCP apps shown in Settings -> MCP Client -> "Add an app"
MCP_APP_CATALOG: Tuple[Dict[str, str], ...] = (
    {
        "id": "gmail",
        "name": "Gmail",
        "hint": "Read, search and dictate email",
        "url": "https://mcp.gmail.example/mcp",
        "auth_type": "oauth",
    },
    {
        "id": "figma",
        "name": "Figma",
        "hint": "Browse files and describe designs aloud",
        "url": "https://mcp.figma.example/mcp",
        "auth_type": "oauth",
    },
    {
        "id": "calendar",
        "name": "Google Calendar",
        "hint": "Hear and create events",
        "url": "https://mcp.calendar.example/mcp",
        "auth_type": "oauth",
    },
    {
        "id": "slack",
        "name": "Slack",
        "hint": "Listen to and send messages",
        "url": "https://mcp.slack.example/mcp",
        "auth_type": "oauth",
    },
    {
        "id": "github",
        "name": "GitHub",
        "hint": "Issues, pull requests and notifications",
        "url": "https://mcp.github.example/mcp",
        "auth_type": "oauth",
    },
    {
        "id": "notion",
        "name": "Notion",
        "hint": "Open and edit pages by voice",
        "url": "https://mcp.notion.example/mcp",
        "auth_type": "oauth",
    },
)


def is_valid_mcp_url(url: str) -> bool:
    clean = (url or "").strip()
    if not _URL_RE.match(clean):
        return False
    try:
        parsed = urllib.parse.urlparse(clean)
        return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def derive_mcp_name(name: str, url: str) -> str:
    clean_name = (name or "").strip()
    if clean_name:
        return clean_name
    try:
        host = urllib.parse.urlparse((url or "").strip()).netloc
        return host or "MCP Server"
    except Exception:
        return "MCP Server"


def _normalize_entry(raw: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    sid = str(raw.get("id") or "").strip()
    url = str(raw.get("url") or "").strip()
    if not sid or not is_valid_mcp_url(url):
        return None
    auth_type = str(raw.get("auth_type") or "api_key").strip().lower()
    if auth_type not in ("api_key", "oauth", "none"):
        auth_type = "api_key"
    return {
        "id": sid,
        "name": derive_mcp_name(str(raw.get("name") or ""), url),
        "url": url,
        "auth_type": auth_type,
        "custom": bool(raw.get("custom", False)),
        "enabled": bool(raw.get("enabled", True)),
        "has_secret": bool(raw.get("has_secret", False)),
        "status": str(raw.get("status") or "connected"),
    }


def load_mcp_servers() -> List[Dict[str, Any]]:
    """Load persisted external MCP servers from SQLite `preferences`."""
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
        out: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for item in parsed:
            norm = _normalize_entry(item)
            if norm and norm["id"] not in seen:
                seen.add(norm["id"])
                out.append(norm)
        return out
    except Exception as exc:
        log.debug("Could not load MCP client servers from SQLite: %s", exc)
        return []


def save_mcp_servers(servers: List[Dict[str, Any]], *, notify_daemon: bool = True) -> bool:
    """Persist external MCP server metadata (never raw secrets) to SQLite."""
    clean_list: List[Dict[str, Any]] = []
    for item in servers or []:
        norm = _normalize_entry(item)
        if norm:
            # Never persist transient UI states like "connecting"
            clean_list.append({**norm, "status": "connected"})

    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.set_preference(
            MCP_SERVERS_PREF_KEY,
            json.dumps(clean_list, ensure_ascii=False),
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


def upsert_mcp_server(
    *,
    name: str,
    url: str,
    server_id: Optional[str] = None,
    auth_type: str = "api_key",
    api_key: Optional[str] = None,
    custom: bool = True,
    enabled: bool = True,
) -> Tuple[bool, Dict[str, Any], str]:
    """Validate, store secret in Keyring, and persist an external MCP server."""
    clean_url = (url or "").strip()
    if not is_valid_mcp_url(clean_url):
        return False, {}, "Enter a Base URL starting with http:// or https://"

    sid = (server_id or "").strip() or f"custom-{int(time.time() * 1000)}"
    clean_name = derive_mcp_name(name, clean_url)
    eff_auth = (auth_type or "api_key").strip().lower()
    if eff_auth not in ("api_key", "oauth", "none"):
        eff_auth = "api_key"

    servers = load_mcp_servers()
    existing = next((s for s in servers if s["id"] == sid), None)
    has_secret = bool(existing.get("has_secret", False)) if existing else False

    if api_key is not None:
        clean_key = api_key.strip()
        if clean_key:
            try:
                from secrets_store import set_mcp_client_secret

                if set_mcp_client_secret(sid, clean_key):
                    has_secret = True
            except Exception as exc:
                log.debug("Could not store MCP client secret in Keyring: %s", exc)
        elif eff_auth == "none":
            try:
                from secrets_store import delete_mcp_client_secret

                delete_mcp_client_secret(sid)
            except Exception:
                pass
            has_secret = False

    record: Dict[str, Any] = {
        "id": sid,
        "name": clean_name,
        "url": clean_url,
        "auth_type": eff_auth,
        "custom": bool(custom if existing is None else existing.get("custom", custom)),
        "enabled": bool(enabled),
        "has_secret": has_secret,
        "status": "connected",
    }

    updated = [record if s["id"] == sid else s for s in servers]
    if existing is None:
        updated.append(record)

    save_mcp_servers(updated)
    return True, record, ""


def remove_mcp_server(server_id: str) -> bool:
    """Remove an external MCP server from SQLite and clear its Keyring secret."""
    sid = (server_id or "").strip()
    if not sid:
        return False
    try:
        from secrets_store import delete_mcp_client_secret

        delete_mcp_client_secret(sid)
    except Exception:
        pass
    servers = [s for s in load_mcp_servers() if s["id"] != sid]
    return save_mcp_servers(servers)


def test_mcp_server_connection(server: Dict[str, Any], *, timeout: float = 4.0) -> Tuple[bool, str]:
    """Plug-in connection test hook for external MCP servers.

    Placeholder catalog endpoints (`*.example`) pass a simulated handshake until real
    remote MCP endpoints / OAuth are wired in. Real URLs perform a fast HTTP reachability probe.
    """
    url = str((server or {}).get("url") or "").strip()
    if not is_valid_mcp_url(url):
        return False, "Invalid Base URL"

    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host.endswith(".example") or host == "example.com":
        time.sleep(0.45)
        return True, "Test passed"

    try:
        import httpx

        headers: Dict[str, str] = {"Accept": "application/json, text/event-stream"}
        sid = str(server.get("id") or "")
        if sid:
            try:
                from secrets_store import get_mcp_client_secret

                sec = get_mcp_client_secret(sid)
                if sec:
                    headers["Authorization"] = f"Bearer {sec}"
            except Exception:
                pass
        with httpx.Client(timeout=timeout, follow_redirects=True) as cli:
            resp = cli.post(
                url,
                headers=headers,
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "GENO", "version": "0.1.0"}}},
            )
            if resp.status_code < 500:
                return True, f"Reachable (HTTP {resp.status_code})"
            return False, f"Server error (HTTP {resp.status_code})"
    except Exception as exc:
        return False, str(exc)[:110]
