"""Typed configuration, discovery, status, and execution models for GENO's MCP Client."""

from __future__ import annotations

import re
import time
import urllib.parse
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_URL_RE = re.compile(r"^https?://.+", re.IGNORECASE)
_SERVER_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_SAFE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_FORBIDDEN_CMD_CHARS = ("\n", "\r", "\x00")


class TransportType(str, Enum):
    """Supported official MCP client transports."""

    STREAMABLE_HTTP = "streamable_http"
    STDIO = "stdio"


class AuthType(str, Enum):
    """Supported authentication strategies for external MCP servers."""

    NONE = "none"
    API_KEY = "api_key"
    BEARER = "bearer"
    OAUTH = "oauth"
    CUSTOM_HEADERS = "custom_headers"


class PermissionMode(str, Enum):
    """Per-server tool execution permission posture."""

    ALLOW = "allow"
    ASK_WRITE = "ask_write"
    ASK = "ask"
    DENY = "deny"


class ConnectionState(str, Enum):
    """Runtime connection lifecycle state for a single MCP server."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    DEGRADED = "degraded"
    ERROR = "error"
    DISABLED = "disabled"


def is_valid_mcp_url(url: str) -> bool:
    """Return True if `url` is a syntactically valid http(s) Streamable HTTP endpoint."""
    clean = (url or "").strip()
    if not clean or not _URL_RE.match(clean):
        return False
    try:
        parsed = urllib.parse.urlparse(clean)
        return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def is_valid_server_id(server_id: str) -> bool:
    """Return True if `server_id` is a safe identifier suitable for keys and tool namespaces."""
    clean = (server_id or "").strip()
    return bool(clean and _SERVER_ID_RE.match(clean))


def sanitize_identifier(raw: str, *, fallback: str = "server", max_len: int = 40) -> str:
    """Sanitize arbitrary text into an OpenAI/Groq/Ollama-safe `[a-zA-Z0-9_-]` slug."""
    cleaned = _SAFE_IDENT_RE.sub("_", (raw or "").strip()).strip("_-")
    if not cleaned:
        cleaned = fallback
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip("_-") or fallback
    return cleaned


def validate_stdio_command(command: str) -> bool:
    """Validate a `stdio` executable name/path (never a multi-line or NUL-injected string)."""
    clean = (command or "").strip()
    if not clean:
        return False
    if any(ch in clean for ch in _FORBIDDEN_CMD_CHARS):
        return False
    return True


def derive_mcp_name(name: str, url: str = "", command: str = "") -> str:
    """Derive a clean human-readable display name when the user leaves Name blank."""
    clean_name = (name or "").strip()
    if clean_name:
        return clean_name
    clean_url = (url or "").strip()
    if clean_url:
        try:
            host = urllib.parse.urlparse(clean_url).netloc
            if host:
                return host
        except Exception:
            pass
    clean_cmd = (command or "").strip()
    if clean_cmd:
        base = clean_cmd.rsplit("/", 1)[-1]
        if base:
            return base
    return "MCP Server"


def _normalize_str_list(values: Any) -> List[str]:
    if values is None:
        return []
    if isinstance(values, str):
        items = [v.strip() for v in values.split(",")]
    elif isinstance(values, (list, tuple, set)):
        items = [str(v).strip() for v in values]
    else:
        return []
    out: List[str] = []
    seen: set[str] = set()
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _normalize_str_dict(mapping: Any) -> Dict[str, str]:
    if not isinstance(mapping, dict):
        return {}
    out: Dict[str, str] = {}
    for k, v in mapping.items():
        ck = str(k or "").strip()
        if not ck or v is None:
            continue
        out[ck] = str(v)
    return out


class MCPServerConfig(BaseModel):
    """Persisted non-secret configuration for one external MCP server."""

    model_config = ConfigDict(extra="ignore", use_enum_values=False)

    id: str
    name: str = ""
    transport: TransportType = TransportType.STREAMABLE_HTTP

    # Streamable HTTP transport fields
    url: str = ""
    headers: Dict[str, str] = Field(default_factory=dict)
    sse_read_timeout: float = Field(default=300.0, ge=5.0, le=3600.0)

    # stdio transport fields
    command: str = ""
    args: List[str] = Field(default_factory=list)
    env: Dict[str, str] = Field(default_factory=dict)
    secret_env_keys: List[str] = Field(default_factory=list)
    cwd: str = ""

    # Auth & metadata (raw secrets are NEVER stored here)
    auth_type: AuthType = AuthType.API_KEY
    oauth_scopes: List[str] = Field(default_factory=list)
    custom: bool = True
    enabled: bool = True
    has_secret: bool = False
    status: str = "connected"

    # Permission & tool filtering controls
    permission_mode: PermissionMode = PermissionMode.ASK_WRITE
    allowed_tools: List[str] = Field(default_factory=list)
    denied_tools: List[str] = Field(default_factory=list)
    confirm_tools: List[str] = Field(default_factory=list)
    tool_prefix: str = ""

    # Operational timeouts & retries
    connect_timeout: float = Field(default=15.0, ge=1.0, le=120.0)
    call_timeout: float = Field(default=30.0, ge=1.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=5)

    @field_validator("id", mode="before")
    @classmethod
    def _clean_id(cls, value: Any) -> str:
        clean = str(value or "").strip()
        if not clean:
            raise ValueError("Server 'id' must be a non-empty string.")
        if not is_valid_server_id(clean):
            clean = sanitize_identifier(clean, fallback=f"srv_{int(time.time() * 1000)}")
        return clean

    @field_validator("transport", mode="before")
    @classmethod
    def _clean_transport(cls, value: Any) -> TransportType:
        if isinstance(value, TransportType):
            return value
        raw = str(value or "streamable_http").strip().lower().replace("-", "_")
        if raw in ("http", "https", "streamable_http", "streamablehttp"):
            return TransportType.STREAMABLE_HTTP
        if raw == "stdio":
            return TransportType.STDIO
        raise ValueError(f"Unsupported MCP transport: {value!r}. Expected 'streamable_http' or 'stdio'.")

    @field_validator("auth_type", mode="before")
    @classmethod
    def _clean_auth_type(cls, value: Any) -> AuthType:
        if isinstance(value, AuthType):
            return value
        raw = str(value or "api_key").strip().lower().replace("-", "_")
        mapping = {
            "none": AuthType.NONE,
            "open": AuthType.NONE,
            "api_key": AuthType.API_KEY,
            "apikey": AuthType.API_KEY,
            "bearer": AuthType.BEARER,
            "oauth": AuthType.OAUTH,
            "oauth2": AuthType.OAUTH,
            "custom_headers": AuthType.CUSTOM_HEADERS,
            "headers": AuthType.CUSTOM_HEADERS,
        }
        return mapping.get(raw, AuthType.API_KEY)

    @field_validator("permission_mode", mode="before")
    @classmethod
    def _clean_permission_mode(cls, value: Any) -> PermissionMode:
        if isinstance(value, PermissionMode):
            return value
        raw = str(value or "ask_write").strip().lower().replace("-", "_")
        try:
            return PermissionMode(raw)
        except ValueError:
            return PermissionMode.ASK_WRITE

    @field_validator("url", "command", "cwd", "tool_prefix", "status", mode="before")
    @classmethod
    def _strip_str(cls, value: Any) -> str:
        return str(value or "").strip()

    @field_validator("args", mode="before")
    @classmethod
    def _clean_args(cls, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value if v is not None]
        if isinstance(value, str):
            import shlex

            clean = value.strip()
            return shlex.split(clean) if clean else []
        return []

    @field_validator("secret_env_keys", "oauth_scopes", "allowed_tools", "denied_tools", "confirm_tools", mode="before")
    @classmethod
    def _clean_list(cls, value: Any) -> List[str]:
        return _normalize_str_list(value)

    @field_validator("headers", "env", mode="before")
    @classmethod
    def _clean_dict(cls, value: Any) -> Dict[str, str]:
        return _normalize_str_dict(value)

    @model_validator(mode="after")
    def _validate_transport_requirements(self) -> "MCPServerConfig":
        if self.transport == TransportType.STREAMABLE_HTTP:
            if not is_valid_mcp_url(self.url):
                raise ValueError("Streamable HTTP server requires a valid 'url' starting with http:// or https://")
        elif self.transport == TransportType.STDIO:
            if not validate_stdio_command(self.command):
                raise ValueError("stdio server requires a non-empty valid 'command'.")
            if self.auth_type not in (AuthType.NONE, AuthType.API_KEY):
                # stdio servers authenticate via environment variables / local config
                self.auth_type = AuthType.NONE

        self.name = derive_mcp_name(self.name, self.url, self.command)
        if not self.status:
            self.status = "connected"
        return self

    def display_endpoint(self) -> str:
        """Human-friendly endpoint description for UI & logs (never contains secrets)."""
        if self.transport == TransportType.STDIO:
            cmd_line = " ".join([self.command, *self.args]).strip()
            return f"stdio://{cmd_line}"
        return self.url

    def effective_prefix(self) -> str:
        """Return the sanitized namespace slug used for `mcp__<prefix>__<tool>` naming."""
        return sanitize_identifier(self.tool_prefix or self.id, fallback="server", max_len=24).lower()

    def to_storage_dict(self) -> Dict[str, Any]:
        """Serialize strictly non-secret metadata for SQLite storage & legacy `mcp_registry` callers."""
        data: Dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "transport": self.transport.value,
            "url": self.url,
            "auth_type": self.auth_type.value,
            "custom": bool(self.custom),
            "enabled": bool(self.enabled),
            "has_secret": bool(self.has_secret),
            "status": "connected" if self.enabled else "disabled",
            "permission_mode": self.permission_mode.value,
            "allowed_tools": list(self.allowed_tools),
            "denied_tools": list(self.denied_tools),
            "confirm_tools": list(self.confirm_tools),
            "connect_timeout": float(self.connect_timeout),
            "call_timeout": float(self.call_timeout),
            "max_retries": int(self.max_retries),
        }
        if self.tool_prefix:
            data["tool_prefix"] = self.tool_prefix
        if self.transport == TransportType.STREAMABLE_HTTP:
            if self.headers:
                data["headers"] = dict(self.headers)
            if self.oauth_scopes:
                data["oauth_scopes"] = list(self.oauth_scopes)
            data["sse_read_timeout"] = float(self.sse_read_timeout)
        else:
            data["command"] = self.command
            data["args"] = list(self.args)
            if self.env:
                data["env"] = dict(self.env)
            if self.secret_env_keys:
                data["secret_env_keys"] = list(self.secret_env_keys)
            if self.cwd:
                data["cwd"] = self.cwd
        return data

    @classmethod
    def from_raw(cls, raw: Any) -> Optional["MCPServerConfig"]:
        """Parse and validate an arbitrary dict into an `MCPServerConfig`, returning None if invalid."""
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, dict):
            return None
        payload = dict(raw)
        # Auto-infer transport if omitted (legacy records only had `url`, Claude configs may only have `command`)
        if "transport" not in payload or not payload.get("transport"):
            if str(payload.get("command") or "").strip() and not str(payload.get("url") or "").strip():
                payload["transport"] = TransportType.STDIO.value
            else:
                payload["transport"] = TransportType.STREAMABLE_HTTP.value
        try:
            return cls.model_validate(payload)
        except Exception:
            return None


class MCPToolAnnotations(BaseModel):
    """Normalized MCP tool safety/behavior annotations (`mcp.types.ToolAnnotations`)."""

    model_config = ConfigDict(extra="ignore")

    title: Optional[str] = None
    read_only_hint: Optional[bool] = None
    destructive_hint: Optional[bool] = None
    idempotent_hint: Optional[bool] = None
    open_world_hint: Optional[bool] = None

    @classmethod
    def from_sdk(cls, annotations: Any) -> "MCPToolAnnotations":
        if annotations is None:
            return cls()
        if isinstance(annotations, cls):
            return annotations

        def _pick(obj: Any, *keys: str) -> Any:
            if isinstance(obj, dict):
                for k in keys:
                    if k in obj and obj[k] is not None:
                        return obj[k]
                return None
            for k in keys:
                val = getattr(obj, k, None)
                if val is not None:
                    return val
            return None

        return cls(
            title=_pick(annotations, "title"),
            read_only_hint=_pick(annotations, "read_only_hint", "readOnlyHint"),
            destructive_hint=_pick(annotations, "destructive_hint", "destructiveHint"),
            idempotent_hint=_pick(annotations, "idempotent_hint", "idempotentHint"),
            open_world_hint=_pick(annotations, "open_world_hint", "openWorldHint"),
        )


class MCPToolDescriptor(BaseModel):
    """Normalized metadata for a single tool discovered from an external MCP server."""

    model_config = ConfigDict(extra="ignore")

    server_id: str
    server_name: str
    remote_name: str
    qualified_name: str
    description: str = ""
    input_schema: Dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    annotations: MCPToolAnnotations = Field(default_factory=MCPToolAnnotations)


class MCPServerStatus(BaseModel):
    """Live runtime connection status snapshot for one MCP server."""

    model_config = ConfigDict(extra="ignore")

    server_id: str
    server_name: str
    transport: TransportType
    state: ConnectionState = ConnectionState.DISCONNECTED
    enabled: bool = True
    tool_count: int = 0
    protocol_version: str = ""
    server_version: str = ""
    last_error: str = ""
    connected_at: Optional[float] = None
    last_checked_at: Optional[float] = None


class MCPToolCallResult(BaseModel):
    """Normalized result returned from executing an external MCP tool."""

    model_config = ConfigDict(extra="ignore")

    server_id: str
    remote_name: str
    qualified_name: str
    text: str = ""
    structured_content: Optional[Any] = None
    is_error: bool = False
    duration_ms: float = 0.0
    truncated: bool = False
