"""GENO External MCP Client package.

Built on the official MCP Python SDK (`mcp`) with support for `stdio` and
Streamable HTTP transports, OS Keyring credential isolation, granular tool
permission policies, and LangChain/LangGraph agent integration.
"""

from __future__ import annotations

from mcp_client.config_store import (
    MCP_APP_CATALOG,
    MCP_SERVERS_PREF_KEY,
    MCPConfigStore,
    get_config_store,
)
from mcp_client.credentials import (
    MCPCredentialStore,
    get_credential_store,
    is_sensitive_key_name,
    redact_secrets,
)
from mcp_client.models import (
    AuthType,
    ConnectionState,
    MCPServerConfig,
    MCPServerStatus,
    MCPToolAnnotations,
    MCPToolCallResult,
    MCPToolDescriptor,
    PermissionMode,
    TransportType,
    derive_mcp_name,
    is_valid_mcp_url,
    is_valid_server_id,
    sanitize_identifier,
    validate_stdio_command,
)

__all__ = [
    "AuthType",
    "ConnectionState",
    "MCP_APP_CATALOG",
    "MCP_SERVERS_PREF_KEY",
    "MCPConfigStore",
    "MCPCredentialStore",
    "MCPServerConfig",
    "MCPServerStatus",
    "MCPToolAnnotations",
    "MCPToolCallResult",
    "MCPToolDescriptor",
    "PermissionMode",
    "TransportType",
    "derive_mcp_name",
    "get_config_store",
    "get_credential_store",
    "is_sensitive_key_name",
    "is_valid_mcp_url",
    "is_valid_server_id",
    "redact_secrets",
    "sanitize_identifier",
    "validate_stdio_command",
]
