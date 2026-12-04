"""GENO External MCP Client package.

Built on the official MCP Python SDK (`mcp`) with support for `stdio` and
Streamable HTTP transports, OS Keyring credential isolation, OAuth 2.0 PKCE,
granular tool permission policies, and LangChain/LangGraph agent integration.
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
from mcp_client.manager import (
    MCPClientManager,
    get_mcp_client_manager,
    reset_mcp_client_manager,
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
from mcp_client.oauth import (
    KeyringTokenStorage,
    LoopbackOAuthCallbackServer,
    OAuthInteractionRequiredError,
    build_oauth_provider,
)
from mcp_client.session import (
    MCPServerConnection,
    make_qualified_tool_name,
    probe_mcp_server_once,
)

__all__ = [
    "AuthType",
    "ConnectionState",
    "KeyringTokenStorage",
    "LoopbackOAuthCallbackServer",
    "MCP_APP_CATALOG",
    "MCP_SERVERS_PREF_KEY",
    "MCPClientManager",
    "MCPConfigStore",
    "MCPCredentialStore",
    "MCPServerConfig",
    "MCPServerConnection",
    "MCPServerStatus",
    "MCPToolAnnotations",
    "MCPToolCallResult",
    "MCPToolDescriptor",
    "OAuthInteractionRequiredError",
    "PermissionMode",
    "TransportType",
    "build_oauth_provider",
    "derive_mcp_name",
    "get_config_store",
    "get_credential_store",
    "get_mcp_client_manager",
    "is_sensitive_key_name",
    "is_valid_mcp_url",
    "is_valid_server_id",
    "make_qualified_tool_name",
    "probe_mcp_server_once",
    "redact_secrets",
    "reset_mcp_client_manager",
    "sanitize_identifier",
    "validate_stdio_command",
]
