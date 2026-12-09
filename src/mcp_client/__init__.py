"""GENO External MCP Client package.

Built on the official MCP Python SDK (`mcp`) with support for `stdio` and
Streamable HTTP transports, OS Keyring credential isolation, OAuth 2.0 PKCE,
granular tool permission policies, and LangChain/LangGraph agent integration.

Uses PEP 562 lazy attribute loading to prevent concurrent/circular `_ModuleLock`
import deadlocks when IPC and Agent startup threads import submodules in parallel.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # config_store
    "MCP_APP_CATALOG": ("mcp_client.config_store", "MCP_APP_CATALOG"),
    "MCP_SERVERS_PREF_KEY": ("mcp_client.config_store", "MCP_SERVERS_PREF_KEY"),
    "MCPConfigStore": ("mcp_client.config_store", "MCPConfigStore"),
    "get_config_store": ("mcp_client.config_store", "get_config_store"),
    # credentials
    "MCPCredentialStore": ("mcp_client.credentials", "MCPCredentialStore"),
    "get_credential_store": ("mcp_client.credentials", "get_credential_store"),
    "is_sensitive_key_name": ("mcp_client.credentials", "is_sensitive_key_name"),
    "redact_secrets": ("mcp_client.credentials", "redact_secrets"),
    # manager
    "MCPClientManager": ("mcp_client.manager", "MCPClientManager"),
    "get_mcp_client_manager": ("mcp_client.manager", "get_mcp_client_manager"),
    "reset_mcp_client_manager": ("mcp_client.manager", "reset_mcp_client_manager"),
    # models
    "AuthType": ("mcp_client.models", "AuthType"),
    "ConnectionState": ("mcp_client.models", "ConnectionState"),
    "MCPServerConfig": ("mcp_client.models", "MCPServerConfig"),
    "MCPServerStatus": ("mcp_client.models", "MCPServerStatus"),
    "MCPToolAnnotations": ("mcp_client.models", "MCPToolAnnotations"),
    "MCPToolCallResult": ("mcp_client.models", "MCPToolCallResult"),
    "MCPToolDescriptor": ("mcp_client.models", "MCPToolDescriptor"),
    "PermissionMode": ("mcp_client.models", "PermissionMode"),
    "TransportType": ("mcp_client.models", "TransportType"),
    "derive_mcp_name": ("mcp_client.models", "derive_mcp_name"),
    "is_valid_mcp_url": ("mcp_client.models", "is_valid_mcp_url"),
    "is_valid_server_id": ("mcp_client.models", "is_valid_server_id"),
    "sanitize_identifier": ("mcp_client.models", "sanitize_identifier"),
    "validate_stdio_command": ("mcp_client.models", "validate_stdio_command"),
    # oauth
    "KeyringTokenStorage": ("mcp_client.oauth", "KeyringTokenStorage"),
    "LoopbackOAuthCallbackServer": ("mcp_client.oauth", "LoopbackOAuthCallbackServer"),
    "OAuthInteractionRequiredError": ("mcp_client.oauth", "OAuthInteractionRequiredError"),
    "build_oauth_provider": ("mcp_client.oauth", "build_oauth_provider"),
    # permissions
    "MCPPermissionEngine": ("mcp_client.permissions", "MCPPermissionEngine"),
    "PermissionAction": ("mcp_client.permissions", "PermissionAction"),
    "PermissionEvaluation": ("mcp_client.permissions", "PermissionEvaluation"),
    "classify_tool_risk": ("mcp_client.permissions", "classify_tool_risk"),
    "get_permission_engine": ("mcp_client.permissions", "get_permission_engine"),
    # session
    "MCPServerConnection": ("mcp_client.session", "MCPServerConnection"),
    "make_qualified_tool_name": ("mcp_client.session", "make_qualified_tool_name"),
    "probe_mcp_server_once": ("mcp_client.session", "probe_mcp_server_once"),
    # tool_adapter
    "build_langchain_tool": ("mcp_client.tool_adapter", "build_langchain_tool"),
    "build_langchain_tools_for_manager": ("mcp_client.tool_adapter", "build_langchain_tools_for_manager"),
    "format_mcp_parent_catalog": ("mcp_client.tool_adapter", "format_mcp_parent_catalog"),
    "format_mcp_tool_doc": ("mcp_client.tool_adapter", "format_mcp_tool_doc"),
    "json_schema_to_pydantic_model": ("mcp_client.tool_adapter", "json_schema_to_pydantic_model"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value
