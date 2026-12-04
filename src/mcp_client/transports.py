"""Official MCP Python SDK transport builders (`stdio` and Streamable HTTP).

All transport context managers enter and exit within a single `AsyncExitStack`
inside the owning server connection task so `anyio` cancel scopes always unwind
in the same task that created them.
"""

from __future__ import annotations

import logging
import os
import shutil
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator, Dict, Optional, Tuple

from mcp.client.stdio import (
    StdioServerParameters,
    get_default_environment,
    stdio_client,
)
from mcp.client.streamable_http import (
    create_mcp_http_client,
    streamable_http_client,
)

from mcp_client.credentials import (
    MCPCredentialStore,
    get_credential_store,
    redact_secrets,
)
from mcp_client.models import (
    AuthType,
    MCPServerConfig,
    TransportType,
    is_valid_mcp_url,
    validate_stdio_command,
)
from mcp_client.oauth import (
    LoopbackOAuthCallbackServer,
    build_oauth_provider,
)

log = logging.getLogger("geno.mcp.transports")


def _resolve_executable(command: str) -> str:
    """Resolve and validate an executable command for `stdio` transport (never uses shell)."""
    clean = (command or "").strip()
    if not validate_stdio_command(clean):
        raise ValueError(f"Invalid stdio command: {command!r}")
    if os.path.isabs(clean) or os.sep in clean:
        expanded = os.path.expanduser(clean)
        if not os.path.isfile(expanded):
            raise FileNotFoundError(f"stdio executable not found: {expanded}")
        return expanded
    found = shutil.which(clean)
    if not found:
        raise FileNotFoundError(f"stdio executable not found on PATH: {clean}")
    return found


def _build_stdio_environment(
    config: MCPServerConfig,
    creds: MCPCredentialStore,
) -> Dict[str, str]:
    """Combine safe default process environment with config env and Keyring secret env."""
    env: Dict[str, str] = {}
    try:
        env.update(get_default_environment())
    except Exception:
        for k in ("PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME"):
            if k in os.environ:
                env[k] = os.environ[k]
    env.update(creds.build_stdio_env(config))
    return env


def _build_http_timeout(config: MCPServerConfig) -> Any:
    """Build an `httpx2.Timeout` (or `httpx.Timeout` fallback) matching the SDK HTTP client."""
    try:
        import httpx2 as _httpx_mod
    except ImportError:
        import httpx as _httpx_mod  # type: ignore[no-redef]
    return _httpx_mod.Timeout(
        connect=float(config.connect_timeout),
        read=float(config.sse_read_timeout),
        write=float(config.call_timeout),
        pool=float(config.connect_timeout),
    )


@asynccontextmanager
async def open_mcp_transport(
    config: MCPServerConfig,
    *,
    credential_store: Optional[MCPCredentialStore] = None,
    interactive_oauth: bool = False,
    callback_server: Optional[LoopbackOAuthCallbackServer] = None,
    on_authorize_url: Optional[Any] = None,
    oauth_timeout: float = 180.0,
    errlog: Optional[Any] = None,
) -> AsyncIterator[Tuple[Any, Any]]:
    """Open an official MCP SDK transport (`stdio` or Streamable HTTP) and yield `(read_stream, write_stream)`."""
    creds = credential_store or get_credential_store()

    async with AsyncExitStack() as stack:
        if config.transport == TransportType.STDIO:
            resolved_cmd = _resolve_executable(config.command)
            child_env = _build_stdio_environment(config, creds)
            cwd: Optional[str] = os.path.expanduser(config.cwd) if config.cwd else None
            if cwd and not os.path.isdir(cwd):
                raise FileNotFoundError(f"stdio working directory does not exist: {cwd}")

            params = StdioServerParameters(
                command=resolved_cmd,
                args=list(config.args),
                env=child_env,
                cwd=cwd,
            )
            kwargs: Dict[str, Any] = {}
            if errlog is not None:
                kwargs["errlog"] = errlog
            log.info("Opening stdio MCP transport for '%s' (%s)", config.id, config.command)
            streams = await stack.enter_async_context(stdio_client(params, **kwargs))
            yield streams[0], streams[1]
            return

        if config.transport == TransportType.STREAMABLE_HTTP:
            if not is_valid_mcp_url(config.url):
                raise ValueError(f"Invalid Streamable HTTP MCP URL: {config.url!r}")

            auth_provider = None
            headers: Dict[str, str] = {}

            if config.auth_type == AuthType.OAUTH:
                # Prefer official OAuthClientProvider when interactive OR when OAuth tokens/client info exist.
                # If a user manually supplied a static Bearer token via api_key slot without OAuth bundle,
                # honor it directly in headers.
                has_oauth_bundle = bool(
                    creds.get_oauth_tokens(config.id) or creds.get_oauth_client_info(config.id)
                )
                has_manual_bearer = bool(creds.get_api_key(config.id))
                if interactive_oauth or has_oauth_bundle or not has_manual_bearer:
                    auth_provider = build_oauth_provider(
                        config,
                        creds,
                        interactive=interactive_oauth,
                        callback_server=callback_server,
                        on_authorize_url=on_authorize_url,
                        callback_timeout=oauth_timeout,
                    )
                    # Non-secret + secret custom headers (excluding Authorization managed by OAuthClientProvider)
                    raw_headers = dict(config.headers)
                    raw_headers.update(creds.get_secret_headers(config.id))
                    headers = {k: v for k, v in raw_headers.items() if k.lower() != "authorization"}
                else:
                    headers = creds.build_auth_headers(config)
            else:
                headers = creds.build_auth_headers(config)

            timeout = _build_http_timeout(config)
            http_client = create_mcp_http_client(
                headers=headers or None,
                timeout=timeout,
                auth=auth_provider,
            )
            await stack.enter_async_context(http_client)
            log.info("Opening Streamable HTTP MCP transport for '%s' (%s)", config.id, config.url)
            try:
                streams = await stack.enter_async_context(
                    streamable_http_client(
                        config.url,
                        http_client=http_client,
                        terminate_on_close=True,
                    )
                )
            except Exception as exc:
                secrets = creds.collect_secret_values(config.id)
                safe_msg = redact_secrets(str(exc), secrets)
                raise type(exc)(safe_msg) from None

            yield streams[0], streams[1]
            return

        raise ValueError(f"Unsupported MCP transport: {config.transport}")
