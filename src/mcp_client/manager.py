"""Multi-server MCP Client Manager with dedicated background asyncio event loop.

Bridges GENO's synchronous Daemon / LangChain Agent / GUI threads to the official
asyncio-based MCP Python SDK with:
- One daemon background event-loop thread (`geno-mcp-loop`)
- Independent per-server supervised actor connections (`MCPServerConnection`)
- Concurrent startup & per-server fault isolation
- Tool discovery cache + automatic invalidation on `notifications/tools/list_changed`
- Single-attempt transparent reconnect on transient transport failures
- Clean teardown of all connections & `stdio` child processes on `shutdown()`
"""

from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import Future as ThreadFuture
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from mcp_client.config_store import MCPConfigStore, get_config_store
from mcp_client.credentials import MCPCredentialStore, get_credential_store
from mcp_client.models import (
    ConnectionState,
    MCPServerConfig,
    MCPServerStatus,
    MCPToolCallResult,
    MCPToolDescriptor,
)
from mcp_client.session import MCPServerConnection, probe_mcp_server_once

log = logging.getLogger("geno.mcp.manager")


def _config_connection_signature(cfg: MCPServerConfig) -> tuple[Any, ...]:
    """Return a fingerprint of transport/auth fields that require reconnecting if modified."""
    return (
        cfg.transport.value,
        cfg.url,
        tuple(sorted(cfg.headers.items())),
        cfg.command,
        tuple(cfg.args),
        tuple(sorted(cfg.env.items())),
        tuple(cfg.secret_env_keys),
        cfg.cwd,
        cfg.auth_type.value,
        tuple(cfg.oauth_scopes),
        cfg.enabled,
        cfg.tool_prefix,
    )


class MCPClientManager:
    """Thread-safe multi-server MCP client lifecycle & tool execution manager."""

    def __init__(
        self,
        *,
        config_store: Optional[MCPConfigStore] = None,
        credential_store: Optional[MCPCredentialStore] = None,
        on_tools_changed: Optional[Callable[[], None]] = None,
    ) -> None:
        self._config_store = config_store or get_config_store()
        self._creds = credential_store or get_credential_store()
        self._on_tools_changed = on_tools_changed

        self._lock = threading.RLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._loop_ready = threading.Event()
        self._shutting_down = False

        self._connections: Dict[str, MCPServerConnection] = {}
        self._configs: Dict[str, MCPServerConfig] = {}
        self._signatures: Dict[str, tuple[Any, ...]] = {}

    # ------------------------------------------------------------------
    # Background asyncio event loop lifecycle
    # ------------------------------------------------------------------

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("MCPClientManager has been shut down.")
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                return self._loop

            self._loop_ready.clear()
            loop = asyncio.new_event_loop()
            self._loop = loop

            def _run_loop() -> None:
                asyncio.set_event_loop(loop)
                self._loop_ready.set()
                try:
                    loop.run_forever()
                finally:
                    try:
                        pending = asyncio.all_tasks(loop)
                        for task in pending:
                            task.cancel()
                        if pending:
                            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                        loop.run_until_complete(loop.shutdown_asyncgens())
                    except Exception:
                        pass
                    finally:
                        loop.close()

            self._thread = threading.Thread(
                target=_run_loop,
                name="geno-mcp-loop",
                daemon=True,
            )
            self._thread.start()

        if not self._loop_ready.wait(timeout=5.0):
            raise RuntimeError("Timed out starting MCP background asyncio event loop.")
        assert self._loop is not None
        return self._loop

    def _run_coro(self, coro: Any, *, timeout: float = 35.0) -> Any:
        loop = self._ensure_loop()
        fut: ThreadFuture[Any] = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result(timeout=timeout)

    def _handle_server_tools_changed(self, server_id: str) -> None:
        log.info("MCP tools changed notification received from server '%s'", server_id)
        if self._on_tools_changed is not None:
            try:
                self._on_tools_changed()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Multi-server lifecycle management
    # ------------------------------------------------------------------

    def sync_from_store(self, *, connect_timeout: Optional[float] = None) -> Dict[str, MCPServerStatus]:
        """Load persisted configs from SQLite and synchronize all live server connections."""
        configs = self._config_store.load_configs()
        return self.sync_configs(configs, connect_timeout=connect_timeout)

    def sync_configs(
        self,
        configs: Sequence[MCPServerConfig],
        *,
        connect_timeout: Optional[float] = None,
    ) -> Dict[str, MCPServerStatus]:
        """Reconcile active connections with `configs` concurrently with per-server fault isolation."""
        target_by_id: Dict[str, MCPServerConfig] = {cfg.id: cfg for cfg in configs}

        async def _sync_async() -> Dict[str, MCPServerStatus]:
            to_disconnect: List[MCPServerConnection] = []
            to_connect: List[Tuple[str, MCPServerConnection]] = []

            with self._lock:
                # 1. Prune removed disabled configs and disconnect removed/disabled/modified servers
                for existing_cfg_id in list(self._configs.keys()):
                    if existing_cfg_id not in target_by_id:
                        self._configs.pop(existing_cfg_id, None)
                        self._signatures.pop(existing_cfg_id, None)

                for existing_id in list(self._connections.keys()):
                    new_cfg = target_by_id.get(existing_id)
                    if new_cfg is None or not new_cfg.enabled:
                        conn = self._connections.pop(existing_id)
                        self._signatures.pop(existing_id, None)
                        if new_cfg is None:
                            self._configs.pop(existing_id, None)
                        else:
                            self._configs[existing_id] = new_cfg
                        to_disconnect.append(conn)
                    else:
                        new_sig = _config_connection_signature(new_cfg)
                        if self._signatures.get(existing_id) != new_sig or not self._connections[existing_id].is_connected:
                            old_conn = self._connections.pop(existing_id)
                            to_disconnect.append(old_conn)
                            new_conn = MCPServerConnection(
                                new_cfg,
                                credential_store=self._creds,
                                on_tools_changed=self._handle_server_tools_changed,
                            )
                            self._connections[existing_id] = new_conn
                            self._configs[existing_id] = new_cfg
                            self._signatures[existing_id] = new_sig
                            to_connect.append((existing_id, new_conn))
                        else:
                            # Update non-transport metadata (e.g. permission_mode, allowed/denied tools) in place
                            self._configs[existing_id] = new_cfg
                            self._connections[existing_id].config = new_cfg

                # 2. Register brand-new servers
                for sid, cfg in target_by_id.items():
                    if not cfg.enabled:
                        self._configs[sid] = cfg
                        continue
                    if sid not in self._connections:
                        conn = MCPServerConnection(
                            cfg,
                            credential_store=self._creds,
                            on_tools_changed=self._handle_server_tools_changed,
                        )
                        self._connections[sid] = conn
                        self._configs[sid] = cfg
                        self._signatures[sid] = _config_connection_signature(cfg)
                        to_connect.append((sid, conn))

            if to_disconnect:
                await asyncio.gather(*(c.disconnect() for c in to_disconnect), return_exceptions=True)

            if to_connect:
                await asyncio.gather(
                    *(c.connect(timeout=connect_timeout) for _, c in to_connect),
                    return_exceptions=True,
                )

            return self.get_all_statuses()

        max_wait = max(
            [float(connect_timeout or c.connect_timeout) for c in configs] or [15.0]
        ) + 10.0
        statuses = self._run_coro(_sync_async(), timeout=max_wait)
        if self._on_tools_changed is not None:
            try:
                self._on_tools_changed()
            except Exception:
                pass
        return statuses

    def connect_server(
        self,
        config: MCPServerConfig,
        *,
        force_reconnect: bool = False,
        timeout: Optional[float] = None,
    ) -> MCPServerStatus:
        """Connect (or reconnect) a single external MCP server."""
        async def _connect_async() -> MCPServerStatus:
            old_conn: Optional[MCPServerConnection] = None
            with self._lock:
                existing = self._connections.get(config.id)
                new_sig = _config_connection_signature(config)
                if (
                    existing is not None
                    and not force_reconnect
                    and existing.is_connected
                    and self._signatures.get(config.id) == new_sig
                ):
                    existing.config = config
                    self._configs[config.id] = config
                    return existing.status
                if existing is not None:
                    old_conn = self._connections.pop(config.id)
                conn = MCPServerConnection(
                    config,
                    credential_store=self._creds,
                    on_tools_changed=self._handle_server_tools_changed,
                )
                self._configs[config.id] = config
                if config.enabled:
                    self._connections[config.id] = conn
                    self._signatures[config.id] = new_sig

            if old_conn is not None:
                await old_conn.disconnect()
            if not config.enabled:
                return MCPServerStatus(
                    server_id=config.id,
                    server_name=config.name,
                    transport=config.transport,
                    state=ConnectionState.DISABLED,
                    enabled=False,
                )
            return await conn.connect(timeout=timeout)

        wait_s = float(timeout if timeout is not None else config.connect_timeout) + 5.0
        status = self._run_coro(_connect_async(), timeout=wait_s)
        if self._on_tools_changed is not None:
            try:
                self._on_tools_changed()
            except Exception:
                pass
        return status

    def disconnect_server(self, server_id: str) -> None:
        """Disconnect a single server cleanly."""
        with self._lock:
            conn = self._connections.pop(server_id, None)
            self._signatures.pop(server_id, None)
        if conn is None:
            return
        try:
            self._run_coro(conn.disconnect(), timeout=8.0)
        except Exception as exc:
            log.debug("Disconnect error for MCP server '%s': %s", server_id, exc)
        if self._on_tools_changed is not None:
            try:
                self._on_tools_changed()
            except Exception:
                pass

    def reconnect_server(self, server_id: str, *, timeout: Optional[float] = None) -> MCPServerStatus:
        """Force reconnect an already-registered server (or reload its config from store)."""
        with self._lock:
            cfg = self._configs.get(server_id)
        if cfg is None:
            cfg = self._config_store.get_config(server_id)
        if cfg is None:
            raise KeyError(f"Unknown MCP server '{server_id}'.")
        return self.connect_server(cfg, force_reconnect=True, timeout=timeout)

    def get_server_config(self, server_id: str) -> Optional[MCPServerConfig]:
        with self._lock:
            return self._configs.get(server_id)

    def get_server_status(self, server_id: str) -> Optional[MCPServerStatus]:
        with self._lock:
            conn = self._connections.get(server_id)
            if conn is not None:
                return conn.status
            cfg = self._configs.get(server_id)
            if cfg is not None:
                return MCPServerStatus(
                    server_id=cfg.id,
                    server_name=cfg.name,
                    transport=cfg.transport,
                    state=ConnectionState.DISABLED if not cfg.enabled else ConnectionState.DISCONNECTED,
                    enabled=cfg.enabled,
                )
            return None

    def get_all_statuses(self) -> Dict[str, MCPServerStatus]:
        with self._lock:
            out: Dict[str, MCPServerStatus] = {}
            for sid, cfg in self._configs.items():
                conn = self._connections.get(sid)
                if conn is not None:
                    out[sid] = conn.status
                else:
                    out[sid] = MCPServerStatus(
                        server_id=cfg.id,
                        server_name=cfg.name,
                        transport=cfg.transport,
                        state=ConnectionState.DISABLED if not cfg.enabled else ConnectionState.DISCONNECTED,
                        enabled=cfg.enabled,
                    )
            return out

    # ------------------------------------------------------------------
    # Tool discovery & execution
    # ------------------------------------------------------------------

    def list_server_tools(self, server_id: str, *, refresh: bool = False) -> List[MCPToolDescriptor]:
        with self._lock:
            conn = self._connections.get(server_id)
        if conn is None or not conn.is_connected:
            return []
        if not refresh and not conn._tools_dirty:
            return conn.cached_tools
        return self._run_coro(conn.list_tools(refresh=True), timeout=float(conn.config.call_timeout) + 5.0)

    def list_all_tools(self, *, refresh: bool = False) -> List[MCPToolDescriptor]:
        with self._lock:
            conns = list(self._connections.values())
        tools: List[MCPToolDescriptor] = []
        for conn in conns:
            if not conn.is_connected:
                continue
            try:
                if refresh or conn._tools_dirty:
                    tools.extend(
                        self._run_coro(
                            conn.list_tools(refresh=True),
                            timeout=float(conn.config.call_timeout) + 5.0,
                        )
                    )
                else:
                    tools.extend(conn.cached_tools)
            except Exception as exc:
                log.warning("Failed listing tools for MCP server '%s': %s", conn.config.id, exc)
        return tools

    def get_tool_descriptor(self, qualified_name: str) -> Optional[MCPToolDescriptor]:
        for desc in self.list_all_tools():
            if desc.qualified_name == qualified_name:
                return desc
        return None

    def ping_server(self, server_id: str, *, timeout: float = 5.0) -> bool:
        with self._lock:
            conn = self._connections.get(server_id)
        if conn is None or not conn.is_connected:
            return False
        try:
            return bool(self._run_coro(conn.ping(timeout=timeout), timeout=timeout + 2.0))
        except Exception:
            return False

    def call_tool(
        self,
        server_id: str,
        remote_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> MCPToolCallResult:
        """Execute a tool on `server_id`, with one automatic reconnect retry on transport drop."""
        with self._lock:
            conn = self._connections.get(server_id)
            cfg = self._configs.get(server_id)

        if cfg is None:
            raise KeyError(f"Unknown MCP server '{server_id}'.")
        if not cfg.enabled:
            raise PermissionError(f"MCP server '{cfg.name}' is disabled.")

        eff_timeout = float(timeout if timeout is not None else cfg.call_timeout)

        if conn is None or not conn.is_connected:
            status = self.connect_server(cfg, force_reconnect=True)
            if status.state != ConnectionState.CONNECTED:
                raise ConnectionError(
                    f"Cannot connect to MCP server '{cfg.name}': {status.last_error or status.state.value}"
                )
            with self._lock:
                conn = self._connections.get(server_id)
            assert conn is not None

        try:
            return self._run_coro(
                conn.call_tool(remote_name, arguments=arguments, timeout=eff_timeout),
                timeout=eff_timeout + 5.0,
            )
        except Exception as first_exc:
            if cfg.max_retries <= 0:
                raise
            # If the transport dropped mid-call, attempt one clean reconnect and retry
            if not conn.is_connected or isinstance(first_exc, (ConnectionError, BrokenPipeError)):
                log.warning(
                    "MCP call %s.%s failed (%s); reconnecting once and retrying...",
                    server_id,
                    remote_name,
                    first_exc,
                )
                status = self.connect_server(cfg, force_reconnect=True)
                if status.state == ConnectionState.CONNECTED:
                    with self._lock:
                        conn2 = self._connections.get(server_id)
                    if conn2 is not None:
                        return self._run_coro(
                            conn2.call_tool(remote_name, arguments=arguments, timeout=eff_timeout),
                            timeout=eff_timeout + 5.0,
                        )
            raise

    def call_qualified_tool(
        self,
        qualified_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> MCPToolCallResult:
        desc = self.get_tool_descriptor(qualified_name)
        if desc is None:
            raise KeyError(f"Unknown MCP tool '{qualified_name}'.")
        return self.call_tool(desc.server_id, desc.remote_name, arguments=arguments, timeout=timeout)

    # ------------------------------------------------------------------
    # Ephemeral connection test & interactive OAuth 2.0 PKCE flow
    # ------------------------------------------------------------------

    def test_server_connection(
        self,
        config: MCPServerConfig,
        *,
        timeout: float = 10.0,
    ) -> Tuple[bool, str, List[MCPToolDescriptor]]:
        """Run an isolated official MCP SDK handshake + tool discovery test."""
        return self._run_coro(
            probe_mcp_server_once(
                config,
                credential_store=self._creds,
                timeout=timeout,
                interactive_oauth=False,
            ),
            timeout=float(timeout) + 5.0,
        )

    def start_oauth_flow(
        self,
        config: MCPServerConfig,
        *,
        timeout: float = 180.0,
        on_authorize_url: Optional[Callable[[str], Any]] = None,
    ) -> Tuple[bool, str]:
        """Run interactive browser OAuth 2.0 PKCE sign-in and verify MCP handshake."""
        ok, detail, _tools = self._run_coro(
            probe_mcp_server_once(
                config,
                credential_store=self._creds,
                timeout=max(15.0, float(config.connect_timeout)),
                interactive_oauth=True,
                on_authorize_url=on_authorize_url,
                oauth_timeout=timeout,
            ),
            timeout=float(timeout) + 15.0,
        )
        return ok, detail

    # ------------------------------------------------------------------
    # Clean shutdown
    # ------------------------------------------------------------------

    def shutdown(self, *, timeout: float = 5.0) -> None:
        """Disconnect all MCP servers, terminate `stdio` children, and stop the event loop."""
        with self._lock:
            if self._shutting_down:
                return
            self._shutting_down = True
            conns = list(self._connections.values())
            self._connections.clear()
            self._signatures.clear()
            loop = self._loop
            thread = self._thread

        if loop is not None and not loop.is_closed():
            if conns:
                async def _close_all() -> None:
                    await asyncio.gather(*(c.disconnect() for c in conns), return_exceptions=True)

                try:
                    fut = asyncio.run_coroutine_threadsafe(_close_all(), loop)
                    fut.result(timeout=timeout)
                except Exception as exc:
                    log.debug("Error during MCP shutdown disconnect: %s", exc)
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

        with self._lock:
            self._loop = None
            self._thread = None


_MANAGER_LOCK = threading.Lock()
_DEFAULT_MANAGER: Optional[MCPClientManager] = None


def get_mcp_client_manager() -> MCPClientManager:
    """Return the process-wide shared `MCPClientManager` singleton."""
    global _DEFAULT_MANAGER
    with _MANAGER_LOCK:
        if _DEFAULT_MANAGER is None or _DEFAULT_MANAGER._shutting_down:
            _DEFAULT_MANAGER = MCPClientManager()
        return _DEFAULT_MANAGER


def reset_mcp_client_manager() -> None:
    """Shut down and clear the singleton manager (used cleanly during daemon stop or tests)."""
    global _DEFAULT_MANAGER
    with _MANAGER_LOCK:
        mgr = _DEFAULT_MANAGER
        _DEFAULT_MANAGER = None
    if mgr is not None:
        mgr.shutdown()
