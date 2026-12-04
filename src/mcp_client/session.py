"""Per-server supervised async MCP session actor (`MCPServerConnection`).

Each connected external MCP server runs inside its own `asyncio.Task` that enters
and exits the `AsyncExitStack` (transport + `mcp.ClientSession`) strictly within
that single task. This guarantees `anyio` cancel scopes never unwind across tasks
and ensures clean teardown of `stdio` child processes and Streamable HTTP sessions.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from mcp import ClientSession
from mcp import types as mcp_types

from mcp_client.credentials import (
    MCPCredentialStore,
    get_credential_store,
    redact_secrets,
)
from mcp_client.models import (
    ConnectionState,
    MCPServerConfig,
    MCPServerStatus,
    MCPToolAnnotations,
    MCPToolCallResult,
    MCPToolDescriptor,
    TransportType,
    sanitize_identifier,
)
from mcp_client.oauth import LoopbackOAuthCallbackServer
from mcp_client.transports import open_mcp_transport

log = logging.getLogger("geno.mcp.session")

GENO_CLIENT_INFO = mcp_types.Implementation(
    name="GENO",
    title="GENO AI Desktop Assistant",
    version="0.1.0",
)

DEFAULT_MAX_OUTPUT_CHARS = 16_000
_MAX_TOOL_PAGES = 20


def make_qualified_tool_name(server_prefix: str, remote_name: str) -> str:
    """Create a deterministic, OpenAI/Groq/Ollama-safe tool name `mcp__<prefix>__<tool>` (<=64 chars)."""
    p = sanitize_identifier(server_prefix, fallback="srv", max_len=20).lower()
    r = sanitize_identifier(remote_name, fallback="tool", max_len=36)
    candidate = f"mcp__{p}__{r}"
    if len(candidate) <= 64:
        return candidate
    digest = hashlib.sha1(f"{server_prefix}:{remote_name}".encode("utf-8")).hexdigest()[:6]
    keep_r = max(8, 64 - len(f"mcp__{p}__") - 7)
    return f"mcp__{p}__{r[:keep_r]}_{digest}"


def _unwrap_exception(exc: BaseException) -> BaseException:
    """Recursively extract the root cause from `anyio` / Python `BaseExceptionGroup` wrappers."""
    cur: BaseException = exc
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        sub_excs = getattr(cur, "exceptions", None)
        if isinstance(sub_excs, tuple) and sub_excs:
            cur = sub_excs[0]
            continue
        break
    return cur


def _format_safe_error(exc: BaseException, secrets: List[str], *, max_len: int = 300) -> str:
    root = _unwrap_exception(exc)
    raw = str(root).strip() or type(root).__name__
    return redact_secrets(raw, secrets)[:max_len]


def _pick_attr(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        val = getattr(obj, name, None)
        if val is not None:
            return val
    return default


def _normalize_sdk_tool(
    config: MCPServerConfig,
    sdk_tool: Any,
    used_names: set[str],
) -> MCPToolDescriptor:
    remote_name = str(_pick_attr(sdk_tool, "name", default="") or "").strip()
    description = str(_pick_attr(sdk_tool, "description", default="") or "").strip()
    raw_schema = _pick_attr(sdk_tool, "input_schema", "inputSchema", default=None)
    if isinstance(raw_schema, dict):
        input_schema = dict(raw_schema)
    elif hasattr(raw_schema, "model_dump"):
        input_schema = raw_schema.model_dump(mode="json", exclude_none=True)
    else:
        input_schema = {"type": "object", "properties": {}}
    if "type" not in input_schema:
        input_schema["type"] = "object"
    if "properties" not in input_schema:
        input_schema["properties"] = {}

    annotations = MCPToolAnnotations.from_sdk(_pick_attr(sdk_tool, "annotations", default=None))

    qualified = make_qualified_tool_name(config.effective_prefix(), remote_name)
    if qualified in used_names:
        suffix = hashlib.sha1(f"{config.id}:{remote_name}:{len(used_names)}".encode("utf-8")).hexdigest()[:6]
        qualified = f"{qualified[:57]}_{suffix}"
    used_names.add(qualified)

    return MCPToolDescriptor(
        server_id=config.id,
        server_name=config.name,
        remote_name=remote_name,
        qualified_name=qualified,
        description=description,
        input_schema=input_schema,
        annotations=annotations,
    )


def _format_call_tool_result(
    config: MCPServerConfig,
    remote_name: str,
    qualified_name: str,
    sdk_result: Any,
    *,
    duration_ms: float,
    secrets_to_redact: List[str],
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
) -> MCPToolCallResult:
    is_error = bool(_pick_attr(sdk_result, "is_error", "isError", default=False))
    structured = _pick_attr(sdk_result, "structured_content", "structuredContent", default=None)
    content_blocks = _pick_attr(sdk_result, "content", default=None) or []

    text_parts: List[str] = []
    for block in content_blocks:
        btype = str(_pick_attr(block, "type", default="") or "").lower()
        if btype == "text" or hasattr(block, "text"):
            txt = getattr(block, "text", None)
            if txt is not None:
                text_parts.append(str(txt))
        elif btype == "image":
            mime = _pick_attr(block, "mime_type", "mimeType", default="image")
            text_parts.append(f"[Image content: {mime}]")
        elif btype == "audio":
            mime = _pick_attr(block, "mime_type", "mimeType", default="audio")
            text_parts.append(f"[Audio content: {mime}]")
        elif btype == "resource":
            res = getattr(block, "resource", None)
            res_text = getattr(res, "text", None) if res is not None else None
            res_uri = getattr(res, "uri", None) if res is not None else None
            if res_text:
                text_parts.append(str(res_text))
            elif res_uri:
                text_parts.append(f"[Embedded resource: {res_uri}]")
        elif btype == "resource_link":
            uri = _pick_attr(block, "uri", default="")
            title = _pick_attr(block, "title", "name", default="")
            text_parts.append(f"[Resource: {title or uri} ({uri})]" if title else f"[Resource: {uri}]")
        else:
            text_parts.append(str(block))

    combined = "\n".join(p for p in text_parts if p).strip()
    if not combined and structured is not None:
        try:
            combined = json.dumps(structured, ensure_ascii=False)
        except Exception:
            combined = str(structured)

    combined = redact_secrets(combined, secrets_to_redact)
    truncated = False
    if max_output_chars > 0 and len(combined) > max_output_chars:
        combined = combined[:max_output_chars] + "\n...[truncated]"
        truncated = True

    return MCPToolCallResult(
        server_id=config.id,
        remote_name=remote_name,
        qualified_name=qualified_name,
        text=combined,
        structured_content=structured,
        is_error=is_error,
        duration_ms=round(duration_ms, 2),
        truncated=truncated,
    )


async def _fetch_all_tools(config: MCPServerConfig, session: ClientSession) -> List[MCPToolDescriptor]:
    """Fetch all tools from `session`, following pagination cursors safely."""
    descriptors: List[MCPToolDescriptor] = []
    used_names: set[str] = set()
    cursor: Optional[str] = None

    for _ in range(_MAX_TOOL_PAGES):
        if cursor:
            try:
                res = await session.list_tools(params=mcp_types.PaginatedRequestParams(cursor=cursor))
            except TypeError:
                res = await session.list_tools(cursor=cursor)  # type: ignore[call-arg]
        else:
            res = await session.list_tools()

        tools_list = getattr(res, "tools", None) or []
        for sdk_tool in tools_list:
            desc = _normalize_sdk_tool(config, sdk_tool, used_names)
            if desc.remote_name:
                descriptors.append(desc)

        next_cursor = _pick_attr(res, "next_cursor", "nextCursor", default=None)
        if not next_cursor:
            break
        cursor = str(next_cursor)

    return descriptors


@dataclass
class _ActorCommand:
    op: str
    payload: Dict[str, Any]
    future: asyncio.Future[Any]


class MCPServerConnection:
    """Supervised single-task actor managing one persistent external MCP server session."""

    def __init__(
        self,
        config: MCPServerConfig,
        *,
        credential_store: Optional[MCPCredentialStore] = None,
        on_tools_changed: Optional[Callable[[str], None]] = None,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        self.config = config
        self._creds = credential_store or get_credential_store()
        self._on_tools_changed = on_tools_changed
        self._max_output_chars = max_output_chars

        self._task: Optional[asyncio.Task[None]] = None
        self._queue: Optional[asyncio.Queue[Optional[_ActorCommand]]] = None
        self._ready_event: Optional[asyncio.Event] = None
        self._tools: List[MCPToolDescriptor] = []
        self._tools_dirty: bool = False
        self._status = MCPServerStatus(
            server_id=config.id,
            server_name=config.name,
            transport=config.transport,
            state=ConnectionState.DISCONNECTED if config.enabled else ConnectionState.DISABLED,
            enabled=config.enabled,
        )

    @property
    def status(self) -> MCPServerStatus:
        return self._status.model_copy()

    @property
    def cached_tools(self) -> List[MCPToolDescriptor]:
        return list(self._tools)

    @property
    def is_connected(self) -> bool:
        return (
            self._status.state == ConnectionState.CONNECTED
            and self._task is not None
            and not self._task.done()
        )

    def _safe_error(self, exc: BaseException) -> str:
        return _format_safe_error(exc, self._creds.collect_secret_values(self.config.id), max_len=300)

    async def connect(self, *, timeout: Optional[float] = None) -> MCPServerStatus:
        """Start the actor task and await handshake + initial tool discovery."""
        if not self.config.enabled:
            self._status = self._status.model_copy(
                update={"state": ConnectionState.DISABLED, "enabled": False, "last_error": ""}
            )
            return self.status

        if self.is_connected:
            return self.status

        await self.disconnect()

        self._queue = asyncio.Queue()
        self._ready_event = asyncio.Event()
        self._status = self._status.model_copy(
            update={
                "state": ConnectionState.CONNECTING,
                "enabled": True,
                "last_error": "",
                "last_checked_at": time.time(),
            }
        )
        self._task = asyncio.create_task(
            self._actor_loop(),
            name=f"geno-mcp-conn-{self.config.id}",
        )

        wait_s = float(timeout if timeout is not None else self.config.connect_timeout)
        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=wait_s)
        except asyncio.TimeoutError:
            self._status = self._status.model_copy(
                update={
                    "state": ConnectionState.ERROR,
                    "last_error": f"Timed out connecting after {wait_s:.1f}s",
                    "last_checked_at": time.time(),
                }
            )
            await self.disconnect()
        return self.status

    async def disconnect(self) -> None:
        """Gracefully stop the actor task and unwind transport/subprocess in that same task."""
        task = self._task
        queue = self._queue
        self._task = None
        self._queue = None

        if task is not None and not task.done():
            if queue is not None:
                try:
                    queue.put_nowait(None)
                except Exception:
                    pass
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await asyncio.wait_for(task, timeout=2.0)
                except BaseException:
                    pass
            except BaseException:
                pass

        self._tools = []
        self._tools_dirty = False
        if self._status.state not in (ConnectionState.ERROR, ConnectionState.DISABLED):
            self._status = self._status.model_copy(
                update={
                    "state": ConnectionState.DISCONNECTED if self.config.enabled else ConnectionState.DISABLED,
                    "tool_count": 0,
                    "connected_at": None,
                }
            )

    async def _send_cmd(self, op: str, payload: Dict[str, Any], *, timeout: float) -> Any:
        if not self.is_connected or self._queue is None:
            raise ConnectionError(
                f"MCP server '{self.config.name}' is not connected (state={self._status.state.value})."
            )
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        await self._queue.put(_ActorCommand(op=op, payload=payload, future=fut))
        return await asyncio.wait_for(fut, timeout=timeout)

    async def list_tools(self, *, refresh: bool = False) -> List[MCPToolDescriptor]:
        if not refresh and not self._tools_dirty and self._tools:
            return list(self._tools)
        tools = await self._send_cmd("list_tools", {}, timeout=float(self.config.call_timeout))
        return list(tools)

    async def call_tool(
        self,
        remote_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        timeout: Optional[float] = None,
    ) -> MCPToolCallResult:
        eff_timeout = float(timeout if timeout is not None else self.config.call_timeout)
        return await self._send_cmd(
            "call_tool",
            {
                "remote_name": remote_name,
                "arguments": dict(arguments or {}),
                "timeout": eff_timeout,
            },
            timeout=eff_timeout + 2.0,
        )

    async def ping(self, *, timeout: float = 5.0) -> bool:
        try:
            await self._send_cmd("ping", {}, timeout=timeout)
            return True
        except Exception:
            return False

    async def _actor_loop(self) -> None:
        assert self._queue is not None and self._ready_event is not None

        async def _message_handler(message: Any) -> None:
            try:
                if isinstance(message, Exception):
                    log.debug("MCP server '%s' stream exception: %s", self.config.id, self._safe_error(message))
                    return
                root = getattr(message, "root", message)
                if isinstance(root, mcp_types.ToolListChangedNotification) or (
                    getattr(root, "method", None) == "notifications/tools/list_changed"
                ):
                    log.info("MCP server '%s' notified tools/list_changed", self.config.id)
                    self._tools_dirty = True
                    if self._on_tools_changed is not None:
                        try:
                            self._on_tools_changed(self.config.id)
                        except Exception:
                            pass
            except Exception:
                pass

        errlog_fh = None
        try:
            async with AsyncExitStack() as stack:
                if self.config.transport == TransportType.STDIO:
                    errlog_fh = open(os.devnull, "w", encoding="utf-8")
                    stack.callback(errlog_fh.close)

                read_stream, write_stream = await stack.enter_async_context(
                    open_mcp_transport(
                        self.config,
                        credential_store=self._creds,
                        errlog=errlog_fh,
                    )
                )
                session = await stack.enter_async_context(
                    ClientSession(
                        read_stream,
                        write_stream,
                        read_timeout_seconds=float(self.config.call_timeout),
                        message_handler=_message_handler,
                        client_info=GENO_CLIENT_INFO,
                    )
                )
                init_result = await session.initialize()
                protocol_ver = str(_pick_attr(init_result, "protocol_version", "protocolVersion", default="") or "")
                server_info = _pick_attr(init_result, "server_info", "serverInfo", default=None)
                server_ver = ""
                if server_info is not None:
                    sname = str(_pick_attr(server_info, "name", default="") or "")
                    sver = str(_pick_attr(server_info, "version", default="") or "")
                    server_ver = f"{sname} {sver}".strip()

                tools = await _fetch_all_tools(self.config, session)
                self._tools = tools
                self._tools_dirty = False
                now = time.time()
                self._status = self._status.model_copy(
                    update={
                        "state": ConnectionState.CONNECTED,
                        "tool_count": len(tools),
                        "protocol_version": protocol_ver,
                        "server_version": server_ver,
                        "last_error": "",
                        "connected_at": now,
                        "last_checked_at": now,
                    }
                )
                log.info(
                    "Connected to MCP server '%s' (%s) — %d tool(s) discovered",
                    self.config.name,
                    self.config.transport.value,
                    len(tools),
                )
                self._ready_event.set()

                # Service commands strictly inside this owning task
                while True:
                    cmd = await self._queue.get()
                    if cmd is None:
                        break
                    if cmd.future.done():
                        continue
                    try:
                        if cmd.op == "list_tools":
                            refreshed = await _fetch_all_tools(self.config, session)
                            self._tools = refreshed
                            self._tools_dirty = False
                            self._status = self._status.model_copy(
                                update={"tool_count": len(refreshed), "last_checked_at": time.time()}
                            )
                            cmd.future.set_result(refreshed)
                        elif cmd.op == "ping":
                            await session.send_ping()
                            self._status = self._status.model_copy(update={"last_checked_at": time.time()})
                            cmd.future.set_result(True)
                        elif cmd.op == "call_tool":
                            remote_name = str(cmd.payload["remote_name"])
                            arguments = dict(cmd.payload.get("arguments") or {})
                            call_timeout = float(cmd.payload.get("timeout") or self.config.call_timeout)
                            t0 = time.monotonic()
                            sdk_res = await asyncio.wait_for(
                                session.call_tool(
                                    remote_name,
                                    arguments=arguments,
                                    read_timeout_seconds=call_timeout,
                                ),
                                timeout=call_timeout,
                            )
                            dur_ms = (time.monotonic() - t0) * 1000.0
                            qualified = make_qualified_tool_name(self.config.effective_prefix(), remote_name)
                            for d in self._tools:
                                if d.remote_name == remote_name:
                                    qualified = d.qualified_name
                                    break
                            formatted = _format_call_tool_result(
                                self.config,
                                remote_name,
                                qualified,
                                sdk_res,
                                duration_ms=dur_ms,
                                secrets_to_redact=self._creds.collect_secret_values(self.config.id),
                                max_output_chars=self._max_output_chars,
                            )
                            cmd.future.set_result(formatted)
                        else:
                            cmd.future.set_exception(ValueError(f"Unknown MCP actor command: {cmd.op}"))
                    except Exception as exc:
                        if not cmd.future.done():
                            safe_exc = RuntimeError(self._safe_error(exc))
                            cmd.future.set_exception(safe_exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err_msg = self._safe_error(exc)
            log.warning("MCP server '%s' connection error: %s", self.config.name, err_msg)
            self._status = self._status.model_copy(
                update={
                    "state": ConnectionState.ERROR,
                    "last_error": err_msg,
                    "tool_count": 0,
                    "connected_at": None,
                    "last_checked_at": time.time(),
                }
            )
            self._tools = []
        finally:
            # Fail any still-queued pending callers cleanly so no caller hangs forever
            if self._queue is not None:
                while True:
                    try:
                        pending = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if pending is not None and not pending.future.done():
                        pending.future.set_exception(
                            ConnectionError(f"MCP server '{self.config.name}' disconnected.")
                        )
            self._ready_event.set()


async def probe_mcp_server_once(
    config: MCPServerConfig,
    *,
    credential_store: Optional[MCPCredentialStore] = None,
    timeout: float = 10.0,
    interactive_oauth: bool = False,
    on_authorize_url: Optional[Callable[[str], Any]] = None,
    oauth_timeout: float = 180.0,
) -> tuple[bool, str, List[MCPToolDescriptor]]:
    """Perform a clean one-shot official MCP SDK `initialize` + `list_tools` probe."""
    creds = credential_store or get_credential_store()
    cb_server: Optional[LoopbackOAuthCallbackServer] = None
    if interactive_oauth:
        cb_server = LoopbackOAuthCallbackServer()
        cb_server.start()

    async def _run() -> tuple[str, List[MCPToolDescriptor]]:
        async with AsyncExitStack() as stack:
            errlog_fh = None
            if config.transport == TransportType.STDIO:
                errlog_fh = open(os.devnull, "w", encoding="utf-8")
                stack.callback(errlog_fh.close)
            read_stream, write_stream = await stack.enter_async_context(
                open_mcp_transport(
                    config,
                    credential_store=creds,
                    interactive_oauth=interactive_oauth,
                    callback_server=cb_server,
                    on_authorize_url=on_authorize_url,
                    oauth_timeout=oauth_timeout,
                    errlog=errlog_fh,
                )
            )
            session = await stack.enter_async_context(
                ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=float(timeout),
                    client_info=GENO_CLIENT_INFO,
                )
            )
            init_res = await session.initialize()
            proto = str(_pick_attr(init_res, "protocol_version", "protocolVersion", default="") or "")
            tools = await _fetch_all_tools(config, session)
            return proto, tools

    try:
        effective_timeout = max(timeout, oauth_timeout) if interactive_oauth else timeout
        proto, tools = await asyncio.wait_for(_run(), timeout=float(effective_timeout))
        count = len(tools)
        noun = "tool" if count == 1 else "tools"
        ver_tag = f" · MCP {proto}" if proto else ""
        return True, f"Connected ({count} {noun}{ver_tag})", tools
    except asyncio.TimeoutError:
        return False, f"Connection timed out after {timeout:.1f}s", []
    except Exception as exc:
        safe = _format_safe_error(exc, creds.collect_secret_values(config.id), max_len=160)
        return False, safe, []
    finally:
        if cb_server is not None:
            cb_server.stop()
