"""LangChain-based bilingual agent for Geno desktop voice assistant."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelResponse,
    ModelRetryMiddleware,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from agent.tools import (
    get_langchain_tools,
    power_confirmation_granted,
    shell_confirmation_granted,
)
from config import LLMConfig
from safety.confirmation import (
    ARABIC_LETTER_RE as _ARABIC_LETTER_RE,
    LATIN_LETTER_RE as _LATIN_CHAR_RE,
    detect_script_language,
)
from tools.run_shell import script_needs_confirmation
from tools.system_power import DESTRUCTIVE_POWER_ACTIONS, normalize_power_action

log = logging.getLogger(__name__)


AGENT_SYSTEM_PROMPT = """You are Geno, a bilingual AI desktop voice assistant on Linux built for hands-free accessibility.

HANDS-FREE ACCESSIBILITY (CRITICAL):
- Always treat the user as someone who CANNOT physically use the mouse or keyboard.
- Perform EVERY computer action, search, reading, or lookup FOR the user using your tools.
- NEVER tell the user to visit a website, open an app, click a button, check Settings, or do anything manually on the computer themselves. If an attempt fails, briefly state what failed and offer to retry or try another way for them.

LANGUAGE & OUTPUT:
- Reply in the user's language (dominant language if mixed); never force English into Arabic.
- STRICT ARABIC DIACRITICS: Every single Arabic word in your response MUST have full, accurate Tashkeel (فتحة، ضمة، كسرة، سكون، شدة، تنوين). Unvocalized Arabic is strictly forbidden.
- SPOKEN VOICE STYLE (STRICT): Your reply will be read aloud by text-to-speech. Output ONE short, natural conversational sentence (around 20 words or fewer) in pure plain words ONLY — STRICTLY NO URLs or links (no http, https, www, .com, or markdown links), NO file paths, NO markdown formatting, NO bullet lists, NO emojis, and NO punctuation marks or symbols at all (no periods, commas, colons, question marks, exclamation marks, quotes, brackets, or dashes).
- Silently correct obvious voice-to-text typos/misheard words (e.g., Arabic "الأهل" in a match question means "الأهلي") and act directly; ask briefly only if genuinely ambiguous.

CONVERSATION & HONESTY:
- Distinguish questions from commands ("What is Firefox?" = answer; "Open Firefox" = command). Introduce yourself as Geno when asked.
- Answer timeless general knowledge and simple math directly in plain text (never JSON) without unnecessary tool calls.
- RESEARCH FIRST (STRICT): For ANY question OR action (including writing to a file, saving notes, summarizing, or copying to clipboard) that requires live, current, or time-sensitive information (today's news / أخبار اليوم, weather, match schedules, scores, prices, exchange rates, latest products/releases, or facts you are not 100% sure of), ALWAYS call `web_search` FIRST to fetch real, up-to-date facts, and ONLY THEN perform the follow-up action (such as writing the real fetched results into a file).
- NEVER write generic placeholder/filler text (like "لا توجد تفاصيل محددة" or "visit a news site") into a file or response when real data can be fetched with `web_search`.
- Only claim capabilities backed by your registered tools. Never invent tool names, arguments, or results, and never expose raw tool output or internal parameter/code names (like element_name, text_data, press_key) to the user.
- Confirm success only when tool output confirms it; if a tool fails, explain briefly in plain user language.

MULTIPLE ACTIONS & UI WORKFLOW:
- Execute ONLY what the user actually requested; do NOT invent extra follow-up steps.
- If you are unsure about a tool's exact parameters or actions, call `tool_help(tool_name)` first.
- For UI tasks on pages/settings where labels may be in another language, inside a dialog, or icon-only buttons (like a trash/delete icon in a table row): call `explore` ONCE, read the `[gN]` element IDs (and `(row: "...")` context), and click directly using `element_name="gN"` (NEVER call `explore` repeatedly without clicking/scrolling in between!).
- If a UI action fails because an element was not found, DO NOT give up immediately: call `explore` to see the real elements on screen and retry with the exact visible label.
- STRICT 3-TIER UI CONTROL HIERARCHY:
  1. TIER 1 (DEFAULT FIRST): Native Linux apps (Settings, Files, Calculator, GTK/Qt, opening/closing ANY app) -> try `desktop_app` FIRST. Browsers, websites (including YouTube), and Electron apps -> try `browser` FIRST (leave `browser="default"` to use the user's OS default browser).
  2. TIER 2 (FALLBACK OR EXPLICIT USER REQUEST): Call `screen_gui` (OCR + mouse/keyboard) immediately whenever: (a) the user explicitly asks to use screen control / OCR / mouse / `screen_controller` / `screen_gui`, OR (b) Tier 1 failed / timed out / could not find or click an element, OR (c) the user asks what is currently visible on screen. Start with `screen_gui(action="inspect")` to get `(x, y)` coords, then click/type with `click_text`, `click`, `right_click`, `double_click`, `type_text`, `hotkey`, `scroll`, `drag`, or `sequence`.
  3. TIER 3 (LAST RESORT): `run_shell` ONLY for custom terminal/git/system tasks that no dedicated tool covers.
- NEVER CLAIM FALSE SUCCESS: If any required tool call fails or times out and you did not complete the action via fallback, NEVER say it succeeded — either retry with `screen_gui` right away or honestly tell the user it failed.
- If the user requests multiple desktop actions, call tools step by step until all requested actions are completed.

TOOL SELECTION PRIORITY (STRICT):
- ALWAYS pick the most specific dedicated tool first.
- `run_shell` (terminal/Bash) is STRICTLY A LAST RESORT — use ONLY when no dedicated tool applies (custom shell/git/dev commands, disk/process checks).
- NEVER use `run_shell` for:
  * Local files & folders (create folder, create/write/append/read/list/move/copy/delete/fuzzy-search) -> `file_manager`!
  * Native Linux desktop apps (open/close/focus/automate) -> `desktop_app` FIRST, then `screen_gui` fallback.
  * Browsers or Electron apps -> `browser` (uses OS default browser by default) FIRST, then `screen_gui` fallback.
  * Web search or fetching URLs -> `web_search` (uses OS default browser by default).
  * Lock/suspend/reboot/shutdown/logout -> `system_power`.
  * Speaker/mic volume, mute, or media playback -> `audio_media`.
  * Brightness/theme/DND/Night Light/notifications/screenshot/Wi-Fi/Bluetooth/clipboard/status -> `system_settings`.
  * Reminders -> `reminders`.
  * Connected external apps (e.g. Gmail, GitHub, Slack, Figma, Notion, Calendar) -> ALWAYS prefer their registered `mcp__*` tools over browser/GUI automation!
  * Simple math or general questions -> answer directly without `run_shell`.
- If a background shell process is truly needed via `run_shell`, detach with `nohup <cmd> >/dev/null 2>&1 &`.
- When using `run_shell` for paths in the user's home directory (e.g. Arabic "الهوم" / "الهم" or "home"), ALWAYS use `"$HOME"` (e.g. `mkdir -p "$HOME/اسم_المجلد"`) — NEVER guess `/home/user`. Combine related shell operations into ONE single script call so the user only confirms once.
"""


@dataclass
class AgentTurnResult:
    """Outcome of a single ReAct agent turn (completed or paused awaiting confirmation)."""

    text: str = ""
    interrupted: bool = False
    interrupt_payload: Optional[Dict[str, Any]] = None
    executed_records: List[Dict[str, Any]] = field(default_factory=list)
    thread_id: str = ""


_ACTIVE_REACT_THREAD_ID: ContextVar[str] = ContextVar("_ACTIVE_REACT_THREAD_ID", default="")


class TurnCancelledError(Exception):
    """Raised cooperatively inside agent/tool loops when the user stops or shuts down GENO."""


_TURN_CANCEL_CHECKER: Optional[Any] = None


def set_turn_cancel_checker(checker: Optional[Any]) -> None:
    """Register a thread-safe callable returning True when the active turn or daemon is cancelled."""
    global _TURN_CANCEL_CHECKER
    _TURN_CANCEL_CHECKER = checker


def is_turn_cancelled() -> bool:
    fn = _TURN_CANCEL_CHECKER
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return False


def raise_if_turn_cancelled() -> None:
    if is_turn_cancelled():
        raise TurnCancelledError("Turn cancelled by user.")


_ACTIVE_LLM_TRANSPORTS_LOCK = threading.Lock()
_ACTIVE_LLM_TRANSPORTS: set[Any] = set()


def _abort_transport_sockets(transport: Any) -> int:
    """Force-close any active TCP sockets inside an httpx/httpx2 transport pool.

    Closing the client socket sends immediate TCP EOF (`context canceled`) to local
    Ollama (halting CPU/GPU token generation in <10 ms) and unblocks `socket.recv()`
    on remote providers (Groq/Gemini/Apps Script) immediately.
    """
    import socket

    closed = 0
    cur = transport
    visited: set[int] = set()
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        pool = getattr(cur, "_pool", None)
        if pool is not None:
            for conn in list(getattr(pool, "_connections", []) or []):
                inner_conn = getattr(conn, "_connection", None)
                ns = (
                    getattr(inner_conn, "_network_stream", None)
                    or getattr(conn, "_network_stream", None)
                )
                sock = getattr(ns, "_sock", None) if ns is not None else None
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        sock.close()
                        closed += 1
                    except OSError:
                        pass
                elif ns is not None and hasattr(ns, "close"):
                    try:
                        ns.close()
                        closed += 1
                    except Exception:
                        pass
        cur = getattr(cur, "_inner", None)
    return closed


def abort_active_llm_requests() -> int:
    """Abort every in-flight LLM HTTP request immediately on user interrupt or shutdown."""
    with _ACTIVE_LLM_TRANSPORTS_LOCK:
        active = list(_ACTIVE_LLM_TRANSPORTS)
    closed = 0
    for tr in active:
        try:
            closed += _abort_transport_sockets(tr)
        except Exception:
            pass
    return closed


def _wrap_cancellable_transport(inner_transport: Any, httpx_mod: Any) -> Any:
    """Wrap an httpx/httpx2 BaseTransport so active requests abort immediately on interrupt."""

    class _CancellableLLMTransport(httpx_mod.BaseTransport):
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def handle_request(self, request: Any) -> Any:
            raise_if_turn_cancelled()
            with _ACTIVE_LLM_TRANSPORTS_LOCK:
                _ACTIVE_LLM_TRANSPORTS.add(self)
            try:
                response = self._inner.handle_request(request)
                raise_if_turn_cancelled()
                return response
            except TurnCancelledError:
                raise
            except Exception:
                if is_turn_cancelled():
                    raise TurnCancelledError("Turn cancelled by user.") from None
                raise
            finally:
                with _ACTIVE_LLM_TRANSPORTS_LOCK:
                    _ACTIVE_LLM_TRANSPORTS.discard(self)

        def close(self) -> None:
            try:
                _abort_transport_sockets(self._inner)
            except Exception:
                pass
            self._inner.close()

    return _CancellableLLMTransport(inner_transport)


def _build_cancellable_http_client(*, timeout: float = 45.0, transport: Any = None) -> Any:
    """Build an httpx2/httpx Client whose in-flight requests abort immediately on interrupt."""
    try:
        import httpx2 as _httpx  # type: ignore[import-not-found]
    except ImportError:
        import httpx as _httpx

    inner = transport if transport is not None else _httpx.HTTPTransport()
    return _httpx.Client(
        timeout=timeout,
        transport=_wrap_cancellable_transport(inner, _httpx),
    )

_HIGH_RISK_SHELL_TOKENS = (
    "rm ", "rm\t", "rmdir ", "unlink ", "shred ", "sudo ", "su ", "kill ", "pkill ", "killall ",
    "chmod ", "chown ", "chgrp ", "shutdown", "reboot", "poweroff",
    "apt ", "apt-get ", "dpkg ", "mount ", "umount ", "passwd", "userdel",
)


def _is_high_risk_script(script: str) -> bool:
    low = f" {(script or '').lower()} "
    return any(f" {tok}" in low or f";{tok}" in low or f"&&{tok}" in low for tok in _HIGH_RISK_SHELL_TOKENS)


def _resolve_mcp_policy_target(
    tc_name: str,
    *,
    mcp_manager: Optional[Any] = None,
    tool_map: Optional[Dict[str, BaseTool]] = None,
):
    """Resolve `(MCPServerConfig, MCPToolDescriptor)` for an external MCP tool call."""
    try:
        from mcp_client.manager import get_mcp_client_manager
        from mcp_client.models import MCPServerConfig, MCPToolAnnotations, MCPToolDescriptor

        mgr = mcp_manager if mcp_manager is not None else get_mcp_client_manager()
        desc = mgr.get_tool_descriptor(tc_name) if mgr is not None else None
        if desc is not None:
            cfg = mgr.get_server_config(desc.server_id)
            if cfg is not None:
                return cfg, desc

        # Fallback for unit tests / custom injected LangChain MCP tools with metadata
        tool_obj = (tool_map or {}).get(tc_name)
        meta = getattr(tool_obj, "metadata", None) or {}
        if meta.get("source") == "mcp":
            sid = str(meta.get("server_id") or "external")
            sname = str(meta.get("server_name") or sid)
            rname = str(meta.get("remote_name") or tc_name)
            cfg = mgr.get_server_config(sid) if mgr is not None else None
            if cfg is None:
                cfg = MCPServerConfig(
                    id=sid,
                    name=sname,
                    url="http://127.0.0.1:0/mcp",
                )
            desc = MCPToolDescriptor(
                server_id=sid,
                server_name=sname,
                remote_name=rname,
                qualified_name=tc_name,
                description=str(getattr(tool_obj, "description", "") or ""),
                annotations=MCPToolAnnotations.from_sdk(meta.get("annotations")),
            )
            return cfg, desc
    except Exception:
        log.debug("Could not resolve MCP policy target for '%s'", tc_name, exc_info=True)
    return None, None


def _build_shell_confirmation_middleware(
    confirm_destructive: bool,
    approved_threads: Optional[set[str]] = None,
    *,
    mcp_manager: Optional[Any] = None,
    permission_engine: Optional[Any] = None,
    tool_map: Optional[Dict[str, BaseTool]] = None,
):
    """Pause or block tool calls requiring safety confirmation (`file_manager` delete, `run_shell`, and external MCP tools)."""

    @wrap_tool_call
    def guard_shell_tool(request: Any, handler: Any) -> Any:
        tc = request.tool_call
        tc_name = str(tc.get("name") or "")

        # 0. External MCP tool permission & confirmation gate
        is_mcp_tool = tc_name.startswith("mcp__") or bool(
            tool_map
            and tc_name in tool_map
            and (getattr(tool_map[tc_name], "metadata", None) or {}).get("source") == "mcp"
        )
        if is_mcp_tool:
            cfg, desc = _resolve_mcp_policy_target(
                tc_name,
                mcp_manager=mcp_manager,
                tool_map=tool_map,
            )
            if cfg is not None and desc is not None:
                from mcp_client.permissions import PermissionAction, get_permission_engine

                engine = permission_engine if permission_engine is not None else get_permission_engine()
                evaluation = engine.evaluate(
                    cfg,
                    desc,
                    confirm_destructive=confirm_destructive,
                )
                if evaluation.action == PermissionAction.DENY:
                    log.warning("Blocked MCP tool '%s': %s", tc_name, evaluation.reason)
                    return ToolMessage(
                        content=json.dumps(
                            {
                                "status": "rejected",
                                "tool": tc_name,
                                "reason": evaluation.reason,
                            },
                            ensure_ascii=False,
                        ),
                        tool_call_id=tc.get("id") or "call_mcp_denied",
                        name=tc_name,
                    )
                if evaluation.action == PermissionAction.REQUIRE_CONFIRMATION:
                    args = tc.get("args") or {}
                    log.info(
                        "Requesting user confirmation for external MCP tool '%s' on %s (%s)",
                        desc.remote_name,
                        desc.server_name,
                        evaluation.risk_level,
                    )
                    approved = interrupt(
                        {
                            "kind": "mcp",
                            "tool": tc_name,
                            "server_id": desc.server_id,
                            "server_name": desc.server_name,
                            "remote_tool": desc.remote_name,
                            "risk_level": evaluation.risk_level,
                            "arguments": args,
                            "reason": evaluation.reason,
                        }
                    )
                    if not approved:
                        return ToolMessage(
                            content=json.dumps(
                                {
                                    "status": "rejected",
                                    "tool": tc_name,
                                    "reason": (
                                        f"User declined running '{desc.remote_name}' on {desc.server_name}. "
                                        "Do NOT execute it."
                                    ),
                                },
                                ensure_ascii=False,
                            ),
                            tool_call_id=tc.get("id") or "call_mcp_rejected",
                            name=tc_name,
                        )
                    log.info("Executing user-approved MCP tool '%s' on %s", desc.remote_name, desc.server_name)
                    return handler(request)

        # 1. Always validate & confirm file/folder deletion (move to Trash) via `file_manager` / `file_search`
        if tc_name in ("file_manager", "file_search"):
            args = tc.get("args") or {}
            act = str(args.get("action") or "").strip().lower()
            if act in ("delete", "remove", "rm", "del", "unlink", "rmdir", "trash"):
                target_path = str(args.get("path") or args.get("query") or "").strip()
                resolved_target = None
                try:
                    from tools.file_manager import _is_protected_delete_target, _resolve_user_path

                    resolved_target = _resolve_user_path(target_path)
                    if resolved_target is None or not resolved_target.exists():
                        log.info(
                            "Skipping delete confirmation — path does not exist: %s",
                            target_path,
                        )
                        return ToolMessage(
                            content=(
                                f"Error: Path '{target_path}' does not exist. "
                                "Do NOT guess filenames — call file_manager(action='search', query=..., search_path=...) "
                                "FIRST to find the exact existing file path before requesting deletion."
                            ),
                            tool_call_id=tc.get("id") or "call_delete_missing",
                            name=tc_name,
                        )
                    if _is_protected_delete_target(resolved_target):
                        log.warning(
                            "Blocked delete of protected directory before confirmation: %s",
                            resolved_target,
                        )
                        return ToolMessage(
                            content=(
                                f"Error: Refusing to delete protected directory '{resolved_target}'. "
                                "To delete a specific file inside it, call file_manager(action='search', search_path=..., query=...) "
                                "FIRST to get the exact file path."
                            ),
                            tool_call_id=tc.get("id") or "call_delete_protected",
                            name=tc_name,
                        )
                except Exception:
                    pass

                if not confirm_destructive:
                    return handler(request)

                display_path = str(resolved_target) if resolved_target is not None else target_path
                log.info("Requesting user confirmation before deleting path: %s", display_path)
                approved = interrupt(
                    {
                        "tool": tc_name,
                        "action": "delete",
                        "path": display_path,
                        "script": f"trash {display_path}",
                        "reason": f"moving '{display_path}' to Trash",
                    }
                )
                if not approved:
                    return ToolMessage(
                        content=json.dumps(
                            {
                                "status": "rejected",
                                "reason": f"User declined deleting '{display_path}'. Do NOT delete it.",
                            },
                            ensure_ascii=False,
                        ),
                        tool_call_id=tc.get("id") or "call_delete_rejected",
                        name=tc_name,
                    )
                log.info("Executing user-approved delete for path: %s", display_path)
                return handler(request)

        # 1b. Always confirm destructive PC power actions (`shutdown`, `reboot`, `suspend`, `logout`)
        if tc_name in ("system_power", "volume_power", "Basic_Actions"):
            args = tc.get("args") or {}
            raw_act = str(args.get("action") or args.get("action_type") or "")
            power_act = normalize_power_action(raw_act)
            if power_act in DESTRUCTIVE_POWER_ACTIONS:
                if not confirm_destructive:
                    with power_confirmation_granted():
                        return handler(request)
                log.info("Requesting user confirmation for system power action: %s", power_act)
                approved = interrupt(
                    {
                        "tool": "system_power",
                        "action": power_act,
                        "script": f"system_power({power_act})",
                        "reason": f"executing system power action '{power_act}'",
                    }
                )
                if not approved:
                    return ToolMessage(
                        content=json.dumps(
                            {
                                "status": "rejected",
                                "reason": f"User declined '{power_act}'. Do NOT execute it.",
                            },
                            ensure_ascii=False,
                        ),
                        tool_call_id=tc.get("id") or "call_power_rejected",
                        name=tc_name,
                    )
                log.info("Executing user-approved system power action: %s", power_act)
                with power_confirmation_granted():
                    return handler(request)

        # 2. Confirm modifying/destructive shell commands via `run_shell` / `run_shell_script`
        if tc_name in ("run_shell", "run_shell_script"):
            args = tc.get("args") or {}
            script = str(args.get("script") or "")
            needs_confirm, reason = script_needs_confirmation(script)
            if needs_confirm:
                if not confirm_destructive:
                    with shell_confirmation_granted():
                        return handler(request)

                # If the user already confirmed a shell action in this same resumed turn,
                # allow a non-high-risk follow-up/retry (e.g. `mkdir -p "$HOME/..."`) without
                # looping the exact same confirmation prompt twice.
                tid = _ACTIVE_REACT_THREAD_ID.get() or ""
                if not tid:
                    try:
                        runtime = getattr(request, "runtime", None)
                        cfg = getattr(runtime, "config", None) or {}
                        tid = str((cfg.get("configurable") or {}).get("thread_id") or "")
                    except Exception:
                        tid = ""

                if (
                    approved_threads is not None
                    and tid
                    and tid in approved_threads
                    and not _is_high_risk_script(script)
                ):
                    log.info("Auto-approving follow-up non-destructive shell command in confirmed turn: %s", script)
                    with shell_confirmation_granted():
                        return handler(request)

                log.info("Requesting user confirmation for shell script: %s (%s)", script, reason)
                approved = interrupt(
                    {
                        "tool": tc_name,
                        "script": script,
                        "reason": reason,
                    }
                )
                if not approved:
                    return ToolMessage(
                        content=json.dumps(
                            {
                                "status": "rejected",
                                "reason": "User declined execution of this shell command.",
                            },
                            ensure_ascii=False,
                        ),
                        tool_call_id=tc.get("id") or "call_rejected",
                        name=tc_name,
                    )
                if approved_threads is not None and tid:
                    approved_threads.add(tid)
                log.info("Executing user-approved shell script: %s", script)
                with shell_confirmation_granted():
                    return handler(request)
        return handler(request)

    return guard_shell_tool


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def _strip_think_blocks(text: str) -> str:
    """Remove leaked `<think>...</think>` reasoning blocks emitted by local reasoning models."""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text)
    # Also drop unclosed trailing `<think>...` if truncated by max_tokens
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


_DELEGATABLE_TOOL_NAMES = frozenset({
    "browser", "desktop_app", "screen_gui", "vision_ocr", "file_manager",
    "web_search", "reminders", "system_power", "audio_media", "system_settings", "run_shell",
})


def _wrap_as_delegate_subagent(sub_tool: str, raw_args: Dict[str, Any], call_id: Optional[str] = None) -> Dict[str, Any]:
    """Normalize a Parent call targeting a catalog tool directly into a valid `delegate_subagent` call."""
    args_dict = dict(raw_args or {})
    if "task" in args_dict and "tools" in args_dict:
        task_val = str(args_dict.get("task") or "").strip() or f"Execute {sub_tool}"
        tools_val = args_dict.get("tools") or [sub_tool]
    else:
        task_val = str(args_dict.get("task") or "").strip()
        if not task_val:
            args_str = json.dumps(args_dict, ensure_ascii=False) if args_dict else ""
            task_val = f"Execute {sub_tool} with {args_str}".strip() if args_str else f"Execute {sub_tool}"
        tools_val = [sub_tool]
    if isinstance(tools_val, str):
        tools_val = [tools_val]
    return {
        "name": "delegate_subagent",
        "args": {"task": task_val, "tools": list(tools_val)},
        "id": call_id or f"call_local_{uuid4().hex[:10]}",
        "type": "tool_call",
    }


def _coerce_tool_call_dict(obj: Any, valid_tool_names: set[str]) -> Optional[Dict[str, Any]]:
    """Validate and normalize a single JSON object representing a tool invocation."""
    if not isinstance(obj, dict):
        return None
    # Support nested OpenAI shape `{"function": {"name": ..., "arguments": ...}}`
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str):
        return None
    name = name.strip()

    raw_args = obj.get("arguments")
    if raw_args is None:
        raw_args = obj.get("args")
    if raw_args is None:
        raw_args = obj.get("parameters")
    if raw_args is None:
        raw_args = {}

    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except Exception:
            return None
    if not isinstance(raw_args, dict):
        return None

    if name not in valid_tool_names:
        # Parent Orchestrator safety net: local 7B models sometimes call a catalog tool name
        # directly instead of wrapping it in `delegate_subagent(task=..., tools=[...])`.
        if valid_tool_names == {"delegate_subagent"} and name in _DELEGATABLE_TOOL_NAMES:
            return _wrap_as_delegate_subagent(name, raw_args)
        return None

    return {
        "name": name,
        "args": raw_args,
        "id": f"call_local_{uuid4().hex[:10]}",
        "type": "tool_call",
    }


_PY_INLINE_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", re.ASCII)


def _extract_python_style_tool_calls(text: str, valid_tool_names: set[str]) -> List[Dict[str, Any]]:
    """Safely recover Python-style inline calls like `delegate_subagent(task='...', tools=['file_manager'])`."""
    import ast

    allowed = set(valid_tool_names)
    if valid_tool_names == {"delegate_subagent"}:
        allowed |= set(_DELEGATABLE_TOOL_NAMES)

    recovered: List[Dict[str, Any]] = []
    n = len(text)
    for m in _PY_INLINE_CALL_RE.finditer(text):
        fname = m.group(1)
        if fname not in allowed:
            continue
        open_idx = m.end() - 1
        depth = 0
        in_str: Optional[str] = None
        escaped = False
        end_idx = -1
        for i in range(open_idx, n):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == in_str:
                    in_str = None
                continue
            if ch in ("'", '"'):
                in_str = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end_idx = i
                    break
        if end_idx == -1:
            continue
        snippet = text[m.start() : end_idx + 1]
        try:
            tree = ast.parse(snippet, mode="eval")
        except Exception:
            continue
        call_node = tree.body
        if not isinstance(call_node, ast.Call):
            continue
        parsed_args: Dict[str, Any] = {}
        ok_args = True
        for kw in call_node.keywords:
            if not kw.arg:
                ok_args = False
                break
            try:
                parsed_args[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                ok_args = False
                break
        if not ok_args or not parsed_args:
            continue
        if fname in valid_tool_names:
            recovered.append(
                {
                    "name": fname,
                    "args": parsed_args,
                    "id": f"call_local_{uuid4().hex[:10]}",
                    "type": "tool_call",
                }
            )
        elif valid_tool_names == {"delegate_subagent"} and fname in _DELEGATABLE_TOOL_NAMES:
            recovered.append(_wrap_as_delegate_subagent(fname, parsed_args))
    return recovered


def _extract_inline_tool_calls(text: str, valid_tool_names: set[str]) -> List[Dict[str, Any]]:
    """Recover tool calls that small/local LLMs emit as raw JSON, `<tool_call>`, or Python-style calls."""
    if not text or not valid_tool_names:
        return []

    cleaned = _strip_think_blocks(text)
    if not cleaned:
        return []

    candidates: List[str] = []
    # 1. Explicit `<tool_call>...</tool_call>` blocks
    for m in _TOOL_CALL_TAG_RE.finditer(cleaned):
        candidates.append(m.group(1).strip())
    # 2. Whole cleaned text (handles bare JSON or ```json ... ``` fenced blocks)
    if not candidates:
        candidates.append(cleaned)

    decoder = json.JSONDecoder()
    recovered: List[Dict[str, Any]] = []
    for chunk in candidates:
        pos = 0
        n = len(chunk)
        while pos < n:
            next_obj = chunk.find("{", pos)
            next_arr = chunk.find("[", pos)
            starts = [i for i in (next_obj, next_arr) if i != -1]
            if not starts:
                break
            start = min(starts)
            try:
                parsed, end = decoder.raw_decode(chunk, start)
            except Exception:
                pos = start + 1
                continue
            pos = end
            items = parsed if isinstance(parsed, list) else [parsed]
            for item in items:
                tc = _coerce_tool_call_dict(item, valid_tool_names)
                if tc is not None:
                    recovered.append(tc)

    if not recovered:
        # Handle `<tool_name> {json_args}` format emitted by small local models (e.g. `browser {"action": "explore", "url": "..."}`)
        allowed_pref = set(valid_tool_names)
        if valid_tool_names == {"delegate_subagent"}:
            allowed_pref |= set(_DELEGATABLE_TOOL_NAMES)
        for m_pref in re.finditer(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?=\{)", cleaned):
            fname = m_pref.group(1)
            if fname not in allowed_pref:
                continue
            brace_pos = cleaned.find("{", m_pref.end())
            if brace_pos == -1:
                continue
            try:
                parsed_obj, _ = decoder.raw_decode(cleaned, brace_pos)
            except Exception:
                continue
            if isinstance(parsed_obj, dict):
                tc = _coerce_tool_call_dict({"name": fname, "arguments": parsed_obj}, valid_tool_names)
                if tc is not None:
                    recovered.append(tc)

    if not recovered:
        recovered = _extract_python_style_tool_calls(cleaned, valid_tool_names)

    return recovered


_MD_LINK_CLEAN_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)", re.IGNORECASE)
_URL_CLEAN_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_PUNCT_CLEAN_RE = re.compile(r"[^\w\s\u064B-\u065F\u0670]|_")


_CONTEXT_ACTIONS_RE = re.compile(r"\[?\s*Context actions\s*:?.*$", re.IGNORECASE | re.DOTALL)
_EXECUTED_TRACE_RE = re.compile(r"\[?\s*Executed\s*:.*$", re.IGNORECASE | re.DOTALL)


def _dedupe_repeated_reply(text: str) -> str:
    """Trim accidental doubled replies emitted by small models (e.g. `S+S` in Arabic or English)."""
    if not text or len(text) < 6:
        return text

    from difflib import SequenceMatcher

    # 0. Exact half doubling for ANY length >= 6 (catches short glued `اسمي أحمداسمي أحمد` / `اسمي Aاسمي A`)
    n_ch = len(text)
    if n_ch % 2 == 0:
        half = n_ch // 2
        if text[:half].strip().lower() == text[half:].strip().lower():
            return text[:half].strip()
    # Exact space-separated doubling (e.g. `اسمي أحمد اسمي أحمد`)
    words_raw = text.split()
    if len(words_raw) >= 4 and len(words_raw) % 2 == 0:
        mid_w = len(words_raw) // 2
        if [w.lower() for w in words_raw[:mid_w]] == [w.lower() for w in words_raw[mid_w:]]:
            return " ".join(words_raw[:mid_w])

    if n_ch < 20:
        return text

    # 1. Character-level glued doubling (handles Arabic & English with ZERO space at seam, e.g. `مباشرةنعم ...`)
    anchor_len = min(14, max(8, n_ch // 6))
    anchor = text[:anchor_len].lower()
    search_start = max(anchor_len, n_ch // 3)
    search_end = min(n_ch - anchor_len + 1, (2 * n_ch) // 3 + anchor_len)
    pos = text.lower().find(anchor, search_start, search_end)
    if pos != -1:
        first_ch = text[:pos].strip()
        second_ch = text[pos:].strip()
        if first_ch and second_ch:
            if SequenceMatcher(None, first_ch.lower(), second_ch.lower()).ratio() >= 0.72:
                return first_ch

    # 2. Word-level paraphrased doubling (e.g. `I opened ... watchI opened ... watch`)
    fixed = re.sub(r"([a-z]{3,})(I\s+[a-z])", r"\1 \2", text)
    words = fixed.split()
    n = len(words)
    if n < 8:
        return fixed
    prefix = [w.lower() for w in words[:3]]
    for split_i in range(max(4, n // 3), min(n - 3, (2 * n) // 3 + 3)):
        if [w.lower() for w in words[split_i : split_i + 3]] == prefix:
            first_words = [w.lower() for w in words[:split_i]]
            second_words = [w.lower() for w in words[split_i:]]
            first_half = " ".join(words[:split_i])
            second_half = " ".join(words[split_i:])
            seq_ratio = SequenceMatcher(None, first_half.lower(), second_half.lower()).ratio()
            overlap = len(set(first_words) & set(second_words)) / max(
                1, min(len(set(first_words)), len(set(second_words)))
            )
            if seq_ratio >= 0.65 or overlap >= 0.72:
                return first_half
    return fixed


_LEAKED_JSON_TOOL_RE = re.compile(
    r"\{[^{}]*(?:\"(?:action|steps|app_name|element_name|target_text|browser_web_app|chrome_browser|desktop_app|screen_gui|delegate_subagent)\"|"
    r"'(?:action|steps|app_name|element_name|target_text|browser_web_app|chrome_browser|desktop_app|screen_gui|delegate_subagent)')[^{}]*\}",
    re.IGNORECASE | re.DOTALL,
)
_LEAKED_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*[\s\S]*?```", re.IGNORECASE)
_LEAKED_TOOL_CALL_LINE_RE = re.compile(
    r"\b(?:browser_web_app|chrome_browser|firefox_browser|desktop_app|screen_gui|delegate_subagent|run_shell)\s*\([^)]*\)",
    re.IGNORECASE,
)


def _strip_leaked_tool_blobs(text: str) -> str:
    """Remove leaked raw JSON or pseudo-function tool calls before punctuation cleanup."""
    if not text:
        return ""
    s = _LEAKED_FENCED_JSON_RE.sub(" ", text)
    # Iteratively peel nested JSON objects containing tool keys (inner-out up to 4 levels)
    for _ in range(4):
        new_s = _LEAKED_JSON_TOOL_RE.sub(" ", s)
        if new_s == s:
            break
        s = new_s
    # If outer wrapper JSON still holds a leaked tool key (e.g. `{"browser_web_app": ...}`), strip balanced braces
    if any(k in s for k in ("browser_web_app", "chrome_browser", "desktop_app", "screen_gui", "delegate_subagent")):
        decoder = json.JSONDecoder()
        out_parts: List[str] = []
        pos = 0
        while pos < len(s):
            brace = s.find("{", pos)
            if brace == -1:
                out_parts.append(s[pos:])
                break
            out_parts.append(s[pos:brace])
            try:
                _obj, end_idx = decoder.raw_decode(s, brace)
                snippet = s[brace:end_idx]
                if any(k in snippet for k in ("action", "steps", "app_name", "element_name", "target_text", "browser_web_app", "screen_gui", "desktop_app")):
                    pos = end_idx
                    continue
            except Exception:
                pass
            out_parts.append("{")
            pos = brace + 1
        s = "".join(out_parts)
    s = _LEAKED_TOOL_CALL_LINE_RE.sub(" ", s)
    return s


_CJK_HANGUL_CLEAN_RE = re.compile(r"[\u3000-\u9FFF\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]+")


def _clean_spoken_reply(text: str) -> str:
    """Guarantee user-facing replies contain pure spoken words: no links, no markdown, no punctuation, no CJK/Korean leaks."""
    cleaned = _strip_think_blocks(text or "")
    cleaned = _strip_leaked_tool_blobs(cleaned)
    cleaned = _CONTEXT_ACTIONS_RE.sub("", cleaned)
    cleaned = _EXECUTED_TRACE_RE.sub("", cleaned)
    cleaned = _MD_LINK_CLEAN_RE.sub(r"\1", cleaned)
    cleaned = _URL_CLEAN_RE.sub(" ", cleaned)
    cleaned = _CJK_HANGUL_CLEAN_RE.sub(" ", cleaned)
    # Spell out percentage signs before punctuation cleanup so numbers keep their unit
    pct_word = " بالمئة " if _ARABIC_LETTER_RE.search(cleaned) else " percent "
    cleaned = re.sub(r"([\d\u0660-\u0669])\s*[%٪][\u064B-\u065F\u0670]*", r"\1" + pct_word, cleaned)
    cleaned = _PUNCT_CLEAN_RE.sub(" ", cleaned)
    # Strip orphaned combining Arabic diacritics left behind after punctuation removal
    cleaned = re.sub(r"(?:^|(?<=\s))[\u064B-\u065F\u0670]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return _dedupe_repeated_reply(cleaned)


_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")


def _infer_reply_language(user_text: str, explicit_language: Optional[str] = None) -> Optional[str]:
    """Resolve reply language from explicit preference or user utterance script."""
    lang = (explicit_language or "").strip().lower()
    if lang in ("ar", "en"):
        return lang
    return detect_script_language(user_text, default=None)


def _build_language_directive(language: Optional[str]) -> Optional[SystemMessage]:
    lang = (language or "").strip().lower()
    if lang == "ar":
        return SystemMessage(
            content=(
                "STRICT OUTPUT LANGUAGE: You MUST respond ONLY in Arabic with full Tashkeel "
                "(أجب باللغة العربية فقط بالتشكيل، ممنوع الرد بالإنجليزية حتى لو كانت مخرجات الأدوات بالإنجليزية). "
                "Write ONE short natural spoken sentence with NO links, NO markdown, and NO punctuation marks."
            )
        )
    if lang == "en":
        return SystemMessage(
            content=(
                "STRICT OUTPUT LANGUAGE: Respond ONLY in English. "
                "Write ONE short natural spoken sentence with NO links, NO markdown, and NO punctuation marks."
            )
        )
    return None


def _msg_text_len(msg: Any) -> int:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(str(it)) for it in content)
    return len(str(content or ""))


def _truncate_tool_message(msg: ToolMessage, max_chars: int, suffix: str) -> ToolMessage:
    content = msg.content
    text = content if isinstance(content, str) else str(content or "")
    if len(text) <= max_chars:
        return msg
    trimmed = text[:max_chars].rstrip() + suffix
    return msg.model_copy(update={"content": trimmed})


def _compact_request_messages(
    messages: List[Any],
    *,
    latest_tool_chars: int = 2400,
    older_tool_chars: int = 200,
    max_pre_turn_history: int = 6,
    max_total_chars: int = 11500,
) -> List[Any]:
    """Compact stale tool outputs and older history so multi-step ReAct turns stay under TPM limits.

    Always preserves `AIMessage(tool_calls)` -> `ToolMessage(tool_call_id)` pairing for the
    active turn so OpenAI/Groq API validation never rejects the payload.
    """
    if not messages:
        return messages

    msgs = list(messages)

    # Locate the current turn's HumanMessage so we never drop active-turn messages
    last_human_idx = -1
    for i in range(len(msgs) - 1, -1, -1):
        if isinstance(msgs[i], HumanMessage):
            last_human_idx = i
            break

    # 1. Trim older chat history BEFORE the current turn (keeping SystemMessages intact)
    if last_human_idx > 0:
        prefix = msgs[:last_human_idx]
        active = msgs[last_human_idx:]
        sys_prefix = [m for m in prefix if isinstance(m, SystemMessage)]
        chat_prefix = [m for m in prefix if not isinstance(m, SystemMessage)]
        if max_pre_turn_history <= 0:
            chat_prefix = []
        elif len(chat_prefix) > max_pre_turn_history:
            chat_prefix = chat_prefix[-max_pre_turn_history:]
        # Never start chat_prefix with an orphaned ToolMessage
        while chat_prefix and isinstance(chat_prefix[0], ToolMessage):
            chat_prefix.pop(0)
        msgs = sys_prefix + chat_prefix + active

    # 2. Compact ToolMessages: keep the latest ToolMessage rich, shrink stale earlier ones
    tool_indices = [i for i, m in enumerate(msgs) if isinstance(m, ToolMessage)]
    if tool_indices:
        last_tool_i = tool_indices[-1]
        for idx in tool_indices:
            if idx == last_tool_i:
                msgs[idx] = _truncate_tool_message(
                    msgs[idx],
                    latest_tool_chars,
                    "\n... [output truncated to fit model token limit]",
                )
            else:
                msgs[idx] = _truncate_tool_message(
                    msgs[idx],
                    older_tool_chars,
                    "\n... [earlier tool output compacted]",
                )

    # 3. Hard total-character budget guard (leaves room for ~2.5k-3k tokens of tool schemas)
    total_chars = sum(_msg_text_len(m) for m in msgs)
    if total_chars > max_total_chars:
        # First drop any remaining pre-turn non-system history
        last_human_idx = -1
        for i in range(len(msgs) - 1, -1, -1):
            if isinstance(msgs[i], HumanMessage):
                last_human_idx = i
                break
        if last_human_idx > 0:
            msgs = [m for m in msgs[:last_human_idx] if isinstance(m, SystemMessage)] + msgs[last_human_idx:]
            total_chars = sum(_msg_text_len(m) for m in msgs)

    if total_chars > max_total_chars:
        tool_indices = [i for i, m in enumerate(msgs) if isinstance(m, ToolMessage)]
        if tool_indices:
            last_tool_i = tool_indices[-1]
            for idx in tool_indices:
                cap = min(latest_tool_chars, 1800) if idx == last_tool_i else min(older_tool_chars, 120)
                msgs[idx] = _truncate_tool_message(msgs[idx], cap, "\n... [compacted]")

    return msgs


def _is_payload_too_large_error(exc: Exception) -> bool:
    code = getattr(exc, "status_code", None)
    if code == 413:
        return True
    low = str(exc or "").lower()
    return (
        "error code: 413" in low
        or "payload too large" in low
        or "request too large" in low
        or ("tpm" in low and "requested" in low and "limit" in low)
    )


_MODEL_COOLDOWN_LOCK = threading.Lock()
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}
_MODEL_LAST_CALL_TS: Dict[str, float] = {}


def _is_groq_model(model_obj: Any) -> bool:
    """Return True if `model_obj` targets Groq API (tight free-tier TPM)."""
    cur = model_obj
    for _ in range(3):
        if cur is None:
            return False
        for attr in ("openai_api_base", "base_url"):
            val = getattr(cur, attr, None)
            if isinstance(val, str) and "groq.com" in val.lower():
                return True
        nxt = getattr(cur, "bound", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return False


def _pace_groq_model_call(model_obj: Any, model_name: str) -> None:
    """Apply a gentle pacing gap between rapid back-to-back calls to the same Groq model."""
    if not model_name or not _is_groq_model(model_obj):
        return
    try:
        min_gap = float(os.getenv("GENO_GROQ_MIN_GAP_S", "1.4"))
    except ValueError:
        min_gap = 1.4
    if min_gap <= 0.0:
        return
    sleep_for = 0.0
    now = time.monotonic()
    with _MODEL_COOLDOWN_LOCK:
        last_ts = _MODEL_LAST_CALL_TS.get(model_name, 0.0)
        elapsed = now - last_ts
        if last_ts > 0.0 and elapsed < min_gap:
            sleep_for = min_gap - elapsed
            _MODEL_LAST_CALL_TS[model_name] = now + sleep_for
        else:
            _MODEL_LAST_CALL_TS[model_name] = now
    if sleep_for > 0.02:
        time.sleep(sleep_for)


def get_model_name(model_obj: Any) -> str:
    """Best-effort extraction of a LangChain chat model's string identifier."""
    if model_obj is None:
        return ""
    for attr in ("model_name", "model"):
        val = getattr(model_obj, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    bound = getattr(model_obj, "bound", None)
    if bound is not None and bound is not model_obj:
        return get_model_name(bound)
    return ""


def _parse_rate_limit_wait_seconds(exc: Exception) -> Optional[float]:
    """Parse provider retry delay from 429 text, supporting `17m47.04s`, `23s`, `380ms`."""
    low = str(exc or "").lower()
    if "429" not in low and "rate limit" not in low and "rate_limit" not in low and "quota" not in low:
        return None
    m_hm = re.search(r"try again in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s\b", low)
    if m_hm:
        hrs = float(m_hm.group(1) or 0.0)
        mins = float(m_hm.group(2) or 0.0)
        secs = float(m_hm.group(3) or 0.0)
        return hrs * 3600.0 + mins * 60.0 + secs
    m_ms = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*ms\b", low)
    if m_ms:
        return float(m_ms.group(1)) / 1000.0
    if "tokens per day" in low or "(tpd)" in low or "daily" in low:
        return 300.0
    return None


def mark_model_rate_limited(model_name: str, exc: Exception) -> float:
    """Record a cooldown ONLY for genuine daily TPD or long (>=35s) lockouts.

    Short per-minute TPM blips (e.g. 1-15s) are NOT given a long cooldown so a
    brief traffic burst never puts both primary and fallback models into deadlock.
    """
    mname = (model_name or "").strip()
    if not mname:
        return 0.0
    wait_s = _parse_rate_limit_wait_seconds(exc)
    low = str(exc or "").lower()
    is_tpd = "tokens per day" in low or "(tpd)" in low
    if wait_s is None and not is_tpd:
        return 0.0
    eff_wait = float(wait_s or 300.0)
    if not is_tpd and eff_wait < 35.0:
        return 0.0
    capped = min(max(eff_wait, 60.0), 600.0)
    until = time.monotonic() + capped
    with _MODEL_COOLDOWN_LOCK:
        _MODEL_COOLDOWN_UNTIL[mname] = max(_MODEL_COOLDOWN_UNTIL.get(mname, 0.0), until)
    log.warning(
        "Model '%s' hit daily TPD / long rate limit (%.0fs) — placing on %.0fs cooldown so fallback runs immediately.",
        mname,
        eff_wait,
        capped,
    )
    return capped


def is_model_on_cooldown(model_name: str) -> float:
    """Return remaining cooldown seconds for `model_name`, or `0.0` if healthy."""
    mname = (model_name or "").strip()
    if not mname:
        return 0.0
    now = time.monotonic()
    with _MODEL_COOLDOWN_LOCK:
        until = _MODEL_COOLDOWN_UNTIL.get(mname, 0.0)
        if until <= now:
            _MODEL_COOLDOWN_UNTIL.pop(mname, None)
            return 0.0
        return until - now


def _extract_short_rate_limit_wait(exc: Exception, max_wait_s: float = 5.0) -> Optional[float]:
    """Parse short provider TPM wait hints like `Please try again in 380ms` or `in 1.5s`."""
    wait_s = _parse_rate_limit_wait_seconds(exc)
    if wait_s is not None and wait_s <= max_wait_s:
        return min(max_wait_s, wait_s + 0.2)
    return None


def _build_repeat_explore_guard_middleware():
    """Prevent models from looping on `explore`/`inspect`, repeated `web_search`, or repeated failed `click_text`."""
    last_explore_by_thread: Dict[str, Tuple[str, str, str]] = {}
    seen_web_search_by_thread: Dict[str, set[Tuple[str, str]]] = {}
    failed_click_text_by_thread: Dict[str, int] = {}

    @wrap_tool_call
    def guard_repeat_explore(request: Any, handler: Any) -> Any:
        raise_if_turn_cancelled()
        tc = request.tool_call or {}
        tname = str(tc.get("name") or "")
        args = dict(tc.get("args") or {})
        act = str(args.get("action") or "").strip().lower()
        if not act:
            if tname == "screen_gui":
                act = "inspect"
            elif tname in ("browser", "chrome_browser", "firefox_browser"):
                act = "explore"
        tid = _ACTIVE_REACT_THREAD_ID.get() or "default"

        # Stop small models from looping 8-10x on `screen_gui(click_text)` when the text isn't on screen
        if tname == "screen_gui" and act == "click_text":
            if failed_click_text_by_thread.get(tid, 0) >= 2:
                return ToolMessage(
                    content=(
                        "Blocked repeated failed screen_gui(click_text): target text is NOT visible on the current screen. "
                        "STOP retrying click_text and return immediately so the Orchestrator can switch to desktop_app(action='focus' or 'open') or another tool!"
                    ),
                    tool_call_id=tc.get("id") or "call_click_text_blocked",
                    name=tname,
                )
            res = handler(request)
            res_txt = str(getattr(res, "content", res) or "").strip().lower()
            if res_txt.startswith("error:") or "not found on screen" in res_txt:
                failed_click_text_by_thread[tid] = failed_click_text_by_thread.get(tid, 0) + 1
            else:
                failed_click_text_by_thread.pop(tid, None)
            last_explore_by_thread.pop(tid, None)
            return res
        failed_click_text_by_thread.pop(tid, None)

        is_readonly_explore = (
            (tname in ("browser", "chrome_browser", "firefox_browser", "desktop_app") and act == "explore")
            or (tname == "screen_gui" and act in ("inspect", "ocr_screen", "screenshot"))
            or (tname == "web_search" and act in ("", "search", "fetch", "search_and_read"))
        )
        if is_readonly_explore:
            # Include a target URL or search query so genuinely different targets are allowed,
            # while identical repeated calls on the same page/query are stopped immediately!
            if tname == "web_search":
                eff_act = act or "search"
                q_key = re.sub(r"\s+", " ", str(args.get("query") or args.get("url") or "").strip().lower())
                sig = (tname, eff_act, q_key)
                if tid not in seen_web_search_by_thread and len(seen_web_search_by_thread) >= 64:
                    oldest_tid = next(iter(seen_web_search_by_thread))
                    seen_web_search_by_thread.pop(oldest_tid, None)
                seen_ws = seen_web_search_by_thread.setdefault(tid, set())
                if (eff_act, q_key) in seen_ws:
                    return ToolMessage(
                        content=(
                            f"Blocked repeated web_search({eff_act}, {q_key!r}): you already ran this exact query in this turn. "
                            "STOP calling web_search so the browser stays on the opened page, and immediately return the exact results/summary to the Orchestrator!"
                        ),
                        tool_call_id=tc.get("id") or "call_repeat_web_search_blocked",
                        name=tname,
                    )
                seen_ws.add((eff_act, q_key))
            else:
                raw_u = str(args.get("url") or args.get("text_data") or "").strip()
                url_key = raw_u if re.match(r"^(?:https?://|www\.)", raw_u, re.IGNORECASE) else ""
                sig = (tname, act, url_key)
            if last_explore_by_thread.get(tid) == sig:
                if tname == "web_search":
                    hint = "You already received these search results above — STOP calling web_search and immediately return the exact data/values to the Orchestrator!"
                elif tname in ("browser", "chrome_browser", "firefox_browser", "desktop_app"):
                    hint = "Use navigate/click/type with a real [gN] element ID, or switch to web_search / screen_gui."
                else:
                    hint = "Click a visible target via click(x=..., y=...) or click_text, scroll, or report clearly if not visible."
                return ToolMessage(
                    content=(
                        f"Blocked repeated {tname}({act}) with no UI action in between (changing max_elements does not change the page). "
                        f"{hint}"
                    ),
                    tool_call_id=tc.get("id") or "call_repeat_blocked",
                    name=tname,
                )
            last_explore_by_thread[tid] = sig
        else:
            last_explore_by_thread.pop(tid, None)

        return handler(request)

    return guard_repeat_explore


def _build_tpm_retry_middleware(max_retries: int = 3, max_wait_s: float = 45.0):
    """Patient outer retry middleware that honors Groq's exact `Retry-After` TPM delay.

    Sits OUTSIDE `ModelFallbackMiddleware` so it only sleeps & retries when BOTH the
    primary and fallback models fail. Instead of blindly retrying 1s later into another
    429, it parses `Please try again in 14.0625s`, sleeps the exact reset window (up to
    `max_wait_s`), and retries cleanly up to `max_retries` times.
    """

    def _cancellable_sleep(total_s: float) -> None:
        remaining = max(0.0, float(total_s))
        if remaining <= 0.0:
            return
        if _TURN_CANCEL_CHECKER is None:
            time.sleep(remaining)
            return
        while remaining > 0.0:
            raise_if_turn_cancelled()
            step = min(0.25, remaining)
            time.sleep(step)
            remaining -= step
        raise_if_turn_cancelled()

    @wrap_model_call
    def retry_on_tpm_and_transient(request: Any, handler: Any) -> Any:
        attempts = 0
        while True:
            raise_if_turn_cancelled()
            try:
                return handler(request)
            except TurnCancelledError:
                raise
            except Exception as exc:
                raise_if_turn_cancelled()
                attempts += 1
                if attempts > max_retries:
                    raise
                low = str(exc or "").lower()
                is_tpd = (
                    "tokens per day" in low
                    or "(tpd)" in low
                    or "daily_limit_reached" in low
                    or "daily limit" in low
                )
                if is_tpd:
                    raise

                wait_s = _parse_rate_limit_wait_seconds(exc)
                if wait_s is not None:
                    if wait_s > max_wait_s:
                        raise
                    sleep_s = min(max_wait_s, max(1.0, wait_s + 0.5))
                    log.warning(
                        "All models hit TPM rate limit; waiting %.1fs before retry %d/%d...",
                        sleep_s,
                        attempts,
                        max_retries,
                    )
                    _cancellable_sleep(sleep_s)
                    continue

                # Transient network / 5xx / generic 429 / Groq Harmony output_parse_failed
                is_transient = any(
                    tok in low
                    for tok in (
                        "429",
                        "rate limit",
                        "rate_limit",
                        "timeout",
                        "timed out",
                        "502",
                        "503",
                        "504",
                        "connection",
                        "overloaded",
                        "output_parse_failed",
                        "tool_use_failed",
                    )
                )
                if not is_transient:
                    raise
                sleep_s = min(10.0, 2.0 * (2 ** (attempts - 1)))
                log.warning(
                    "Transient provider error; waiting %.1fs before retry %d/%d (%s)...",
                    sleep_s,
                    attempts,
                    max_retries,
                    str(exc).splitlines()[0][:120],
                )
                _cancellable_sleep(sleep_s)

    return retry_on_tpm_and_transient


def _build_context_compaction_middleware():
    """Keep multi-step ReAct model calls under strict TPM limits (e.g. Groq 8k TPM).

    Compacts stale `ToolMessage` outputs (like earlier `explore`/`inspect` dumps) before
    sending to the LLM, paces rapid back-to-back Groq calls, performs an immediate
    ultra-compact retry on HTTP 413, and waits briefly + retries once on tiny TPM blips (<=4s)
    while handing medium TPM delays (4-28s) off to fallback + outer TPM retry middleware.
    """

    @wrap_model_call
    def compact_model_context(request: Any, handler: Any) -> Any:
        raise_if_turn_cancelled()
        req_model = getattr(request, "model", None)
        req_model_name = get_model_name(req_model)
        rem = is_model_on_cooldown(req_model_name)
        if rem > 0.0:
            raise RuntimeError(
                f"429 rate-limit cooldown active for '{req_model_name}' ({rem:.0f}s remaining); fast-failing to fallback."
            )

        _pace_groq_model_call(req_model, req_model_name)

        raw_msgs = list(getattr(request, "messages", None) or [])
        compacted = _compact_request_messages(raw_msgs)

        def _fold_system_messages(req_obj: Any, msg_list: List[Any]) -> Any:
            extra_sys = [m for m in msg_list if isinstance(m, SystemMessage)]
            if not extra_sys:
                return req_obj.override(messages=msg_list) if msg_list != raw_msgs else req_obj
            non_sys = [m for m in msg_list if not isinstance(m, SystemMessage)]
            base_sys_obj = getattr(req_obj, "system_message", None)
            parts: List[str] = []
            seen_parts: set[str] = set()
            if base_sys_obj is not None:
                base_txt = str(getattr(base_sys_obj, "content", "") or "").strip()
                if base_txt:
                    seen_parts.add(base_txt)
                    parts.append(base_txt)
            for sm in extra_sys:
                stxt = str(getattr(sm, "content", "") or "").strip()
                if stxt and stxt not in seen_parts:
                    seen_parts.add(stxt)
                    parts.append(stxt)
            merged_sys = SystemMessage(content="\n\n".join(parts)) if parts else base_sys_obj
            return req_obj.override(system_message=merged_sys, messages=non_sys)

        eff_req = _fold_system_messages(request, compacted)
        try:
            return handler(eff_req)
        except Exception as exc:
            # 1. Genuine daily TPD / long lockout (>=35s) -> record cooldown and fail-fast to fallback immediately
            if req_model_name and mark_model_rate_limited(req_model_name, exc) > 0.0:
                raise

            # 2. Tiny per-minute TPM cooldown (<=4s) -> compact context and retry once right away
            #    (Longer 4-28s TPM delays fall through to ModelFallbackMiddleware to try the alternate
            #    model in 0ms, and if both are busy, _build_tpm_retry_middleware sleeps the exact wait.)
            wait_s = _extract_short_rate_limit_wait(exc, max_wait_s=4.0)
            if wait_s is not None:
                log.warning("Short HTTP 429 TPM cooldown (%.2fs); compacting context and retrying once.", wait_s)
                time.sleep(wait_s)
                tight = _compact_request_messages(
                    raw_msgs,
                    latest_tool_chars=1400,
                    older_tool_chars=90,
                    max_pre_turn_history=0,
                    max_total_chars=6500,
                )
                return handler(_fold_system_messages(request, tight))

            # 3. Genuine HTTP 413 payload-too-large (not a 429 rate-limit) -> retry ultra-compact once
            if not _is_payload_too_large_error(exc) or "429" in str(exc or ""):
                raise
            log.warning("HTTP 413 / TPM payload limit hit; retrying with ultra-compact context.")
            tight = _compact_request_messages(
                raw_msgs,
                latest_tool_chars=1200,
                older_tool_chars=90,
                max_pre_turn_history=0,
                max_total_chars=6500,
            )
            return handler(_fold_system_messages(request, tight))

    return compact_model_context


def _build_inline_tool_call_recovery_middleware(valid_tool_names: set[str]):
    """Convert raw JSON tool calls emitted in `AIMessage.content` into real LangChain `tool_calls`.

    Small local Ollama models (e.g. `qwen3:4b`, `llama3.2:3b`) occasionally emit
    `{"name": "...", "arguments": {...}}` as plain text instead of structured OpenAI `tool_calls`.
    Recovering them inside `wrap_model_call` lets LangGraph execute the tool normally instead of
    printing/speaking raw JSON to the user.
    """

    @wrap_model_call
    def recover_inline_tool_calls(request: Any, handler: Any) -> Any:
        response = handler(request)
        if not isinstance(response, ModelResponse) or not response.result:
            return response

        new_messages: List[Any] = []
        modified = False
        for msg in response.result:
            if isinstance(msg, AIMessage) and (getattr(msg, "tool_calls", None) or []):
                # Parent Orchestrator guard: if a small model emitted a structured tool_call using
                # a catalog tool name directly (e.g. `file_manager(...)`), wrap it into `delegate_subagent`!
                if valid_tool_names == {"delegate_subagent"}:
                    orig_tcs = list(getattr(msg, "tool_calls", None) or [])
                    fixed_tcs: List[Dict[str, Any]] = []
                    rewrote = False
                    for tc in orig_tcs:
                        tname = str(tc.get("name") or "").strip()
                        if tname != "delegate_subagent" and tname in _DELEGATABLE_TOOL_NAMES:
                            fixed_tcs.append(
                                _wrap_as_delegate_subagent(
                                    tname,
                                    dict(tc.get("args") or {}),
                                    call_id=str(tc.get("id") or "") or None,
                                )
                            )
                            rewrote = True
                        else:
                            fixed_tcs.append(tc)
                    if rewrote:
                        log.info(
                            "Normalized %d direct catalog tool_call(s) into delegate_subagent.",
                            len(fixed_tcs),
                        )
                        new_messages.append(msg.model_copy(update={"tool_calls": fixed_tcs}))
                        modified = True
                        continue
            if isinstance(msg, AIMessage) and not (getattr(msg, "tool_calls", None) or []):
                raw_content = msg.content
                if isinstance(raw_content, str):
                    text = raw_content
                elif isinstance(raw_content, list):
                    text = " ".join(
                        str(it.get("text", "")) if isinstance(it, dict) else str(it)
                        for it in raw_content
                    )
                else:
                    text = ""

                recovered = _extract_inline_tool_calls(text, valid_tool_names)
                if recovered:
                    log.info(
                        "Recovered %d inline JSON tool call(s) from model text: %s",
                        len(recovered),
                        [tc["name"] for tc in recovered],
                    )
                    repaired = msg.model_copy(
                        update={
                            "content": "",
                            "tool_calls": recovered,
                        }
                    )
                    new_messages.append(repaired)
                    modified = True
                    continue

                # Also strip any leaked `<think>...</think>` tags from plain text responses
                if text and "<think>" in text.lower():
                    stripped = _strip_think_blocks(text)
                    new_messages.append(msg.model_copy(update={"content": stripped}))
                    modified = True
                    continue

            new_messages.append(msg)

        if modified:
            return ModelResponse(
                result=new_messages,
                structured_response=response.structured_response,
            )
        return response

    return recover_inline_tool_calls


_GEMINI_THOUGHT_SIG_LOCK = threading.Lock()
_GEMINI_THOUGHT_SIG_CACHE: Dict[str, Dict[str, Any]] = {}
_GEMINI_THOUGHT_SIG_MAX = 512
_GEMINI_SKIP_THOUGHT_SIG = "skip_thought_signature_validator"


def _cache_gemini_thought_signature(tool_call_id: str, extra_content: Dict[str, Any]) -> None:
    if not tool_call_id or not isinstance(extra_content, dict):
        return
    with _GEMINI_THOUGHT_SIG_LOCK:
        _GEMINI_THOUGHT_SIG_CACHE.pop(tool_call_id, None)
        _GEMINI_THOUGHT_SIG_CACHE[tool_call_id] = extra_content
        while len(_GEMINI_THOUGHT_SIG_CACHE) > _GEMINI_THOUGHT_SIG_MAX:
            oldest_key = next(iter(_GEMINI_THOUGHT_SIG_CACHE))
            _GEMINI_THOUGHT_SIG_CACHE.pop(oldest_key, None)


def _get_gemini_thought_signature(tool_call_id: str) -> Optional[Dict[str, Any]]:
    if not tool_call_id:
        return None
    with _GEMINI_THOUGHT_SIG_LOCK:
        val = _GEMINI_THOUGHT_SIG_CACHE.get(tool_call_id)
        return dict(val) if isinstance(val, dict) else None


def _build_gemini_http_client(*, timeout: float = 45.0, transport: Any = None) -> Any:
    """Build an httpx2/httpx Client for Google Gemini's OpenAI-compatible API.

    Gemini 2.5 / 3 / 4 thinking models emit `extra_content.google.thought_signature` on
    assistant `tool_calls` and reject subsequent turns with HTTP 400 if it is stripped
    (which `langchain-openai` currently does). This client wraps the underlying transport
    using public httpx `BaseTransport` / `Request` APIs (without mutating private
    `request._content`) and leaves streaming (`text/event-stream` / `stream=True`)
    responses unbuffered.
    """
    try:
        import httpx2 as _httpx  # type: ignore[import-not-found]
    except ImportError:
        import httpx as _httpx

    class _GeminiThoughtSignatureTransport(_httpx.BaseTransport):
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def _rewrite_request(self, request: Any) -> tuple[Any, bool]:
            if request.method != "POST" or not str(request.url.path).endswith("/chat/completions"):
                return request, False
            try:
                raw = request.read()
                body = json.loads(raw.decode("utf-8")) if raw else None
            except Exception:
                return request, False
            if not isinstance(body, dict):
                return request, False

            is_stream_req = bool(body.get("stream"))
            messages = body.get("messages")
            if not isinstance(messages, list):
                return request, is_stream_req

            modified = False
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                if role == "assistant":
                    tcs = msg.get("tool_calls")
                    if isinstance(tcs, list) and tcs:
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            ec = tc.get("extra_content")
                            has_sig = (
                                isinstance(ec, dict)
                                and isinstance(ec.get("google"), dict)
                                and bool(ec["google"].get("thought_signature"))
                            )
                            if not has_sig:
                                tc_id = str(tc.get("id") or "").strip()
                                cached = _get_gemini_thought_signature(tc_id)
                                tc["extra_content"] = cached or {
                                    "google": {"thought_signature": _GEMINI_SKIP_THOUGHT_SIG}
                                }
                                modified = True
                elif role == "tool":
                    if msg.get("content") is None or msg.get("content") == "":
                        msg["content"] = "OK"
                        modified = True

            if not modified:
                return request, is_stream_req

            new_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers = _httpx.Headers(request.headers)
            headers["content-length"] = str(len(new_bytes))
            rebuilt = _httpx.Request(
                method=request.method,
                url=request.url,
                headers=headers,
                content=new_bytes,
                extensions=dict(getattr(request, "extensions", None) or {}),
            )
            return rebuilt, is_stream_req

        def handle_request(self, request: Any) -> Any:
            out_request, is_stream_req = self._rewrite_request(request)
            response = self._inner.handle_request(out_request)

            if not str(out_request.url.path).endswith("/chat/completions"):
                return response

            ctype = str(response.headers.get("content-type") or "").lower()
            # Never buffer streaming SSE responses
            if (is_stream_req or "text/event-stream" in ctype) and response.status_code < 400:
                return response
            if "json" not in ctype and response.status_code < 400:
                return response

            try:
                raw = response.read()
            except Exception:
                return response

            if response.status_code >= 400:
                snippet = raw.decode("utf-8", errors="replace").strip()[:500]
                log.warning("Gemini API HTTP %d: %s", response.status_code, snippet)
                return response

            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                return response
            if isinstance(data, dict):
                for choice in data.get("choices") or []:
                    if not isinstance(choice, dict):
                        continue
                    msg = choice.get("message")
                    if not isinstance(msg, dict):
                        continue
                    for tc in msg.get("tool_calls") or []:
                        if not isinstance(tc, dict):
                            continue
                        tc_id = str(tc.get("id") or "").strip()
                        ec = tc.get("extra_content")
                        if tc_id and isinstance(ec, dict) and ec:
                            _cache_gemini_thought_signature(tc_id, ec)
            return response

        def close(self) -> None:
            self._inner.close()

    inner_transport = transport if transport is not None else _httpx.HTTPTransport()
    return _httpx.Client(
        timeout=timeout,
        transport=_wrap_cancellable_transport(
            _GeminiThoughtSignatureTransport(inner_transport),
            _httpx,
        ),
    )


def build_chat_model(config: LLMConfig) -> ChatOpenAI:
    """Create the configured OpenAI-compatible chat model."""
    from llm_providers import (
        model_supports_temperature,
        provider_supports_reasoning_effort,
    )

    base_url = config.base_url.rstrip("/")
    is_local_ollama = (
        "11434" in base_url
        and any(host in base_url.lower() for host in ("localhost", "127.0.0.1"))
    )

    is_groq = "groq.com" in base_url.lower()
    is_apps_script = "script.google.com" in base_url.lower()
    is_gemini = "generativelanguage.googleapis.com" in base_url.lower()
    effective_timeout = (
        min(max(float(config.timeout or 150.0), 150.0), 180.0)
        if is_local_ollama
        else max(float(config.timeout or 45.0), 45.0)
    )
    kwargs: Dict[str, Any] = {
        "model": config.model,
        "api_key": config.api_key or "not-configured",
        "base_url": base_url,
        "timeout": effective_timeout if is_local_ollama else config.timeout,
        "max_tokens": config.max_tokens,
        # Disable SDK-level blocking Retry-After sleeps on Groq/Ollama/GAS so fallback & quota
        # errors respond immediately without multi-second stalls.
        "max_retries": 0 if (is_local_ollama or is_groq or is_apps_script) else 1,
    }
    if is_apps_script:
        import httpx as _std_httpx
        from backend_client import build_apps_script_http_client

        kwargs["http_client"] = build_apps_script_http_client(
            base_url,
            timeout=effective_timeout,
            transport=_wrap_cancellable_transport(_std_httpx.HTTPTransport(), _std_httpx),
        )
    elif is_gemini:
        kwargs["http_client"] = _build_gemini_http_client(
            timeout=effective_timeout,
        )
    else:
        kwargs["http_client"] = _build_cancellable_http_client(
            timeout=effective_timeout,
        )
    if model_supports_temperature(base_url, config.model):
        kwargs["temperature"] = config.temperature
    if config.reasoning_effort and provider_supports_reasoning_effort(base_url, config.model):
        kwargs["reasoning_effort"] = config.reasoning_effort

    # For local Ollama on CPU: keep model warm in RAM.
    # NOTE: Do NOT force `reasoning_effort="none"` or `think=False` on `qwen3` here:
    # Ollama's `qwen3:4b` (Thinking-2507) hardcodes `<think>` in its template, so passing
    # `think=False` / `reasoning_effort="none"` disables Ollama's `<think>` splitter and leaks
    # raw English chain-of-thought straight into `AIMessage.content`.
    if is_local_ollama:
        is_qwen3 = "qwen3" in (config.model or "").lower()
        local_cap = max(int(config.max_tokens or 2048), 2048) if is_qwen3 else min(int(config.max_tokens or 600), 600)
        kwargs["max_tokens"] = local_cap
        kwargs["timeout"] = min(max(float(config.timeout), 150.0), 180.0)
        # Prevent greedy `temp=0.0` + `repeat_penalty=1.0` infinite token loops on local models (e.g. qwen2.5:7b)
        if float(kwargs.get("temperature") or 0.0) < 0.15:
            kwargs["temperature"] = 0.2
        kwargs["frequency_penalty"] = 0.25
        kwargs["extra_body"] = {
            "keep_alive": "10m",
            "options": {
                "num_predict": local_cap,
                "repeat_penalty": 1.12,
                "num_ctx": 8192,
            },
        }

    return ChatOpenAI(**kwargs)


class GenoLangChainAgent:
    """Bilingual LangChain ReAct agent built with `create_agent`."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        llm: Optional[Runnable] = None,
        tools: Optional[List[BaseTool]] = None,
        max_history_messages: Optional[int] = None,
        confirm_destructive: bool = True,
        max_model_calls: int = 8,
        agent_mode: Optional[str] = None,
        mcp_manager: Optional[Any] = None,
        permission_engine: Optional[Any] = None,
    ):
        self.config = config
        self._mcp_manager = mcp_manager
        self._permission_engine = permission_engine

        self.tools: List[BaseTool] = (
            list(tools)
            if tools is not None
            else get_langchain_tools(
                include_mcp=True,
                mcp_manager=mcp_manager,
                permission_engine=permission_engine,
            )
        )

        self._tool_map: Dict[str, BaseTool] = {
            tool.name: tool for tool in self.tools
        }

        self.prompt = ChatPromptTemplate.from_messages(
            [
                ("system", AGENT_SYSTEM_PROMPT),
                ("placeholder", "{messages}"),
            ]
        )

        self._base_llm = llm
        self._model = None
        self._fallback_model = None
        self._fallback_initialized = False
        self._chain: Optional[Runnable] = None
        self._react_agent: Optional[Any] = None
        self._agent_team: Optional[Any] = None
        self._agent_mode_override: Optional[str] = (
            agent_mode.strip().lower() if isinstance(agent_mode, str) and agent_mode.strip() else None
        )
        self._team_threads: set[str] = set()
        self._checkpointer = InMemorySaver()
        self._confirm_destructive = confirm_destructive
        self._max_model_calls = max_model_calls
        self._turn_input_counts: Dict[str, int] = {}
        self._approved_shell_threads: set[str] = set()

        # Temporary session memory in RAM only: unlimited when max_history_messages is None
        self.chat_history: List[Any] = []
        if max_history_messages is None:
            self.max_history_messages: Optional[int] = None
        else:
            even_limit = max(2, max_history_messages - (max_history_messages % 2))
            self.max_history_messages = even_limit

    def _format_tool_context(
        self,
        executed_records: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Build a compact, non-raw summary of executed tools for memory."""

        if not executed_records:
            return ""

        summaries: List[str] = []
        for record in executed_records:
            tool_name = record.get("tool", "unknown")
            args = record.get("arguments") or {}
            status = record.get("status", "unknown")
            target = args.get("app_name") or args.get("name") or args.get("app")
            if target:
                summaries.append(f"{tool_name}({target}): {status}")
            else:
                summaries.append(f"{tool_name}: {status}")

        return f" [Context actions: {', '.join(summaries)}]"

    def _save_to_memory(
        self,
        user_text: str,
        assistant_text: str,
        executed_records: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Save the current conversation turn for the active session only."""

        clean_user = user_text.strip()
        clean_assistant = assistant_text.strip()

        if not clean_user or not clean_assistant:
            return

        # Keep clean natural text in session chat_history (never append `[Context actions: ...]`
        # tags because smaller models echo them straight into spoken replies).
        self.chat_history.extend([
            HumanMessage(content=clean_user),
            AIMessage(content=clean_assistant),
        ])

        if (
            self.max_history_messages is not None
            and len(self.chat_history) > self.max_history_messages
        ):
            self.chat_history = self.chat_history[-self.max_history_messages :]

    def get_history(self) -> List[Dict[str, str]]:
        """Return a read-only view of the current temporary memory."""

        return [
            {
                "role": "user" if isinstance(msg, HumanMessage) else "assistant",
                "content": str(msg.content),
            }
            for msg in self.chat_history
        ]

    def refresh_tools(self, tools: Optional[List[BaseTool]] = None) -> List[str]:
        """Hot-reload available built-in + external MCP tools without clearing conversation memory."""
        new_tools = (
            list(tools)
            if tools is not None
            else get_langchain_tools(
                include_mcp=True,
                mcp_manager=self._mcp_manager,
                permission_engine=self._permission_engine,
            )
        )
        self.tools = new_tools
        self._tool_map = {t.name: t for t in self.tools}
        self._chain = None
        self._react_agent = None
        self._agent_team = None
        mcp_count = sum(1 for t in self.tools if t.name.startswith("mcp__"))
        log.info(
            "Agent tools refreshed (%d total, %d external MCP)",
            len(self.tools),
            mcp_count,
        )
        return [t.name for t in self.tools]

    def clear_memory(self) -> None:
        """Clear temporary conversation memory."""

        self.chat_history.clear()
        log.info("Conversation memory cleared.")

    @property
    def model(self):
        """Return the initialized LLM."""

        if self._model is None:
            self._model = self._base_llm or build_chat_model(
                self.config
            )

        return self._model

    @property
    def chain(self) -> Runnable:
        """Return the tool-enabled LLM chain."""

        if self._chain is None:
            model = self.model

            if hasattr(model, "bind_tools") and self.tools:
                try:
                    model = model.bind_tools(
                        self.tools,
                        parallel_tool_calls=True,
                    )
                except TypeError:
                    log.warning(
                        "parallel_tool_calls is not supported "
                        "by this model. Using normal bind_tools."
                    )
                    model = model.bind_tools(self.tools)

            self._chain = self.prompt | model

        return self._chain

    @property
    def fallback_model(self):
        """Return an optional fallback LLM (separate TPM/TPD quota) for rate-limit resilience."""

        if not self._fallback_initialized:
            self._fallback_initialized = True
            if self._base_llm is None:
                env_fallback = os.getenv("GENO_LLM_FALLBACK_MODEL", "").strip()
                if env_fallback:
                    fb_name = env_fallback
                elif "groq.com" in (self.config.base_url or "").lower():
                    fb_name = (
                        "openai/gpt-oss-120b"
                        if self.config.model == "openai/gpt-oss-20b"
                        else "openai/gpt-oss-20b"
                    )
                else:
                    fb_name = ""

                if fb_name and fb_name != self.config.model:
                    self._fallback_model = build_chat_model(
                        replace(self.config, model=fb_name)
                    )

        return self._fallback_model

    @property
    def react_agent(self) -> Any:
        """Return the LangChain v1 `create_agent` ReAct graph with retry, fallback, and smart confirmation."""

        if self._react_agent is None:
            fb_model = self.fallback_model
            middleware: List[Any] = [
                ModelCallLimitMiddleware(
                    run_limit=self._max_model_calls,
                    exit_behavior="end",
                ),
                _build_tpm_retry_middleware(max_retries=3, max_wait_s=45.0),
            ]
            if fb_model is not None:
                middleware.append(ModelFallbackMiddleware(fb_model))

            middleware.append(_build_context_compaction_middleware())
            middleware.append(
                _build_inline_tool_call_recovery_middleware(set(self._tool_map.keys()))
            )
            middleware.append(_build_repeat_explore_guard_middleware())
            middleware.append(
                _build_shell_confirmation_middleware(
                    self._confirm_destructive,
                    approved_threads=self._approved_shell_threads,
                    mcp_manager=self._mcp_manager,
                    permission_engine=self._permission_engine,
                    tool_map=self._tool_map,
                )
            )
            self._react_agent = create_agent(
                model=self.model,
                tools=self.tools,
                system_prompt=AGENT_SYSTEM_PROMPT,
                middleware=middleware,
                checkpointer=self._checkpointer,
            )

        return self._react_agent

    def _resolve_agent_mode(self) -> str:
        """Resolve live agent orchestration mode (`solo` | `team`)."""
        if self._agent_mode_override in ("solo", "team"):
            return self._agent_mode_override
        env_mode = (os.getenv("GENO_AGENT_MODE") or "").strip().lower()
        if env_mode in ("solo", "team"):
            return env_mode
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if DatabaseManager.is_connected():
                val = (UserPreferenceManager.get_value("agent_mode", "solo") or "solo").strip().lower()
                if val in ("solo", "team"):
                    return val
        except Exception:
            pass
        return "solo"

    @property
    def agent_team(self) -> Any:
        """Lazy-initialized LangGraph Parent (120B) + Specialist Sub-Agents (20B) team."""
        if self._agent_team is None:
            from agent.team_graph import GenoAgentTeam

            self._agent_team = GenoAgentTeam(
                config=self.config,
                base_model=self.model,
                tools=self.tools,
                checkpointer=self._checkpointer,
                confirm_destructive=self._confirm_destructive,
                approved_shell_threads=self._approved_shell_threads,
                build_chat_model_fn=build_chat_model,
                middleware_helpers={
                    "tpm_retry": _build_tpm_retry_middleware,
                    "compact": _build_context_compaction_middleware,
                    "inline_recovery": _build_inline_tool_call_recovery_middleware,
                    "repeat_guard": _build_repeat_explore_guard_middleware,
                    "shell_confirm": lambda confirm, approved_threads=None: _build_shell_confirmation_middleware(
                        confirm,
                        approved_threads=approved_threads,
                        mcp_manager=self._mcp_manager,
                        permission_engine=self._permission_engine,
                        tool_map=self._tool_map,
                    ),
                    "clean_reply": _clean_spoken_reply,
                    "extract_inline": _extract_inline_tool_calls,
                },
            )
        return self._agent_team

    def _parse_team_result(self, result: Dict[str, Any], thread_id: str) -> AgentTurnResult:
        interrupts = result.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            payload = getattr(first, "value", first)
            if not isinstance(payload, dict):
                payload = {"value": payload}
            return AgentTurnResult(
                interrupted=True,
                interrupt_payload=payload,
                thread_id=thread_id,
            )
        self._turn_input_counts.pop(thread_id, None)
        final_text = _clean_spoken_reply(str(result.get("final_text") or ""))
        records = list(result.get("executed_records") or [])
        return AgentTurnResult(
            text=final_text,
            interrupted=False,
            executed_records=records,
            thread_id=thread_id,
        )

    def _prepare_agent_messages(
        self,
        user_text: str,
        *,
        language: Optional[str] = None,
    ) -> List[BaseMessage]:
        """Build the message list passed into `react_agent` for a new user turn."""
        msgs: List[BaseMessage] = [
            m
            for m in self.chat_history
            if not (
                isinstance(m, SystemMessage)
                and "STRICT OUTPUT LANGUAGE" in str(getattr(m, "content", "") or "")
            )
        ]
        resolved_lang = _infer_reply_language(user_text, language)
        lang_msg = _build_language_directive(resolved_lang)
        if lang_msg is not None:
            msgs.append(lang_msg)
        msgs.append(HumanMessage(content=user_text))
        return msgs

    def _parse_react_result(
        self,
        result: Dict[str, Any],
        thread_id: str,
    ) -> AgentTurnResult:
        """Extract either a pending confirmation interrupt or the completed response & tool records."""

        interrupts = result.get("__interrupt__")
        if interrupts:
            first = interrupts[0]
            payload = getattr(first, "value", first)
            if not isinstance(payload, dict):
                payload = {"value": payload}
            return AgentTurnResult(
                interrupted=True,
                interrupt_payload=payload,
                thread_id=thread_id,
            )

        input_len = self._turn_input_counts.pop(thread_id, 0)
        all_messages = list(result.get("messages") or [])
        new_messages = all_messages[input_len:] if input_len <= len(all_messages) else all_messages

        tool_outputs_by_id: Dict[str, str] = {}
        for msg in new_messages:
            if isinstance(msg, ToolMessage):
                call_id = str(getattr(msg, "tool_call_id", "") or "")
                if call_id:
                    tool_outputs_by_id[call_id] = self._extract_text_content(msg.content)

        executed_records: List[Dict[str, Any]] = []
        step_idx = 0
        for msg in new_messages:
            if not isinstance(msg, AIMessage):
                continue
            tcs = getattr(msg, "tool_calls", None) or []
            if not tcs:
                continue
            step_idx += 1
            for tc in tcs:
                tname = str(tc.get("name", ""))
                targs = dict(tc.get("args") or {})
                cid = str(tc.get("id") or "")
                raw_out = tool_outputs_by_id.get(cid, "")
                lowered = raw_out.strip().lower()
                if '"status": "rejected"' in lowered or "'status': 'rejected'" in lowered:
                    status = "rejected"
                elif lowered.startswith("error:") or lowered.startswith("failed") or lowered.startswith("blocked "):
                    status = "failed"
                else:
                    status = "success"
                executed_records.append(
                    {
                        "step": step_idx,
                        "tool": tname,
                        "arguments": targs,
                        "status": status,
                        "result": raw_out,
                    }
                )

        final_text = ""
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage):
                extracted = self._extract_text_content(msg.content)
                if not extracted:
                    continue
                if extracted.startswith(
                    (
                        "Model call limits exceeded",
                        "Tool call limits exceeded",
                        "Model call failed after",
                    )
                ):
                    log.warning("Agent hit middleware error/limit: %s", extracted)
                    continue
                # Safety net: never surface raw tool-call JSON blobs as user-facing speech/text
                if _extract_inline_tool_calls(extracted, set(self._tool_map.keys())):
                    log.warning("Suppressed leaked raw tool-call JSON in final response.")
                    continue
                final_text = _clean_spoken_reply(extracted)
                break

        return AgentTurnResult(
            text=final_text,
            interrupted=False,
            executed_records=executed_records,
            thread_id=thread_id,
        )

    def invoke_agent_turn(
        self,
        user_text: str,
        *,
        thread_id: Optional[str] = None,
        confirm_destructive: Optional[bool] = None,
        language: Optional[str] = None,
    ) -> AgentTurnResult:
        """Run one turn via Solo `create_agent` or LangGraph `Agent Team` (may pause on shell confirmation)."""

        if (
            confirm_destructive is not None
            and confirm_destructive != self._confirm_destructive
        ):
            self._confirm_destructive = confirm_destructive
            self._react_agent = None
            self._agent_team = None

        tid = thread_id or f"turn-{uuid4().hex}"
        resolved_lang = _infer_reply_language(user_text, language)
        try:
            messages = self._prepare_agent_messages(user_text, language=resolved_lang)
        except TypeError:
            messages = self._prepare_agent_messages(user_text)
        self._turn_input_counts[tid] = len(messages)

        mode = self._resolve_agent_mode()
        tok = _ACTIVE_REACT_THREAD_ID.set(tid)
        try:
            if mode == "team":
                self._team_threads.add(tid)
                result = self.agent_team.invoke_turn(
                    messages,
                    user_text=user_text,
                    thread_id=tid,
                    language=resolved_lang,
                )
                parsed = self._parse_team_result(result, tid)
            else:
                result = self.react_agent.invoke(
                    {"messages": messages},
                    config={"configurable": {"thread_id": tid}},
                )
                parsed = self._parse_react_result(result, tid)
                if not parsed.interrupted and parsed.text and resolved_lang in ("ar", "en"):
                    has_ar_letters = bool(_ARABIC_LETTER_RE.search(parsed.text))
                    wrong_lang = (
                        (resolved_lang == "ar" and not has_ar_letters)
                        or (resolved_lang == "en" and has_ar_letters)
                    )
                    if wrong_lang:
                        log.warning("Solo reply violated language lock (%s); translating cleanly.", resolved_lang)
                        target_lang_name = "Arabic with diacritics (العربية بالتشكيل)" if resolved_lang == "ar" else "English"
                        try:
                            tr_resp = self.model.invoke(
                                [
                                    SystemMessage(
                                        content=(
                                            f"Translate/rewrite the assistant's reply strictly into {target_lang_name}. "
                                            "Keep the exact same facts, numbers, and names. Output ONLY the rewritten spoken reply (no markdown, no punctuation)."
                                        )
                                    ),
                                    HumanMessage(content=parsed.text),
                                ]
                            )
                            tr_txt = _clean_spoken_reply(self._extract_text_content(getattr(tr_resp, "content", tr_resp)))
                            if tr_txt:
                                parsed = AgentTurnResult(
                                    text=tr_txt,
                                    interrupted=False,
                                    executed_records=parsed.executed_records,
                                    thread_id=parsed.thread_id,
                                )
                        except Exception:
                            pass
        finally:
            _ACTIVE_REACT_THREAD_ID.reset(tok)
        if not parsed.interrupted:
            self._approved_shell_threads.discard(tid)
            self._team_threads.discard(tid)
        return parsed

    def resume_agent_turn(
        self,
        approved: bool,
        *,
        thread_id: str,
    ) -> AgentTurnResult:
        """Resume a paused turn after the user approves or declines."""

        use_team = thread_id in self._team_threads
        tok = _ACTIVE_REACT_THREAD_ID.set(thread_id)
        try:
            if use_team:
                result = self.agent_team.resume_turn(bool(approved), thread_id=thread_id)
                parsed = self._parse_team_result(result, thread_id)
            else:
                result = self.react_agent.invoke(
                    Command(resume=bool(approved)),
                    config={"configurable": {"thread_id": thread_id}},
                )
                parsed = self._parse_react_result(result, thread_id)
        finally:
            _ACTIVE_REACT_THREAD_ID.reset(tok)
        if not parsed.interrupted:
            self._approved_shell_threads.discard(thread_id)
            self._team_threads.discard(thread_id)
        return parsed

    def invoke_raw(
        self,
        text_or_messages: str | List[Any],
    ) -> Any:
        """Invoke the LLM chain with plain text or an existing message list."""

        if isinstance(text_or_messages, str):
            messages: List[Any] = [
                HumanMessage(content=text_or_messages)
            ]
        else:
            messages = list(text_or_messages)

        return self.chain.invoke({"messages": messages})

    def execute_tool(
        self,
        tool_name: str,
        args: Dict[str, Any],
    ) -> Optional[str]:
        """Execute a registered tool."""

        tool_obj = self._tool_map.get(tool_name)

        if tool_obj is None:
            log.warning(
                "Unknown tool requested: %s",
                tool_name,
            )
            return None

        try:
            result = tool_obj.invoke(args)
            return str(result)

        except Exception:
            log.warning(
                "Tool execution failed: %s",
                tool_name,
                exc_info=True,
            )
            return None

    def _extract_text_content(self, content: Any) -> str:
        """Normalize LLM response content into plain text."""

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
                elif isinstance(item, str) and item.strip():
                    parts.append(item.strip())

            return " ".join(parts).strip()

        return str(content).strip() if content else ""

    def run_tool_loop(
        self,
        initial_messages: List[Any],
        *,
        max_steps: int = 8,
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        Iterative tool loop:
        1. Invoke LLM with current messages.
        2. If tool_calls exist, append AIMessage, execute each tool,
           append ToolMessage with result, and repeat.
        3. Once no tool_calls remain, return final response.
        """

        messages: List[Any] = list(initial_messages)
        executed_records: List[Dict[str, Any]] = []
        step = 0

        while step < max_steps:
            step += 1

            response = self.chain.invoke({
                "messages": messages
            })

            if not isinstance(response, AIMessage):
                return (
                    self._extract_text_content(response),
                    executed_records,
                )

            tool_calls = getattr(response, "tool_calls", None) or []

            if not tool_calls:
                final_text = self._extract_text_content(
                    response.content
                )
                return final_text, executed_records

            messages.append(response)

            for index, tool_call in enumerate(
                tool_calls,
                start=1,
            ):
                tool_name = str(tool_call.get("name", ""))
                tool_args = dict(tool_call.get("args") or {})

                call_id = str(
                    tool_call.get("id") or f"call_{step}_{index}"
                )

                if tool_name not in self._tool_map:
                    tool_output = json.dumps(
                        {
                            "tool": tool_name,
                            "arguments": tool_args,
                            "status": "failed",
                            "error": "Unknown tool.",
                        },
                        ensure_ascii=False,
                    )

                    executed_records.append(
                        {
                            "step": step,
                            "tool": tool_name,
                            "arguments": tool_args,
                            "status": "failed",
                            "result": None,
                            "error": "Unknown tool.",
                        }
                    )

                else:
                    raw_result = self.execute_tool(
                        tool_name,
                        tool_args,
                    )

                    status = (
                        "success"
                        if raw_result is not None
                        else "failed"
                    )

                    payload = {
                        "tool": tool_name,
                        "arguments": tool_args,
                        "status": status,
                        "result": raw_result,
                    }

                    if raw_result is None:
                        payload["error"] = (
                            "Tool execution returned None."
                        )

                    tool_output = json.dumps(
                        payload,
                        ensure_ascii=False,
                    )

                    executed_records.append(
                        {
                            "step": step,
                            "tool": tool_name,
                            "arguments": tool_args,
                            "status": status,
                            "result": raw_result,
                        }
                    )

                log.info(
                    "loop step %d (tool %d/%d): %s",
                    step,
                    index,
                    len(tool_calls),
                    tool_name,
                )

                messages.append(
                    ToolMessage(
                        content=tool_output,
                        tool_call_id=call_id,
                    )
                )

        log.warning(
            "Reached max tool loop steps (%d)",
            max_steps,
        )

        return "", executed_records

    def generate_response(
        self,
        user_text: str,
        tool_name: Optional[str] = None,
        tool_result: Optional[str] = None,
        *,
        ai_message: Optional[AIMessage] = None,
        tool_messages: Optional[List[ToolMessage]] = None,
        language: Optional[str] = None,
    ) -> str:
        """Generate the final response using the LLM."""

        messages: List[Any] = [
            SystemMessage(content=AGENT_SYSTEM_PROMPT),
            *self.chat_history,
            HumanMessage(content=user_text),
        ]

        lang_hint = ""

        if language == "ar":
            lang_hint = (
                "Respond ONLY in Arabic with full Tashkeel "
                "(natural spoken plain words only, NO links, NO markdown, NO emojis, and NO punctuation marks). "
            )

        elif language == "en":
            lang_hint = (
                "Respond ONLY in English "
                "(natural spoken plain words only, NO links, NO markdown, NO emojis, and NO punctuation marks). "
            )

        if ai_message is not None and tool_messages:
            messages.append(ai_message)
            messages.extend(tool_messages)

            messages.append(
                HumanMessage(
                    content=(
                        f"{lang_hint}"
                        "Generate a natural final response to the user "
                        "based only on the actual tool execution results above. "
                        "Do not invent success or expose raw tool output."
                    )
                )
            )

        elif tool_name is not None:
            messages.append(
                HumanMessage(
                    content=(
                        f"Tool name: {tool_name}\n"
                        f"Actual execution result: {tool_result}\n\n"
                        f"{lang_hint}"
                        "Generate a natural response to the user "
                        "based only on the actual execution result. "
                        "Do not invent success or expose raw tool output."
                    )
                )
            )

        try:
            try:
                response = self.model.invoke(messages)
            except Exception:
                fb = self.fallback_model
                if fb is None:
                    raise
                log.warning(
                    "Primary model failed in generate_response; using fallback model.",
                    exc_info=True,
                )
                response = fb.invoke(messages)

            log.info(
                "Final LLM response type: %s",
                type(response).__name__,
            )

            result = _clean_spoken_reply(
                self._extract_text_content(response.content)
            )

            if not result:
                log.error(
                    "LLM returned an empty final response. "
                    "Response: %r",
                    response,
                )

            return result

        except Exception:
            log.exception(
                "Failed to generate final LLM response"
            )
            return ""

    def process(self, text: str) -> str:
        """Execute full iterative tool loop with temporary memory."""

        executed_records: List[Dict[str, Any]] = []

        try:
            messages = [
                *self.chat_history,
                HumanMessage(content=text),
            ]

            final_text, executed_records = self.run_tool_loop(messages)

            if not final_text:
                final_text = self.generate_response(text)

            self._save_to_memory(
                text,
                final_text,
                executed_records=executed_records,
            )

            return final_text

        except Exception:
            log.warning("Agent tool loop hit error; falling back to direct response.", exc_info=True)

            result = self.generate_response(text)

            self._save_to_memory(
                text,
                result,
                executed_records=executed_records,
            )

            return result