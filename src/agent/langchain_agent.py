"""LangChain-based bilingual agent for Geno desktop voice assistant."""

from __future__ import annotations

import json
import logging
import os
import re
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

from agent.tools import get_langchain_tools, shell_confirmation_granted
from config import LLMConfig
from tools.run_shell_script import script_needs_confirmation

log = logging.getLogger(__name__)


AGENT_SYSTEM_PROMPT = """You are Geno, a bilingual AI desktop voice assistant on Linux.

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
  1. TIER 1 (DEFAULT FIRST): Native Linux apps (Settings, Files, Calculator, GTK/Qt) -> try `desktop_app` (AT-SPI2) FIRST. Browsers, websites (including YouTube), and Electron apps -> try `chrome_browser` (Playwright) or `firefox_browser` (Selenium) FIRST.
  2. TIER 2 (FALLBACK OR EXPLICIT USER REQUEST): Call `screen_gui` (OCR + mouse/keyboard) immediately whenever: (a) the user explicitly asks to use screen control / OCR / mouse / `screen_controller` / `screen_gui`, OR (b) Tier 1 failed / timed out / could not find or click an element, OR (c) the user asks what is currently visible on screen. Start with `screen_gui(action="inspect")` to get `(x, y)` coords, then click/type with `click_text`, `click`, `right_click`, `double_click`, `type_text`, `hotkey`, `scroll`, `drag`, or `sequence`.
  3. TIER 3 (LAST RESORT): `run_shell` ONLY for terminal/file/git/system tasks that no dedicated tool covers.
- NEVER CLAIM FALSE SUCCESS: If any required tool call fails or times out and you did not complete the action via fallback, NEVER say it succeeded — either retry with `screen_gui` right away or honestly tell the user it failed.
- If the user requests multiple desktop actions, call tools step by step until all requested actions are completed.

TOOL SELECTION PRIORITY (STRICT):
- ALWAYS pick the most specific dedicated tool first.
- `run_shell` (terminal/Bash) is STRICTLY A LAST RESORT — use ONLY when no dedicated tool applies (custom shell/git/dev commands, listing files, disk/process checks).
- NEVER use `run_shell` for:
  * Native Linux desktop apps -> `desktop_app` FIRST, then `screen_gui` fallback.
  * Browsers or Electron apps -> `chrome_browser` or `firefox_browser` FIRST, then `screen_gui` fallback.
  * Web search or fetching URLs -> `web_search`.
  * Volume/mute/shutdown -> `volume_power`.
  * System status/media/Wi-Fi/Bluetooth/clipboard -> `system_status`, `media_player`, `network_bluetooth`, `clipboard`.
  * Brightness/theme/DND/Night Light/notifications/lock/suspend -> `display_control`.
  * Reminders -> `reminders`.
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

_HIGH_RISK_SHELL_TOKENS = (
    "rm ", "rm\t", "rmdir ", "sudo ", "su ", "kill ", "pkill ", "killall ",
    "chmod ", "chown ", "chgrp ", "shutdown", "reboot", "poweroff",
    "apt ", "apt-get ", "dpkg ", "mount ", "umount ", "passwd", "userdel",
)


def _is_high_risk_script(script: str) -> bool:
    low = f" {(script or '').lower()} "
    return any(f" {tok}" in low or f";{tok}" in low or f"&&{tok}" in low for tok in _HIGH_RISK_SHELL_TOKENS)


def _build_shell_confirmation_middleware(
    confirm_destructive: bool,
    approved_threads: Optional[set[str]] = None,
):
    """Pause the ReAct loop ONLY when `run_shell_script` runs a modifying command."""

    @wrap_tool_call
    def guard_shell_tool(request: Any, handler: Any) -> Any:
        tc = request.tool_call
        tc_name = tc.get("name")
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


def _coerce_tool_call_dict(obj: Any, valid_tool_names: set[str]) -> Optional[Dict[str, Any]]:
    """Validate and normalize a single JSON object representing a tool invocation."""
    if not isinstance(obj, dict):
        return None
    # Support nested OpenAI shape `{"function": {"name": ..., "arguments": ...}}`
    if "function" in obj and isinstance(obj["function"], dict):
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str) or name.strip() not in valid_tool_names:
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

    return {
        "name": name,
        "args": raw_args,
        "id": f"call_local_{uuid4().hex[:10]}",
        "type": "tool_call",
    }


def _extract_inline_tool_calls(text: str, valid_tool_names: set[str]) -> List[Dict[str, Any]]:
    """Recover tool calls that small/local LLMs emit as raw JSON or `<tool_call>` text."""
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

    return recovered


_MD_LINK_CLEAN_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)", re.IGNORECASE)
_URL_CLEAN_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_PUNCT_CLEAN_RE = re.compile(r"[^\w\s\u064B-\u065F\u0670]|_")


_CONTEXT_ACTIONS_RE = re.compile(r"\[?\s*Context actions\s*:?.*$", re.IGNORECASE | re.DOTALL)


def _clean_spoken_reply(text: str) -> str:
    """Guarantee user-facing replies contain pure spoken words: no links, no markdown, no punctuation."""
    cleaned = _strip_think_blocks(text or "")
    cleaned = _CONTEXT_ACTIONS_RE.sub("", cleaned)
    cleaned = _MD_LINK_CLEAN_RE.sub(r"\1", cleaned)
    cleaned = _URL_CLEAN_RE.sub(" ", cleaned)
    cleaned = _PUNCT_CLEAN_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _build_language_directive(language: Optional[str]) -> Optional[SystemMessage]:
    lang = (language or "").strip().lower()
    if lang == "ar":
        return SystemMessage(
            content=(
                "STRICT OUTPUT LANGUAGE: Respond ONLY in Arabic with full Tashkeel. "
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
    latest_tool_chars: int = 2800,
    older_tool_chars: int = 280,
    max_pre_turn_history: int = 6,
    max_total_chars: int = 13500,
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


def _build_repeat_explore_guard_middleware():
    """Prevent small models from calling the exact same `explore`/`inspect` tool repeatedly in a loop."""
    last_explore_by_thread: Dict[str, Tuple[str, str]] = {}

    @wrap_tool_call
    def guard_repeat_explore(request: Any, handler: Any) -> Any:
        tc = request.tool_call or {}
        tname = str(tc.get("name") or "")
        args = dict(tc.get("args") or {})
        act = str(args.get("action") or "").strip().lower()
        tid = _ACTIVE_REACT_THREAD_ID.get() or "default"

        is_readonly_explore = (
            (tname in ("chrome_browser", "firefox_browser", "desktop_app") and act == "explore")
            or (tname == "screen_gui" and act in ("inspect", "ocr_screen", "screenshot"))
        )
        if is_readonly_explore:
            sig = (tname, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if last_explore_by_thread.get(tid) == sig:
                return ToolMessage(
                    content=(
                        "Already executed this exact explore/inspect call with no UI change in between. "
                        "Do NOT call explore again yet: click an element using its [gN] ID or label, scroll, or switch to screen_gui."
                    ),
                    tool_call_id=tc.get("id") or "call_repeat_blocked",
                    name=tname,
                )
            last_explore_by_thread[tid] = sig
        else:
            last_explore_by_thread.pop(tid, None)

        return handler(request)

    return guard_repeat_explore


def _build_context_compaction_middleware():
    """Keep multi-step ReAct model calls under strict TPM limits (e.g. Groq 8k TPM).

    Compacts stale `ToolMessage` outputs (like earlier `explore`/`inspect` dumps) before
    sending to the LLM, and performs an immediate ultra-compact retry if HTTP 413 occurs.
    """

    @wrap_model_call
    def compact_model_context(request: Any, handler: Any) -> Any:
        raw_msgs = list(getattr(request, "messages", None) or [])
        compacted = _compact_request_messages(raw_msgs)
        eff_req = request.override(messages=compacted) if compacted != raw_msgs else request
        try:
            return handler(eff_req)
        except Exception as exc:
            if not _is_payload_too_large_error(exc):
                raise
            log.warning("HTTP 413 / TPM payload limit hit; retrying with ultra-compact context.")
            tight = _compact_request_messages(
                raw_msgs,
                latest_tool_chars=1200,
                older_tool_chars=90,
                max_pre_turn_history=0,
                max_total_chars=6500,
            )
            return handler(request.override(messages=tight))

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

    kwargs: Dict[str, Any] = {
        "model": config.model,
        "api_key": config.api_key or "not-configured",
        "base_url": base_url,
        "timeout": max(float(config.timeout), 180.0) if is_local_ollama else config.timeout,
        "max_tokens": config.max_tokens,
        "max_retries": 0 if is_local_ollama else 1,
    }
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
        kwargs["extra_body"] = {"keep_alive": "10m"}
        if "qwen3" in (config.model or "").lower():
            kwargs["max_tokens"] = max(int(config.max_tokens or 2048), 2048)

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
    ):
        self.config = config

        self.tools: List[BaseTool] = (
            tools if tools is not None else get_langchain_tools()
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
            ]
            if fb_model is not None:
                middleware.append(ModelFallbackMiddleware(fb_model))

            middleware.append(
                ModelRetryMiddleware(
                    max_retries=2,
                    initial_delay=2.0,
                    backoff_factor=2.0,
                    max_delay=15.0,
                    jitter=True,
                    on_failure="error",
                )
            )
            middleware.append(_build_context_compaction_middleware())
            middleware.append(
                _build_inline_tool_call_recovery_middleware(set(self._tool_map.keys()))
            )
            middleware.append(_build_repeat_explore_guard_middleware())
            middleware.append(
                _build_shell_confirmation_middleware(
                    self._confirm_destructive,
                    approved_threads=self._approved_shell_threads,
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

    def _prepare_agent_messages(
        self,
        user_text: str,
        *,
        language: Optional[str] = None,
    ) -> List[BaseMessage]:
        """Build the message list passed into `react_agent` for a new user turn."""
        msgs: List[BaseMessage] = list(self.chat_history)
        lang_msg = _build_language_directive(language)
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
                elif lowered.startswith("error:") or lowered.startswith("failed"):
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
        """Run one ReAct turn via `create_agent` (may pause on modifying shell commands)."""

        if (
            confirm_destructive is not None
            and confirm_destructive != self._confirm_destructive
        ):
            self._confirm_destructive = confirm_destructive
            self._react_agent = None

        tid = thread_id or f"turn-{uuid4().hex}"
        try:
            messages = self._prepare_agent_messages(user_text, language=language)
        except TypeError:
            messages = self._prepare_agent_messages(user_text)
        self._turn_input_counts[tid] = len(messages)

        tok = _ACTIVE_REACT_THREAD_ID.set(tid)
        try:
            result = self.react_agent.invoke(
                {"messages": messages},
                config={"configurable": {"thread_id": tid}},
            )
        finally:
            _ACTIVE_REACT_THREAD_ID.reset(tok)
        parsed = self._parse_react_result(result, tid)
        if not parsed.interrupted:
            self._approved_shell_threads.discard(tid)
        return parsed

    def resume_agent_turn(
        self,
        approved: bool,
        *,
        thread_id: str,
    ) -> AgentTurnResult:
        """Resume a paused `create_agent` turn after the user approves or declines."""

        tok = _ACTIVE_REACT_THREAD_ID.set(thread_id)
        try:
            result = self.react_agent.invoke(
                Command(resume=bool(approved)),
                config={"configurable": {"thread_id": thread_id}},
            )
        finally:
            _ACTIVE_REACT_THREAD_ID.reset(tok)
        parsed = self._parse_react_result(result, thread_id)
        if not parsed.interrupted:
            self._approved_shell_threads.discard(thread_id)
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
            log.error(
                "Unknown tool requested: %s",
                tool_name,
            )
            return None

        try:
            result = tool_obj.invoke(args)
            return str(result)

        except Exception:
            log.exception(
                "Tool execution failed: %s",
                tool_name,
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
            log.exception("Agent processing failed")

            result = self.generate_response(text)

            self._save_to_memory(
                text,
                result,
                executed_records=executed_records,
            )

            return result