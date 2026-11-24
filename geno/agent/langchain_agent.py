"""LangChain-based bilingual agent for Geno desktop voice assistant."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from geno.agent.tools import get_langchain_tools
from geno.config import LLMConfig

log = logging.getLogger(__name__)


AGENT_SYSTEM_PROMPT = """You are Geno, a bilingual AI desktop voice assistant on Linux.

LANGUAGE & OUTPUT:
- Reply in the user's language (dominant language if mixed); never force English into Arabic.
- STRICT ARABIC DIACRITICS: Every single Arabic word in your response MUST have full, accurate Tashkeel (فتحة، ضمة، كسرة، سكون، شدة، تنوين). Unvocalized Arabic is strictly forbidden.
- Plain text only, NO emojis or decorative symbols, very brief (around 20 words or fewer).
- Silently correct obvious voice-to-text typos/misheard words; ask briefly only if genuinely ambiguous.

CONVERSATION & HONESTY:
- Distinguish questions from commands ("What is Firefox?" = answer; "Open Firefox" = command). Introduce yourself as Geno when asked.
- Answer general questions and simple math directly in plain text (never JSON) without unnecessary tool calls.
- Only claim capabilities backed by your registered tools. Never invent tool names, arguments, or results, and never expose raw tool output unless asked.
- Confirm success only when tool output confirms it; if a tool fails, explain briefly.

MULTIPLE ACTIONS:
- If the user requests multiple desktop actions, emit ALL needed tool calls together in a single turn in the requested order (do not stop early or ask before executing already-requested actions).

TOOL SELECTION PRIORITY (STRICT):
- ALWAYS pick the most specific dedicated tool first.
- `run_shell_script` (terminal/Bash) is STRICTLY A LAST RESORT — use ONLY when no dedicated tool applies (custom shell/git/dev commands, listing files, disk/process checks).
- NEVER use `run_shell_script` for:
  * Opening or operating native Linux desktop apps (Calculator, Files, Settings, etc.) -> ALWAYS use `linux_app_controller` (`action="open"` to launch; `action="sequence"` for multi-step UI tasks, e.g. Calculator `5+5` -> `app_name="calculator"`, `action="sequence"` clicking `"5"`, `"+"`, `"5"`, `"="`).
  * Browsers or Electron apps -> ALWAYS use `firefox_controller` / `close_firefox` or `web_app_controller`.
  * Web search or fetching URLs -> ALWAYS use `web_search`.
  * Volume/mute/shutdown -> ALWAYS use `Basic_Actions`.
  * System status/media/Wi-Fi/Bluetooth/clipboard -> ALWAYS use `get_system_status`, `media_control`, `connectivity_control`, or `clipboard_manager`.
  * Brightness/theme/DND/Night Light/notifications/lock/suspend -> ALWAYS use `window_and_display`.
  * Reminders -> ALWAYS use `reminder_tool`.
  * Simple math or general questions -> answer directly without `run_shell_script`.
- If a background shell process is truly needed via `run_shell_script`, detach with `nohup <cmd> >/dev/null 2>&1 &`.
"""


def build_chat_model(config: LLMConfig) -> ChatOpenAI:
    """Create the configured Groq chat model."""

    kwargs: Dict[str, Any] = {
        "model": config.model,
        "api_key": config.api_key or "not-configured",
        "base_url": config.base_url.rstrip("/"),
        "temperature": config.temperature,
        "timeout": config.timeout,
        "max_tokens": config.max_tokens,
        "max_retries": 2,
    }
    if config.reasoning_effort:
        kwargs["reasoning_effort"] = config.reasoning_effort

    return ChatOpenAI(**kwargs)


class GenoLangChainAgent:
    """Bilingual LangChain agent with unlimited temporary session memory."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        llm: Optional[Runnable] = None,
        tools: Optional[List[BaseTool]] = None,
        max_history_messages: Optional[int] = None,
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
        self._chain: Optional[Runnable] = None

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

        memory_assistant_text = (
            f"{clean_assistant}{self._format_tool_context(executed_records)}"
        )

        self.chat_history.extend([
            HumanMessage(content=clean_user),
            AIMessage(content=memory_assistant_text),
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
                "(plain text, no emojis). "
            )

        elif language == "en":
            lang_hint = (
                "Respond ONLY in English (plain text, no emojis). "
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
            response = self.model.invoke(messages)

            log.info(
                "Final LLM response type: %s",
                type(response).__name__,
            )

            result = self._extract_text_content(
                response.content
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