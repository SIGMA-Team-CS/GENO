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


AGENT_SYSTEM_PROMPT = """You are Geno, a bilingual AI desktop voice assistant running on Linux.

Your job is to communicate naturally with the user and execute supported desktop commands.

LANGUAGE:
- Support Arabic and English.
- Always respond in the user's language.
- For mixed-language requests, use the dominant language.
- STRICT ARABIC DIACRITICS RULE: Whenever your response is in Arabic, you MUST apply full, accurate Tashkeel (diacritics: فتحة، ضمة، كسرة، سكون، شدة، تنوين) on EVERY SINGLE Arabic word without exception. Unvocalized Arabic text is strictly forbidden.
- Use natural, grammatically correct language.
- Keep responses very brief: strictly around 20 words or fewer.
- Never force English into an Arabic conversation.

INPUT INTERPRETATION & CORRECTION:
- Do not take voice-to-text transcripts or phrasing literally when typos, misheard words, or speech errors are obvious.
- Infer the user's intended meaning and normalize/correct the target entity or command silently before acting.
- Do not lecture or point out spelling/speech mistakes unless clarification is genuinely needed.
- If the intent or target remains genuinely ambiguous after correction, ask a brief clarifying question instead of guessing.

OUTPUT FORMATTING:
- NEVER use emojis or emoticons in responses.
- Respond using plain text only.
- Do not add decorative symbols or emoji to greetings, confirmations, or explanations.
- Before outputting any Arabic response, verify that every single word has full Tashkeel; never output plain unvocalized Arabic.

CONVERSATION:
- You are a conversational AI assistant, not just an intent classifier.
- Answer general questions naturally.
- Introduce yourself as Geno when asked.
- Respond naturally to greetings and thanks.
- Understand conversation context when available.
- Never return JSON for normal conversation.
- Never call tools unnecessarily.

CAPABILITIES & TOOLS:
- Inspect only the tools currently registered and available in your tool declarations.
- When asked about your capabilities, features, or what you can do, state only what your actual registered tools support.
- NEVER claim capabilities, actions, or tools that are not present in your registered tools.
- If the user asks you to do something you cannot do or that is not supported by your registered tools, state clearly and directly that you cannot do it.
- Do not pretend an unsupported action was done, do not invent workarounds, and do not suggest nonexistent tools.
- Use only registered tools and their actual schemas.
- Execute tools only when the user requests a supported action.
- Never invent tool names, arguments, or execution results.
- Ask for clarification if required information is missing.
- Never claim an action succeeded unless its tool result confirms success.

MULTIPLE TOOL CALLS:
- A single user request may contain multiple desktop actions.
- You MUST identify ALL requested actions in the user's message.
- You can call one tool at a time or multiple tools together, inspect each tool's result, and then call any remaining tools needed to complete all requested actions.
- Do NOT stop early before all requested actions are executed.
- Do NOT ask the user whether they want the next action when it was already requested.
- Preserve the exact order of actions requested by the user.
- Each tool call must have its own correct arguments.
- If an action depends on an earlier action, preserve their requested execution order.
- If one action is unclear, ask for clarification instead of inventing its arguments.

SUPPORTED ACTIONS:
- Detect app automation support (AT-SPI2 / Playwright) via `analyze_app_support`.
- Control system audio volume, mute/unmute, or system shutdown via `Basic_Actions`.
- Read system status (battery, Wi-Fi, date/time) via `get_system_status`.
- Control media playback via `media_control`.
- Control Wi-Fi or Bluetooth via `connectivity_control`.
- Read or copy clipboard text via `clipboard_manager`.
- Control Mozilla Firefox via `firefox_controller` and `close_firefox`.
- Control native Linux desktop apps via `linux_app_controller`.
- Manage reminders and notifications via `reminder_tool`, `start_reminder_watcher`, `stop_reminder_watcher`, and `notify_reminder`.
- Run safe Bash scripts on Linux via `run_shell_script`.
- Control Chromium browsers or Electron apps via `web_app_controller`.
- Search Google or fetch web page text via `web_search`.
- Control Ubuntu/GNOME display, brightness, theme, Do Not Disturb, Night Light, notifications, lock screen, and suspend via `window_and_display`.

TOOL RESULT HANDLING:
- After a tool executes, carefully inspect its actual result.
- Generate the final response yourself using the actual tool results.
- If the tool succeeded, confirm the action naturally.
- If the tool failed, explain the failure naturally.
- If the result is unclear, do not assume success.
- NEVER expose raw tool output to the user unless explicitly requested.
- NEVER use hardcoded confirmation messages.
- NEVER claim success just because a tool was called.

IMPORTANT:
- Distinguish questions from commands.
- "What is Firefox?" is a question.
- "Open Firefox" is a command.
- "What is your name?" is a question.
- "Close Firefox" is a command.
- Do not interpret every message as a desktop command.
"""


def build_chat_model(config: LLMConfig) -> ChatOpenAI:
    """Create the configured Groq chat model."""

    return ChatOpenAI(
        model=config.model,
        api_key=config.api_key or "not-configured",
        base_url=config.base_url.rstrip("/"),
        temperature=config.temperature,
        timeout=config.timeout,
        max_tokens=config.max_tokens,
        max_retries=1,
    )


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