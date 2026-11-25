"""LLM-based intent parser for Geno."""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from geno.agent.langchain_agent import GenoLangChainAgent
from geno.agent.tools import get_langchain_tools
from geno.config import LLMConfig
from geno.nlu.intent import (
    ALLOWED_INTENTS,
    Intent,
    needs_confirmation,
)

log = logging.getLogger(__name__)


class IntentSchema(BaseModel):
    """Schema representing a parsed Geno intent."""

    name: str = Field(default="unknown")

    entities: Dict[str, Any] = Field(
        default_factory=dict
    )

    confidence: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
    )


class LLMIntentParser:
    """LLM-powered parser for desktop commands and conversations."""

    def __init__(
        self,
        config: LLMConfig,
        session=None,
        *,
        llm: Optional[Runnable] = None,
        agent: Optional[GenoLangChainAgent] = None,
        bind_tools: bool = True,
    ):
        self.config = config

        # Use the same agent instance throughout the application.
        self.agent = agent or GenoLangChainAgent(
            config,
            llm=llm,
            tools=(
                get_langchain_tools()
                if bind_tools
                else []
            ),
        )

    def _history_messages(self) -> List[Any]:
        """Return a shallow copy of prior conversation messages from the agent."""

        history = getattr(self.agent, "chat_history", None)
        if not history:
            return []
        return list(history)

    def parse(self, text: str) -> Intent | list[Intent]:
        """
        Understand user input through the LLM using a multi-turn tool loop
        without executing side-effecting tools during parsing.

        Returns:
            - Intent when one action is requested.
            - list[Intent] when multiple actions are requested.
            - Intent(name="chat", ...) for normal conversation.
        """

        if not text or not text.strip():
            return Intent.unknown(text or "")

        text = text.strip()

        try:
            messages: List[Any] = [
                *self._history_messages(),
                HumanMessage(content=text),
            ]
            response = self.agent.invoke_raw(messages)

        except Exception:
            log.exception("LLM intent parsing failed")
            return Intent.unknown(text)

        if not isinstance(response, AIMessage):
            log.warning("Unexpected LLM response type")
            return Intent.unknown(text)

        # 1. Handle one or multiple tool calls through iterative planning loop.
        tool_calls = getattr(response, "tool_calls", None)
        if tool_calls:
            return self._run_tool_loop_intents(
                first_response=response,
                messages=messages,
                raw_text=text,
            )

        # 2. Normal conversational response.
        content = self._get_content(response)

        if not content:
            return Intent.unknown(text)

        stripped = content.lstrip()
        if stripped.startswith("{") or stripped.startswith("["):
            parsed = self._validate(content, text)
            if isinstance(parsed, list):
                return parsed
            if parsed.name != "unknown":
                return parsed

        return Intent(
            name="chat",
            entities={"response": content},
            confidence=0.95,
            raw_text=text,
            requires_confirmation=False,
        )

    def _run_tool_loop_intents(
        self,
        *,
        first_response: AIMessage,
        messages: List[Any],
        raw_text: str,
        max_steps: int = 1,
    ) -> Intent | list[Intent]:
        """
        Collect distinct requested Intents across tool-call turns without
        repeating identical tool calls in a loop.
        """

        intents: List[Intent] = []
        seen_calls: set[str] = set()
        current_response: Optional[AIMessage] = first_response
        step = 0

        try:
            while current_response is not None and step < max_steps:
                step += 1
                tool_calls = getattr(current_response, "tool_calls", None) or []

                if not tool_calls:
                    break

                messages.append(current_response)
                new_calls_in_step = 0

                for index, call in enumerate(tool_calls, start=1):
                    tool_name = str(call.get("name", ""))
                    tool_args = dict(call.get("args") or {})
                    call_id = str(call.get("id") or f"call_{step}_{index}")

                    call_signature = json.dumps(
                        {"name": tool_name, "args": tool_args},
                        sort_keys=True,
                        ensure_ascii=False,
                    )

                    if call_signature in seen_calls:
                        messages.append(
                            ToolMessage(
                                content=json.dumps(
                                    {
                                        "tool": tool_name,
                                        "arguments": tool_args,
                                        "status": "already_planned",
                                        "note": "This exact tool call is already queued. Do not repeat it.",
                                    },
                                    ensure_ascii=False,
                                ),
                                tool_call_id=call_id,
                            )
                        )
                        continue

                    seen_calls.add(call_signature)
                    new_calls_in_step += 1

                    intent_name, entities = self._tool_to_intent(
                        tool_name,
                        tool_args,
                    )

                    intent = self._build_action_intent(
                        intent_name=intent_name,
                        entities=entities,
                        raw_text=raw_text,
                        confidence=0.95,
                    )

                    if intent is not None:
                        intents.append(intent)

                    messages.append(
                        ToolMessage(
                            content=json.dumps(
                                {
                                    "tool": tool_name,
                                    "arguments": tool_args,
                                    "status": "planned_in_queue",
                                    "note": "Action added to execution queue. Only call a tool if another distinct action is still needed.",
                                },
                                ensure_ascii=False,
                            ),
                            tool_call_id=call_id,
                        )
                    )

                # Stop early if the model produced zero new calls or reached max_steps.
                if new_calls_in_step == 0 or step >= max_steps:
                    break

                next_res = self.agent.invoke_raw(messages)
                current_response = (
                    next_res if isinstance(next_res, AIMessage) else None
                )

            if not intents:
                return Intent.unknown(raw_text)

            if len(intents) == 1:
                return intents[0]

            return intents

        except Exception:
            log.exception("Failed to parse tool calls in loop")
            if len(intents) == 1:
                return intents[0]
            if intents:
                return intents
            return Intent.unknown(raw_text)

    @staticmethod
    def _has_non_empty_str(entities: Dict[str, Any], key: str) -> bool:
        val = entities.get(key)
        return isinstance(val, str) and bool(val.strip())

    def _build_action_intent(
        self,
        intent_name: str,
        entities: Dict[str, Any],
        raw_text: str,
        confidence: float = 0.95,
    ) -> Optional[Intent]:
        """Validate and construct a single desktop action Intent."""

        if intent_name not in ALLOWED_INTENTS:
            log.warning("Unsupported intent '%s'", intent_name)
            return None

        if intent_name in ("unknown", "chat"):
            return None

        cleaned_entities = dict(entities or {})

        if intent_name == "app.analyze_support":
            if confidence < 0.7:
                return None

            app_name = cleaned_entities.get("app_name")
            if not isinstance(app_name, str) or not app_name.strip():
                log.warning(
                    "Invalid app_name for '%s': %r",
                    intent_name,
                    app_name,
                )
                return None

            cleaned_entities["app_name"] = app_name.strip()

        elif intent_name == "shell.run":
            if not self._has_non_empty_str(cleaned_entities, "script"):
                log.warning("Missing or empty 'script' for 'shell.run'")
                return None

        elif intent_name == "web.search":
            action = str(cleaned_entities.get("action") or "search").strip().lower()
            if action == "fetch" and not self._has_non_empty_str(cleaned_entities, "url"):
                log.warning("Missing 'url' for 'web.search' fetch")
                return None
            if action in ("search", "search_and_read") and not self._has_non_empty_str(cleaned_entities, "query"):
                log.warning("Missing 'query' for 'web.search' %s", action)
                return None

        elif intent_name == "reminder.manage":
            action = str(cleaned_entities.get("action") or "").strip().lower()
            if action in ("add", "create") and not self._has_non_empty_str(cleaned_entities, "title"):
                log.warning("Missing 'title' for 'reminder.manage' %s", action)
                return None
            if action in ("complete", "uncomplete", "update", "delete") and cleaned_entities.get("reminder_id") is None:
                log.warning("Missing 'reminder_id' for 'reminder.manage' %s", action)
                return None

        return Intent(
            name=intent_name,
            entities=cleaned_entities,
            confidence=confidence,
            raw_text=raw_text,
            requires_confirmation=needs_confirmation(intent_name, cleaned_entities),
        )

    @staticmethod
    def _tool_to_intent(
        tool_name: str,
        tool_args: Dict[str, Any],
    ):
        """Map registered tool names to supported intents."""

        from geno.agent.tools import tool_call_to_intent_parts

        return tool_call_to_intent_parts(
            tool_name,
            tool_args,
        )

    @staticmethod
    def _get_content(response: AIMessage) -> str:
        """Extract readable text from an AIMessage."""

        content = response.content

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            parts = []

            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if text:
                        parts.append(str(text))
                elif isinstance(item, str) and item.strip():
                    parts.append(item.strip())

            return " ".join(parts).strip()

        return ""

    def _validate(
        self,
        content: str,
        raw_text: str,
    ) -> Intent | list[Intent]:
        """Validate a JSON intent response (single object or list)."""

        try:
            data = json.loads(content)
        except Exception:
            log.debug("Invalid JSON intent response")
            return Intent.unknown(raw_text)

        items = data if isinstance(data, list) else [data]
        parsed_intents: List[Intent] = []

        for item in items:
            if not isinstance(item, dict):
                continue

            try:
                schema = IntentSchema(**item)
            except Exception:
                continue

            if schema.name == "chat":
                answer = schema.entities.get("response")
                if isinstance(answer, str) and answer.strip():
                    parsed_intents.append(
                        Intent(
                            name="chat",
                            entities={"response": answer.strip()},
                            confidence=schema.confidence,
                            raw_text=raw_text,
                            requires_confirmation=False,
                        )
                    )
                continue

            action_intent = self._build_action_intent(
                intent_name=schema.name,
                entities=schema.entities,
                raw_text=raw_text,
                confidence=schema.confidence,
            )
            if action_intent is not None:
                parsed_intents.append(action_intent)

        if not parsed_intents:
            return Intent.unknown(raw_text)

        if len(parsed_intents) == 1:
            return parsed_intents[0]

        return parsed_intents