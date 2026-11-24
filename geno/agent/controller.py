"""GenoController: LLM-driven command controller."""

from __future__ import annotations

import json
import logging
from enum import Enum
from typing import Any, Callable, Optional

from geno.config import Config
from geno.nlu.intent import Intent
from geno.nlu.parser import LLMIntentParser
from geno.safety.confirmation import (
    ConfirmationHandler,
    ConfirmationResult,
)

log = logging.getLogger(__name__)


class State(str, Enum):
    IDLE = "idle"
    CONFIRMING = "confirming"


class GenoController:

    def __init__(
        self,
        config: Config,
        *,
        parser: LLMIntentParser,
        registry,
        on_result: Callable[..., None],
        language: str = "en",
        agent: Optional[Any] = None,
    ):
        self.config = config
        self.parser = parser
        self.registry = registry
        self.on_result = on_result

        # LangChain agent responsible for all user-facing responses and memory.
        self.agent = agent or getattr(parser, "agent", None)

        self.confirm = ConfirmationHandler()

        self.state = State.IDLE
        self.command_text = ""

        # Support multiple intents in one request.
        self.current_intents: list[Intent] = []

        self.current_language = language

    def _record_turn(
        self,
        user_text: str,
        assistant_text: str,
        executed_records: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        """Persist a completed turn into the agent's temporary memory if available."""

        if not user_text or not assistant_text or self.agent is None:
            return

        save_fn = getattr(self.agent, "_save_to_memory", None)
        if not callable(save_fn):
            return

        try:
            save_fn(
                user_text,
                assistant_text,
                executed_records=executed_records,
            )
        except TypeError:
            # Fallback if a custom/older agent only accepts (user_text, assistant_text)
            save_fn(user_text, assistant_text)
        except Exception:
            log.exception("Failed to record turn into agent memory")

    def handle_text(self, text: str) -> None:

        if not text:
            return

        text = text.strip()

        if not text:
            return

        log.info("command: %s", text)

        if self.state == State.CONFIRMING:
            self._handle_confirm(text)
            return

        self.command_text = text
        self.current_language = self.confirm.detect_language(text)

        self._execute_command()

    def _llm_response(
        self,
        *,
        tool_name: Optional[str] = None,
        tool_result: Optional[str] = None,
    ) -> str:
        """Generate every user-facing response through the LLM."""

        if self.agent is None:
            log.error(
                "No GenoLangChainAgent configured. "
                "The controller requires an agent for responses."
            )
            return ""

        try:
            response = self.agent.generate_response(
                self.command_text,
                tool_name=tool_name,
                tool_result=tool_result,
                language=self.current_language,
            )

            return response or ""

        except Exception:
            log.exception("LLM response generation failed")
            return ""

    def _execute_command(self) -> None:
        if not self.command_text:
            return

        user_prompt = self.command_text

        try:
            parsed = self.parser.parse(self.command_text)

        except Exception:
            log.exception("intent parsing failed")

            response = self._llm_response(
                tool_name="intent_parser",
                tool_result=(
                    "ERROR: Failed to understand the user's request."
                ),
            )

            self.on_result(None, message=response)
            self._record_turn(user_prompt, response)
            self._reset()
            return

        # Normalize single and multiple intents.
        if isinstance(parsed, list):
            intents = parsed
        elif parsed is None:
            intents = []
        else:
            intents = [parsed]

        if not intents:
            intents = [Intent.unknown(self.command_text)]

        self.current_intents = intents

        log.info(
            "parsed %d intent(s): %s",
            len(intents),
            [intent.name for intent in intents],
        )

        # Normal conversation (single chat intent).
        if len(intents) == 1 and intents[0].name == "chat":

            response = intents[0].entities.get("response", "")

            self.on_result(
                intents[0],
                message=response,
            )

            self._record_turn(user_prompt, response)
            self._reset()
            return

        # Reject unknown or unsupported requests.
        if any(intent.name == "unknown" for intent in intents):

            response = self._llm_response(
                tool_name="intent_parser",
                tool_result=(
                    "The request could not be mapped completely "
                    "to supported desktop actions."
                ),
            )

            self.on_result(
                intents[0] if len(intents) == 1 else intents,
                message=response,
            )

            self._record_turn(user_prompt, response)
            self._reset()
            return

        # Validate all non-chat handlers before executing anything.
        missing_handlers = [
            intent.name
            for intent in intents
            if intent.name != "chat" and self.registry.get(intent.name) is None
        ]

        if missing_handlers:

            response = self._llm_response(
                tool_name="intent_parser",
                tool_result=(
                    f"ERROR: Missing handlers: {missing_handlers}"
                ),
            )

            self.on_result(
                intents[0] if len(intents) == 1 else intents,
                message=response,
            )

            self._record_turn(user_prompt, response)
            self._reset()
            return

        # Ask once BEFORE execution if any action requires confirmation.
        requires_confirmation = any(
            intent.requires_confirmation
            for intent in intents
        )

        if (
            self.config.agent.confirm_destructive
            and requires_confirmation
        ):
            self.state = State.CONFIRMING

            actions = [
                f"{intent.name}: {intent.entities}"
                for intent in intents
            ]

            question = self._llm_response(
                tool_name="confirmation",
                tool_result=(
                    f"The requested actions are: {actions}. "
                    "Ask the user naturally whether they want "
                    "to execute all these actions. "
                    "Do not execute anything yet."
                ),
            )

            self.on_result(
                intents[0] if len(intents) == 1 else intents,
                awaiting_confirmation=True,
                message=question,
            )

            log.info(
                "awaiting confirmation for %d actions",
                len(intents),
            )
            return

        # Execute once if no confirmation is needed.
        self._run_actions(intents)

    def _handle_confirm(self, text: str) -> None:

        if not self.current_intents:
            self._reset()
            return

        user_prompt = self.command_text or text
        decision = self.confirm.interpret(text)

        if decision == ConfirmationResult.YES:

            # Copy and reset state before executing so actions run strictly once.
            intents_to_run = list(self.current_intents)
            self._reset()
            self.command_text = user_prompt
            self._run_actions(intents_to_run)
            self.command_text = ""

        elif decision == ConfirmationResult.NO:

            response = self._llm_response(
                tool_name="confirmation",
                tool_result=(
                    "The user declined all requested actions. "
                    "Nothing was executed."
                ),
            )

            self.on_result(
                self.current_intents[0]
                if len(self.current_intents) == 1
                else self.current_intents,
                cancelled=True,
                message=response,
            )

            self._record_turn(user_prompt, response)
            log.info("user cancelled the requested actions")
            self._reset()

        else:

            response = self._llm_response(
                tool_name="confirmation",
                tool_result=(
                    "The user's answer was unclear. "
                    "Ask them to answer yes or no. "
                    "Do not execute any action."
                ),
            )

            self.on_result(
                self.current_intents[0]
                if len(self.current_intents) == 1
                else self.current_intents,
                awaiting_confirmation=True,
                message=response,
            )

    def _run_actions(self, intents: list[Intent]) -> None:
        """Execute multiple actions sequentially, once each."""

        user_prompt = self.command_text
        results: list[dict[str, Any]] = []
        executed_records: list[dict[str, Any]] = []

        for index, intent in enumerate(intents, start=1):

            if intent.name == "chat":
                chat_reply = intent.entities.get("response", "")
                results.append({
                    "action": "chat",
                    "status": "success",
                    "result": chat_reply,
                })
                log.info(
                    "action %d/%d completed: chat",
                    index,
                    len(intents),
                )
                continue

            handler = self.registry.get(intent.name)

            if handler is None:
                err_entry = {
                    "action": intent.name,
                    "status": "failed",
                    "error": "No registered handler exists.",
                }
                results.append(err_entry)
                executed_records.append({
                    "tool": intent.name,
                    "arguments": intent.entities,
                    "status": "failed",
                })
                continue

            try:
                call_entities = dict(intent.entities)
                if intent.name == "shell.run" or (
                    intent.name == "display.control"
                    and str(call_entities.get("action", "")).strip().lower() == "suspend"
                ):
                    call_entities.setdefault("confirm", lambda _: True)

                result = handler(**call_entities)

                results.append({
                    "action": intent.name,
                    "status": "success",
                    "result": repr(result),
                })
                executed_records.append({
                    "tool": intent.name,
                    "arguments": intent.entities,
                    "status": "success",
                })

                log.info(
                    "action %d/%d completed: %s",
                    index,
                    len(intents),
                    intent.name,
                )

            except TypeError as exc:
                log.exception(
                    "invalid parameters for %s",
                    intent.name,
                )

                results.append({
                    "action": intent.name,
                    "status": "failed",
                    "error": f"Invalid parameters: {exc}",
                })
                executed_records.append({
                    "tool": intent.name,
                    "arguments": intent.entities,
                    "status": "failed",
                })

            except Exception as exc:
                log.exception(
                    "execution failed: %s",
                    intent.name,
                )

                results.append({
                    "action": intent.name,
                    "status": "failed",
                    "error": f"Execution failed: {exc}",
                })
                executed_records.append({
                    "tool": intent.name,
                    "arguments": intent.entities,
                    "status": "failed",
                })

        # Let the AI generate the final response for all actions.
        response = self._llm_response(
            tool_name="multiple_actions",
            tool_result=json.dumps(results, ensure_ascii=False),
        )

        callback_intent = (
            intents[0] if len(intents) == 1 else intents
        )

        self.on_result(
            callback_intent,
            result=results,
            message=response,
        )

        self._record_turn(
            user_prompt,
            response,
            executed_records=executed_records,
        )

    def _reset(self) -> None:
        self.state = State.IDLE
        self.command_text = ""
        self.current_intents = []