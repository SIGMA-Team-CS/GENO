"""GenoController: LLM-driven command controller."""

from __future__ import annotations

import json
import logging
import os
import re
from enum import Enum
from typing import Any, Callable, Optional

from config import Config
from nlu.intent import Intent
from nlu.parser import LLMIntentParser
from safety.confirmation import (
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

        # Support multiple intents in one request (legacy path).
        self.current_intents: list[Intent] = []

        # Pending ReAct (`create_agent`) confirmation state.
        self._pending_thread_id: Optional[str] = None
        self._pending_interrupt: Optional[dict[str, Any]] = None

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
            log.warning("Failed to record turn into agent memory", exc_info=True)

    def _resolve_active_language(self, text: str, *, is_typed: bool = False) -> str:
        """Resolve active reply language.

        - For typed text commands (`is_typed=True`), follow the actual script the user typed
          (e.g. typing English replies in English even if voice STT is set to Arabic), falling
          back to `stt_language` only when the text has no clear Arabic/Latin script.
        - For voice commands, honor explicit `stt_language` ('ar'|'en') from Settings when set,
          otherwise auto-detect from the transcript.
        """
        if is_typed:
            has_ar = bool(re.search(r"[\u0621-\u064A\u0671-\u06D3]", text or ""))
            has_en = bool(re.search(r"[A-Za-z]", text or ""))
            if has_ar or has_en:
                return self.confirm.detect_language(text)
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            pref_lang = (UserPreferenceManager.get_value("stt_language", "auto") or "auto").strip().lower()
            if pref_lang in ("ar", "en"):
                return pref_lang
        except Exception:
            pass
        return self.confirm.detect_language(text)

    def handle_text(self, text: str, *, is_typed: bool = False) -> None:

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
        self.current_language = self._resolve_active_language(text, is_typed=is_typed)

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

    def _uses_react_agent(self) -> bool:
        """Return True when the configured agent supports `create_agent` ReAct turns."""
        return (
            self.agent is not None
            and callable(getattr(self.agent, "invoke_agent_turn", None))
            and callable(getattr(self.agent, "resume_agent_turn", None))
        )

    def _handle_react_turn(self, user_prompt: str, turn: Any) -> None:
        """Handle either a confirmation pause or completion from a `create_agent` turn."""

        if getattr(turn, "interrupted", False):
            payload = getattr(turn, "interrupt_payload", None) or {}
            self.state = State.CONFIRMING
            self._pending_thread_id = str(getattr(turn, "thread_id", "") or "")
            self._pending_interrupt = payload

            tool_name_int = str(payload.get("tool") or "").strip().lower()
            kind_int = str(payload.get("kind") or "").strip().lower()
            action_int = str(payload.get("action") or "").strip().lower()
            target_path = str(payload.get("path") or "").strip()
            script = payload.get("script") or payload.get("value") or ""
            reason = payload.get("reason") or "modifying system state"

            is_ar = (self.current_language or "ar").lower().startswith("ar")
            if kind_int == "mcp" or tool_name_int.startswith("mcp__"):
                server_name = str(payload.get("server_name") or payload.get("server_id") or "external app").strip()
                remote_tool = str(payload.get("remote_tool") or tool_name_int).strip()
                friendly_action = remote_tool.replace("_", " ").replace("-", " ").strip() or "this action"
                question = (
                    f"هَلْ أَنْتَ مُتَأَكِّدٌ أَنَّكَ تُرِيدُ تَنْفِيذَ {friendly_action} عَلَى {server_name}؟ قُلْ نَعَمْ لِلتَّأْكِيدِ أَوْ لَا لِلْإِلْغَاءِ"
                    if is_ar
                    else f"Are you sure you want to run {friendly_action} on {server_name}? Say yes to confirm or no to cancel."
                )
                log.info("awaiting confirmation for external MCP action: %s on %s", remote_tool, server_name)
            elif tool_name_int in ("file_manager", "file_search") and action_int == "delete":
                short_name = os.path.basename(target_path.rstrip("/\\")) or target_path or "this item"
                question = (
                    f"هَلْ أَنْتَ مُتَأَكِّدٌ أَنَّكَ تُرِيدُ نَقْلَ {short_name} إِلَى سَلَّةِ الْمَحْذُوفَاتِ؟ قُلْ نَعَمْ لِلتَّأْكِيدِ أَوْ لَا لِلْإِلْغَاءِ"
                    if is_ar
                    else f"Are you sure you want to move {short_name} to Trash? Say yes to confirm or no to cancel."
                )
                log.info("awaiting confirmation for file_manager delete (move to Trash): %s", target_path)
            elif tool_name_int == "system_power" and action_int in ("shutdown", "reboot", "suspend", "logout"):
                power_labels_ar = {
                    "shutdown": "إِيقَافَ تَشْغِيلِ الْجِهَازِ",
                    "reboot": "إِعَادَةَ تَشْغِيلِ الْجِهَازِ",
                    "suspend": "وَضْعَ الْجِهَازِ فِي وَضْعِ السُّكُونِ",
                    "logout": "تَسْجِيلَ الْخُرُوجِ مِنَ الْجَلْسَةِ",
                }
                power_labels_en = {
                    "shutdown": "shut down the computer",
                    "reboot": "restart the computer",
                    "suspend": "put the computer to sleep",
                    "logout": "log out of your session",
                }
                question = (
                    f"هَلْ أَنْتَ مُتَأَكِّدٌ أَنَّكَ تُرِيدُ {power_labels_ar[action_int]}؟ قُلْ نَعَمْ لِلتَّأْكِيدِ أَوْ لَا لِلْإِلْغَاءِ"
                    if is_ar
                    else f"Are you sure you want to {power_labels_en[action_int]}? Say yes to confirm or no to cancel."
                )
                log.info("awaiting confirmation for system_power(%s)", action_int)
            else:
                question = self._llm_response(
                    tool_name="confirmation",
                    tool_result=(
                        f"The assistant wants to run a shell command: {script} "
                        f"(Reason: {reason}). "
                        "Ask the user briefly in plain language whether they want to run it. "
                        "Do not execute anything yet."
                    ),
                )
                if not (question or "").strip():
                    question = (
                        "هَلْ أَنْتَ مُتَأَكِّدٌ أَنَّكَ تُرِيدُ تَنْفِيذَ هَذَا الْأَمْرِ؟ قُلْ نَعَمْ لِلتَّأْكِيدِ أَوْ لَا لِلْإِلْغَاءِ"
                        if is_ar
                        else "Are you sure you want to run this command? Say yes to confirm or no to cancel."
                    )
                log.info("awaiting confirmation for shell command: %s", script)

            self.on_result(
                None,
                awaiting_confirmation=True,
                message=question,
            )
            return

        executed_records = list(getattr(turn, "executed_records", None) or [])
        final_text = str(getattr(turn, "text", "") or "").strip()

        if not final_text:
            final_text = self._llm_response(
                tool_name="agent_actions",
                tool_result=json.dumps(executed_records, ensure_ascii=False)
                if executed_records
                else "The request was processed.",
            )

        for idx, rec in enumerate(executed_records, start=1):
            tname = rec.get("tool", "?")
            tstatus = rec.get("status", "?")
            sub = rec.get("subagent") or ""
            sub_tag = f" [{sub}]" if sub else ""
            targs = rec.get("arguments") or {}
            brief_args = ", ".join(f"{k}={str(v)[:32]!r}" for k, v in list(targs.items())[:3])
            brief_res = str(rec.get("result") or "").replace("\n", " ")[:120]
            log.info("Tool %d/%d%s: %s(%s) [%s] -> %s", idx, len(executed_records), sub_tag, tname, brief_args, tstatus, brief_res)

        log.info(
            "ReAct turn completed (%d tool call(s))",
            len(executed_records),
        )

        # Persist to SQLite BEFORE invoking on_result so GUI History reloads
        # triggered by on_result/turn_completed always see the committed row.
        self._record_turn(
            user_prompt,
            final_text,
            executed_records=executed_records,
        )

        self.on_result(
            None,
            result=executed_records,
            message=final_text,
        )
        self._reset()

    def _emit_ai_error(self, user_prompt: str, error_code: str, error_message: str) -> None:
        """Report a mode-aware configuration/auth/model error directly (without calling broken LLM)."""
        log.warning("AI error [%s]: %s", error_code, error_message)
        try:
            self.on_result(
                None,
                message=error_message,
                cancelled=True,
                error_code=error_code,
            )
        except TypeError:
            self.on_result(
                None,
                message=error_message,
                cancelled=True,
            )
        self._reset()

    def _execute_command(self) -> None:
        if not self.command_text:
            return

        user_prompt = self.command_text

        # Pre-flight check: detect missing API key / unconfigured subscription / missing local model
        # BEFORE calling the LLM so the user immediately hears + sees a tailored message.
        try:
            from llm_providers import classify_llm_error, diagnose_llm_preflight

            preflight = diagnose_llm_preflight(
                self.config.llm,
                language=self.current_language,
            )
            if preflight is not None:
                err_code, err_msg = preflight
                self._emit_ai_error(user_prompt, err_code, err_msg)
                return
        except Exception:
            classify_llm_error = None  # type: ignore[assignment]

        # Preferred path: LangChain v1 `create_agent` ReAct loop with smart confirmation.
        if self._uses_react_agent():
            try:
                try:
                    turn = self.agent.invoke_agent_turn(
                        user_prompt,
                        confirm_destructive=self.config.agent.confirm_destructive,
                        language=self.current_language,
                    )
                except TypeError:
                    turn = self.agent.invoke_agent_turn(
                        user_prompt,
                        confirm_destructive=self.config.agent.confirm_destructive,
                    )
            except Exception as exc:
                if type(exc).__name__ == "TurnCancelledError":
                    log.info("ReAct turn cancelled cleanly by user.")
                    self._reset()
                    return
                log.exception("ReAct agent execution failed")
                if classify_llm_error is not None:
                    err_code, err_msg = classify_llm_error(
                        exc,
                        self.config.llm,
                        language=self.current_language,
                    )
                    self._emit_ai_error(user_prompt, err_code, err_msg)
                    return
                response = self._llm_response(
                    tool_name="agent",
                    tool_result="ERROR: The assistant encountered a temporary error while processing the request.",
                )
                self._record_turn(user_prompt, response)
                self.on_result(None, message=response)
                self._reset()
                return

            self._handle_react_turn(user_prompt, turn)
            return

        try:
            parsed = self.parser.parse(self.command_text)

        except Exception as exc:
            log.exception("intent parsing failed")
            if classify_llm_error is not None:
                err_code, err_msg = classify_llm_error(
                    exc,
                    self.config.llm,
                    language=self.current_language,
                )
                self._emit_ai_error(user_prompt, err_code, err_msg)
                return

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

        # ReAct (`create_agent`) confirmation resume path.
        if self._pending_thread_id:
            user_prompt = self.command_text or text
            decision = self.confirm.interpret(text)
            thread_id = self._pending_thread_id

            if decision == ConfirmationResult.YES:
                self._pending_thread_id = None
                self._pending_interrupt = None
                self.state = State.IDLE
                try:
                    turn = self.agent.resume_agent_turn(
                        True,
                        thread_id=thread_id,
                    )
                except Exception as exc:
                    if type(exc).__name__ == "TurnCancelledError":
                        log.info("Approved ReAct turn cancelled cleanly by user.")
                        self._reset()
                        return
                    log.exception("Failed to resume ReAct turn after approval")
                    response = self._llm_response(
                        tool_name="confirmation",
                        tool_result="ERROR: Failed to execute the approved command.",
                    )
                    self.on_result(None, message=response)
                    self._record_turn(user_prompt, response)
                    self._reset()
                    return

                self._handle_react_turn(user_prompt, turn)
                return

            if decision == ConfirmationResult.NO:
                self._pending_thread_id = None
                self._pending_interrupt = None
                self.state = State.IDLE
                executed_records: list[dict[str, Any]] = []
                response = ""
                try:
                    turn = self.agent.resume_agent_turn(
                        False,
                        thread_id=thread_id,
                    )
                    response = str(getattr(turn, "text", "") or "").strip()
                    executed_records = list(getattr(turn, "executed_records", None) or [])
                except Exception as exc:
                    if type(exc).__name__ == "TurnCancelledError":
                        log.info("Cancelled ReAct turn aborted cleanly by user.")
                        self._reset()
                        return
                    log.exception("Failed to resume ReAct turn after cancellation")

                if not response:
                    response = self._llm_response(
                        tool_name="confirmation",
                        tool_result="The user declined the command. Nothing was executed.",
                    )

                self._record_turn(
                    user_prompt,
                    response,
                    executed_records=executed_records,
                )
                self.on_result(
                    None,
                    cancelled=True,
                    message=response,
                )
                log.info("user cancelled the pending shell command")
                self._reset()
                return

            pending = self._pending_interrupt or {}
            is_ar = (self.current_language or "ar").lower().startswith("ar")
            tool_name_p = str(pending.get("tool") or "").strip().lower()
            kind_p = str(pending.get("kind") or "").strip().lower()
            action_p = str(pending.get("action") or "").strip().lower()

            if kind_p == "mcp" or tool_name_p.startswith("mcp__"):
                srv_name = str(pending.get("server_name") or pending.get("server_id") or "external app").strip()
                rem_action = str(pending.get("remote_tool") or tool_name_p).replace("_", " ").replace("-", " ").strip()
                response = (
                    f"لَمْ أَفْهَمْ رَدَّكَ. هَلْ تُرِيدُ تَنْفِيذَ {rem_action} عَلَى {srv_name}؟ قُلْ نَعَمْ أَوْ لَا"
                    if is_ar
                    else f"I didn't catch that. Should I run {rem_action} on {srv_name}? Please say yes or no."
                )
            elif tool_name_p in ("file_manager", "file_search") and action_p == "delete":
                target_path = str(pending.get("path") or "").strip()
                short_name = os.path.basename(target_path.rstrip("/\\")) or target_path or "this item"
                response = (
                    f"لَمْ أَفْهَمْ رَدَّكَ. هَلْ تُرِيدُ نَقْلَ {short_name} إِلَى سَلَّةِ الْمَحْذُوفَاتِ؟ قُلْ نَعَمْ أَوْ لَا"
                    if is_ar
                    else f"I didn't catch that. Should I move {short_name} to Trash? Please say yes or no."
                )
            elif tool_name_p == "system_power" and action_p in ("shutdown", "reboot", "suspend", "logout"):
                power_labels_ar = {
                    "shutdown": "إِيقَافَ تَشْغِيلِ الْجِهَازِ",
                    "reboot": "إِعَادَةَ تَشْغِيلِ الْجِهَازِ",
                    "suspend": "وَضْعَ الْجِهَازِ فِي وَضْعِ السُّكُونِ",
                    "logout": "تَسْجِيلَ الْخُرُوجِ مِنَ الْجَلْسَةِ",
                }
                power_labels_en = {
                    "shutdown": "shut down the computer",
                    "reboot": "restart the computer",
                    "suspend": "put the computer to sleep",
                    "logout": "log out of your session",
                }
                response = (
                    f"لَمْ أَفْهَمْ رَدَّكَ. هَلْ تُرِيدُ {power_labels_ar[action_p]}؟ قُلْ نَعَمْ أَوْ لَا"
                    if is_ar
                    else f"I didn't catch that. Should I {power_labels_en[action_p]}? Please say yes or no."
                )
            else:
                response = (
                    "لَمْ أَفْهَمْ رَدَّكَ. هَلْ تُرِيدُ تَنْفِيذَ الْأَمْرِ؟ قُلْ نَعَمْ أَوْ لَا"
                    if is_ar
                    else "I didn't catch that. Should I proceed with the command? Please say yes or no."
                )
            self.on_result(
                None,
                awaiting_confirmation=True,
                message=response,
            )
            return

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

            pending = self._pending_interrupt or {}
            if str(pending.get("kind") or "").lower() == "mcp":
                srv_name = str(pending.get("server_name") or "external app")
                rem_action = str(pending.get("remote_tool") or "action").replace("_", " ")
                pending_desc = f"Pending external action '{rem_action}' on {srv_name}."
            else:
                pending_desc = f"Pending shell command: {pending.get('script', '')}."
            response = self._llm_response(
                tool_name="confirmation",
                tool_result=(
                    f"{pending_desc} "
                    f"The user replied '{text}', which was unclear. "
                    "Briefly ask them to answer yes or no to proceed. "
                    "Do not execute any action or invent new details."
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
        self._pending_thread_id = None
        self._pending_interrupt = None