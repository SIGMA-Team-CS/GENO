"""GenoController: transcript-driven command controller."""

from __future__ import annotations

import logging
from enum import Enum
from typing import Callable, Optional

from geno.config import Config
from geno.nlu.intent import Intent
from geno.nlu.parser import LLMIntentParser
from geno.safety.confirmation import (
    ConfirmationHandler,
    ConfirmationResult,
)

log = logging.getLogger(__name__)

def start(path):
    print(path)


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
        language
    ):
        self.config = config
        self.parser = parser
        self.registry = registry
        self.on_result = on_result

        self.confirm = ConfirmationHandler()

        self.state = State.IDLE
        self.command_text = ""
        self.current_intent: Optional[Intent] = None
        self.current_language = language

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

        # Detect the user's language
        self.current_language = self.confirm.detect_language(text)

        self._execute_command()

    def _execute_command(self) -> None:
        if not self.command_text:
            return

        try:
            intent = self.parser.parse(self.command_text)

        except Exception:
            log.exception("intent parsing failed")
            self.on_result(
                None,
                message=self._message(
                    "حدث خطأ أثناء فهم الأمر.",
                    "An error occurred while understanding the command."
                )
            )
            self._reset()
            return

        self.current_intent = intent

        log.info(
            "intent: %s (%.2f) %s",
            intent.name,
            intent.confidence,
            intent.entities,
        )

        if intent.name == "unknown":
            self.on_result(
                intent,
                message=self._message(
                    "لم أتمكن من فهم الأمر.",
                    "I couldn't understand the command."
                )
            )
            self._reset()
            return

        if (
            self.config.agent.confirm_destructive
            and intent.requires_confirmation
        ):
            self.state = State.CONFIRMING

            question = self._message(
                "هل أنت متأكد أنك تريد تنفيذ الأمر؟",
                "Are you sure you want to proceed?"
            )

            self.on_result(
                intent,
                awaiting_confirmation=True,
                message=question,
            )

            log.info("awaiting confirmation: %s", question)
            return

        self._run_action(intent)

    def _handle_confirm(self, text: str) -> None:
        intent = self.current_intent

        if intent is None:
            self._reset()
            return

        decision = self.confirm.interpret(text)

        if decision == ConfirmationResult.YES:
            self._run_action(intent)

        elif decision == ConfirmationResult.NO:
            self.on_result(
                intent,
                cancelled=True,
                message=self._message(
                    "تم إلغاء العملية.",
                    "The operation has been cancelled."
                )
            )

            log.info("user cancelled %s", intent.name)
            self._reset()

        else:
            self.on_result(
                intent,
                awaiting_confirmation=True,
                message=self._message(
                    "من فضلك أجب بنعم أو لا.",
                    "Please answer yes or no."
                )
            )

    def _run_action(self, intent: Intent) -> None:
        handler = self.registry.get(intent.name)

        if handler is None:
            self.on_result(
                intent,
                result="no handler",
                message=self._message(
                    "عذرًا، لا يوجد إجراء لتنفيذ هذا الأمر.",
                    "Sorry, no handler is available for this command."
                )
            )
            self._reset()
            return

        try:
            result = handler(**intent.entities)

        except TypeError:
            log.exception("invalid parameters for %s", intent.name)

            self.on_result(
                intent,
                result="invalid parameters",
                message=self._message(
                    "بيانات الأمر غير صحيحة.",
                    "Invalid command parameters."
                )
            )
            self._reset()
            return

        except Exception:
            log.exception("execution failed: %s", intent.name)

            self.on_result(
                intent,
                result="execution failed",
                message=self._message(
                    "حدث خطأ أثناء تنفيذ الأمر.",
                    "An error occurred while executing the command."
                )
            )
            self._reset()
            return

        self.on_result(intent, result=result)
        self._reset()

    def _message(self, arabic: str, english: str) -> str:
        return arabic if self.current_language == "ar" else english

    def _reset(self) -> None:
        self.state = State.IDLE
        self.command_text = ""
        self.current_intent = None