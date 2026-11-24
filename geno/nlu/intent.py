"""Intent type and destructive-action risk table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet


# Actions requiring explicit user confirmation.
CONFIRM_INTENTS: FrozenSet[str] = frozenset({
    # "app.close",
    # "browser.firefox.close",
    # "system.basic_action",
    "shell.run",
    # "display.control",
})


# All supported intent names.
ALLOWED_INTENTS: FrozenSet[str] = frozenset({
    "app.open",
    "app.close",
    "app.analyze_support",
    "system.basic_action",
    "system.status",
    "media.control",
    "connectivity.control",
    "clipboard.manage",
    "browser.firefox",
    "browser.firefox.close",
    "desktop.linux_app",
    "reminder.manage",
    "reminder.watcher.start",
    "reminder.watcher.stop",
    "reminder.notify",
    "shell.run",
    "browser.web_app",
    "web.search",
    "display.control",
    "chat",
    "unknown",
})


class IntentParseError(ValueError):
    """Raised when an LLM response cannot be parsed into a valid Intent."""


@dataclass(frozen=True)
class Intent:
    """Represents a classified user request."""

    name: str
    entities: Dict[str, Any]
    confidence: float
    raw_text: str
    requires_confirmation: bool

    def __post_init__(self) -> None:
        if self.name not in ALLOWED_INTENTS:
            raise IntentParseError(
                f"Unsupported intent name: {self.name}"
            )

        if not 0.0 <= self.confidence <= 1.0:
            raise IntentParseError(
                f"Invalid confidence value: {self.confidence}"
            )

        if not isinstance(self.entities, dict):
            raise IntentParseError(
                "Intent entities must be a dictionary."
            )

    @classmethod
    def unknown(cls, raw_text: str) -> "Intent":
        """Create an unknown intent."""

        return cls(
            name="unknown",
            entities={},
            confidence=0.0,
            raw_text=raw_text,
            requires_confirmation=False,
        )


def needs_confirmation(intent_name: str, entities: Dict[str, Any] | None = None) -> bool:
    """Check whether an intent requires user confirmation."""

    if intent_name not in CONFIRM_INTENTS:
        return False

    data = entities or {}
    action = str(data.get("action") or data.get("action_type") or "").strip().lower()

    # Only confirm system.basic_action when shutting down the system.
    if intent_name == "system.basic_action":
        return action == "shut down"

    # Only confirm display.control when suspending the PC.
    if intent_name == "display.control":
        return action == "suspend"

    return True