"""Intent type and destructive-action risk table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet


# Actions requiring explicit user confirmation.
CONFIRM_INTENTS: FrozenSet[str] = frozenset({
    "app.close",
})


# All supported intent names.
ALLOWED_INTENTS: FrozenSet[str] = frozenset({
    "app.open",
    "app.close",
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


def needs_confirmation(intent_name: str) -> bool:
    """Check whether an intent requires user confirmation."""

    return intent_name in CONFIRM_INTENTS