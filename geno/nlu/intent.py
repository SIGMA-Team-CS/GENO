"""Intent type and destructive-action risk table."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet

# Intents that change state or close apps and therefore need a yes/no confirmation
# when GENO_CONFIRM_DESTRUCTIVE=true.
CONFIRM_INTENTS: FrozenSet[str] = frozenset({
    "app.close",
    "volume.mute",
    "volume.unmute",
    "volume.set",
    "media.stop",
    "media.next",
    "media.previous",
    "display.brightness_set",
    "system.lock",
    "system.suspend",
    "system.shutdown",
    "system.reboot",
    "system.clipboard_write",
})

class IntentParseError(ValueError):
    """Raised when the LLM response cannot be parsed into a valid Intent."""


# Known intent names the controller will dispatch. Anything else is "unknown".
ALLOWED_INTENTS: FrozenSet[str] = frozenset({
    "app.open",
    "app.close",
    "volume.get",
    "volume.set",
    "volume.up",
    "volume.down",
    "volume.mute",
    "volume.unmute",
    "media.play",
    "media.pause",
    "media.play_pause",
    "media.next",
    "media.previous",
    "media.stop",
    "display.brightness_get",
    "display.brightness_set",
    "display.brightness_up",
    "display.brightness_down",
    "display.screenshot",
    "system.notify",
    "system.clipboard_read",
    "system.clipboard_write",
    "system.lock",
    "system.suspend",
    "system.shutdown",
    "system.reboot",
    "system.time",
    "unknown",
})


@dataclass(frozen=True)
class Intent:
    name: str
    entities: Dict[str, Any]
    confidence: float
    raw_text: str
    requires_confirmation: bool

    @classmethod
    def unknown(cls, raw_text: str) -> "Intent":
        return cls(
            name="unknown",
            entities={},
            confidence=0.0,
            raw_text=raw_text,
            requires_confirmation=False,
        )


def needs_confirmation(intent_name: str) -> bool:
    return intent_name in CONFIRM_INTENTS
