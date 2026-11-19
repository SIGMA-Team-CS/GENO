"""Intent type and destructive-action risk table."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet

# Intents that close apps or power-state the system and therefore need a yes/no
# confirmation when GENO_CONFIRM_DESTRUCTIVE=true.
#---------------actions needed Confirm from user-----------------------------------
CONFIRM_INTENTS: FrozenSet[str] = frozenset({
    "app.close",
})
#-----------------------available action to ues--------------------------------------
# Known intent names the controller will dispatch. Anything else is "unknown".
ALLOWED_INTENTS: FrozenSet[str] = frozenset({
    "app.open",
    "app.close",
    "unknown",
})
#-------------------------------------------------------------------------------------------------------------
class IntentParseError(ValueError):
    """Raised when the LLM response cannot be parsed into a valid Intent."""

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
