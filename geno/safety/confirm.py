"""Voice/keyboard confirmation manager with timeout."""

from __future__ import annotations

from typing import Callable, Optional

YES_WORDS = frozenset({"yes", "yeah", "yep", "sure", "ok", "okay", "please", "go ahead", "confirm"})
NO_WORDS = frozenset({"no", "nope", "cancel", "stop", "abort", "never mind", "nevermind", "don't", "dont"})


class ConfirmationManager:
    def __init__(
        self,
        *,
        prompt: Callable[[str], Optional[str]],
        timeout: float = 8.0,
    ):
        """prompt(user_message) -> user reply text or None when it times out."""
        self.prompt = prompt
        self.timeout = timeout

    def interpret(self, text: Optional[str]) -> bool:
        if text is None:
            return False
        cleaned = " ".join(text.strip().lower().split())
        if not cleaned:
            return False
        # First word decides.
        head = cleaned.split()[0]
        if head in YES_WORDS or cleaned in YES_WORDS:
            return True
        if head in NO_WORDS or cleaned in NO_WORDS:
            return False
        return False

    def prompt_for(self, message: str) -> bool:
        reply = self.prompt(message)
        return self.interpret(reply)
