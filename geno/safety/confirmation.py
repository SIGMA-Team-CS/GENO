from __future__ import annotations

from enum import Enum
import re
from typing import Optional


class ConfirmationResult(str, Enum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class ConfirmationHandler:

    YES_WORDS = {
        "yes", "yeah", "yep", "sure",
        "confirm", "ok", "okay",
        "نعم", "ايوه", "أيوه",
        "موافق", "نفذ", "نفّذ", "تمام"
    }

    NO_WORDS = {
        "no", "nope", "cancel",
        "stop", "abort",
        "لا", "لأ", "الغاء", "إلغاء",
        "الغي", "إلغي", "مش موافق"
    }

    @staticmethod
    def _normalize(text: Optional[str]) -> str:
        if not text or not isinstance(text, str):
            return ""
        cleaned = text.strip().lower()
        cleaned = re.sub(r"[إأآا]", "ا", cleaned)
        cleaned = re.sub(r"[.!?؟،,]+$", "", cleaned).strip()
        return cleaned

    def interpret(self, text: str) -> ConfirmationResult:
        normalized = self._normalize(text)
        if not normalized:
            return ConfirmationResult.UNKNOWN

        if normalized in self.YES_WORDS:
            return ConfirmationResult.YES

        if normalized in self.NO_WORDS:
            return ConfirmationResult.NO

        return ConfirmationResult.UNKNOWN

    def detect_language(self, text: str) -> str:
        if text and any("\u0600" <= char <= "\u06FF" for char in text):
            return "ar"

        return "en"