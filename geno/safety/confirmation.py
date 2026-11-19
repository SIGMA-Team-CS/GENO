from enum import Enum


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

    def interpret(self, text: str) -> ConfirmationResult:
        text = text.strip().lower()

        if text in self.YES_WORDS:
            return ConfirmationResult.YES

        if text in self.NO_WORDS:
            return ConfirmationResult.NO

        return ConfirmationResult.UNKNOWN
    
    def detect_language(self, text: str) -> str:
        if any('\u0600' <= char <= '\u06FF' for char in text):
            return "ar"

        return "en"