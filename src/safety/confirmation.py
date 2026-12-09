from __future__ import annotations

from enum import Enum
import re
from typing import Optional


ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")


def detect_script_language(text: str, *, default: Optional[str] = "en") -> Optional[str]:
    """Detect Arabic vs. English from real script letters (ignoring Arabic punctuation like `،`)."""
    clean = (text or "").strip()
    if not clean:
        return default
    ar_letters = len(ARABIC_LETTER_RE.findall(clean))
    en_letters = len(LATIN_LETTER_RE.findall(clean))
    if ar_letters == 0:
        return "en" if en_letters > 0 else default
    if en_letters == 0:
        return "ar"
    words = [w for w in re.split(r"\s+", clean) if w]
    ar_words = sum(1 for w in words if ARABIC_LETTER_RE.search(w))
    en_words = sum(1 for w in words if LATIN_LETTER_RE.search(w) and not ARABIC_LETTER_RE.search(w))
    first_is_ar = bool(words and ARABIC_LETTER_RE.search(words[0]))
    if first_is_ar or ar_words >= en_words:
        return "ar"
    return "en"


class ConfirmationResult(str, Enum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class ConfirmationHandler:

    YES_WORDS = {
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay",
        "confirm", "confirmed", "approve", "approved", "proceed", "go ahead", "do it",
        "نعم", "ايوه", "أيوه", "ايوا", "آيوه", "اه", "آه",
        "موافق", "نفذ", "نفذه", "تمام", "ماشي", "طيب", "حسنا", "اوكي", "اوك",
        "اعملها", "اعمله", "انشئه", "انشؤه", "كمل", "اكيد",
    }

    NO_WORDS = {
        "no", "nope", "nah", "cancel", "cancelled", "stop", "abort", "decline", "never mind", "dont", "don't",
        "لا", "لأ", "لآ", "لاء", "لاا", "لأه", "لأا", "لے",
        "الغاء", "الغي", "مش موافق", "بلاش", "توقف", "وقف", "ارفض", "لا شكرا", "مش عايز",
    }

    _DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
    _PUNCT_RE = re.compile(r"[^\w\s']")

    @classmethod
    def _normalize(cls, text: Optional[str]) -> str:
        if not text or not isinstance(text, str):
            return ""
        cleaned = text.strip().lower()
        cleaned = cls._DIACRITICS_RE.sub("", cleaned)
        cleaned = re.sub(r"[إأآا]", "ا", cleaned)
        cleaned = re.sub(r"[ى]", "ي", cleaned)
        cleaned = re.sub(r"[ة]", "ه", cleaned)
        cleaned = cls._PUNCT_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @classmethod
    def _normalized_sets(cls) -> tuple[set[str], set[str]]:
        return (
            {cls._normalize(w) for w in cls.YES_WORDS},
            {cls._normalize(w) for w in cls.NO_WORDS},
        )

    def interpret(self, text: str) -> ConfirmationResult:
        normalized = self._normalize(text)
        if not normalized:
            return ConfirmationResult.UNKNOWN

        yes_set, no_set = self._normalized_sets()

        if normalized in yes_set:
            return ConfirmationResult.YES
        if normalized in no_set:
            return ConfirmationResult.NO

        # Multi-word voice replies (e.g. "نعم، انسيو.", "أيوه اعمله", "yes please", "لا بلاش")
        tokens = normalized.split()
        first = tokens[0] if tokens else ""
        first_two = " ".join(tokens[:2]) if len(tokens) >= 2 else ""

        # Ambiguous phrases like "نعم ولا" / "yes or no" should remain UNKNOWN
        if any(t in {"ولا", "or"} for t in tokens) and len(tokens) <= 3:
            return ConfirmationResult.UNKNOWN

        has_yes = (first in yes_set) or (first_two in yes_set) or any(t in yes_set for t in tokens)
        has_no = (first in no_set) or (first_two in no_set) or any(t in no_set for t in tokens)

        # Prioritize explicit leading yes/no when clear; avoid ambiguity if both appear unless leading
        if (first in no_set or first_two in no_set) and not (first in yes_set):
            return ConfirmationResult.NO
        if (first in yes_set or first_two in yes_set) and not has_no:
            return ConfirmationResult.YES
        if has_no and not has_yes:
            return ConfirmationResult.NO
        if has_yes and not has_no:
            return ConfirmationResult.YES

        return ConfirmationResult.UNKNOWN

    _AR_LETTER_RE = ARABIC_LETTER_RE
    _LATIN_LETTER_RE = LATIN_LETTER_RE

    def detect_language(self, text: str) -> str:
        """Detect Arabic vs. English from real script letters (ignoring Arabic punctuation like `،`)."""
        return detect_script_language(text, default="en") or "en"