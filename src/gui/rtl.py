"""Arabic shaping & BiDi RTL display helper for Linux Tkinter / CustomTkinter.

Standard Tcl/Tk 8.6 on Linux (Xft) does not perform Arabic contextual shaping
or BiDi ordering, causing Arabic text to appear backwards with disconnected
letters. This module reshapes Arabic characters into Unicode Presentation
Forms-B (including Lam-Alef ligatures) and converts lines to visual RTL order,
wrapping multi-line text *before* visual reversal so wrapped lines stay in
natural top-to-bottom reading order.

If `arabic_reshaper` and `python-bidi` are installed, they are used
automatically; otherwise the built-in pure-Python shaper handles it with zero
extra dependencies.
"""

from __future__ import annotations

import re
import textwrap
from typing import Optional

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

# (isolated, final, initial, medial) — None means the letter does NOT connect to the next letter
_FORMS: dict[str, tuple[str, str, Optional[str], Optional[str]]] = {
    "\u0621": ("\uFE80", "\uFE80", None, None),        # ء
    "\u0622": ("\uFE81", "\uFE82", None, None),        # آ
    "\u0623": ("\uFE83", "\uFE84", None, None),        # أ
    "\u0624": ("\uFE85", "\uFE86", None, None),        # ؤ
    "\u0625": ("\uFE87", "\uFE88", None, None),        # إ
    "\u0626": ("\uFE89", "\uFE8A", "\uFE8B", "\uFE8C"),  # ئ
    "\u0627": ("\uFE8D", "\uFE8E", None, None),        # ا
    "\u0628": ("\uFE8F", "\uFE90", "\uFE91", "\uFE92"),  # ب
    "\u0629": ("\uFE93", "\uFE94", None, None),        # ة
    "\u062A": ("\uFE95", "\uFE96", "\uFE97", "\uFE98"),  # ت
    "\u062B": ("\uFE99", "\uFE9A", "\uFE9B", "\uFE9C"),  # ث
    "\u062C": ("\uFE9D", "\uFE9E", "\uFE9F", "\uFEA0"),  # ج
    "\u062D": ("\uFEA1", "\uFEA2", "\uFEA3", "\uFEA4"),  # ح
    "\u062E": ("\uFEA5", "\uFEA6", "\uFEA7", "\uFEA8"),  # خ
    "\u062F": ("\uFEA9", "\uFEAA", None, None),        # د
    "\u0630": ("\uFEAB", "\uFEAC", None, None),        # ذ
    "\u0631": ("\uFEAD", "\uFEAE", None, None),        # ر
    "\u0632": ("\uFEAF", "\uFEB0", None, None),        # ز
    "\u0633": ("\uFEB1", "\uFEB2", "\uFEB3", "\uFEB4"),  # س
    "\u0634": ("\uFEB5", "\uFEB6", "\uFEB7", "\uFEB8"),  # ش
    "\u0635": ("\uFEB9", "\uFEBA", "\uFEBB", "\uFEBC"),  # ص
    "\u0636": ("\uFEBD", "\uFEBE", "\uFEBF", "\uFEC0"),  # ض
    "\u0637": ("\uFEC1", "\uFEC2", "\uFEC3", "\uFEC4"),  # ط
    "\u0638": ("\uFEC5", "\uFEC6", "\uFEC7", "\uFEC8"),  # ظ
    "\u0639": ("\uFEC9", "\uFECA", "\uFECB", "\uFECC"),  # ع
    "\u063A": ("\uFECD", "\uFECE", "\uFECF", "\uFED0"),  # غ
    "\u0640": ("\u0640", "\u0640", "\u0640", "\u0640"),  # ـ tatweel
    "\u0641": ("\uFED1", "\uFED2", "\uFED3", "\uFED4"),  # ف
    "\u0642": ("\uFED5", "\uFED6", "\uFED7", "\uFED8"),  # ق
    "\u0643": ("\uFED9", "\uFEDA", "\uFEDB", "\uFEDC"),  # ك
    "\u0644": ("\uFEDD", "\uFEDE", "\uFEDF", "\uFEE0"),  # ل
    "\u0645": ("\uFEE1", "\uFEE2", "\uFEE3", "\uFEE4"),  # م
    "\u0646": ("\uFEE5", "\uFEE6", "\uFEE7", "\uFEE8"),  # ن
    "\u0647": ("\uFEE9", "\uFEEA", "\uFEEB", "\uFEEC"),  # ه
    "\u0648": ("\uFEED", "\uFEEE", None, None),        # و
    "\u0649": ("\uFEEF", "\uFEF0", None, None),        # ى
    "\u064A": ("\uFEF1", "\uFEF2", "\uFEF3", "\uFEF4"),  # ي
}

# Lam + Alef ligatures: (isolated, final)
_LAM_ALEF: dict[str, tuple[str, str]] = {
    "\u0622": ("\uFEF5", "\uFEF6"),  # لآ
    "\u0623": ("\uFEF7", "\uFEF8"),  # لأ
    "\u0625": ("\uFEF9", "\uFEFA"),  # لإ
    "\u0627": ("\uFEFB", "\uFEFC"),  # لا
}

_MIRROR_PAIRS = str.maketrans("()[]{}<>«»", ")(][}{><»«")


def has_arabic(text: str) -> bool:
    return bool(text and _ARABIC_RE.search(text))


def _can_connect_next(ch: str) -> bool:
    forms = _FORMS.get(ch)
    return bool(forms and forms[2] is not None)


def _reshape_arabic_pure(text: str) -> str:
    # Strip combining diacritics for crisp Linux Tk/Xft rendering (avoids broken floating boxes)
    clean = _TASHKEEL_RE.sub("", text)
    out: list[str] = []
    n = len(clean)
    i = 0

    while i < n:
        ch = clean[i]
        if ch not in _FORMS:
            out.append(ch)
            i += 1
            continue

        prev_connects = i > 0 and _can_connect_next(clean[i - 1])

        # Handle Lam + Alef ligatures
        if ch == "\u0644" and i + 1 < n and clean[i + 1] in _LAM_ALEF:
            lig = _LAM_ALEF[clean[i + 1]]
            out.append(lig[1] if prev_connects else lig[0])
            i += 2
            continue

        next_in_arabic = i + 1 < n and clean[i + 1] in _FORMS
        forms = _FORMS[ch]
        can_next = forms[2] is not None and next_in_arabic

        if prev_connects and can_next and forms[3] is not None:
            out.append(forms[3])
        elif prev_connects:
            out.append(forms[1])
        elif can_next and forms[2] is not None:
            out.append(forms[2])
        else:
            out.append(forms[0])
        i += 1

    return "".join(out)


def _visual_rtl_line(reshaped_line: str) -> str:
    """Convert a reshaped logical RTL line to visual LTR order, preserving Latin/digit runs."""
    # Reverse the entire line first (with mirrored brackets), then un-reverse contiguous LTR runs
    rev = reshaped_line[::-1].translate(_MIRROR_PAIRS)
    return re.sub(r"[A-Za-z0-9][A-Za-z0-9._:/+-]*", lambda m: m.group(0)[::-1], rev)


def _shape_line(line: str) -> str:
    if not has_arabic(line):
        return line
    try:
        import arabic_reshaper  # type: ignore[import-not-found]
        from bidi.algorithm import get_display  # type: ignore[import-not-found]

        return get_display(arabic_reshaper.reshape(line))
    except ImportError:
        return _visual_rtl_line(_reshape_arabic_pure(line))


def fix_arabic(text: str, *, max_line_chars: Optional[int] = None) -> str:
    """Shape and reorder Arabic text for correct visual display in Linux Tkinter widgets."""
    if not text or not has_arabic(text):
        return text

    result_lines: list[str] = []
    for raw_line in text.splitlines():
        if max_line_chars and len(raw_line) > max_line_chars:
            wrapped = textwrap.wrap(
                raw_line,
                width=max_line_chars,
                break_long_words=False,
                break_on_hyphens=False,
            ) or [raw_line]
            for seg in wrapped:
                result_lines.append(_shape_line(seg))
        else:
            result_lines.append(_shape_line(raw_line))
    return "\n".join(result_lines)
