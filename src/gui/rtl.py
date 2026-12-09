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


_LTR_ALNUM = r"A-Za-z0-9\u0660-\u0669\u06F0-\u06F9"
# Allow punctuation/separators only *inside* an LTR run (e.g. `1,000.50`, `2026-12-09`, URLs),
# never trailing/leading punctuation so `,` or `-` after a word/number is not flipped to the wrong side.
_LTR_RUN_RE = re.compile(
    rf"[{_LTR_ALNUM}](?:[{_LTR_ALNUM}._:/+,\u066B\u066C-]*[{_LTR_ALNUM}])?"
)


def _visual_rtl_line(reshaped_line: str) -> str:
    """Convert a reshaped logical RTL line to visual LTR order, preserving Latin and digit runs."""
    # Reverse the entire line first (with mirrored brackets), then un-reverse contiguous LTR runs
    # (including Western 0-9, Arabic-Indic ٠-٩, and Persian ۰-۹ numbers so 41/٤١ never flips to 14/١٤).
    rev = reshaped_line[::-1].translate(_MIRROR_PAIRS)
    return _LTR_RUN_RE.sub(lambda m: m.group(0)[::-1], rev)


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


def install_linux_entry_bindings(root) -> None:
    """Fix Linux/X11 Tk Entry ergonomics globally across all tk.Entry & CTkEntry widgets.

    1. `<<Paste>>` deletes any active selection BEFORE inserting clipboard text
       (Linux Tk's default `tk::EntryPaste` appends without deleting selected text!).
    2. `Ctrl+A` selects all text instead of moving cursor to line start.
    3. Arabic keyboard layout `Ctrl+A/C/V/X` (`Arabic_sheen/hamzaonyeh/ra/hamza`) work natively.
    """
    import tkinter as tk

    def _entry_paste_replace(event):
        w = event.widget
        # Widgets that manage their own Arabic/placeholder paste handle it directly
        if getattr(w, "_geno_custom_paste", False):
            return None
        try:
            clip = w.clipboard_get()
        except tk.TclError:
            return "break"
        clip = clip.replace("\r\n", "").replace("\n", "").replace("\r", "")
        try:
            if w.selection_present():
                w.delete("sel.first", "sel.last")
        except tk.TclError:
            pass
        try:
            w.insert("insert", clip)
            if hasattr(w, "see"):
                w.see("insert")
            elif hasattr(w, "xview"):
                w.xview("insert")
        except tk.TclError:
            return "break"
        # Notify listeners (e.g. Settings Save-button sync) after paste completes
        try:
            w.after_idle(lambda widget=w: widget.event_generate("<<GenoAfterPaste>>") if widget.winfo_exists() else None)
        except Exception:
            pass
        return "break"

    def _entry_select_all(event):
        w = event.widget
        try:
            w.selection_range(0, "end")
            w.icursor("end")
        except tk.TclError:
            pass
        return "break"

    def _entry_arabic_ctrl(event):
        ks = getattr(event, "keysym", "")
        w = event.widget
        if ks == "Arabic_sheen":       # Ctrl+A on Arabic keyboard
            return _entry_select_all(event)
        if ks == "Arabic_ra":          # Ctrl+V on Arabic keyboard
            w.event_generate("<<Paste>>")
            return "break"
        if ks == "Arabic_hamzaonyeh":  # Ctrl+C on Arabic keyboard
            w.event_generate("<<Copy>>")
            return "break"
        if ks == "Arabic_hamza":       # Ctrl+X on Arabic keyboard
            w.event_generate("<<Cut>>")
            return "break"
        return None

    for cls in ("Entry", "TEntry"):
        root.bind_class(cls, "<<Paste>>", _entry_paste_replace)
        root.bind_class(cls, "<Control-a>", _entry_select_all)
        root.bind_class(cls, "<Control-A>", _entry_select_all)
        root.bind_class(cls, "<Control-KeyPress>", _entry_arabic_ctrl, add="+")

    _patch_ctk_scrollable_frame_scroll()


def _patch_ctk_scrollable_frame_scroll() -> None:
    """Fix CustomTkinter bug where scrolling over popups/destroyed widgets passes a raw `str` Tcl path."""
    try:
        import tkinter as tk
        from customtkinter.windows.widgets.ctk_scrollable_frame import CTkScrollableFrame

        if getattr(CTkScrollableFrame, "_geno_str_scroll_patched", False):
            return
        orig = CTkScrollableFrame._check_if_valid_scroll

        def _safe_check_if_valid_scroll(self, widget):
            if widget is None:
                return False
            if isinstance(widget, str):
                try:
                    widget = self.nametowidget(widget)
                except Exception:
                    return False
            if not hasattr(widget, "master"):
                return False
            try:
                return orig(self, widget)
            except (AttributeError, tk.TclError):
                return False

        CTkScrollableFrame._check_if_valid_scroll = _safe_check_if_valid_scroll
        CTkScrollableFrame._geno_str_scroll_patched = True
    except Exception:
        pass

    # Fix CustomTkinter bug on icon-only CTkButton(text=""): `_text_label` is None,
    # causing `focus()` / `focus_set()` / `focus_force()` to raise AttributeError on click.
    try:
        import tkinter as tk
        from customtkinter.windows.widgets.ctk_button import CTkButton

        if getattr(CTkButton, "_geno_focus_patched", False):
            return

        def _make_safe_btn_focus(method_name: str):
            def _safe_focus(self):
                target = getattr(self, "_text_label", None) or getattr(self, "_image_label", None) or getattr(self, "_canvas", None)
                if target is not None:
                    try:
                        return getattr(target, method_name)()
                    except (AttributeError, tk.TclError):
                        return None
                try:
                    return getattr(super(CTkButton, self), method_name)()
                except (AttributeError, tk.TclError):
                    return None

            return _safe_focus

        for _m in ("focus", "focus_set", "focus_force"):
            setattr(CTkButton, _m, _make_safe_btn_focus(_m))
        CTkButton._geno_focus_patched = True
    except Exception:
        pass


class ArabicAwareEntryMixin:
    """Mixin for single-line `tk.Entry` widgets so Arabic displays shaped & RTL on Linux Tk 8.6.

    - For pure Latin/digit input (or password fields), standard `tk.Entry` editing is untouched.
    - When any Arabic character is typed or pasted in a non-password field, the widget stores the
      real logical Unicode string in `self._logical_text` and renders `fix_arabic(...)` right-aligned.
    - `get_logical_value()` ALWAYS returns the real logical Unicode string (never visual forms).
    """

    _geno_custom_paste = True
    _IGNORED_KEYSYMS = frozenset({
        "Tab", "ISO_Left_Tab", "Shift_L", "Shift_R", "Control_L", "Control_R",
        "Alt_L", "Alt_R", "Super_L", "Super_R", "Meta_L", "Meta_R",
        "Caps_Lock", "Num_Lock", "ISO_Next_Group", "ISO_Prev_Group",
        "Mode_switch", "Escape", "Return", "KP_Enter",
    })

    def _init_arabic_entry(self, *, is_password: bool = False) -> None:
        self._ar_is_password = bool(is_password)
        self._logical_text: str = ""
        self._ar_mode: bool = False
        self.bind("<KeyPress>", self._ar_on_key_press, add="+")
        self.bind("<KeyRelease>", self._ar_on_key_release, add="+")
        self.bind("<<Paste>>", self._ar_on_paste)
        self.bind("<<Copy>>", self._ar_on_copy)
        self.bind("<<Cut>>", self._ar_on_cut)

    def _ar_is_placeholder(self) -> bool:
        return bool(getattr(self, "showing_placeholder", False))

    def _ar_clear_placeholder_if_needed(self) -> None:
        if self._ar_is_placeholder():
            self.showing_placeholder = False
            self.delete(0, "end")
            fg = getattr(self, "_ar_active_fg", None)
            if fg:
                self.configure(fg=fg)
            if self._ar_is_password:
                self.configure(show="•")
            else:
                self.configure(show="")

    def _ar_render_visual(self) -> None:
        """Render `self._logical_text` visually in the Entry (shaped RTL when Arabic is present)."""
        if not self._logical_text:
            self._ar_mode = False
            self.configure(justify="left")
            self.delete(0, "end")
            return

        if not self._ar_is_password and has_arabic(self._logical_text):
            self._ar_mode = True
            self.configure(justify="right")
            visual = fix_arabic(self._logical_text)
            self.delete(0, "end")
            self.insert(0, visual)
            # In visual RTL order, the latest typed Arabic character sits on the left edge (index 0)
            self.icursor(0)
        else:
            self._ar_mode = False
            self.configure(justify="left")
            self.delete(0, "end")
            self.insert(0, self._logical_text)
            self.icursor("end")

    def _ar_on_key_press(self, event):
        ks = getattr(event, "keysym", "")
        state = getattr(event, "state", 0)
        ctrl_or_alt = bool(state & 0x0004) or bool(state & 0x0008)

        if ks in self._IGNORED_KEYSYMS or ctrl_or_alt:
            return None

        ch = getattr(event, "char", "") or ""
        is_printable = bool(ch) and (ord(ch) >= 32) and ch != "\x7f"

        # Handle placeholder clearing only on real editing keys (never on Alt+Shift layout switch!)
        if self._ar_is_placeholder():
            if is_printable or ks in ("BackSpace", "Delete"):
                self._ar_clear_placeholder_if_needed()
                if ks in ("BackSpace", "Delete"):
                    return "break"
            else:
                return None

        if self._ar_is_password:
            return None

        # Entering or staying in Arabic RTL mode
        if self._ar_mode or (is_printable and has_arabic(ch)):
            if not self._ar_mode:
                # Sync any existing pure-Latin text typed before switching to Arabic
                self._logical_text = self.get()

            try:
                has_sel = self.selection_present()
            except Exception:
                has_sel = False

            if ks in ("BackSpace", "Delete"):
                if has_sel:
                    self._logical_text = ""
                elif self._logical_text:
                    self._logical_text = self._logical_text[:-1]
                self._ar_render_visual()
                return "break"

            if ks in ("Left", "Right", "Home", "End"):
                return "break"

            if is_printable:
                if has_sel:
                    self._logical_text = ch
                else:
                    self._logical_text += ch
                self._ar_render_visual()
                return "break"

        return None

    def _ar_on_key_release(self, _event=None):
        if self._ar_is_placeholder():
            return
        if not self._ar_mode and not self._ar_is_password:
            self._logical_text = self.get()

    def _ar_on_paste(self, _event=None):
        import tkinter as tk

        try:
            clip = self.clipboard_get()
        except tk.TclError:
            return "break"
        clip = clip.replace("\r\n", "").replace("\n", "").replace("\r", "")
        if not clip:
            return "break"

        self._ar_clear_placeholder_if_needed()

        if self._ar_is_password:
            try:
                if self.selection_present():
                    self.delete("sel.first", "sel.last")
            except tk.TclError:
                pass
            self.insert("insert", clip)
            self.see("insert")
            return "break"

        if self._ar_mode or has_arabic(clip):
            if not self._ar_mode:
                self._logical_text = self.get()
            try:
                if self.selection_present():
                    self._logical_text = clip
                else:
                    self._logical_text += clip
            except tk.TclError:
                self._logical_text += clip
            self._ar_render_visual()
            return "break"

        # Pure LTR paste: delete selection first, then insert
        try:
            if self.selection_present():
                self.delete("sel.first", "sel.last")
        except tk.TclError:
            pass
        self.insert("insert", clip)
        self.see("insert")
        self._logical_text = self.get()
        return "break"

    def _ar_on_copy(self, _event=None):
        if self._ar_mode:
            try:
                self.clipboard_clear()
                self.clipboard_append(self._logical_text)
            except Exception:
                pass
            return "break"
        return None

    def _ar_on_cut(self, _event=None):
        if self._ar_mode:
            try:
                self.clipboard_clear()
                self.clipboard_append(self._logical_text)
            except Exception:
                pass
            self._logical_text = ""
            self._ar_render_visual()
            return "break"
        return None

    def get_logical_value(self) -> str:
        if self._ar_is_placeholder():
            return ""
        if self._ar_mode and not self._ar_is_password:
            return self._logical_text.strip()
        return self.get().strip()
