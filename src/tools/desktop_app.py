"""TOOL: linux_app_controller

Controls native Linux/Ubuntu desktop applications via AT-SPI2 (Dogtail).
If the target application is not open yet, it automatically calls
`analyze_app_support` to launch it and detect its exact AT-SPI2 name.

Recommended AI workflow:
    1. Call `action="explore"` on the target `app_name` FIRST to see the exact
       names and roles of visible UI elements (do not guess button labels).
    2. For a single step, use `click`, `double_click`, `right_click`, `type`,
       `read`, or `press_key` with the exact `element_name` from `explore`.
    3. For multi-step tasks (e.g. typing an equation, filling a form, opening
       a menu then clicking an item), prefer `action="sequence"` with `steps=[...]`
       so the whole workflow runs in ONE tool call on a single AT-SPI2 connection.
    4. Use `action="list_apps"` (with `app_name=""`) whenever you are unsure
       what applications are currently visible to AT-SPI2.
    5. For Electron/Chromium internal web content (e.g. Chrome tabs, VS Code webviews),
       use `web_app_controller` (Playwright); use this tool for native OS apps
       (Calculator, Files/Nautilus, Settings, Text Editor, GTK/Qt apps) and native
       window controls.

Supported actions:
    - list_apps    : List all applications currently visible to AT-SPI2.
                     (`app_name` can be empty `""`.)
    - explore      : List visible interactive UI elements inside `app_name`
                     formatted as `[role] name` (or `[role] name = 'live text'`).
    - click        : Click `element_name` (prioritizes clickable roles and
                     uses AT-SPI2 logical actions first for Wayland reliability).
    - double_click : Double-click `element_name`.
    - right_click  : Right-click `element_name` (context menu).
    - type         : Enter `text_data` into `element_name` (uses EditableText
                     first, then falls back to keyboard typing).
    - read         : Read the live text/value of `element_name` (e.g. calculator
                     result, text field contents, label text).
    - press_key    : Focus the application's window and send a key/shortcut via
                     `text_data` (Dogtail format: `"<Control>c"`, `"<Control>s"`,
                     `"<Alt>F4"`, `"Return"`, `"Escape"`).
    - sequence     : Execute a list of steps in order on `app_name` using `steps`.
                     Each step is a dict, e.g.:
                       {"action": "click", "element_name": "1"}
                       {"action": "type", "element_name": "Search", "text_data": "hello"}
                       {"action": "press_key", "text_data": "Return"}
                       {"action": "wait", "seconds": 0.5}
                       {"action": "read", "element_name": "Display"}

Parameters:
    app_name      (str)        : Application name or partial name (e.g. `"calculator"`,
                                 `"gnome-calculator"`, `"nautilus"`). Optional only for
                                 `action="list_apps"`.
    action        (str)        : One of: `list_apps`, `explore`, `click`, `double_click`,
                                 `right_click`, `type`, `read`, `press_key`, `sequence`.
    element_name  (str)        : Target UI element label/name (for single-step actions).
                                 Matches exact name first, then substring for names >= 3 chars.
    text_data     (str)        : Text to type (for `type`) or key combo (for `press_key`).
    steps         (list[dict]) : Ordered list of step dicts (or JSON string) for `action="sequence"`.
    delay         (float)      : Pause in seconds between sequence steps (default: 0.15).
    stop_on_error (bool)       : Stop `sequence` immediately if a step fails (default: True).
    max_elements  (int)        : Max number of elements returned by `explore` (default: 150).

Returns:
    str : Human- and LLM-readable result string describing success, the list of
          apps/UI elements, the step-by-step sequence results, the read content,
          or an `"Error: ..."` / `"Failed ..."` message explaining what went wrong.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Optional

import psutil

try:
    from .app_inspector import (
        _AtspiBridgeFallbackError,
        _load_dogtail_rawinput,
        _load_dogtail_root,
        analyze_app_support,
    )
    from .atspi_bridge import call_system_atspi
except ImportError:
    from app_inspector import (  # type: ignore[no-redef]
        _AtspiBridgeFallbackError,
        _load_dogtail_rawinput,
        _load_dogtail_root,
        analyze_app_support,
    )
    from atspi_bridge import call_system_atspi  # type: ignore[no-redef]

CLICKABLE_ROLES = {
    "push button", "button", "toggle button", "switch",
    "menu", "menu item", "check menu item", "radio menu item",
    "check box", "radio button", "combo box", "page tab",
    "link", "list item", "tree item", "table cell",
}
EDITABLE_ROLES = {"text", "entry", "password text", "spin button", "combo box"}
READABLE_ROLES = {"text", "entry", "label", "spin button", "slider"}
VALID_ROLES = CLICKABLE_ROLES | EDITABLE_ROLES | READABLE_ROLES

_DETECTED_NAME_RE = re.compile(r"detected as '([^']+)'")


def _safe_str(node, attr: str) -> str:
    try:
        val = getattr(node, attr, "")
        return val.strip().replace("\n", " ") if isinstance(val, str) else ""
    except Exception:
        return ""


def _get_name(node) -> str:
    """Extract a readable name from a node (including GTK4 nested child labels)."""
    for attr in ("name", "text", "description"):
        val = _safe_str(node, attr)
        if val:
            return val
    try:
        for child in node.children:
            for attr in ("name", "text", "description"):
                val = _safe_str(child, attr)
                if val:
                    return val
    except Exception:
        pass
    return ""


def _find_app(app_name: str):
    root = _load_dogtail_root()
    target = app_name.strip().lower()
    partial = None
    for node in root.applications():
        name = _safe_str(node, "name").lower()
        if not name:
            continue
        if name == target:
            return node
        if partial is None and (target in name or name in target):
            partial = node
    return partial


def _get_or_launch_app(app_name: str):
    """Find running AT-SPI2 app, or use `analyze_app_support` to launch & detect it."""
    app = _find_app(app_name)
    if app is not None:
        return app, None

    analysis = analyze_app_support(app_name)
    match = _DETECTED_NAME_RE.search(analysis)
    detected_name = match.group(1) if match else app_name

    app = _find_app(detected_name) or _find_app(app_name)
    if app is None:
        return None, analysis
    return app, None


def _preferred_roles_for(action: str) -> set[str]:
    if action in {"click", "double_click", "right_click"}:
        return CLICKABLE_ROLES
    if action == "type":
        return EDITABLE_ROLES
    if action == "read":
        return READABLE_ROLES
    return VALID_ROLES


def _find_element(app, element_name: str, action: str):
    target = element_name.strip().lower()
    preferred = _preferred_roles_for(action)

    def search(roles: set[str], exact_only: bool, showing_only: bool):
        def pred(node) -> bool:
            if _safe_str(node, "roleName").lower() not in roles:
                return False
            name = _get_name(node).lower()
            return name == target if exact_only else target in name

        return app.find_child(pred, retry=False, require_result=False, showing_only=showing_only)

    # 1. Exact match on action-appropriate roles FIRST (avoids clicking a history label `=` instead of button `=`)
    for roles in (preferred, VALID_ROLES):
        for showing in (True, False):
            el = search(roles, exact_only=True, showing_only=showing)
            if el is not None:
                return el

    # 2. Substring fallback for multi-character labels (e.g. "Save" -> "Save As...")
    if len(target) >= 3:
        for roles in (preferred, VALID_ROLES):
            el = search(roles, exact_only=False, showing_only=True)
            if el is not None:
                return el
    return None


def _click_target(element):
    """In GTK4, labels often sit inside the actual clickable button parent."""
    role = _safe_str(element, "roleName").lower()
    parent = getattr(element, "parent", None)
    if role in {"label", "text"} and parent is not None:
        parent_role = _safe_str(parent, "roleName").lower()
        if any(k in parent_role for k in ("button", "menu item", "switch", "tab")):
            return parent
    return element


def _execute_action(
    app,
    action: str,
    element_name: str = "",
    text_data: str = "",
    max_elements: int = 80,
) -> tuple[bool, str]:
    """Execute one action against an already-connected AT-SPI2 `app`. Returns `(ok, message)`."""
    action = action.strip().lower()

    # OPEN / LAUNCH (app is already launched & connected by _get_or_launch_app)
    if action in {"open", "launch"}:
        for child in getattr(app, "children", []):
            if _safe_str(child, "roleName").lower() in {"frame", "window", "dialog"}:
                try:
                    child.grab_focus()
                    break
                except Exception:
                    pass
        app_label = _safe_str(app, "name") or "application"
        return True, f"Opened '{app_label}'."

    # EXPLORE
    if action == "explore":
        nodes = app.find_children(
            lambda x: _safe_str(x, "roleName").lower() in VALID_ROLES,
            showing_only=True,
        ) or []
        items = []
        for node in nodes:
            role = _safe_str(node, "roleName")
            name = _get_name(node)
            if not name:
                continue
            line = f"[{role}] {name}"
            if role.lower() in {"text", "entry", "label"}:
                live = _safe_str(node, "text")
                if live and live != name:
                    line += f" = {live!r}"
            items.append(line)

        unique = list(dict.fromkeys(items))
        if not unique:
            return True, "The application is visible, but no interactive elements were found."
        out = "Available UI Elements:\n" + "\n".join(unique[:max_elements])
        if len(unique) > max_elements:
            out += f"\n... (showing {max_elements} of {len(unique)} elements)"
        return True, out

    # PRESS_KEY
    if action == "press_key":
        if not text_data:
            return False, "Error: 'text_data' is required for 'press_key'."
        key_combo, _ = _load_dogtail_rawinput()
        for child in getattr(app, "children", []):
            if _safe_str(child, "roleName").lower() in {"frame", "window", "dialog"}:
                try:
                    child.grab_focus()
                    time.sleep(0.2)
                    break
                except Exception:
                    pass
        key_combo(text_data)
        return True, f"Successfully pressed shortcut: {text_data}"

    # Element-based actions
    if action not in {"click", "double_click", "right_click", "type", "read"}:
        return False, f"Error: Unknown action '{action}'."
    if not element_name.strip():
        return False, f"Error: 'element_name' is required for '{action}'."

    element = _find_element(app, element_name, action)
    if not element:
        return False, f"Error: Element '{element_name}' not found. Try 'explore' first."

    # CLICK
    if action == "click":
        target = _click_target(element)
        actions = getattr(target, "actions", None) or {}
        for pref in ("press", "click", "activate", "toggle"):
            if pref in actions:
                target.do_action_named(pref)
                return True, f"Clicked '{element_name}' (action: {pref})."
        try:
            target.click()
            return True, f"Clicked '{element_name}' (mouse)."
        except Exception as exc:
            return False, (
                f"Failed to click '{element_name}' (element has no AT-SPI2 click action "
                f"and mouse click was blocked: {exc})."
            )

    # DOUBLE_CLICK / RIGHT_CLICK
    if action == "double_click":
        _click_target(element).double_click()
        return True, f"Double-clicked '{element_name}'."

    if action == "right_click":
        _click_target(element).click(button=3)
        return True, f"Right-clicked '{element_name}'."

    # TYPE
    if action == "type":
        if not text_data:
            return False, "Error: 'text_data' is required for 'type'."
        try:
            element.text = text_data
            return True, f"Typed into '{element_name}' (EditableText)."
        except Exception:
            key_combo, type_text = _load_dogtail_rawinput()
            try:
                element.grab_focus()
            except Exception:
                element.click()
            time.sleep(0.15)
            # For Unicode/Arabic text, paste via clipboard (Wayland wl-copy / X11 xclip)
            # because simulated key typing often garbles non-ASCII layouts.
            if any(ord(ch) > 127 for ch in text_data):
                try:
                    try:
                        from .screen_gui import _read_clipboard, _write_clipboard
                    except ImportError:
                        from screen_gui import _read_clipboard, _write_clipboard  # type: ignore[no-redef]

                    prev_clip = _read_clipboard()
                    if _write_clipboard(text_data):
                        time.sleep(0.06)
                        key_combo("<Control>v")
                        time.sleep(0.12)
                        if prev_clip is not None:
                            _write_clipboard(prev_clip)
                        return True, f"Typed into '{element_name}' (clipboard paste)."
                except Exception:
                    pass
            type_text(text_data)
            return True, f"Typed into '{element_name}' (keyboard)."

    # READ (prioritize live text/value over static widget name)
    if action == "read":
        content = _safe_str(element, "text")
        if not content:
            val = getattr(element, "value", None)
            content = str(val) if val is not None and not isinstance(val, bool) else _get_name(element)
        if not content:
            return False, f"Element '{element_name}' has no readable text."
        return True, f"Content of '{element_name}': {content}"

    return False, f"Error: Unknown action '{action}'."


def _first_step_str(step: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        val = step.get(k)
        if val is not None and str(val).strip():
            return str(val)
    return ""


_GNOME_SETTINGS_PANELS: dict[str, str] = {
    "system": "system",
    "region": "system",
    "language": "system",
    "languages": "system",
    "region & language": "system",
    "اللغة": "system",
    "اللغه": "system",
    "المنطقة": "system",
    "النظام": "system",
    "keyboard": "keyboard",
    "input": "keyboard",
    "الكيبورد": "keyboard",
    "لوحة المفاتيح": "keyboard",
    "wifi": "wifi",
    "wi-fi": "wifi",
    "الواي فاي": "wifi",
    "network": "network",
    "الشبكة": "network",
    "bluetooth": "bluetooth",
    "البلوتوث": "bluetooth",
    "sound": "sound",
    "audio": "sound",
    "الصوت": "sound",
    "display": "display",
    "screen": "display",
    "الشاشة": "display",
    "mouse": "mouse",
    "touchpad": "mouse",
    "الماوس": "mouse",
    "power": "power",
    "battery": "power",
    "الطاقة": "power",
    "background": "background",
    "appearance": "background",
    "wallpaper": "background",
    "الخلفية": "background",
    "المظهر": "background",
    "privacy": "privacy",
    "الخصوصية": "privacy",
    "notifications": "notifications",
    "الإشعارات": "notifications",
    "applications": "applications",
    "apps": "applications",
    "التطبيقات": "applications",
    "universal-access": "universal-access",
    "accessibility": "universal-access",
    "printers": "printers",
    "sharing": "sharing",
    "search": "search",
    "ubuntu": "ubuntu",
}


def _try_open_gnome_settings_panel(app_name: str, panel_hint: str) -> Optional[str]:
    """Open GNOME Settings (`gnome-control-center`) directly to a specific panel when requested."""
    if not shutil.which("gnome-control-center"):
        return None
    raw_app = (app_name or "").strip().lower()
    is_settings = any(k in raw_app for k in ("gnome-control-center", "settings", "الاعدادات", "الإعدادات"))
    if not is_settings:
        return None

    # Extract panel hint from `text_data`/`element_name` OR trailing words in `app_name`
    tail = raw_app.replace("gnome-control-center", "").replace("settings", "").strip()
    probe = f"{panel_hint} {tail}".strip().lower()
    if not probe:
        return None

    chosen_panel = None
    for key, panel in _GNOME_SETTINGS_PANELS.items():
        if key in probe:
            chosen_panel = panel
            break
    if not chosen_panel:
        return None

    subprocess.Popen(
        ["gnome-control-center", chosen_panel],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    time.sleep(0.7)
    extra = (
        " ('Region & Language' is inside this 'System' panel — click 'Region & Language' next if needed.)"
        if chosen_panel == "system"
        else ""
    )
    return f"Opened GNOME Settings directly to the '{chosen_panel}' panel.{extra}"


_COMMON_APP_ALIASES: dict[str, tuple[str, ...]] = {
    "calculator": ("gnome-calculator", "org.gnome.Calculator", "kcalc", "galculator"),
    "الحاسبة": ("gnome-calculator", "org.gnome.Calculator"),
    "الالة الحاسبة": ("gnome-calculator", "org.gnome.Calculator"),
    "الآلة الحاسبة": ("gnome-calculator", "org.gnome.Calculator"),
    "files": ("files", "nautilus", "org.gnome.Nautilus", "dolphin", "thunar", "nemo"),
    "file manager": ("files", "nautilus", "org.gnome.Nautilus", "dolphin", "thunar"),
    "الملفات": ("files", "nautilus", "org.gnome.Nautilus"),
    "مدير الملفات": ("files", "nautilus", "org.gnome.Nautilus"),
    "terminal": ("terminal", "ptyxis", "gnome-terminal", "org.gnome.Terminal", "konsole", "xfce4-terminal", "alacritty", "kitty"),
    "التيرمنال": ("terminal", "ptyxis", "gnome-terminal", "org.gnome.Terminal"),
    "الطرفية": ("terminal", "ptyxis", "gnome-terminal", "org.gnome.Terminal"),
    "settings": ("settings", "gnome-control-center", "org.gnome.Settings"),
    "الاعدادات": ("settings", "gnome-control-center", "org.gnome.Settings"),
    "الإعدادات": ("settings", "gnome-control-center", "org.gnome.Settings"),
    "text editor": ("text editor", "gnome-text-editor", "org.gnome.TextEditor", "gedit", "kate", "mousepad"),
    "محرر النصوص": ("text editor", "gnome-text-editor", "org.gnome.TextEditor", "gedit"),
    "code": ("code", "visual studio code", "vs code", "code_code.desktop", "com.microsoft.VSCode.desktop"),
    "vscode": ("code", "visual studio code", "vs code", "code_code.desktop", "com.microsoft.VSCode.desktop"),
    "vs code": ("code", "visual studio code", "vs code", "code_code.desktop", "com.microsoft.VSCode.desktop"),
    "visual studio code": ("code", "visual studio code", "vs code", "code_code.desktop", "com.microsoft.VSCode.desktop"),
    "chrome": ("google chrome", "google-chrome-stable", "google-chrome", "com.google.Chrome", "chrome"),
    "google chrome": ("google chrome", "google-chrome-stable", "google-chrome", "com.google.Chrome", "chrome"),
    "google-chrome": ("google chrome", "google-chrome-stable", "google-chrome", "com.google.Chrome", "chrome"),
    "كروم": ("google chrome", "google-chrome-stable", "google-chrome", "com.google.Chrome", "chrome"),
    "firefox": ("firefox", "firefox_firefox"),
    "فايرفوكس": ("firefox", "firefox_firefox"),
    "brave": ("brave-browser", "brave"),
    "edge": ("microsoft-edge-stable", "microsoft-edge"),
    "vlc": ("vlc",),
    "spotify": ("spotify",),
    "discord": ("discord",),
    "slack": ("slack",),
    "telegram": ("telegram-desktop", "org.telegram.desktop"),
    "gimp": ("gimp",),
    "obs": ("obs", "com.obsproject.Studio"),
    "libreoffice": ("libreoffice", "soffice.bin"),
    "writer": ("libreoffice --writer", "libreoffice-writer", "soffice.bin"),
    "calc": ("libreoffice --calc", "libreoffice-calc", "soffice.bin"),
    "system monitor": ("gnome-system-monitor", "org.gnome.SystemMonitor"),
    "calendar": ("gnome-calendar", "org.gnome.Calendar"),
    "التقويم": ("gnome-calendar", "org.gnome.Calendar"),
    "clock": ("gnome-clocks", "org.gnome.clocks"),
    "الساعة": ("gnome-clocks", "org.gnome.clocks"),
    "camera": ("snapshot", "org.gnome.Snapshot", "cheese"),
    "الكاميرا": ("snapshot", "org.gnome.Snapshot", "cheese"),
    "app center": ("snap-store", "app center", "gnome-software", "ubuntu software"),
    "appcenter": ("snap-store", "app center", "gnome-software", "ubuntu software"),
    "software": ("snap-store", "app center", "gnome-software"),
    "متجر التطبيقات": ("snap-store", "app center", "gnome-software"),
}

_DESKTOP_ENTRY_DIRS: tuple[Path, ...] = (
    Path.home() / ".local" / "share" / "applications",
    Path("/usr/share/applications"),
    Path("/usr/local/share/applications"),
    Path("/var/lib/snapd/desktop/applications"),
    Path("/var/lib/flatpak/exports/share/applications"),
    Path.home() / ".local" / "share" / "flatpak" / "exports" / "share" / "applications",
)


def _candidate_tokens(app_name: str) -> list[str]:
    raw = (app_name or "").strip().lower()
    if not raw:
        return []
    tokens: list[str] = []
    if raw in _COMMON_APP_ALIASES:
        tokens.extend(_COMMON_APP_ALIASES[raw])
    for alias, targets in _COMMON_APP_ALIASES.items():
        if alias != raw and (alias in raw or raw in alias) and len(alias) >= 3:
            tokens.extend(targets)
    tokens.append(raw)
    tokens.append(raw.replace(" ", "-"))
    return list(dict.fromkeys(t.lower() for t in tokens if t))


def _norm_compact(text: str) -> str:
    return re.sub(r"[^a-z0-9\u0600-\u06ff]+", "", (text or "").strip().lower())


def _fuzzy_score(query: str, candidate: str) -> float:
    q = (query or "").strip().lower()
    c = (candidate or "").strip().lower()
    if not q or not c:
        return 0.0
    qc = _norm_compact(q)
    cc = _norm_compact(c)
    if q == c or (qc and qc == cc):
        return 1.0
    if len(qc) >= 3 and (qc in cc or cc in qc):
        return 0.90
    if len(q) >= 3 and (q in c or c in q):
        return 0.88
    return SequenceMatcher(None, qc or q, cc or c).ratio()


def _find_desktop_entry(app_name: str) -> Optional[Path]:
    """Find the best launchable `.desktop` file using exact, space-insensitive, and fuzzy matching.

    Works even with typos, missing spaces (e.g. `Appcenter` -> `App Center` / `snap-store`),
    or partial app names across Native, Snap, and Flatpak `.desktop` files!
    """
    tokens = _candidate_tokens(app_name)
    if not tokens:
        return None
    best_file: Optional[Path] = None
    best_score = 0.0
    for d in _DESKTOP_ENTRY_DIRS:
        if not d.is_dir():
            continue
        try:
            entries = sorted(d.glob("*.desktop"))
        except OSError:
            continue
        for desktop_file in entries:
            stem = desktop_file.stem.lower()
            if "url-handler" in stem or stem.endswith("-handler"):
                continue
            try:
                head = desktop_file.read_text(encoding="utf-8", errors="ignore")[:2400]
            except OSError:
                continue
            head_low = head.lower()
            if "nodisplay=true" in head_low or "hidden=true" in head_low:
                continue

            name_val = ""
            generic_val = ""
            exec_bin = ""
            keywords_vals: list[str] = []
            for line in head.splitlines():
                if line.startswith("Name=") and not name_val:
                    name_val = line.split("=", 1)[1].strip()
                elif line.startswith("GenericName=") and not generic_val:
                    generic_val = line.split("=", 1)[1].strip()
                elif line.startswith("Exec=") and not exec_bin:
                    raw_exec = line.split("=", 1)[1].strip()
                    if raw_exec:
                        try:
                            exec_bin = Path(shlex.split(raw_exec)[0]).name
                        except Exception:
                            exec_bin = Path(raw_exec.split()[0]).name
                elif line.startswith("Keywords="):
                    keywords_vals = [kw.strip().lower() for kw in line.split("=", 1)[1].split(";") if kw.strip()]

            candidates = [stem, name_val, generic_val, exec_bin]
            score = 0.0
            for tok in tokens:
                for cand in candidates:
                    if not cand:
                        continue
                    s = _fuzzy_score(tok, cand)
                    if s > score:
                        score = s
                if score < 0.75 and keywords_vals and any(tok == kw or _norm_compact(tok) == _norm_compact(kw) for kw in keywords_vals):
                    score = max(score, 0.74)

            if score >= 1.0:
                return desktop_file
            if score > best_score:
                best_score = score
                best_file = desktop_file

    return best_file if best_score >= 0.72 else None


def _parse_desktop_exec(desktop_file: Path) -> list[str]:
    """Parse the `Exec=` command from a `.desktop` file, stripping freedesktop `%` placeholders."""
    try:
        for line in desktop_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("Exec="):
                raw_exec = line.split("=", 1)[1].strip()
                parts = [p for p in shlex.split(raw_exec) if not re.fullmatch(r"%[fFuUdDnNickvm]", p)]
                return parts
    except Exception:
        pass
    return []


def _launch_app_direct(app_name: str) -> Optional[str]:
    """Launch any installed Linux app via binary (`PATH`), `.desktop` (`gtk-launch`), or direct `Exec=`."""
    tokens = _candidate_tokens(app_name)
    if not tokens:
        return None

    # 1. Try direct binary match from known aliases or exact name
    for tok in tokens:
        parts = tok.split()
        exe = shutil.which(parts[0])
        if exe:
            try:
                subprocess.Popen(
                    [exe, *parts[1:]],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    close_fds=True,
                )
                time.sleep(0.5)
                return f"Opened '{app_name}' ({Path(exe).name})."
            except Exception:
                continue

    # 2. Try fuzzy-matched `.desktop` entry via `gtk-launch`, then direct `Exec=` fallback
    desktop = _find_desktop_entry(app_name)
    if desktop is not None:
        if shutil.which("gtk-launch"):
            try:
                res = subprocess.run(
                    ["gtk-launch", desktop.name],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
                if res.returncode == 0:
                    time.sleep(0.5)
                    return f"Opened '{app_name}' via {desktop.name}."
            except Exception:
                pass
        exec_cmd = _parse_desktop_exec(desktop)
        if exec_cmd:
            try:
                subprocess.Popen(
                    exec_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                    close_fds=True,
                )
                time.sleep(0.5)
                return f"Opened '{app_name}' via {desktop.name}."
            except Exception:
                pass

    return None


def _close_app_processes(app_name: str, force: bool = False) -> str:
    """Close a running Linux application gracefully (`SIGTERM`) or forcibly (`SIGKILL`)."""
    raw = (app_name or "").strip()
    if not raw:
        return "Error: 'app_name' is required for 'close'."

    tokens = _candidate_tokens(raw)
    # Never terminate GENO itself or its parent shell/desktop session
    protected_pids = {os.getpid(), os.getppid()}
    protected_names = {"systemd", "gnome-shell", "xwayland", "dbus-daemon", "init", "geno"}

    matched: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = proc.info["pid"]
            if pid in protected_pids:
                continue
            pname = (proc.info.get("name") or "").lower()
            if not pname or pname in protected_names:
                continue
            cmdline_list = proc.info.get("cmdline") or []
            cmdline_str = " ".join(cmdline_list).lower()
            if "geno" in cmdline_str and "geno" not in raw.lower():
                continue

            exe_base = Path(cmdline_list[0]).name.lower() if cmdline_list else ""
            if any(
                t == pname
                or t == exe_base
                or (len(t) >= 3 and (t in pname or t in exe_base))
                for t in tokens
            ):
                matched.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not matched:
        return f"Application '{raw}' does not appear to be running."

    for proc in matched:
        try:
            if force:
                proc.kill()
            else:
                proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _, alive = psutil.wait_procs(matched, timeout=1.5)
    if alive and force:
        for proc in alive:
            try:
                proc.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    closed_count = len(matched) - len(alive)
    if closed_count > 0:
        extra = f" ({len(alive)} still exiting)" if alive else ""
        return f"Closed '{raw}' ({closed_count} process(es)){extra}."
    return f"Sent close signal to '{raw}', but {len(alive)} process(es) did not exit (try force close if needed)."


def _name_matches_tokens(candidate: str, tokens: list[str]) -> bool:
    cand = (candidate or "").strip().lower()
    if not cand:
        return False
    for tok in tokens:
        if not tok or tok.endswith(".desktop"):
            continue
        if cand == tok:
            return True
        if len(tok) >= 3 and (tok in cand or (len(cand) >= 3 and cand in tok)):
            return True
    return False


def _get_active_window_info(root: Any) -> Optional[tuple[str, str]]:
    """Return `(app_name, window_title)` for the currently active compositor window via AT-SPI2."""
    try:
        for app in root.applications():
            an = _safe_str(app, "name")
            if not an or an.lower() == "gnome-shell":
                continue
            for child in getattr(app, "children", []):
                if _safe_str(child, "roleName").lower() in {"frame", "window", "dialog"}:
                    if getattr(child, "active", False):
                        return (an, _safe_str(child, "name"))
    except Exception:
        pass
    return None


def _active_matches_tokens(root: Any, tokens: list[str]) -> Optional[tuple[str, str]]:
    info = _get_active_window_info(root)
    if info is None:
        return None
    an, title = info
    if _name_matches_tokens(an, tokens) or _name_matches_tokens(title, tokens):
        return info
    return None


def _find_running_window_match(root: Any, tokens: list[str]) -> Optional[tuple[Any, str, str]]:
    """Discover a currently running visible GUI app matching `tokens` via AT-SPI2 (app name OR frame title)."""
    try:
        for app in root.applications():
            an = _safe_str(app, "name")
            if not an or an.lower() in {"gnome-shell", "gjs", "ibus-extension-gtk3", "update-notifier", "xdg-desktop-portal-gtk"}:
                continue
            frames = [
                c for c in getattr(app, "children", [])
                if _safe_str(c, "roleName").lower() in {"frame", "window", "dialog"}
            ]
            if not frames:
                continue
            for fr in frames:
                ftitle = _safe_str(fr, "name")
                if _name_matches_tokens(an, tokens) or _name_matches_tokens(ftitle, tokens):
                    return (app, an, ftitle)
    except Exception:
        pass
    return None


def _find_ubuntu_dock_slot(root: Any, tokens: list[str]) -> Optional[tuple[int, str]]:
    """Read the live Ubuntu/GNOME Dock button order from `gnome-shell` AT-SPI2 and return 1-based slot (1..9)."""
    try:
        shell = None
        for app in root.applications():
            if _safe_str(app, "name").lower() == "gnome-shell":
                shell = app
                break
        if shell is None:
            return None

        dock_buttons: list[str] = []

        def _scan(node: Any, depth: int = 0) -> None:
            if depth > 13 or dock_buttons:
                return
            role = _safe_str(node, "roleName").lower()
            name = _safe_str(node, "name")
            if role == "toggle button" and name == "Show Apps":
                parent = getattr(node, "parent", None)
                while parent is not None:
                    found: list[str] = []

                    def _collect(x: Any, d: int = 0) -> None:
                        if d > 5:
                            return
                        if _safe_str(x, "roleName").lower() == "button":
                            bn = _safe_str(x, "name")
                            if bn:
                                found.append(bn)
                        for ch in getattr(x, "children", []):
                            _collect(ch, d + 1)

                    _collect(parent)
                    if len(found) >= 2:
                        dock_buttons.extend(found)
                        return
                    parent = getattr(parent, "parent", None)
                return
            for ch in getattr(node, "children", []):
                cn = _safe_str(ch, "name")
                if cn in {"Overview", "Window group", "Top window group", "Feedback group"}:
                    continue
                _scan(ch, depth + 1)

        _scan(shell)
        for idx, btn_name in enumerate(dock_buttons[:9], start=1):
            if _name_matches_tokens(btn_name, tokens):
                return (idx, btn_name)
    except Exception:
        pass
    return None


def _send_wayland_hotkey(combo: str) -> bool:
    """Send a compositor-level shortcut (`super+1`, `enter`, etc.) via `screen_gui` Wayland RemoteDesktop."""
    try:
        try:
            from .screen_gui import screen_controller
        except ImportError:
            from screen_gui import screen_controller  # type: ignore[no-redef]
        res = screen_controller(action="hotkey", text_data=combo)
        return not str(res or "").strip().lower().startswith("error:")
    except Exception:
        return False


def _send_wayland_type(text: str, press_enter: bool = False) -> bool:
    try:
        try:
            from .screen_gui import screen_controller
        except ImportError:
            from screen_gui import screen_controller  # type: ignore[no-redef]
        res = screen_controller(action="type_text", text_data=text, press_enter=press_enter)
        return not str(res or "").strip().lower().startswith("error:")
    except Exception:
        return False


def _focus_or_open_app(app_name: str, *, allow_launch: bool = True) -> str:
    """Unified smart focus-or-open for ANY Linux app (Wayland & X11).

    1. Discovers whether the app is ALREADY running (via AT-SPI2 app names + window titles).
    2. If running: focuses the EXISTING window (NEVER opens a duplicate Chrome window!) via:
       - Already-active check (`frame.active`)
       - Live Ubuntu/GNOME Dock `Super+1..9` (+ `enter` if multi-window appspread opens)
       - X11/XWayland `wmctrl -a`
       - GNOME Overview search activation (for running apps outside dock slots 1..9)
       and VERIFIES `frame.active == True` before reporting success!
    3. If NOT running (and `allow_launch=True`): launches it cleanly ONCE via binary or visible `.desktop`.
    """
    raw = (app_name or "").strip()
    if not raw:
        return "Error: 'app_name' is required."

    tokens = _candidate_tokens(raw)
    root = None
    try:
        root = _load_dogtail_root()
    except Exception:
        root = None

    # Step 1: Discover running window via AT-SPI2 (exact real name + window title!)
    running_match = _find_running_window_match(root, tokens) if root is not None else None
    if running_match is not None:
        app_node, real_app_name, real_title = running_match
        match_tokens = list(dict.fromkeys([*tokens, real_app_name.lower()]))

        # 1a. Already focused right now?
        active_now = _active_matches_tokens(root, match_tokens)
        if active_now is not None:
            return f"Focused '{active_now[0]}' ({active_now[1]})."

        # 1b. GNOME Wayland Ubuntu Dock `Super+1..9` (raises existing window with 0 duplicate windows!)
        dock_hit = _find_ubuntu_dock_slot(root, match_tokens)
        if dock_hit is not None:
            slot_idx, dock_label = dock_hit
            if _send_wayland_hotkey(f"super+{slot_idx}"):
                time.sleep(0.45)
                verified = _active_matches_tokens(root, match_tokens)
                if verified is not None:
                    return f"Focused '{verified[0]}' ({verified[1]})."
                # Multi-window apps (e.g. 2 Chrome windows) open GNOME appspread on Super+N; Enter picks the top window
                if _send_wayland_hotkey("enter"):
                    time.sleep(0.45)
                    verified = _active_matches_tokens(root, match_tokens)
                    if verified is not None:
                        return f"Focused '{verified[0]}' ({verified[1]})."

        # 1c. X11 / XWayland `wmctrl -a`
        if shutil.which("wmctrl"):
            for tok in match_tokens:
                if tok.endswith(".desktop"):
                    continue
                proc = subprocess.run(
                    ["wmctrl", "-a", tok],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if proc.returncode == 0:
                    time.sleep(0.3)
                    verified = _active_matches_tokens(root, match_tokens)
                    if verified is not None:
                        return f"Focused '{verified[0]}' ({verified[1]})."

        # 1d. AT-SPI2 grab_focus (only accepted if `frame.active` actually flips to True!)
        for child in getattr(app_node, "children", []):
            if _safe_str(child, "roleName").lower() in {"frame", "window", "dialog"}:
                try:
                    child.grab_focus()
                    time.sleep(0.25)
                    verified = _active_matches_tokens(root, match_tokens)
                    if verified is not None:
                        return f"Focused '{verified[0]}' ({verified[1]})."
                except Exception:
                    pass

        # 1e. Universal GNOME Wayland Overview activation (for running apps outside dock slots 1..9)
        if _send_wayland_hotkey("super"):
            time.sleep(0.4)
            _send_wayland_type(real_app_name, press_enter=True)
            time.sleep(0.55)
            verified = _active_matches_tokens(root, match_tokens)
            if verified is not None:
                return f"Focused '{verified[0]}' ({verified[1]})."
            _send_wayland_hotkey("escape")

        active_after = _get_active_window_info(root)
        active_desc = f"'{active_after[0]}' ({active_after[1]})" if active_after else "unknown"
        return (
            f"Error: '{real_app_name}' is running, but could not bring its window to the front "
            f"(active window is still {active_desc})."
        )

    # Fallback when AT-SPI2 is unavailable (e.g. X11-only or headless): try wmctrl before launching
    if root is None and shutil.which("wmctrl"):
        for tok in tokens:
            if tok.endswith(".desktop"):
                continue
            proc = subprocess.run(
                ["wmctrl", "-a", tok],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                return f"Focused window matching '{raw}'."

    if not allow_launch:
        return f"Error: Could not find a visible running window for '{raw}'."

    # Step 2: App is NOT currently running -> launch it cleanly ONCE!
    direct_msg = _launch_app_direct(raw)
    if direct_msg:
        if root is not None:
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                verified = _active_matches_tokens(root, tokens)
                if verified is not None:
                    return f"Opened and focused '{verified[0]}' ({verified[1]})."
                time.sleep(0.35)
        return direct_msg

    return f"Error: Could not find or launch application '{raw}'."


def _focus_app_window(app_name: str) -> str:
    """Focus a running Linux application window, or launch it cleanly if it is not open yet."""
    return _focus_or_open_app(app_name, allow_launch=True)


def _list_running_gui_apps() -> str:
    """List currently running applications visible to AT-SPI2 (with host `/usr/bin/python3` bridge fallback)."""
    try:
        root = _load_dogtail_root()
        atspi_apps = list(
            dict.fromkeys(_safe_str(a, "name") for a in root.applications() if _safe_str(a, "name"))
        )
    except _AtspiBridgeFallbackError as exc:
        br = call_system_atspi({"op": "list_apps"}, timeout=8.0)
        if not br.get("ok"):
            raise RuntimeError(
                f"AT-SPI2 accessibility bridge unavailable ({br.get('error') or exc}). "
                "Install python3-pyatspi and python3-gi (or click 'Install Tools' in GENO Settings)."
            ) from exc
        atspi_apps = list(
            dict.fromkeys(str(a.get("name") or "").strip() for a in (br.get("apps") or []) if str(a.get("name") or "").strip())
        )
    if atspi_apps:
        return "Visible Desktop Applications (AT-SPI2):\n" + "\n".join(f"- {a}" for a in atspi_apps)
    return "No applications are currently visible to AT-SPI2."


def _run_via_system_atspi_bridge(
    app_name: str,
    action: str,
    element_name: str,
    text_data: str,
    steps: Optional[list[dict[str, Any]] | str],
    delay: float,
    stop_on_error: bool,
    max_elements: int,
) -> str:
    """Fallback executor using host `/usr/bin/python3` + system `pyatspi` inside `.deb` / `AppImage`."""
    if action == "press_key":
        if not text_data:
            return "Error: 'text_data' is required for 'press_key'."
        _focus_or_open_app(app_name, allow_launch=True)
        combo = (
            text_data.replace("<Control>", "ctrl+")
            .replace("<Alt>", "alt+")
            .replace("<Shift>", "shift+")
            .replace("<Super>", "super+")
            .replace("Return", "enter")
            .replace("Escape", "escape")
            .lower()
        )
        if _send_wayland_hotkey(combo):
            return f"Successfully pressed shortcut: {text_data}"
        return f"Error: Could not send shortcut '{text_data}'."

    if action == "sequence":
        parsed_steps = steps
        if isinstance(parsed_steps, str):
            try:
                parsed_steps = json.loads(parsed_steps)
            except json.JSONDecodeError as exc:
                return f"Error: Invalid JSON for 'steps': {exc}"
        if not isinstance(parsed_steps, list) or not parsed_steps:
            return "Error: 'steps' must be a non-empty list of step dicts for 'sequence'."
        payload: dict[str, Any] = {
            "op": "sequence",
            "app_name": app_name,
            "steps": parsed_steps,
            "delay": delay,
            "stop_on_error": stop_on_error,
            "max_elements": max_elements,
        }
    else:
        payload = {
            "op": "explore" if action == "explore" else "action",
            "app_name": app_name,
            "action": action,
            "element_name": element_name,
            "text_data": text_data,
            "max_elements": max_elements,
        }

    br = call_system_atspi(payload, timeout=15.0)
    if not br.get("ok") and "not visible in at-spi2" in str(br.get("error") or "").lower():
        # Auto-launch app once and retry via system AT-SPI2 bridge!
        launched = _launch_app_direct(app_name)
        if launched:
            time.sleep(1.5)
            br = call_system_atspi(payload, timeout=15.0)
    if br.get("ok"):
        return str(br.get("message") or "Done.")
    return f"Error: {br.get('error') or br.get('message') or 'AT-SPI2 bridge failed.'}"


def linux_app_controller(
    app_name: Optional[str] = "",
    action: Optional[str] = "list_apps",
    element_name: Optional[str] = "",
    text_data: Optional[str] = "",
    steps: Optional[list[dict[str, Any]] | str] = None,
    delay: Optional[float] = 0.15,
    stop_on_error: Optional[bool] = True,
    max_elements: Optional[int] = 80,
) -> str:
    def _clean_opt(v: Optional[str]) -> str:
        s = (v or "").strip()
        return "" if s.lower() in {"none", "null", "nil"} else s

    app_name = _clean_opt(app_name)
    action = (_clean_opt(action) or "list_apps").lower()
    element_name = _clean_opt(element_name)
    text_data = _clean_opt(text_data)
    delay = 0.15 if delay is None else float(delay)
    stop_on_error = True if stop_on_error is None else bool(stop_on_error)
    max_elements = 80 if max_elements is None else int(max_elements)

    try:
        # LIST_APPS / LIST_RUNNING
        if action in {"list_apps", "list_running", "list"}:
            return _list_running_gui_apps()

        # CLOSE / QUIT / KILL (works for ANY running app — no AT-SPI2 required!)
        if action in {"close", "quit", "exit", "kill", "force_close"}:
            force = action in {"kill", "force_close"} or "force" in (text_data or "").lower()
            return _close_app_processes(app_name, force=force)

        # FOCUS / SWITCH (smart unified focus-if-running, open-if-closed!)
        if action in {"focus", "switch", "activate"}:
            return _focus_or_open_app(app_name, allow_launch=True)

        # OPEN / LAUNCH: GNOME Settings shortcut -> smart focus-if-running (never duplicates!) -> fuzzy launch
        if action in {"open", "launch"}:
            if not (app_name or "").strip():
                return "Error: 'app_name' is required for 'open'."
            panel_msg = _try_open_gnome_settings_panel(app_name, f"{text_data} {element_name}")
            if panel_msg:
                return panel_msg
            smart_msg = _focus_or_open_app(app_name, allow_launch=True)
            if not smart_msg.startswith("Error:"):
                return smart_msg
            return smart_msg

        # Connect ONCE (auto-launch via analyze_app_support if closed; fall back to host `/usr/bin/python3`
        # AT-SPI2 bridge automatically inside bundled `.deb` / `AppImage` runtimes!)
        try:
            app, launch_err = _get_or_launch_app(app_name)
        except _AtspiBridgeFallbackError:
            return _run_via_system_atspi_bridge(
                app_name=app_name,
                action=action,
                element_name=element_name,
                text_data=text_data,
                steps=steps,
                delay=delay,
                stop_on_error=stop_on_error,
                max_elements=max_elements,
            )
        if not app:
            return f"Error: Could not open or connect to '{app_name}'. {launch_err}"

        # SEQUENCE: run multiple steps in order on the same app connection
        if action == "sequence":
            if isinstance(steps, str):
                try:
                    steps = json.loads(steps)
                except json.JSONDecodeError as exc:
                    return f"Error: Invalid JSON for 'steps': {exc}"
            if not isinstance(steps, list) or not steps:
                return "Error: 'steps' must be a non-empty list of step dicts for 'sequence'."

            results: list[str] = []
            total = len(steps)
            for idx, step in enumerate(steps, start=1):
                if not isinstance(step, dict) or not step.get("action"):
                    msg = f"Step {idx}/{total} failed: each step must be a dict with 'action'."
                    results.append(msg)
                    if stop_on_error:
                        break
                    continue

                step_action = str(step["action"]).strip().lower()
                if step_action == "wait":
                    secs = max(0.0, min(float(step.get("seconds", 0.5)), 10.0))
                    time.sleep(secs)
                    results.append(f"Step {idx}/{total}: Waited {secs}s.")
                    continue

                ok, msg = _execute_action(
                    app,
                    action=step_action,
                    element_name=_first_step_str(
                        step,
                        (
                            "element_name",
                            "element",
                            "target",
                            "name",
                            "field",
                            "label",
                            "placeholder",
                            "input",
                        ),
                    ),
                    text_data=_first_step_str(
                        step, ("text_data", "key", "keys", "shortcut", "text", "value")
                    ),
                    max_elements=max_elements,
                )
                results.append(f"Step {idx}/{total}: {msg}")
                if not ok and stop_on_error:
                    break
                if idx < total and delay > 0:
                    time.sleep(delay)

            return "\n".join(results)

        # Single action
        _, msg = _execute_action(app, action, element_name, text_data, max_elements)
        return msg

    except RuntimeError as exc:
        return f"Error: {exc}"
    except Exception as exc:
        return f"Failed to execute '{action}' on '{app_name}': {exc}"


if __name__ == "__main__":
    import sys

    print("=== Running desktop_app self-tests ===")
    # 1. Safe validation & alias checks
    assert "Error:" in linux_app_controller("", "open")
    assert "Error:" in linux_app_controller("", "close")
    assert "Error:" in linux_app_controller("", "focus")
    assert "does not appear to be running" in linux_app_controller("nonexistent_geno_app_xyz_999", "close")
    assert "gnome-calculator" in _candidate_tokens("calculator")
    assert "gnome-calculator" in _candidate_tokens("الحاسبة")
    print("[PASS] 1. open/close/focus validation & Arabic/English app aliases")

    # 2. Non-destructive list_apps (requires an active desktop D-Bus/AT-SPI2 session)
    if "--live" in sys.argv or os.environ.get("DBUS_SESSION_BUS_ADDRESS"):
        print("\n--- Visible Desktop Apps ---")
        print(linux_app_controller("", "list_apps"))
    else:
        print("[SKIP] 2. list_apps (no active desktop D-Bus session; run inside your desktop session or with `--live`)")

    if "--live" in sys.argv:
        equation_steps = [
            {"action": "click", "element_name": "C"},
            {"action": "click", "element_name": "1"},
            {"action": "click", "element_name": "5"},
            {"action": "click", "element_name": "+"},
            {"action": "click", "element_name": "2"},
            {"action": "click", "element_name": "0"},
            {"action": "click", "element_name": "×"},
            {"action": "click", "element_name": "3"},
            {"action": "click", "element_name": "="},
        ]
        print("\n--- Live Calculator Sequence Test ---")
        print(linux_app_controller("calculator", "sequence", steps=equation_steps))
    else:
        print("\n(Run with `--live` to run the live Calculator AT-SPI2 sequence test.)")
    print("=== desktop_app self-tests complete! ===")
