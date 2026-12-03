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
import re
import shutil
import subprocess
import time
from typing import Any, Optional

try:
    from .analyze_app_support import (
        _load_dogtail_rawinput,
        _load_dogtail_root,
        analyze_app_support,
    )
except ImportError:
    from analyze_app_support import (  # type: ignore[no-redef]
        _load_dogtail_rawinput,
        _load_dogtail_root,
        analyze_app_support,
    )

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
                        from .screen_controller import _read_clipboard, _write_clipboard
                    except ImportError:
                        from screen_controller import _read_clipboard, _write_clipboard  # type: ignore[no-redef]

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


def linux_app_controller(
    app_name: str = "",
    action: str = "list_apps",
    element_name: str = "",
    text_data: str = "",
    steps: Optional[list[dict[str, Any]] | str] = None,
    delay: float = 0.15,
    stop_on_error: bool = True,
    max_elements: int = 80,
) -> str:
    action = action.strip().lower()

    try:
        # LIST_APPS
        if action == "list_apps":
            root = _load_dogtail_root()
            apps = [_safe_str(a, "name") for a in root.applications() if _safe_str(a, "name")]
            if not apps:
                return "No applications are currently visible to AT-SPI2."
            return "Visible Applications:\n" + "\n".join(dict.fromkeys(apps))

        # Fast-path direct GNOME Settings panel launch (e.g. Language -> `gnome-control-center system`)
        if action in {"open", "launch"}:
            panel_msg = _try_open_gnome_settings_panel(app_name, f"{text_data} {element_name}")
            if panel_msg:
                return panel_msg

        # Connect ONCE (auto-launch via analyze_app_support if closed)
        app, launch_err = _get_or_launch_app(app_name)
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
    # Runs the entire equation in ONE `sequence` call (auto-launches Calculator if closed!)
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

    print("--- Running Calculator Sequence Test ---")
    print(linux_app_controller("calculator", "sequence", steps=equation_steps))
    print("--- Test Complete ---")
