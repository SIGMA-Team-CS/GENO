"""LangChain @tool definitions wrapping Geno's desktop actions.

Design for speed & low token usage (fits comfortably under 8k TPM limits):
- Clear, self-explanatory tool names (`desktop_app`, `chrome_browser`, `screen_gui`, etc.).
- Compact 1-line descriptions sent on every LLM call (~60% fewer schema tokens).
- Full parameter docs & examples available on demand via `tool_help(tool_name)`.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional, Tuple

from langchain_core.tools import BaseTool, tool

from tools.analyze_app_support import analyze_app_support
from tools.basic_actions import Basic_Actions
from tools.dvice_status import (
    clipboard_manager,
    connectivity_control,
    get_system_status,
    media_control,
)
from tools.firefox_controller import close_firefox, firefox_controller
from tools.linux_app_controller import linux_app_controller
from tools.reminder_tool import (
    notify_reminder,
    reminder_tool,
    start_reminder_watcher,
    stop_reminder_watcher,
)
from tools.run_shell_script import run_shell_script
from tools.screen_controller import screen_controller
from tools.web_app_controller import web_app_controller
from tools.web_search import web_search
from tools.window_and_display import window_and_display

# ---------- Mapping from LangChain tool name -> Geno canonical intent name ----------
TOOL_TO_INTENT: Dict[str, str] = {
    # New concise tool names
    "desktop_app": "desktop.linux_app",
    "chrome_browser": "browser.web_app",
    "firefox_browser": "browser.firefox",
    "screen_gui": "desktop.screen",
    "web_search": "web.search",
    "reminders": "reminder.manage",
    "display_control": "display.control",
    "volume_power": "system.basic_action",
    "media_player": "media.control",
    "network_bluetooth": "connectivity.control",
    "clipboard": "clipboard.manage",
    "system_status": "system.status",
    "run_shell": "shell.run",
    "tool_help": "agent.tool_help",
    # Legacy aliases (for older history/records)
    "analyze_app_support": "app.analyze_support",
    "Basic_Actions": "system.basic_action",
    "get_system_status": "system.status",
    "media_control": "media.control",
    "connectivity_control": "connectivity.control",
    "clipboard_manager": "clipboard.manage",
    "firefox_controller": "browser.firefox",
    "close_firefox": "browser.firefox.close",
    "linux_app_controller": "desktop.linux_app",
    "reminder_tool": "reminder.manage",
    "start_reminder_watcher": "reminder.watcher.start",
    "stop_reminder_watcher": "reminder.watcher.stop",
    "notify_reminder": "reminder.notify",
    "run_shell_script": "shell.run",
    "screen_controller": "desktop.screen",
    "web_app_controller": "browser.web_app",
    "window_and_display": "display.control",
}

# ---------- Full on-demand documentation returned by `tool_help(tool_name)` ----------
_TOOL_DOCS: Dict[str, str] = {
    "desktop_app": (
        "desktop_app (Tier 1 — Native Linux apps via AT-SPI2 / Dogtail)\n"
        "Params: app_name, action, element_name, text_data, steps, delay, max_elements.\n"
        "Actions: open, list_apps, explore, click, double_click, right_click, type, read, press_key, sequence.\n"
        "Auto-launches the app if closed. Call action='explore' first to see exact labels, then click/type/sequence.\n"
        "Example sequence: steps=[{'action':'click','element_name':'5'},{'action':'click','element_name':'+'},{'action':'click','element_name':'='}]."
    ),
    "chrome_browser": (
        "chrome_browser (Tier 1 — Chrome/Chromium/Brave/Electron via Playwright CDP)\n"
        "Params: app_name='chrome', action, element_name, text_data, steps, tab_index, port, max_elements.\n"
        "Actions: open, list_tabs, switch_tab, new_tab, close_tab, navigate, explore, click, type, press_key, read, scroll, back, forward, reload, sequence.\n"
        "Use text_data for URL (navigate), text (type), shortcut like 'Control+l' (press_key), or 'down'/'up' (scroll).\n"
        "Workflow: list_tabs -> switch_tab(tab_index=N) -> explore -> click/type."
    ),
    "firefox_browser": (
        "firefox_browser (Tier 1 — Mozilla Firefox via Selenium)\n"
        "Params: action, element_name, text_data, steps, tab_index, max_elements.\n"
        "Actions: open, navigate, explore, click, type, press_key, read, scroll, back, forward, reload, list_tabs, switch_tab, new_tab, close_tab, close_browser, sequence."
    ),
    "screen_gui": (
        "screen_gui (Tier 2 FALLBACK — Visual OCR + Native Mouse/Keyboard on Wayland & X11)\n"
        "Use ONLY if desktop_app/chrome_browser/firefox_browser failed or missed an element, or to read what is on screen.\n"
        "Params: action, target_text, text_data, x, y, end_x, end_y, end_text, button ('left'|'right'|'middle'), clicks (1|2), occurrence (1..N), clear (bool), press_enter (bool), amount (scroll >0 up, <0 down), horizontal (bool), steps.\n"
        "Actions: inspect (screenshot+OCR with (x,y) coords; optional target_text filter), click_text, click, double_click, right_click, type_text (supports Arabic/Unicode via clipboard+paste), hotkey (e.g. text_data='ctrl+l' or 'enter'), scroll, drag, switch_window, sequence, capabilities."
    ),
    "web_search": (
        "web_search (Live Google search & webpage reader)\n"
        "Params: action ('search'|'fetch'|'search_and_read'), query, url, max_results, max_chars, keep_tab.\n"
        "Call FIRST whenever live/current facts (news, weather, scores, prices, latest releases) are needed."
    ),
    "reminders": (
        "reminders (SQLite reminders & tasks)\n"
        "Params: action ('add'|'list'|'pending'|'completed'|'due'|'complete'|'uncomplete'|'update'|'delete'|'clear_completed'), title, description, details, due_time, in_minutes, in_seconds, reminder_id, notify."
    ),
    "display_control": (
        "display_control (Ubuntu/GNOME display & session)\n"
        "Params: action, value (0..100 for brightness), title, message.\n"
        "Actions: status, brightness_get/set/up/down, theme_get/dark/light/toggle, dnd_get/on/off/toggle, night_light_get/on/off/toggle, display_info, notify, lock_screen, suspend."
    ),
    "volume_power": (
        "volume_power (Audio volume & shutdown)\n"
        "Params: action_type ('set'|'volume up'|'volume down'|'mute'|'unmute'|'shut down'), v (float 0.0..1.0 delta/level, e.g. 0.1)."
    ),
    "media_player": (
        "media_player (Active media playback via playerctl)\n"
        "Params: action ('play-pause'|'next'|'previous')."
    ),
    "network_bluetooth": (
        "network_bluetooth (Wi-Fi & Bluetooth toggle/connect)\n"
        "Params: device_type ('wifi'|'bluetooth'), state ('on'|'off'|'connect'), mac_address (optional)."
    ),
    "clipboard": (
        "clipboard (System clipboard)\n"
        "Params: action ('get'|'set'), text (required for 'set')."
    ),
    "system_status": (
        "system_status (No params) -> returns battery %, charging state, Wi-Fi SSID, and current time."
    ),
    "run_shell": (
        "run_shell (Tier 3 LAST RESORT — short Linux Bash commands)\n"
        "Params: script, timeout (default 10, max 120), cwd.\n"
        "Use ONLY when no dedicated tool applies. Use \"$HOME\" for home paths. Modifying commands require user confirmation."
    ),
}


def get_tool_help(tool_name: str = "") -> str:
    """Return full documentation for one tool, or list all tool names if omitted."""
    key = (tool_name or "").strip().lower()
    if not key:
        return "Available tools: " + ", ".join(_TOOL_DOCS.keys())
    if key in _TOOL_DOCS:
        return _TOOL_DOCS[key]
    # Friendly alias lookup
    for name, doc in _TOOL_DOCS.items():
        if key in name or name in key:
            return doc
    return f"Unknown tool '{tool_name}'. Available tools: {', '.join(_TOOL_DOCS.keys())}"


_SHELL_CONFIRMED: ContextVar[bool] = ContextVar("_SHELL_CONFIRMED", default=False)


@contextmanager
def shell_confirmation_granted() -> Iterator[None]:
    """Temporarily mark the current `run_shell` invocation as user-approved."""
    token = _SHELL_CONFIRMED.set(True)
    try:
        yield
    finally:
        _SHELL_CONFIRMED.reset(token)


def _run_shell_lc(
    script: str,
    timeout: float = 10,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    confirm_cb = (lambda _: True) if _SHELL_CONFIRMED.get() else None
    if cwd is None:
        return run_shell_script(script=script, timeout=timeout, confirm=confirm_cb)
    return run_shell_script(script=script, timeout=timeout, cwd=cwd, confirm=confirm_cb)


def _display_control_lc(
    action: str,
    value: Optional[int] = None,
    title: str = "GENO",
    message: str = "",
) -> str:
    return window_and_display(
        action=action,
        value=value,
        title=title,
        message=message,
    )


# ---------- Compact 1-line LangChain tool wrappers (low token footprint) ----------
desktop_app_tool = tool(
    "desktop_app",
    description="Native Linux apps (AT-SPI2, Tier 1). Actions: open, list_apps, explore, click, type, read, press_key, sequence.",
)(linux_app_controller)

chrome_browser_tool = tool(
    "chrome_browser",
    description="Chrome/Chromium/Electron apps (Playwright, Tier 1). Actions: open, list_tabs, switch_tab, navigate, explore, click, type, sequence.",
)(web_app_controller)

firefox_browser_tool = tool(
    "firefox_browser",
    description="Firefox browser (Selenium, Tier 1). Actions: open, list_tabs, switch_tab, navigate, explore, click, type, close_browser, sequence.",
)(firefox_controller)

screen_gui_tool = tool(
    "screen_gui",
    description="Visual OCR + mouse/keyboard FALLBACK (Tier 2 only after Tier 1 fails or to read screen). Actions: inspect, click_text, click, right_click, double_click, type_text, hotkey, scroll, drag, sequence.",
)(screen_controller)

web_search_tool = tool(
    "web_search",
    description="Live Google search & webpage fetch. Actions: search, fetch, search_and_read.",
)(web_search)

reminders_tool = tool(
    "reminders",
    description="Manage reminders/tasks. Actions: add, list, pending, completed, due, complete, update, delete.",
)(reminder_tool)

display_control_tool = tool(
    "display_control",
    description="Display & GNOME settings: status, brightness_set/up/down, theme_dark/light, dnd_on/off, night_light, notify, lock_screen, suspend.",
)(_display_control_lc)

volume_power_tool = tool(
    "volume_power",
    description="System volume & power. action_type: set, volume up, volume down, mute, unmute, shut down.",
)(Basic_Actions)

media_player_tool = tool(
    "media_player",
    description="Media playback control: play-pause, next, previous.",
)(media_control)

network_bluetooth_tool = tool(
    "network_bluetooth",
    description="Toggle Wi-Fi or Bluetooth (on/off) or connect Bluetooth device.",
)(connectivity_control)

clipboard_tool = tool(
    "clipboard",
    description="System clipboard: get or set text.",
)(clipboard_manager)

system_status_tool = tool(
    "system_status",
    description="Get battery level, charging state, Wi-Fi SSID, and current time.",
)(get_system_status)

run_shell_tool = tool(
    "run_shell",
    description="LAST RESORT (Tier 3): run short Linux Bash script when no dedicated tool applies.",
)(_run_shell_lc)

tool_help_tool = tool(
    "tool_help",
    description="Get full parameters, actions, and examples for any tool by name.",
)(get_tool_help)

# Backwards-compatible exports for any caller importing old tool variables
linux_app_controller_tool = desktop_app_tool
web_app_controller_tool = chrome_browser_tool
firefox_controller_tool = firefox_browser_tool
screen_controller_tool = screen_gui_tool
run_shell_script_tool = run_shell_tool
window_and_display_tool = display_control_tool
reminder_tool_lc = reminders_tool
basic_actions_tool = volume_power_tool
get_system_status_tool = system_status_tool
media_control_tool = media_player_tool
connectivity_control_tool = network_bluetooth_tool
clipboard_manager_tool = clipboard_tool


def get_langchain_tools() -> List[BaseTool]:
    """Return the lean, clear list of LangChain tools available to the Geno agent."""
    return [
        desktop_app_tool,
        chrome_browser_tool,
        firefox_browser_tool,
        screen_gui_tool,
        web_search_tool,
        reminders_tool,
        display_control_tool,
        volume_power_tool,
        media_player_tool,
        network_bluetooth_tool,
        clipboard_tool,
        system_status_tool,
        run_shell_tool,
        tool_help_tool,
    ]


def tool_call_to_intent_parts(tool_name: str, tool_args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Convert a LangChain tool call (name, args) into a Geno (intent_name, entities) pair."""
    intent_name = TOOL_TO_INTENT.get(tool_name, tool_name)
    entities = dict(tool_args or {})
    return intent_name, entities
