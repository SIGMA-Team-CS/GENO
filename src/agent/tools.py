"""LangChain @tool definitions wrapping Geno's desktop actions."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional, Tuple
from langchain_core.tools import BaseTool, tool

from tools.analyze_app_support import analyze_app_support
from tools.basic_actions import Basic_Actions
from tools.dvice_status import (
    get_system_status,
    media_control,
    connectivity_control,
    clipboard_manager,
)
from tools.firefox_controller import firefox_controller, close_firefox
from tools.linux_app_controller import linux_app_controller
from tools.reminder_tool import (
    reminder_tool,
    start_reminder_watcher,
    stop_reminder_watcher,
    notify_reminder,
)
from tools.run_shell_script import run_shell_script
from tools.screen_controller import screen_controller
from tools.web_app_controller import web_app_controller
from tools.web_search import web_search
from tools.window_and_display import window_and_display




# ----------Mapping from LangChain tool function name -> Geno canonical intent name-----------------
TOOL_TO_INTENT: Dict[str, str] = {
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
    "web_search": "web.search",
    "window_and_display": "display.control",
}

#---------------------- tool loading and description----------------------
analyze_app_support_tool = tool(
    description=(
        "Checks whether an app supports AT-SPI2, Playwright, or both (and launches it if closed to detect support). "
        "Input: app_name (str)."
    )
)(analyze_app_support)
basic_actions_tool = tool(
    description=(
        "Controls volume or shuts down the system via PulseAudio/subprocess. "
        "Actions (action_type): 'set', 'volume up', 'volume down', 'mute', 'unmute', 'shut down'. "
        "Input: v (float volume level/delta, e.g. 0.1)."
    )
)(Basic_Actions)
get_system_status_tool = tool(
    description="Returns battery percentage, charging state, Wi-Fi status/SSID, and current time."
)(get_system_status)
media_control_tool = tool(
    description="Controls active media playback using playerctl. Actions: 'play-pause', 'next', 'previous'."
)(media_control)
connectivity_control_tool = tool(
    description=(
        "Toggles Wi-Fi or Bluetooth ('on'/'off') or connects to a Bluetooth device ('connect' with mac_address). "
        "Inputs: device_type, state, mac_address (optional)."
    )
)(connectivity_control)
clipboard_manager_tool = tool(
    description=(
        "Manages the system clipboard: reads text ('get') or copies text ('set' with text). "
        "Inputs: action, text (optional)."
    )
)(clipboard_manager)
firefox_controller_tool = tool(
    description=(
        "Controls Mozilla Firefox on Ubuntu via Selenium. "
        "Actions: open, navigate, explore, click, type, press_key, read, scroll, back, forward, reload, "
        "list_tabs, switch_tab, new_tab, close_tab, close_browser, sequence. "
        "Key params: action, element_name, text_data (URL/text/key), steps, tab_index."
    )
)(firefox_controller)
close_firefox_tool = tool(
    description="Closes GENO's managed Firefox browser session."
)(close_firefox)
linux_app_controller_tool = tool(
    description=(
        "PREFERRED tool to open and interact with native Ubuntu/GTK/Qt desktop apps (Calculator, Files, Settings, etc.) "
        "via AT-SPI2 (Dogtail). Automatically launches the app if closed. Use action='open' to just launch, or "
        "action='sequence' with steps=[{'action':'click','element_name':...}, ...] to perform multi-step UI tasks (like calculations in Calculator). "
        "Actions: open, list_apps, explore, click, double_click, right_click, type, read, press_key, sequence. "
        "Key params: app_name, action, element_name, text_data, steps."
    )
)(linux_app_controller)
reminder_tool_lc = tool(
    description=(
        "Manages reminders and tasks in GENO's SQLite DB. "
        "Actions: add, list, pending, completed, due, complete, uncomplete, update, delete, clear_completed. "
        "Key params: action, title, description, details, due_time, in_minutes, in_seconds, reminder_id, notify."
    )
)(reminder_tool)
_SHELL_CONFIRMED: ContextVar[bool] = ContextVar("_SHELL_CONFIRMED", default=False)


@contextmanager
def shell_confirmation_granted() -> Iterator[None]:
    """Temporarily mark the current run_shell_script invocation as user-approved."""
    token = _SHELL_CONFIRMED.set(True)
    try:
        yield
    finally:
        _SHELL_CONFIRMED.reset(token)


def _start_reminder_watcher_lc(idle_check_seconds: float = 60.0) -> None:
    return start_reminder_watcher(idle_check_seconds=idle_check_seconds)


def _run_shell_script_lc(
    script: str,
    timeout: float = 10,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    confirm_cb = (lambda _: True) if _SHELL_CONFIRMED.get() else None
    if cwd is None:
        return run_shell_script(script=script, timeout=timeout, confirm=confirm_cb)
    return run_shell_script(script=script, timeout=timeout, cwd=cwd, confirm=confirm_cb)


def _window_and_display_lc(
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


start_reminder_watcher_tool = tool(
    "start_reminder_watcher",
    description="Starts the background thread that triggers reminders at their exact due_time. Optional: idle_check_seconds.",
)(_start_reminder_watcher_lc)
stop_reminder_watcher_tool = tool(
    description="Stops the background reminder watcher thread cleanly."
)(stop_reminder_watcher)
notify_reminder_tool = tool(
    description="Sends an Ubuntu desktop notification for a reminder dict via notify-send."
)(notify_reminder)
run_shell_script_tool = tool(
    "run_shell_script",
    description=(
        "LAST RESORT ONLY: Runs short Linux Bash commands (default timeout: 10s, max: 120s) ONLY when no other "
        "dedicated tool can do the job (e.g., custom file/system/git/dev terminal commands). "
        "NEVER use this to open/control desktop apps (use linux_app_controller), browsers/Electron apps "
        "(use firefox_controller/web_app_controller), volume, Wi-Fi/Bluetooth, display, media, clipboard, reminders, "
        "web search, or simple math. "
        "Key params: script, timeout, cwd."
    ),
)(_run_shell_script_lc)
web_app_controller_tool = tool(
    description=(
        "Controls Chromium browsers (Chrome, Brave, Edge) or Electron apps (VS Code, Discord, etc.) via Playwright CDP. "
        "Actions: open, list_tabs, switch_tab, new_tab, close_tab, navigate, explore, click, type, press_key, read, "
        "scroll, back, forward, reload, sequence. "
        "Key params: app_name, action, element_name, text_data (required for navigate URL, type text, press_key shortcut like 'Control+Shift+I', or scroll direction), steps, tab_index, port."
    )
)(web_app_controller)
web_search_tool = tool(
    description=(
        "Searches Google in GENO's Chrome (extracting AI Overview, Direct Answer, and Top Results) or fetches a URL's text. "
        "ALWAYS call this FIRST before answering OR writing files whenever the user asks for live/current info "
        "(today's news, weather, match schedules, prices, latest releases). "
        "Actions: search, fetch, search_and_read. "
        "Key params: action, query, url, max_results, max_chars, keep_tab."
    )
)(web_search)
window_and_display_tool = tool(
    "window_and_display",
    description=(
        "Controls Ubuntu/GNOME display, brightness, theme, Do Not Disturb, Night Light, notifications, and session. "
        "Actions: status, brightness_get/set/up/down, theme_get/dark/light/toggle, dnd_get/on/off/toggle, "
        "night_light_get/on/off/toggle, display_info, notify, lock_screen, suspend. "
        "Key params: action, value, title, message."
    ),
)(_window_and_display_lc)
screen_controller_tool = tool(
    description=(
        "STRICTLY FALLBACK visual OCR + mouse/keyboard controller for Linux (Wayland & X11). "
        "PRIORITY ORDER: ALWAYS try linux_app_controller (AT-SPI2) for native apps or web_app_controller/firefox_controller (Playwright/Selenium) for browsers FIRST. "
        "Use screen_controller ONLY when: (1) AT-SPI2 or Playwright/Selenium failed or could not find/click the target element (e.g., YouTube video cards/controls, custom settings dialogs, canvas UI), "
        "OR (2) the user explicitly asks what is visible on their screen right now. "
        "Actions: inspect (screenshot + OCR listing visible text & (x, y) coords; optional target_text filter), "
        "click_text (OCR-find target_text & click), click (exact x, y), double_click, right_click, "
        "type_text (supports Arabic/Unicode via clipboard+paste; optional target_text/x/y, clear, press_enter), "
        "hotkey (e.g. text_data='ctrl+l' or 'enter'), scroll (amount>0 up, <0 down), drag, switch_window, "
        "sequence (multi-step list), capabilities. "
        "Key params: action, target_text, text_data, x, y, clear, press_enter, amount, steps."
    )
)(screen_controller)

#------------------------------------------------------------------------------
def get_langchain_tools() -> List[BaseTool]:
    """Return the complete list of LangChain tools available to the Geno agent."""
    return [
        analyze_app_support_tool,
        basic_actions_tool,
        get_system_status_tool,
        media_control_tool,
        connectivity_control_tool,
        clipboard_manager_tool,
        firefox_controller_tool,
        close_firefox_tool,
        linux_app_controller_tool,
        screen_controller_tool,
        reminder_tool_lc,
        start_reminder_watcher_tool,
        stop_reminder_watcher_tool,
        notify_reminder_tool,
        web_app_controller_tool,
        web_search_tool,
        window_and_display_tool,
        run_shell_script_tool,
    ] #-------------->send tool------------------


def tool_call_to_intent_parts(tool_name: str, tool_args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Convert a LangChain tool call (name, args) into a Geno (intent_name, entities) pair."""
    intent_name = TOOL_TO_INTENT.get(tool_name, tool_name)
    entities = dict(tool_args or {})
    return intent_name, entities