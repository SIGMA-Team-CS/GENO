"""LangChain @tool definitions wrapping Geno's desktop actions."""
from __future__ import annotations
from typing import Any, Dict, List, Tuple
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
        "Actions: navigate, explore, click, type, press_key, read, scroll, back, forward, reload, "
        "list_tabs, switch_tab, new_tab, close_tab, close_browser, sequence. "
        "Key params: action, element_name, text_data, steps, tab_index."
    )
)(firefox_controller)
close_firefox_tool = tool(
    description="Closes GENO's managed Firefox browser session."
)(close_firefox)
linux_app_controller_tool = tool(
    description=(
        "Controls native Ubuntu/GTK/Qt desktop apps (Calculator, Files, Settings, etc.) via AT-SPI2 (Dogtail). "
        "Actions: list_apps, explore, click, double_click, right_click, type, read, press_key, sequence. "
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
start_reminder_watcher_tool = tool(
    description="Starts the background thread that triggers reminders at their exact due_time. Optional: idle_check_seconds."
)(start_reminder_watcher)
stop_reminder_watcher_tool = tool(
    description="Stops the background reminder watcher thread cleanly."
)(stop_reminder_watcher)
notify_reminder_tool = tool(
    description="Sends an Ubuntu desktop notification for a reminder dict via notify-send."
)(notify_reminder)
run_shell_script_tool = tool(
    description=(
        "Runs Bash scripts on Linux with safety checks (denies destructive/secret commands, asks confirmation for "
        "modifying/code commands, runs read-only directly). "
        "Key params: script, timeout, cwd, confirm."
    )
)(run_shell_script)
web_app_controller_tool = tool(
    description=(
        "Controls Chromium browsers (Chrome, Brave, Edge) or Electron apps (VS Code, Discord, etc.) via Playwright CDP. "
        "Actions: list_tabs, switch_tab, new_tab, close_tab, navigate, explore, click, type, press_key, read, "
        "scroll, back, forward, reload, sequence. "
        "Key params: app_name, action, element_name, text_data, steps, tab_index, port."
    )
)(web_app_controller)
web_search_tool = tool(
    description=(
        "Searches Google in GENO's Chrome (extracting AI Overview, Direct Answer, and Top Results) or fetches a URL's text. "
        "Actions: search, fetch, search_and_read. "
        "Key params: action, query, url, max_results, max_chars, keep_tab."
    )
)(web_search)
window_and_display_tool = tool(
    description=(
        "Controls Ubuntu/GNOME display, brightness, theme, Do Not Disturb, Night Light, notifications, and session. "
        "Actions: status, brightness_get/set/up/down, theme_get/dark/light/toggle, dnd_get/on/off/toggle, "
        "night_light_get/on/off/toggle, display_info, notify, lock_screen, suspend. "
        "Key params: action, value, title, message, confirm."
    )
)(window_and_display)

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
        reminder_tool_lc,
        start_reminder_watcher_tool,
        stop_reminder_watcher_tool,
        notify_reminder_tool,
        run_shell_script_tool,
        web_app_controller_tool,
        web_search_tool,
        window_and_display_tool,
    ] #-------------->send tool------------------


def tool_call_to_intent_parts(tool_name: str, tool_args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Convert a LangChain tool call (name, args) into a Geno (intent_name, entities) pair."""
    intent_name = TOOL_TO_INTENT.get(tool_name, tool_name)
    entities = dict(tool_args or {})
    return intent_name, entities