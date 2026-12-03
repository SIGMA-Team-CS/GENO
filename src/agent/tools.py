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
from tools.smart_file_navigator import file_manager, smart_file_navigator
from tools.vision_ocr_tool import vision_and_ocr_tool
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
    "vision_ocr": "desktop.vision_ocr",
    "file_manager": "desktop.file_manager",
    "file_search": "desktop.file_manager",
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

# ---------- Full on-demand documentation returned by `tool_help(tool_name)` & auto-injected into Sub-Agents ----------
_TOOL_DOCS: Dict[str, str] = {
    "desktop_app": (
        "desktop_app (Tier 1 — Native Linux apps & GNOME Settings via AT-SPI2)\n"
        "Params: app_name, action, element_name, text_data, steps, delay, max_elements.\n"
        "Actions: open, list_apps, explore, click, double_click, right_click, type, read, press_key, sequence.\n"
        "GNOME Settings shortcut: action='open', app_name='gnome-control-center', text_data='system' (Region & Language is inside 'system'; also 'keyboard', 'wifi', 'bluetooth', 'sound', 'display', 'mouse', 'power', 'background', 'privacy').\n"
        "Workflow: open -> explore ONCE -> click/type/sequence using exact labels."
    ),
    "chrome_browser": (
        "chrome_browser (Tier 1 — Chrome/Chromium/YouTube/Electron via Playwright CDP)\n"
        "Params: app_name='chrome', action, element_name, text_data (or url for navigate), steps, tab_index, max_elements.\n"
        "Actions: open, list_tabs, switch_tab, new_tab, close_tab, navigate, explore, click, type, press_key, read, scroll, back, forward, reload, sequence.\n"
        "YouTube shortcut: navigate to 'https://www.youtube.com/results?search_query=<query>', explore once, check (playlist)/(video) tags, click [gN] until URL has '/watch?v='.\n"
        "Click returns the current page title & URL."
    ),
    "firefox_browser": (
        "firefox_browser (Tier 1 — Mozilla Firefox via Selenium)\n"
        "Params: action, element_name, text_data (or url for navigate), steps, tab_index, max_elements.\n"
        "Actions: open, navigate, explore, click, type, press_key, read, scroll, back, forward, reload, list_tabs, switch_tab, new_tab, close_tab, close_browser, sequence."
    ),
    "screen_gui": (
        "screen_gui (Tier 2 — Visual OCR + Direct Mouse/Keyboard on Wayland & X11)\n"
        "Params: action, target_text, text_data, x, y, end_x, end_y, end_text, button ('left'|'right'|'middle'), clicks (1|2), occurrence (1..N), clear (bool), press_enter (bool), amount (scroll >0 up, <0 down), horizontal (bool), steps.\n"
        "Actions: inspect (returns [BUTTON]/[INPUT]/[ROW] clickable items vs [LABEL]/[TEXT] read-only text with (x,y) coords), click_text, click, double_click, right_click, type_text (supports x,y + press_enter=True in ONE call & Arabic via clipboard), hotkey (text_data='ctrl+l'|'enter'), scroll, drag, switch_window, sequence.\n"
        "RULE: NEVER click a [LABEL] or [TEXT] heading — click the adjacent [BUTTON]/[INPUT]/[ROW] control next to or below it!"
    ),
    "vision_ocr": (
        "vision_ocr (Visual Perception & Document Reader — Screen, Front Camera, PDF/Word)\n"
        "Params: action ('screen'|'camera'|'document'|'image'), prompt, file_path, camera_index (0), save_path, max_chars.\n"
        "Use 'camera' for front webcam photo, 'document' to read/explain a PDF or Word (.docx/.odt) file (explicit path or auto-detected open document), 'screen' for visual description+OCR."
    ),
    "file_manager": (
        "file_manager (Full Local File & Folder Manager — NO terminal needed!)\n"
        "Params: action ('search'|'list'|'create_folder'|'create_file'|'append_file'|'read_file'|'move'|'copy'|'delete'|'info'), "
        "path (file/folder path or alias like 'Desktop/notes.txt', 'سطح المكتب/ملف', '~/H'), destination (for move/copy), content (for create_file/append_file), "
        "query, similar_names (list of alternative Arabic+English spellings for search), search_path, file_types (e.g. ['.pdf','.docx']), include_folders, max_results, overwrite.\n"
        "ALWAYS use `file_manager` FIRST to create folders/files, write/read/append text files, list folders, rename/move/copy/delete, or fuzzy-search files — NEVER jump to `run_shell` for normal file operations!"
    ),
    "web_search": (
        "web_search (Live Google Search & Webpage Reader)\n"
        "Params: action ('search'|'fetch'|'search_and_read'), query, url, max_results, max_chars.\n"
        "Use for any live/current facts (today's news, weather, prices, exchange rates, match scores, schedules)."
    ),
    "reminders": (
        "reminders (SQLite Personal Organizer & Timed Alarms)\n"
        "Params: action ('add'|'list'|'pending'|'completed'|'due'|'complete'|'uncomplete'|'update'|'delete'|'clear_completed'), title, description, details, due_time (ISO or natural Arabic/English like 'يوم السبت الساعة 1 مساءً' / 'tomorrow 09:30'), in_minutes, in_seconds, reminder_id, notify."
    ),
    "display_control": (
        "display_control (Ubuntu/GNOME Display & Session Settings)\n"
        "Params: action, value (0..100 for brightness), title, message.\n"
        "Actions: status, brightness_get/set/up/down, theme_get/dark/light/toggle, dnd_get/on/off/toggle, night_light_get/on/off/toggle, display_info, notify, lock_screen, suspend."
    ),
    "volume_power": (
        "volume_power (System Audio Volume & Shutdown)\n"
        "Params: action_type ('set'|'volume up'|'volume down'|'mute'|'unmute'|'shut down'), v (float 0.0..1.0 level/delta, e.g. 0.1)."
    ),
    "media_player": (
        "media_player (Active Media Playback via playerctl)\n"
        "Params: action ('play-pause'|'next'|'previous')."
    ),
    "network_bluetooth": (
        "network_bluetooth (Wi-Fi & Bluetooth Control)\n"
        "Params: device_type ('wifi'|'bluetooth'), state ('on'|'off'|'connect'), mac_address (optional)."
    ),
    "clipboard": (
        "clipboard (System Clipboard)\n"
        "Params: action ('get'|'set'), text (required for 'set')."
    ),
    "system_status": (
        "system_status (No params) -> returns battery %, charging state, Wi-Fi SSID, and current time."
    ),
    "run_shell": (
        "run_shell (Tier 3 LAST RESORT — Short Linux Bash Command)\n"
        "Params: script, timeout (default 10, max 120), cwd.\n"
        "Use ONLY when no dedicated tool applies. Use \"$HOME\" for home paths. Never run dummy commands like `echo 'done'`."
    ),
}

# Ultra-compact 1-line tool catalog given to Parent Agent (keeps Parent token usage tiny!)
_PARENT_TOOL_CATALOG: Dict[str, str] = {
    "chrome_browser": "Chrome/YouTube/websites automation (Playwright)",
    "firefox_browser": "Firefox browser automation (Selenium)",
    "desktop_app": "Native Linux apps & GNOME Settings panels (AT-SPI2)",
    "screen_gui": "Screen OCR + direct mouse click/scroll/drag & keyboard typing",
    "vision_ocr": "Visual screen description, front webcam photo, open PDF/Word reader",
    "file_manager": "Full file & folder manager: create/write/read/move/copy/delete/list & fuzzy search",
    "web_search": "Live Google search & webpage reader for current facts/news/prices",
    "reminders": "Save, list, update, or delete timed reminders in SQLite",
    "volume_power": "System volume up/down/set/mute/unmute and shutdown",
    "display_control": "Brightness, dark/light theme, DND, night light, lock/suspend",
    "media_player": "Play/pause, next, or previous media track",
    "network_bluetooth": "Toggle Wi-Fi or Bluetooth on/off or connect device",
    "clipboard": "Read or write system clipboard text",
    "system_status": "Battery percentage, charging state, Wi-Fi SSID, current time",
    "run_shell": "Last-resort Linux Bash script when no dedicated tool applies",
}

_TOOL_NAME_ALIASES: Dict[str, str] = {
    "web_app_controller": "chrome_browser",
    "chrome": "chrome_browser",
    "firefox_controller": "firefox_browser",
    "firefox": "firefox_browser",
    "linux_app_controller": "desktop_app",
    "screen_controller": "screen_gui",
    "vision_and_ocr_tool": "vision_ocr",
    "smart_file_navigator": "file_manager",
    "file_search": "file_manager",
    "files": "file_manager",
    "file_navigator": "file_manager",
    "reminder_tool": "reminders",
    "window_and_display": "display_control",
    "basic_actions": "volume_power",
    "media_control": "media_player",
    "connectivity_control": "network_bluetooth",
    "clipboard_manager": "clipboard",
    "get_system_status": "system_status",
    "run_shell_script": "run_shell",
    "shell": "run_shell",
}


def resolve_tool_alias(name: str) -> str:
    """Resolve a canonical or legacy tool name to its active GENO LangChain tool name."""
    key = (name or "").strip().lower()
    if key in _TOOL_DOCS:
        return key
    return _TOOL_NAME_ALIASES.get(key, key)


def get_parent_tool_catalog() -> str:
    """Return a concise 1-line-per-tool catalog for the Parent Orchestrator (low token cost)."""
    return "\n".join(f"- {name}: {desc}" for name, desc in _PARENT_TOOL_CATALOG.items())


def get_tool_docs_for(tool_names: Any) -> str:
    """Return full parameter documentation ONLY for the requested tool names (auto-injected into Sub-Agents)."""
    blocks: List[str] = []
    seen: set[str] = set()
    for raw in tool_names or []:
        canonical = resolve_tool_alias(str(raw))
        if canonical in seen or canonical not in _TOOL_DOCS:
            continue
        seen.add(canonical)
        blocks.append(_TOOL_DOCS[canonical])
    return "\n\n".join(blocks)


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

vision_ocr_tool = tool(
    "vision_ocr",
    description="See screen, capture front camera photo, or read/explain open PDF/Word (.pdf/.docx/.odt) documents. Actions: screen, camera, document, image.",
)(vision_and_ocr_tool)

file_manager_tool = tool(
    "file_manager",
    description="Full local File & Folder Manager (no terminal needed): create_folder, create_file, append_file, read_file, list, move, copy, delete, info, and smart fuzzy search.",
)(file_manager)
file_search_tool = file_manager_tool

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
        vision_ocr_tool,
        file_manager_tool,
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
