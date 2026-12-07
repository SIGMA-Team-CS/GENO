"""LangChain @tool definitions wrapping Geno's Linux desktop actions.

Design for clarity, reliability, and low token usage (fits well under 8k TPM limits):
- Consolidated, domain-aligned tools (11 core tools + on-demand `tool_help`):
    * `browser`         : Unified web browser control (defaults to OS default browser!).
    * `web_search`      : Live Google search & page reader (uses OS default browser!).
    * `desktop_app`     : Open, close, focus, list & control native Linux apps (AT-SPI2).
    * `file_manager`    : Full local file/folder manager (Trash delete, xdg-open, fuzzy search).
    * `system_power`    : Safe Linux power & session control (lock, suspend, reboot, shutdown, logout).
    * `audio_media`     : PipeWire/PulseAudio volume (0..100%), mic mute & MPRIS media playback.
    * `system_settings` : Display/GNOME settings, screenshot, Wi-Fi/Bluetooth, clipboard & status.
    * `screen_gui`      : Tier 2 visual OCR + direct mouse/keyboard control (Wayland & X11).
    * `vision_ocr`      : Visual screen description, webcam photo, open PDF/Word reader.
    * `reminders`       : SQLite personal organizer & timed alarms.
    * `run_shell`       : Tier 3 last-resort Linux Bash execution (confirmation-guarded).
- Full backwards-compatible aliases in `TOOL_TO_INTENT` & `_TOOL_NAME_ALIASES`.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional, Tuple

from langchain_core.tools import BaseTool, tool

from tools.audio_media import audio_media
from tools.browser import browser_controller
from tools.desktop_app import linux_app_controller
from tools.file_manager import file_manager, smart_file_navigator
from tools.reminders import (
    notify_reminder,
    reminder_tool,
    start_reminder_watcher,
    stop_reminder_watcher,
)
from tools.run_shell import run_shell_script
from tools.screen_gui import screen_controller
from tools.system_power import system_power
from tools.system_settings import system_settings
from tools.vision_ocr import vision_and_ocr_tool
from tools.web_search import web_search

# ---------- Mapping from LangChain tool name -> Geno canonical intent name ----------
TOOL_TO_INTENT: Dict[str, str] = {
    # Consolidated primary tools
    "browser": "browser.unified",
    "desktop_app": "desktop.linux_app",
    "screen_gui": "desktop.screen",
    "vision_ocr": "desktop.vision_ocr",
    "file_manager": "desktop.file_manager",
    "web_search": "web.search",
    "reminders": "reminder.manage",
    "system_power": "system.power",
    "audio_media": "system.audio_media",
    "system_settings": "system.settings",
    "run_shell": "shell.run",
    "tool_help": "agent.tool_help",
    # Legacy aliases (for older history/records & tests)
    "chrome_browser": "browser.unified",
    "firefox_browser": "browser.unified",
    "file_search": "desktop.file_manager",
    "display_control": "system.settings",
    "volume_power": "system.audio_media",
    "media_player": "system.audio_media",
    "network_bluetooth": "system.settings",
    "clipboard": "system.settings",
    "system_status": "system.settings",
    "analyze_app_support": "app.analyze_support",
    "Basic_Actions": "system.audio_media",
    "get_system_status": "system.settings",
    "media_control": "system.audio_media",
    "connectivity_control": "system.settings",
    "clipboard_manager": "system.settings",
    "firefox_controller": "browser.unified",
    "close_firefox": "browser.firefox.close",
    "linux_app_controller": "desktop.linux_app",
    "reminder_tool": "reminder.manage",
    "start_reminder_watcher": "reminder.watcher.start",
    "stop_reminder_watcher": "reminder.watcher.stop",
    "notify_reminder": "reminder.notify",
    "run_shell_script": "shell.run",
    "screen_controller": "desktop.screen",
    "web_app_controller": "browser.unified",
    "window_and_display": "system.settings",
}

# ---------- Full on-demand documentation returned by `tool_help(tool_name)` & auto-injected into Sub-Agents ----------
_TOOL_DOCS: Dict[str, str] = {
    "browser": (
        "browser (Tier 1 — Unified Linux Web Browser Control; automatically uses the OS default browser!)\n"
        "Params: action, browser ('default'|'firefox'|'chrome'|'chromium'|'brave'|'edge'|Electron app like 'discord'/'vscode'), element_name, text_data (or url for navigate), steps, tab_index, max_elements.\n"
        "Actions: open, navigate, explore, click, type, press_key, read, scroll, back, forward, reload, list_tabs, switch_tab, new_tab, close_tab, close_browser, default_browser, sequence.\n"
        "RULE 1: Leave browser='default' unless the user explicitly names a specific browser (e.g. 'firefox' or 'chrome') or you are staying in an active session.\n"
        "RULE 2: NEVER use close_tab or close_browser to skip or dismiss an ad, banner, or popup! To skip an ad or dismiss a popup, ALWAYS call explore and click the Skip/Close/Dismiss button on the page instead. Only use close_tab when the user explicitly asks to close the tab.\n"
        "RULE 3: NEVER guess or invent creator/channel/profile/item URL slugs (like /c/Name, /@Name, /user/Name, or /watch?v=...)! ALWAYS open the website's search page (e.g. search_query=<name> or use its search bar), call explore to see the REAL (channel)/profile/item links and their (meta: \"...\") creator/date details, use Filters/Sort or the REAL creator (channel)/profile page when asked for latest/newest/by creator, and click the verified target [gN]."
    ),
    "desktop_app": (
        "desktop_app (Tier 1 — Open/Close/Focus ANY Linux app & control native UI via AT-SPI2)\n"
        "Params: app_name, action, element_name, text_data, steps, delay, max_elements.\n"
        "Actions: open, close (use text_data='force' only if needed), focus, list_apps, explore, click, double_click, right_click, type, read, press_key, sequence.\n"
        "GNOME Settings shortcut: action='open', app_name='gnome-control-center', text_data='system' (Region & Language is inside 'system'; also 'keyboard', 'wifi', 'bluetooth', 'sound', 'display', 'mouse', 'power', 'background', 'privacy').\n"
        "Workflow: open/close/focus works for ALL Linux apps (Native, Snap, Flatpak); for UI clicks call explore ONCE then click/type/sequence."
    ),
    "screen_gui": (
        "screen_gui (Tier 2 — Visual OCR + Direct Mouse/Keyboard on Wayland & X11)\n"
        "Params: action, target_text, text_data, x, y, end_x, end_y, end_text, button ('left'|'right'|'middle'), clicks (1|2), occurrence (1..N), clear (bool), press_enter (bool), amount (scroll >0 up, <0 down), horizontal (bool), steps.\n"
        "Actions: inspect (returns [BUTTON]/[INPUT]/[ROW]/[VIDEO] clickable items vs [LABEL]/[TEXT] read-only text with (x,y) coords), click_text, click, double_click, right_click, type_text (supports x,y + press_enter=True in ONE call & Arabic via clipboard), hotkey (text_data='ctrl+l'|'enter'), scroll, drag, switch_window, sequence.\n"
        "RULE: NEVER click a [LABEL] or [TEXT] heading — click the adjacent [BUTTON]/[INPUT]/[ROW]/[VIDEO] control next to or below it!"
    ),
    "vision_ocr": (
        "vision_ocr (Visual Perception & Document Reader — Screen, Front Camera, PDF/Word)\n"
        "Params: action ('screen'|'camera'|'document'|'image'), prompt, file_path, camera_index (0), save_path, max_chars.\n"
        "Use 'camera' for front webcam photo, 'document' to read/explain a PDF or Word (.docx/.odt) file (explicit path or auto-detected open document), 'screen' for visual description+OCR."
    ),
    "file_manager": (
        "file_manager (Full Local File & Folder Manager — NO terminal needed!)\n"
        "Params: action ('search'|'list'|'create_folder'|'create_file'|'append_file'|'read_file'|'open'|'move'|'copy'|'delete'|'info'), "
        "path (file/folder path or alias like 'Desktop/notes.txt', 'سطح المكتب/ملف', '~/H'), destination (for move/copy), content (for create_file/append_file), "
        "query, similar_names (list of alternative Arabic+English spellings for search), search_path, file_types (e.g. ['.pdf','.docx']), include_folders, max_results, overwrite.\n"
        "Note: `delete` safely moves items to Trash (with user confirmation); `open` launches a file/folder with its default Linux app."
    ),
    "web_search": (
        "web_search (Live Google Search & Webpage Reader using the OS default browser)\n"
        "Params: action ('search'|'fetch'|'search_and_read'), query, url, browser ('default' or explicit browser name), max_results, max_chars.\n"
        "Use for any live/current facts (today's news, weather, prices, exchange rates, match scores, schedules)."
    ),
    "reminders": (
        "reminders (SQLite Personal Organizer & Timed Alarms)\n"
        "Params: action ('add'|'list'|'pending'|'completed'|'due'|'complete'|'uncomplete'|'update'|'delete'|'clear_completed'), title, description, details, due_time (ISO or natural Arabic/English like 'يوم السبت الساعة 1 مساءً' / 'tomorrow 09:30'), in_minutes, in_seconds, reminder_id, notify."
    ),
    "system_power": (
        "system_power (Linux Power & Session Control — passwordless & confirmation-guarded)\n"
        "Params: action ('lock'|'suspend'|'reboot'|'shutdown'|'logout').\n"
        "Note: `lock` locks the screen immediately; `suspend`, `reboot`, `shutdown`, and `logout` automatically ask the user for confirmation first."
    ),
    "audio_media": (
        "audio_media (Linux Speaker/Mic Audio Volume 0..100% & Media Playback)\n"
        "Params: action, value (0..100 percent for volume_set, or step default 10 for volume_up/volume_down).\n"
        "Audio actions: volume_get, volume_set, volume_up, volume_down, mute, unmute, toggle_mute, mic_mute, mic_unmute, mic_toggle.\n"
        "Media actions: play, pause, play_pause, stop, next, previous, now_playing."
    ),
    "system_settings": (
        "system_settings (Ubuntu/GNOME Settings, Connectivity, Clipboard, Screenshot & Live Status)\n"
        "Params: action, value (0..100 for brightness), text (for notify/clipboard_set/bluetooth_connect/screenshot path), title (for notify).\n"
        "Actions: system_status, brightness_get/set/up/down, theme_get/dark/light/toggle, dnd_get/on/off/toggle, night_light_get/on/off/toggle, display_info, notify, screenshot, wifi_on/off/status, bluetooth_on/off/status/connect, clipboard_get, clipboard_set."
    ),
    "run_shell": (
        "run_shell (Tier 3 LAST RESORT — Short Linux Bash Command)\n"
        "Params: script, timeout (default 10, max 120), cwd.\n"
        "Use ONLY when no dedicated tool applies. Use \"$HOME\" for home paths. Never run dummy commands like `echo 'done'`."
    ),
}

# Ultra-compact 1-line tool catalog given to Parent Agent (keeps Parent token usage tiny!)
_PARENT_TOOL_CATALOG: Dict[str, str] = {
    "browser": "Interactive web browser control (clicking/playing YouTube videos, forms, tabs — NOT for plain web fact/price research)",
    "desktop_app": "Open, close, focus, list & automate native Linux apps & GNOME Settings panels",
    "screen_gui": "Screen OCR + direct mouse click/scroll/drag & keyboard typing (Tier 2 fallback)",
    "vision_ocr": "Visual screen description, front webcam photo, open PDF/Word reader",
    "file_manager": "Full file & folder manager: create/write/read/open/move/copy/delete(Trash)/list & fuzzy search",
    "web_search": "FAST live web search & webpage text reader (USE THIS FIRST for news, weather, exchange rates, prices, facts, or multi-day web data to save into files!)",
    "reminders": "Save, list, update, or delete timed reminders in SQLite",
    "system_power": "PC power & session: lock screen, suspend, reboot, shutdown, logout",
    "audio_media": "Speaker/mic volume (0..100%), mute, and media playback (play/pause/stop/next/prev/now_playing)",
    "system_settings": "Brightness, dark/light theme, DND, night light, screenshot, Wi-Fi/Bluetooth, clipboard & live PC status",
    "run_shell": "Last-resort Linux Bash script when no dedicated tool applies",
}

_TOOL_NAME_ALIASES: Dict[str, str] = {
    "web_app_controller": "browser",
    "chrome_browser": "browser",
    "chrome": "browser",
    "firefox_controller": "browser",
    "firefox_browser": "browser",
    "firefox": "browser",
    "browser_controller": "browser",
    "linux_app_controller": "desktop_app",
    "app_manager": "desktop_app",
    "screen_controller": "screen_gui",
    "vision_and_ocr_tool": "vision_ocr",
    "smart_file_navigator": "file_manager",
    "file_search": "file_manager",
    "files": "file_manager",
    "file_navigator": "file_manager",
    "reminder_tool": "reminders",
    "power": "system_power",
    "shutdown": "system_power",
    "volume_power": "audio_media",
    "basic_actions": "audio_media",
    "media_player": "audio_media",
    "media_control": "audio_media",
    "volume": "audio_media",
    "window_and_display": "system_settings",
    "display_control": "system_settings",
    "network_bluetooth": "system_settings",
    "connectivity_control": "system_settings",
    "clipboard": "system_settings",
    "clipboard_manager": "system_settings",
    "system_status": "system_settings",
    "get_system_status": "system_settings",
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
    resolved = resolve_tool_alias(key)
    if resolved in _TOOL_DOCS:
        return _TOOL_DOCS[resolved]
    for name, doc in _TOOL_DOCS.items():
        if key in name or name in key:
            return doc
    return f"Unknown tool '{tool_name}'. Available tools: {', '.join(_TOOL_DOCS.keys())}"


_SHELL_CONFIRMED: ContextVar[bool] = ContextVar("_SHELL_CONFIRMED", default=False)
_POWER_CONFIRMED: ContextVar[bool] = ContextVar("_POWER_CONFIRMED", default=False)


@contextmanager
def shell_confirmation_granted() -> Iterator[None]:
    """Temporarily mark the current `run_shell` invocation as user-approved."""
    token = _SHELL_CONFIRMED.set(True)
    try:
        yield
    finally:
        _SHELL_CONFIRMED.reset(token)


@contextmanager
def power_confirmation_granted() -> Iterator[None]:
    """Temporarily mark the current `system_power` invocation as user-approved."""
    token = _POWER_CONFIRMED.set(True)
    try:
        yield
    finally:
        _POWER_CONFIRMED.reset(token)


def _run_shell_lc(
    script: str,
    timeout: float = 10,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    confirm_cb = (lambda _: True) if _SHELL_CONFIRMED.get() else None
    if cwd is None:
        return run_shell_script(script=script, timeout=timeout, confirm=confirm_cb)
    return run_shell_script(script=script, timeout=timeout, cwd=cwd, confirm=confirm_cb)


def _system_power_lc(action: str) -> str:
    confirm_cb = (lambda _: True) if _POWER_CONFIRMED.get() else None
    return system_power(action=action, confirm=confirm_cb)


# ---------- Compact 1-line LangChain tool wrappers (low token footprint) ----------
browser_tool = tool(
    "browser",
    description="Unified web browser control (uses OS default browser unless `browser` specifies 'firefox'/'chrome'/etc.). Actions: open, navigate, explore, click, type, read, scroll, list_tabs, switch_tab, new_tab, close_tab, close_browser, default_browser, sequence.",
)(browser_controller)

desktop_app_tool = tool(
    "desktop_app",
    description="Open, close, focus, list & automate native Linux apps (AT-SPI2, Tier 1). Actions: open, close, focus, list_apps, explore, click, type, read, press_key, sequence.",
)(linux_app_controller)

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
    description="Full local File & Folder Manager (no terminal needed): create_folder, create_file, append_file, read_file, open, list, move, copy, delete(Trash), info, and smart fuzzy search.",
)(file_manager)
file_search_tool = file_manager_tool

web_search_tool = tool(
    "web_search",
    description="Live Google search & webpage fetch in the OS default browser. Actions: search, fetch, search_and_read.",
)(web_search)

reminders_tool = tool(
    "reminders",
    description="Manage reminders/tasks. Actions: add, list, pending, completed, due, complete, update, delete.",
)(reminder_tool)

system_power_tool = tool(
    "system_power",
    description="PC power & session control: lock, suspend, reboot, shutdown, logout.",
)(_system_power_lc)

audio_media_tool = tool(
    "audio_media",
    description="Speaker/mic volume (0..100%) & media playback: volume_get/set/up/down, mute/unmute, mic_mute/unmute, play, pause, play_pause, stop, next, previous, now_playing.",
)(audio_media)

system_settings_tool = tool(
    "system_settings",
    description="GNOME settings, Wi-Fi/Bluetooth, clipboard, screenshot & status: system_status, brightness_*, theme_*, dnd_*, night_light_*, display_info, notify, screenshot, wifi_*, bluetooth_*, clipboard_get/set.",
)(system_settings)

run_shell_tool = tool(
    "run_shell",
    description="LAST RESORT (Tier 3): run short Linux Bash script when no dedicated tool applies.",
)(_run_shell_lc)

tool_help_tool = tool(
    "tool_help",
    description="Get full parameters, actions, and examples for any tool by name.",
)(get_tool_help)

# Backwards-compatible exports for any caller importing old tool variables
chrome_browser_tool = browser_tool
firefox_browser_tool = browser_tool
linux_app_controller_tool = desktop_app_tool
web_app_controller_tool = browser_tool
firefox_controller_tool = browser_tool
screen_controller_tool = screen_gui_tool
run_shell_script_tool = run_shell_tool
display_control_tool = system_settings_tool
window_and_display_tool = system_settings_tool
reminder_tool_lc = reminders_tool
volume_power_tool = audio_media_tool
basic_actions_tool = audio_media_tool
system_status_tool = system_settings_tool
get_system_status_tool = system_settings_tool
media_player_tool = audio_media_tool
media_control_tool = audio_media_tool
network_bluetooth_tool = system_settings_tool
connectivity_control_tool = system_settings_tool
clipboard_tool = system_settings_tool
clipboard_manager_tool = system_settings_tool


def get_langchain_tools() -> List[BaseTool]:
    """Return the lean, consolidated list of LangChain tools available to the Geno agent."""
    return [
        browser_tool,
        desktop_app_tool,
        screen_gui_tool,
        vision_ocr_tool,
        file_manager_tool,
        web_search_tool,
        reminders_tool,
        system_power_tool,
        audio_media_tool,
        system_settings_tool,
        run_shell_tool,
        tool_help_tool,
    ]


def tool_call_to_intent_parts(tool_name: str, tool_args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Convert a LangChain tool call (name, args) into a Geno (intent_name, entities) pair."""
    intent_name = TOOL_TO_INTENT.get(tool_name, tool_name)
    entities = dict(tool_args or {})
    return intent_name, entities
