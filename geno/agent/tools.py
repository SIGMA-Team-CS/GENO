"""LangChain @tool definitions wrapping Geno's desktop actions."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from langchain_core.tools import BaseTool, tool

from geno.actions.apps import close_app as _close_app, open_app as _open_app
from geno.actions.audio import (
    adjust_volume as _adjust_volume,
    get_volume as _get_volume,
    set_mute as _set_mute,
    set_volume as _set_volume,
)
from geno.actions.display import (
    adjust_brightness as _adjust_brightness,
    get_brightness as _get_brightness,
    set_brightness as _set_brightness,
    take_screenshot as _take_screenshot,
)
from geno.actions.media import media_command as _media_command
from geno.actions.system import (
    clipboard_read as _clipboard_read,
    clipboard_write as _clipboard_write,
    get_time as _get_time,
    lock_screen as _lock_screen,
    notify as _notify,
    suspend as _suspend,
)
from geno.agent.registry import _reboot_action, _shutdown_action

# Mapping from LangChain tool function name -> Geno canonical intent name
TOOL_TO_INTENT: Dict[str, str] = {
    "open_app": "app.open",
    "close_app": "app.close",
    "get_volume": "volume.get",
    "set_volume": "volume.set",
    "volume_up": "volume.up",
    "volume_down": "volume.down",
    "mute_volume": "volume.mute",
    "unmute_volume": "volume.unmute",
    "media_play": "media.play",
    "media_pause": "media.pause",
    "media_play_pause": "media.play_pause",
    "media_next": "media.next",
    "media_previous": "media.previous",
    "media_stop": "media.stop",
    "get_brightness": "display.brightness_get",
    "set_brightness": "display.brightness_set",
    "brightness_up": "display.brightness_up",
    "brightness_down": "display.brightness_down",
    "take_screenshot": "display.screenshot",
    "send_notification": "system.notify",
    "clipboard_read": "system.clipboard_read",
    "clipboard_write": "system.clipboard_write",
    "lock_screen": "system.lock",
    "suspend_system": "system.suspend",
    "shutdown_system": "system.shutdown",
    "reboot_system": "system.reboot",
    "get_system_time": "system.time",
}


@tool
def open_app(app_name: str) -> str:
    """Open or launch a desktop application by its spoken name (e.g. 'firefox', 'terminal', 'files')."""
    return _open_app(app_name=app_name).message


@tool
def close_app(app_name: str) -> str:
    """Close or quit a running desktop application by its spoken name."""
    return _close_app(app_name=app_name).message


@tool
def get_volume() -> str:
    """Get the current system audio volume percentage and mute state."""
    return _get_volume().message


@tool
def set_volume(level: int) -> str:
    """Set the system audio volume to an exact percentage between 0 and 100."""
    return _set_volume(level=level).message


@tool
def volume_up(delta: int = 5) -> str:
    """Increase the system audio volume by delta percentage points (default 5)."""
    return _adjust_volume(abs(int(delta))).message


@tool
def volume_down(delta: int = 5) -> str:
    """Decrease the system audio volume by delta percentage points (default 5)."""
    return _adjust_volume(-abs(int(delta))).message


@tool
def mute_volume() -> str:
    """Mute the system audio output."""
    return _set_mute(True).message


@tool
def unmute_volume() -> str:
    """Unmute the system audio output."""
    return _set_mute(False).message


@tool
def media_play() -> str:
    """Start or resume media playback."""
    return _media_command("play").message


@tool
def media_pause() -> str:
    """Pause media playback."""
    return _media_command("pause").message


@tool
def media_play_pause() -> str:
    """Toggle media play/pause state."""
    return _media_command("play_pause").message


@tool
def media_next() -> str:
    """Skip to the next media track."""
    return _media_command("next").message


@tool
def media_previous() -> str:
    """Go back to the previous media track."""
    return _media_command("previous").message


@tool
def media_stop() -> str:
    """Stop media playback."""
    return _media_command("stop").message


@tool
def get_brightness() -> str:
    """Read the current screen brightness percentage."""
    return _get_brightness().message


@tool
def set_brightness(level: int) -> str:
    """Set the screen brightness to an exact percentage between 0 and 100."""
    return _set_brightness(level=level).message


@tool
def brightness_up(delta: int = 10) -> str:
    """Increase the screen brightness by delta percentage points (default 10)."""
    return _adjust_brightness(abs(int(delta))).message


@tool
def brightness_down(delta: int = 10) -> str:
    """Decrease the screen brightness by delta percentage points (default 10)."""
    return _adjust_brightness(-abs(int(delta))).message


@tool
def take_screenshot() -> str:
    """Take a screenshot of the screen and save it to Pictures/Screenshots."""
    return _take_screenshot().message


@tool
def send_notification(body: str, title: str = "Geno") -> str:
    """Send a desktop notification with a body message and optional title."""
    return _notify(message=body, title=title, body=body).message


@tool
def clipboard_read() -> str:
    """Read the current text contents of the system clipboard."""
    return _clipboard_read().message


@tool
def clipboard_write(text: str) -> str:
    """Copy the given text string to the system clipboard."""
    return _clipboard_write(text=text).message


@tool
def lock_screen() -> str:
    """Lock the desktop screen."""
    return _lock_screen().message


@tool
def suspend_system() -> str:
    """Suspend (sleep) the computer."""
    return _suspend().message


@tool
def shutdown_system() -> str:
    """Power off / shut down the computer."""
    res = _shutdown_action()
    return getattr(res, "message", str(res))


@tool
def reboot_system() -> str:
    """Reboot / restart the computer."""
    res = _reboot_action()
    return getattr(res, "message", str(res))


@tool
def get_system_time() -> str:
    """Tell the current local time."""
    return _get_time().message


def get_langchain_tools() -> List[BaseTool]:
    """Return the complete list of LangChain tools available to the Geno agent."""
    return [
        open_app,
        close_app,
        get_volume,
        set_volume,
        volume_up,
        volume_down,
        mute_volume,
        unmute_volume,
        media_play,
        media_pause,
        media_play_pause,
        media_next,
        media_previous,
        media_stop,
        get_brightness,
        set_brightness,
        brightness_up,
        brightness_down,
        take_screenshot,
        send_notification,
        clipboard_read,
        clipboard_write,
        lock_screen,
        suspend_system,
        shutdown_system,
        reboot_system,
        get_system_time,
    ]


def tool_call_to_intent_parts(tool_name: str, tool_args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Convert a LangChain tool call (name, args) into a Geno (intent_name, entities) pair."""
    intent_name = TOOL_TO_INTENT.get(tool_name, tool_name)
    entities = dict(tool_args or {})
    return intent_name, entities

