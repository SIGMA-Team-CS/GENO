"""Action registry mapping intent names to callables."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)

Handler = Callable[..., object]


class ActionRegistry:
    def __init__(self) -> None:
        self._handlers: Dict[str, Handler] = {}

    def register(self, intent_name: str, handler: Handler) -> None:
        self._handlers[intent_name] = handler
        log.debug("registered handler for %s", intent_name)

    def get(self, intent_name: str) -> Optional[Handler]:
        return self._handlers.get(intent_name)

    def __contains__(self, intent_name: str) -> bool:
        return intent_name in self._handlers


def build_default_registry() -> "ActionRegistry":
    registry = ActionRegistry()
    # Imported lazily so the module imports without heavy optional deps.
    from geno.actions.apps import close_app, open_app
    from geno.actions.audio import adjust_volume, get_volume, set_mute, set_volume
    from geno.actions.display import adjust_brightness, get_brightness, set_brightness, take_screenshot
    from geno.actions.media import media_command
    from geno.actions.system import clipboard_read, clipboard_write, get_time, lock_screen, notify, suspend

    registry.register("app.open", open_app)
    registry.register("app.close", close_app)
    registry.register("volume.get", get_volume)
    registry.register("volume.set", set_volume)
    registry.register("volume.up", lambda **kw: adjust_volume(int(kw.get("delta", 5))))
    registry.register("volume.down", lambda **kw: adjust_volume(-int(kw.get("delta", 5))))
    registry.register("volume.mute", lambda **kw: set_mute(True))
    registry.register("volume.unmute", lambda **kw: set_mute(False))
    registry.register("media.play", lambda **kw: media_command("play"))
    registry.register("media.pause", lambda **kw: media_command("pause"))
    registry.register("media.play_pause", lambda **kw: media_command("play_pause"))
    registry.register("media.next", lambda **kw: media_command("next"))
    registry.register("media.previous", lambda **kw: media_command("previous"))
    registry.register("media.stop", lambda **kw: media_command("stop"))
    registry.register("display.brightness_get", get_brightness)
    registry.register("display.brightness_set", set_brightness)
    registry.register("display.brightness_up", lambda **kw: adjust_brightness(int(kw.get("delta", 10))))
    registry.register("display.brightness_down", lambda **kw: adjust_brightness(-int(kw.get("delta", 10))))
    registry.register("display.screenshot", take_screenshot)
    registry.register("system.notify", notify)
    registry.register("system.clipboard_read", clipboard_read)
    registry.register("system.clipboard_write", clipboard_write)
    registry.register("system.lock", lock_screen)
    registry.register("system.suspend", suspend)
    registry.register("system.shutdown", lambda **kw: _shutdown_action())
    registry.register("system.reboot", lambda **kw: _reboot_action())
    registry.register("system.time", lambda **kw: get_time())
    return registry


def _shutdown_action() -> object:
    from geno.actions.system import shell

    if shell.tool_exists("systemctl") and shell.run(["systemctl", "poweroff"], timeout=10).ok:
        from geno.actions.base import ok

        return ok("Powering off.")
    from geno.actions.base import fail

    return fail("I couldn't power off.")


def _reboot_action() -> object:
    from geno.actions.system import shell

    if shell.tool_exists("systemctl") and shell.run(["systemctl", "reboot"], timeout=10).ok:
        from geno.actions.base import ok

        return ok("Rebooting.")
    from geno.actions.base import fail

    return fail("I couldn't reboot.")
