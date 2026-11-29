"""Action registry mapping intent names to callables."""

from __future__ import annotations
import logging
from typing import Callable, Dict, Optional

from agent.tools import (
    analyze_app_support,
    Basic_Actions,
    get_system_status,
    media_control,
    connectivity_control,
    clipboard_manager,
    firefox_controller,
    close_firefox,
    linux_app_controller,
    reminder_tool,
    start_reminder_watcher,
    stop_reminder_watcher,
    notify_reminder,
    run_shell_script,
    screen_controller,
    web_app_controller,
    web_search,
    window_and_display,
    get_tool_help,
)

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
#-----------------connect between tool and intent----------------
    registry.register("app.analyze_support", analyze_app_support)
    registry.register("system.basic_action", Basic_Actions)
    registry.register("system.status", get_system_status)
    registry.register("media.control", media_control)
    registry.register("connectivity.control", connectivity_control)
    registry.register("clipboard.manage", clipboard_manager)
    registry.register("browser.firefox", firefox_controller)
    registry.register("browser.firefox.close", close_firefox)
    registry.register("desktop.linux_app", linux_app_controller)
    registry.register("reminder.manage", reminder_tool)
    registry.register("reminder.watcher.start", start_reminder_watcher)
    registry.register("reminder.watcher.stop", stop_reminder_watcher)
    registry.register("reminder.notify", notify_reminder)
    registry.register("shell.run", run_shell_script)
    registry.register("desktop.screen", screen_controller)
    registry.register("browser.web_app", web_app_controller)
    registry.register("web.search", web_search)
    registry.register("display.control", window_and_display)
    registry.register("agent.tool_help", get_tool_help)
#----------------------------------------------------------------
    return registry