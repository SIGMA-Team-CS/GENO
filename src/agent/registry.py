"""Action registry mapping intent names to callables."""

from __future__ import annotations

import logging
from typing import Callable, Dict, Optional

from agent.tools import (
    audio_media,
    browser_controller,
    file_manager,
    get_tool_help,
    linux_app_controller,
    notify_reminder,
    reminder_tool,
    run_shell_script,
    screen_controller,
    start_reminder_watcher,
    stop_reminder_watcher,
    system_power,
    system_settings,
    vision_and_ocr_tool,
    web_search,
)
from tools.app_inspector import analyze_app_support
from tools.browser_chromium import web_app_controller
from tools.browser_firefox import close_firefox, firefox_controller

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
    # Consolidated primary intents
    registry.register("browser.unified", browser_controller)
    registry.register("desktop.linux_app", linux_app_controller)
    registry.register("desktop.screen", screen_controller)
    registry.register("desktop.vision_ocr", vision_and_ocr_tool)
    registry.register("desktop.file_manager", file_manager)
    registry.register("web.search", web_search)
    registry.register("reminder.manage", reminder_tool)
    registry.register("reminder.watcher.start", start_reminder_watcher)
    registry.register("reminder.watcher.stop", stop_reminder_watcher)
    registry.register("reminder.notify", notify_reminder)
    registry.register("system.power", system_power)
    registry.register("system.audio_media", audio_media)
    registry.register("system.settings", system_settings)
    registry.register("shell.run", run_shell_script)
    registry.register("agent.tool_help", get_tool_help)
    # Legacy compatibility intents
    registry.register("app.analyze_support", analyze_app_support)
    registry.register("browser.firefox", firefox_controller)
    registry.register("browser.firefox.close", close_firefox)
    registry.register("browser.web_app", web_app_controller)
    registry.register("system.basic_action", audio_media)
    registry.register("system.status", system_settings)
    registry.register("media.control", audio_media)
    registry.register("connectivity.control", system_settings)
    registry.register("clipboard.manage", system_settings)
    registry.register("display.control", system_settings)
    return registry
