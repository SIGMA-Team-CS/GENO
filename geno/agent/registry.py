"""Action registry mapping intent names to callables."""

from __future__ import annotations
import logging
from typing import Any, Callable, Dict, Optional
from geno.agent.tools import open_app, close_app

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
    registry.register("app.open", open_app)# for example connect
    registry.register("app.close", close_app)#for example too 
#----------------------------------------------------------------
    return registry
