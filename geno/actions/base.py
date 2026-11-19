"""Shared action result type and helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict


@dataclass(frozen=True)
class ActionResult:
    success: bool
    message: str
    data: Dict[str, Any] = field(default_factory=dict)


def ok(message: str, **data: Any) -> ActionResult:
    return ActionResult(True, message, dict(data))


def fail(message: str, **data: Any) -> ActionResult:
    return ActionResult(False, message, dict(data))
