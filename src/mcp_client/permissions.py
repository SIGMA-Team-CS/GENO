"""Granular permission and safety policy engine for external MCP tool execution.

Evaluates every external MCP tool call against:
1. Lock-screen / pre-login isolation (hard DENY when screen is locked)
2. Server enablement & `PermissionMode` (`allow`, `ask_write`, `ask`, `deny`)
3. Per-server `denied_tools` and `allowed_tools` glob/exact filters
4. Explicit `confirm_tools` overrides
5. Official MCP `ToolAnnotations` (`readOnlyHint`, `destructiveHint`) + conservative
   read-only vs write/destructive heuristics when annotations are omitted
"""

from __future__ import annotations

import fnmatch
import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Iterable, List, Optional, Sequence

from mcp_client.models import MCPServerConfig, MCPToolDescriptor, PermissionMode

log = logging.getLogger("geno.mcp.permissions")


class PermissionAction(str, Enum):
    """Decision returned by `MCPPermissionEngine.evaluate`."""

    ALLOW = "allow"
    REQUIRE_CONFIRMATION = "require_confirmation"
    DENY = "deny"


@dataclass(frozen=True)
class PermissionEvaluation:
    """Structured result of evaluating one external MCP tool invocation."""

    action: PermissionAction
    risk_level: str  # "read_only" | "write" | "destructive" | "blocked"
    reason: str
    server_id: str
    server_name: str
    remote_name: str
    qualified_name: str

    @property
    def allowed(self) -> bool:
        return self.action == PermissionAction.ALLOW

    @property
    def needs_confirmation(self) -> bool:
        return self.action == PermissionAction.REQUIRE_CONFIRMATION

    @property
    def denied(self) -> bool:
        return self.action == PermissionAction.DENY


_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

_DESTRUCTIVE_VERBS = frozenset(
    {
        "delete",
        "del",
        "remove",
        "rm",
        "destroy",
        "drop",
        "purge",
        "erase",
        "wipe",
        "trash",
        "revoke",
        "terminate",
        "kill",
        "archive",
        "unpublish",
        "reset",
        "clear",
        "empty",
        "ban",
        "kick",
        "uninstall",
    }
)

_WRITE_VERBS = frozenset(
    {
        "send",
        "post",
        "reply",
        "forward",
        "create",
        "add",
        "new",
        "make",
        "write",
        "edit",
        "update",
        "patch",
        "put",
        "set",
        "modify",
        "change",
        "append",
        "insert",
        "merge",
        "close",
        "reopen",
        "assign",
        "unassign",
        "comment",
        "publish",
        "share",
        "invite",
        "upload",
        "move",
        "rename",
        "copy",
        "book",
        "schedule",
        "cancel",
        "approve",
        "reject",
        "exec",
        "execute",
        "run",
        "trigger",
        "deploy",
        "pay",
        "transfer",
        "submit",
        "draft",
        "mark",
        "label",
        "tag",
        "pin",
        "unpin",
        "star",
        "unstar",
        "react",
        "mute",
        "unmute",
        "join",
        "leave",
        "fork",
        "push",
        "commit",
        "sync",
    }
)

_READ_ONLY_VERBS = frozenset(
    {
        "get",
        "list",
        "read",
        "search",
        "find",
        "query",
        "fetch",
        "lookup",
        "describe",
        "inspect",
        "show",
        "view",
        "check",
        "status",
        "info",
        "count",
        "stats",
        "browse",
        "preview",
        "ping",
        "health",
        "whoami",
        "me",
        "resolve",
        "diff",
        "export",
        "download",
        "analyze",
        "summarize",
        "inspect",
        "echo",
        "calculate",
        "convert",
        "validate",
    }
)


def _camel_to_tokens(name: str) -> List[str]:
    """Split camelCase, snake_case, kebab-case, and dot.case tool names into lowercase tokens."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name or "")
    return [tok for tok in _TOKEN_SPLIT_RE.split(spaced.lower()) if tok]


def _matches_any_pattern(patterns: Iterable[str], *candidates: str) -> bool:
    clean_patterns = [p.strip().lower() for p in patterns if str(p or "").strip()]
    if not clean_patterns:
        return False
    low_candidates = [c.strip().lower() for c in candidates if str(c or "").strip()]
    for pat in clean_patterns:
        for cand in low_candidates:
            if cand == pat or fnmatch.fnmatchcase(cand, pat):
                return True
    return False


def classify_tool_risk(descriptor: MCPToolDescriptor) -> tuple[str, str]:
    """Classify an MCP tool's inherent risk level (`read_only` | `write` | `destructive`).

    Returns `(risk_level, reason)`.
    Prioritizes official MCP `ToolAnnotations`, falling back to conservative
    name-token heuristics (fail-safe: unannotated unknown tools default to `write`).
    """
    ann = descriptor.annotations
    if ann.destructive_hint is True:
        return "destructive", f"'{descriptor.remote_name}' is marked destructive by {descriptor.server_name}"
    if ann.read_only_hint is True:
        return "read_only", f"'{descriptor.remote_name}' is marked read-only by {descriptor.server_name}"
    if ann.read_only_hint is False:
        return "write", f"'{descriptor.remote_name}' modifies external state on {descriptor.server_name}"

    tokens = _camel_to_tokens(descriptor.remote_name)
    token_set = set(tokens)
    if token_set & _DESTRUCTIVE_VERBS:
        return "destructive", f"'{descriptor.remote_name}' appears to delete or destroy data on {descriptor.server_name}"
    if token_set & _WRITE_VERBS:
        return "write", f"'{descriptor.remote_name}' performs a write or external action on {descriptor.server_name}"
    if tokens and (tokens[0] in _READ_ONLY_VERBS or (token_set & _READ_ONLY_VERBS)):
        return "read_only", f"'{descriptor.remote_name}' appears to be a read-only lookup on {descriptor.server_name}"

    # Fail-safe default for unannotated tools with ambiguous names
    return "write", f"'{descriptor.remote_name}' on {descriptor.server_name} has no read-only annotation"


def _default_is_screen_locked() -> bool:
    try:
        from device_identity import is_screen_locked_or_gdm

        return bool(is_screen_locked_or_gdm())
    except Exception:
        return False


class MCPPermissionEngine:
    """Evaluates exposure and execution permissions for external MCP tools."""

    def __init__(
        self,
        *,
        is_screen_locked_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._is_screen_locked_fn = is_screen_locked_fn or _default_is_screen_locked

    def is_tool_exposed(self, config: MCPServerConfig, descriptor: MCPToolDescriptor) -> bool:
        """Return True if a discovered tool should be exposed to the AI Agent at all."""
        if not config.enabled:
            return False
        if config.permission_mode == PermissionMode.DENY:
            return False
        if _matches_any_pattern(config.denied_tools, descriptor.remote_name, descriptor.qualified_name):
            return False
        if config.allowed_tools and not _matches_any_pattern(
            config.allowed_tools, descriptor.remote_name, descriptor.qualified_name
        ):
            return False
        return True

    def filter_exposed_tools(
        self,
        config: MCPServerConfig,
        tools: Sequence[MCPToolDescriptor],
    ) -> List[MCPToolDescriptor]:
        """Filter a server's discovered tools according to its allow/deny policy."""
        return [t for t in tools if self.is_tool_exposed(config, t)]

    def evaluate(
        self,
        config: MCPServerConfig,
        descriptor: MCPToolDescriptor,
        *,
        confirm_destructive: bool = True,
    ) -> PermissionEvaluation:
        """Decide whether executing `descriptor` on `config` is ALLOW, REQUIRE_CONFIRMATION, or DENY."""
        base = {
            "server_id": config.id,
            "server_name": config.name,
            "remote_name": descriptor.remote_name,
            "qualified_name": descriptor.qualified_name,
        }

        # 1. Hard lock-screen isolation — external MCP tools NEVER run on locked/GDM screens
        try:
            if self._is_screen_locked_fn():
                return PermissionEvaluation(
                    action=PermissionAction.DENY,
                    risk_level="blocked",
                    reason="External MCP tools are disabled while the screen is locked.",
                    **base,
                )
        except Exception:
            pass

        # 2. Server disabled or globally denied
        if not config.enabled:
            return PermissionEvaluation(
                action=PermissionAction.DENY,
                risk_level="blocked",
                reason=f"MCP server '{config.name}' is disabled.",
                **base,
            )
        if config.permission_mode == PermissionMode.DENY:
            return PermissionEvaluation(
                action=PermissionAction.DENY,
                risk_level="blocked",
                reason=f"All tools on MCP server '{config.name}' are denied by permission policy.",
                **base,
            )

        # 3. Per-tool denylist & allowlist
        if _matches_any_pattern(config.denied_tools, descriptor.remote_name, descriptor.qualified_name):
            return PermissionEvaluation(
                action=PermissionAction.DENY,
                risk_level="blocked",
                reason=f"Tool '{descriptor.remote_name}' is blocked by '{config.name}' denylist.",
                **base,
            )
        if config.allowed_tools and not _matches_any_pattern(
            config.allowed_tools, descriptor.remote_name, descriptor.qualified_name
        ):
            return PermissionEvaluation(
                action=PermissionAction.DENY,
                risk_level="blocked",
                reason=f"Tool '{descriptor.remote_name}' is not in '{config.name}' allowlist.",
                **base,
            )

        risk_level, risk_reason = classify_tool_risk(descriptor)

        # 4. Explicit per-tool confirmation override
        if _matches_any_pattern(config.confirm_tools, descriptor.remote_name, descriptor.qualified_name):
            return PermissionEvaluation(
                action=PermissionAction.REQUIRE_CONFIRMATION,
                risk_level=risk_level,
                reason=f"Tool '{descriptor.remote_name}' on {config.name} requires explicit user confirmation.",
                **base,
            )

        # 5. Server permission mode evaluation
        mode = config.permission_mode
        if mode == PermissionMode.ASK:
            return PermissionEvaluation(
                action=PermissionAction.REQUIRE_CONFIRMATION,
                risk_level=risk_level,
                reason=f"Server '{config.name}' requires confirmation before running '{descriptor.remote_name}'.",
                **base,
            )

        if mode == PermissionMode.ASK_WRITE:
            if risk_level == "read_only":
                return PermissionEvaluation(
                    action=PermissionAction.ALLOW,
                    risk_level="read_only",
                    reason=risk_reason,
                    **base,
                )
            if not confirm_destructive:
                return PermissionEvaluation(
                    action=PermissionAction.ALLOW,
                    risk_level=risk_level,
                    reason=f"Global destructive confirmation disabled; allowing '{descriptor.remote_name}'.",
                    **base,
                )
            return PermissionEvaluation(
                action=PermissionAction.REQUIRE_CONFIRMATION,
                risk_level=risk_level,
                reason=risk_reason,
                **base,
            )

        # mode == PermissionMode.ALLOW
        if risk_level == "destructive" and descriptor.annotations.destructive_hint is True and confirm_destructive:
            return PermissionEvaluation(
                action=PermissionAction.REQUIRE_CONFIRMATION,
                risk_level="destructive",
                reason=risk_reason,
                **base,
            )

        return PermissionEvaluation(
            action=PermissionAction.ALLOW,
            risk_level=risk_level,
            reason=risk_reason,
            **base,
        )


_DEFAULT_PERMISSION_ENGINE = MCPPermissionEngine()


def get_permission_engine() -> MCPPermissionEngine:
    """Return the shared MCP permission engine instance."""
    return _DEFAULT_PERMISSION_ENGINE
