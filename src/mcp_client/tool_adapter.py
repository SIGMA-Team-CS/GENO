"""LangChain `StructuredTool` adapter & JSON Schema -> Pydantic v2 compiler for MCP tools.

Converts discovered external `MCPToolDescriptor` objects into token-lean LangChain
`BaseTool` instances compatible with GENO's Solo ReAct agent, LangGraph Team
sub-agents, `tool_help`, and confirmation middleware.
"""

from __future__ import annotations

import json
import keyword
import logging
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Type, Union

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from mcp_client.credentials import redact_secrets
from mcp_client.manager import MCPClientManager
from mcp_client.models import MCPServerConfig, MCPToolDescriptor
from mcp_client.permissions import (
    MCPPermissionEngine,
    classify_tool_risk,
    get_permission_engine,
)

log = logging.getLogger("geno.mcp.adapter")

_MAX_SHORT_DESC_CHARS = 160
_MAX_FIELD_DESC_CHARS = 120
_VALID_PY_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]")


def _truncate_line(text: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def _safe_field_name(raw_name: str, used: set[str]) -> str:
    """Convert any JSON property name (e.g. `from`, `issue-id`, `class`) into a safe Python identifier."""
    candidate = _VALID_PY_IDENT_RE.sub("_", (raw_name or "").strip())
    if not candidate or candidate[0].isdigit():
        candidate = f"arg_{candidate}"
    if keyword.iskeyword(candidate) or candidate in ("model_fields", "model_config", "model_dump", "schema"):
        candidate = f"{candidate}_arg"
    if candidate.startswith("_"):
        candidate = f"arg{candidate}"
    base = candidate
    idx = 2
    while candidate in used:
        candidate = f"{base}_{idx}"
        idx += 1
    used.add(candidate)
    return candidate


def _json_schema_to_python_type(
    schema: Any,
    *,
    model_prefix: str,
    depth: int = 0,
) -> Any:
    """Recursively map a JSON Schema snippet to a Python/Pydantic v2 typing annotation."""
    if not isinstance(schema, dict) or depth > 5:
        return Any

    # Handle enum values -> Literal[...] when primitive
    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        primitives = tuple(v for v in enum_vals if isinstance(v, (str, int, float, bool)))
        if primitives:
            try:
                return Literal[primitives]  # type: ignore[valid-type]
            except Exception:
                pass

    # Handle anyOf / oneOf (including OpenAPI/JSON Schema nullable patterns)
    for union_key in ("anyOf", "oneOf"):
        variants = schema.get(union_key)
        if isinstance(variants, list) and variants:
            py_types: List[Any] = []
            nullable = False
            for idx, sub in enumerate(variants):
                if isinstance(sub, dict) and sub.get("type") == "null":
                    nullable = True
                    continue
                py_types.append(
                    _json_schema_to_python_type(
                        sub,
                        model_prefix=f"{model_prefix}_opt{idx}",
                        depth=depth + 1,
                    )
                )
            if not py_types:
                return Optional[Any]
            resolved = py_types[0] if len(py_types) == 1 else Union[tuple(py_types)]  # type: ignore[valid-type]
            return Optional[resolved] if nullable else resolved

    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        nullable = "null" in raw_type
        if not non_null:
            return Optional[Any]
        sub_types = [
            _json_schema_to_python_type({**schema, "type": t}, model_prefix=model_prefix, depth=depth + 1)
            for t in non_null
        ]
        resolved = sub_types[0] if len(sub_types) == 1 else Union[tuple(sub_types)]  # type: ignore[valid-type]
        return Optional[resolved] if nullable else resolved

    if raw_type == "string":
        return str
    if raw_type == "integer":
        return int
    if raw_type == "number":
        return float
    if raw_type == "boolean":
        return bool
    if raw_type == "array":
        items = schema.get("items")
        item_type = (
            _json_schema_to_python_type(items, model_prefix=f"{model_prefix}_item", depth=depth + 1)
            if isinstance(items, dict)
            else Any
        )
        return List[item_type]  # type: ignore[valid-type]
    if raw_type == "object" or "properties" in schema:
        props = schema.get("properties")
        if isinstance(props, dict) and props and depth < 4:
            sub_model, _ = json_schema_to_pydantic_model(f"{model_prefix}_Obj", schema, depth=depth + 1)
            return sub_model
        return Dict[str, Any]

    return Any


def json_schema_to_pydantic_model(
    model_name: str,
    input_schema: Optional[Dict[str, Any]],
    *,
    depth: int = 0,
) -> Tuple[Type[BaseModel], Dict[str, str]]:
    """Compile an MCP tool JSON Schema object into a Pydantic v2 `BaseModel`.

    Returns `(ModelClass, py_field_to_remote_key_map)` so reserved Python identifiers
    (like `from`, `type`, `class`, or hyphenated names) round-trip cleanly to the exact
    remote MCP JSON parameter names.
    """
    schema = input_schema if isinstance(input_schema, dict) else {}
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        properties = {}
    required_set = set(schema.get("required") or []) if isinstance(schema.get("required"), list) else set()

    fields: Dict[str, Any] = {}
    py_to_remote: Dict[str, str] = {}
    used_names: set[str] = set()

    for remote_key, prop_schema in properties.items():
        if not isinstance(remote_key, str) or not remote_key.strip():
            continue
        py_name = _safe_field_name(remote_key, used_names)
        py_to_remote[py_name] = remote_key

        prop_dict = prop_schema if isinstance(prop_schema, dict) else {}
        py_type = _json_schema_to_python_type(
            prop_dict,
            model_prefix=f"{model_name}_{py_name}",
            depth=depth,
        )
        desc = _truncate_line(str(prop_dict.get("description") or ""), _MAX_FIELD_DESC_CHARS) or None
        is_req = remote_key in required_set
        has_default = "default" in prop_dict

        field_kwargs: Dict[str, Any] = {}
        if desc:
            field_kwargs["description"] = desc
        if py_name != remote_key:
            field_kwargs["alias"] = remote_key

        if is_req and not has_default:
            fields[py_name] = (py_type, Field(..., **field_kwargs))
        else:
            default_val = prop_dict.get("default") if has_default else None
            ann_type = py_type if (has_default and default_val is not None) else Optional[py_type]
            fields[py_name] = (ann_type, Field(default=default_val, **field_kwargs))

    safe_model_name = _VALID_PY_IDENT_RE.sub("_", model_name) or "MCPToolInput"
    if safe_model_name[0].isdigit():
        safe_model_name = f"M_{safe_model_name}"

    model_cls = create_model(
        safe_model_name,
        __config__=ConfigDict(extra="allow", populate_by_name=True),
        **fields,
    )
    return model_cls, py_to_remote


def _normalize_call_arguments(
    raw_kwargs: Dict[str, Any],
    py_to_remote: Dict[str, str],
    required_remote_keys: set[str],
) -> Dict[str, Any]:
    """Convert Pydantic/LangChain kwargs back to clean JSON arguments for remote MCP `call_tool`."""
    out: Dict[str, Any] = {}
    for k, v in raw_kwargs.items():
        remote_key = py_to_remote.get(k, k)
        if v is None and remote_key not in required_remote_keys:
            continue
        if isinstance(v, BaseModel):
            out[remote_key] = v.model_dump(mode="json", by_alias=True, exclude_none=True)
        elif isinstance(v, list):
            out[remote_key] = [
                item.model_dump(mode="json", by_alias=True, exclude_none=True)
                if isinstance(item, BaseModel)
                else item
                for item in v
            ]
        else:
            out[remote_key] = v
    return out


def format_mcp_tool_doc(descriptor: MCPToolDescriptor) -> str:
    """Build full on-demand documentation for `tool_help` and Team Sub-Agents."""
    risk_level, _ = classify_tool_risk(descriptor)
    schema = descriptor.input_schema if isinstance(descriptor.input_schema, dict) else {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    req_set = set(schema.get("required") or []) if isinstance(schema.get("required"), list) else set()

    header = f"{descriptor.qualified_name} (External MCP: {descriptor.server_name} · remote '{descriptor.remote_name}' · {risk_level})"
    lines = [header]
    if descriptor.description:
        lines.append(descriptor.description.strip())

    if props:
        param_parts: List[str] = []
        for pname, pspec in props.items():
            pspec_d = pspec if isinstance(pspec, dict) else {}
            ptype = pspec_d.get("type") or "any"
            req_tag = "required" if pname in req_set else "optional"
            pdesc = _truncate_line(str(pspec_d.get("description") or ""), 90)
            entry = f"{pname} ({ptype}, {req_tag})"
            if pdesc:
                entry = f"{entry}: {pdesc}"
            param_parts.append(entry)
        lines.append("Params: " + "; ".join(param_parts))
    else:
        lines.append("Params: none")

    return "\n".join(lines)


def format_mcp_parent_catalog(tools: Sequence[MCPToolDescriptor]) -> str:
    """Build an ultra-compact 1-line-per-tool catalog for GENO's Parent Orchestrator."""
    lines: List[str] = []
    for desc in tools:
        short = _truncate_line(desc.description or desc.remote_name, 100)
        lines.append(f"- {desc.qualified_name}: [{desc.server_name}] {short}")
    return "\n".join(lines)


def build_langchain_tool(
    descriptor: MCPToolDescriptor,
    config: MCPServerConfig,
    manager: MCPClientManager,
    *,
    permission_engine: Optional[MCPPermissionEngine] = None,
) -> BaseTool:
    """Wrap one external `MCPToolDescriptor` as a LangChain `StructuredTool`."""
    perm_engine = permission_engine or get_permission_engine()
    args_schema, py_to_remote = json_schema_to_pydantic_model(
        f"{descriptor.qualified_name}_Args",
        descriptor.input_schema,
    )
    required_keys = set(descriptor.input_schema.get("required") or []) if isinstance(
        descriptor.input_schema.get("required"), list
    ) else set()

    short_desc = _truncate_line(
        descriptor.description or f"Run '{descriptor.remote_name}' on {descriptor.server_name}.",
        _MAX_SHORT_DESC_CHARS,
    )
    compact_desc = f"[MCP:{descriptor.server_name}] {short_desc}"
    risk_level, _ = classify_tool_risk(descriptor)

    def _invoke_mcp(**kwargs: Any) -> str:
        # Defense-in-depth permission check (hard blocks DENY / lock-screen even on direct `.invoke()`)
        evaluation = perm_engine.evaluate(config, descriptor, confirm_destructive=False)
        if evaluation.denied:
            return json.dumps(
                {
                    "status": "rejected",
                    "tool": descriptor.qualified_name,
                    "reason": evaluation.reason,
                },
                ensure_ascii=False,
            )

        clean_args = _normalize_call_arguments(kwargs, py_to_remote, required_keys)
        try:
            res = manager.call_tool(
                descriptor.server_id,
                descriptor.remote_name,
                arguments=clean_args,
                timeout=config.call_timeout,
            )
            if res.is_error:
                err_txt = res.text or f"Remote MCP tool '{descriptor.remote_name}' returned an error."
                return f"ERROR: {err_txt}"
            return res.text or "OK"
        except Exception as exc:
            safe_err = redact_secrets(str(exc) or type(exc).__name__)
            log.warning("MCP tool '%s' execution failed: %s", descriptor.qualified_name, safe_err)
            return f"ERROR: Failed to execute {descriptor.remote_name} on {descriptor.server_name}: {safe_err}"

    return StructuredTool.from_function(
        func=_invoke_mcp,
        name=descriptor.qualified_name,
        description=compact_desc,
        args_schema=args_schema,
        metadata={
            "source": "mcp",
            "server_id": descriptor.server_id,
            "server_name": descriptor.server_name,
            "remote_name": descriptor.remote_name,
            "qualified_name": descriptor.qualified_name,
            "risk_level": risk_level,
            "annotations": descriptor.annotations.model_dump(),
        },
    )


def build_langchain_tools_for_manager(
    manager: MCPClientManager,
    *,
    permission_engine: Optional[MCPPermissionEngine] = None,
) -> Tuple[List[BaseTool], Dict[str, MCPToolDescriptor], Dict[str, str]]:
    """Build LangChain tools, descriptor map, and on-demand docs for all exposed MCP tools.

    Returns `(langchain_tools, descriptor_by_name, docs_by_name)`.
    """
    perm_engine = permission_engine or get_permission_engine()
    lc_tools: List[BaseTool] = []
    descriptors_by_name: Dict[str, MCPToolDescriptor] = {}
    docs_by_name: Dict[str, str] = {}

    for desc in manager.list_all_tools():
        cfg = manager.get_server_config(desc.server_id)
        if cfg is None:
            continue
        if not perm_engine.is_tool_exposed(cfg, desc):
            continue
        lc_tool = build_langchain_tool(
            desc,
            cfg,
            manager,
            permission_engine=perm_engine,
        )
        lc_tools.append(lc_tool)
        descriptors_by_name[desc.qualified_name] = desc
        docs_by_name[desc.qualified_name] = format_mcp_tool_doc(desc)

    return lc_tools, descriptors_by_name, docs_by_name
