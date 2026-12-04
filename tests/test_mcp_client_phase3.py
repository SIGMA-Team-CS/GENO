"""Phase 3 unit & live integration tests for MCP Permission Engine & LangChain Tool Adapter.

Covers:
- Full `MCPPermissionEngine` policy matrix (lock-screen block, disabled server,
  allow/deny globs, `allow`/`ask_write`/`ask`/`deny`, MCP `ToolAnnotations`,
  conservative read-only vs write/destructive heuristics)
- JSON Schema -> Pydantic v2 `args_schema` compiler (nested objects, enums,
  arrays, `anyOf` nullables, reserved keywords & hyphenated aliases)
- LangChain `StructuredTool` wrapper execution against a REAL local MCP SDK server,
  including tool exposure filtering, error formatting, catalog/docs generation,
  and lock-screen defense-in-depth rejection
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

from langchain_core.tools import BaseTool
from pydantic import ValidationError

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from mcp_client import (
    ConnectionState,
    MCPClientManager,
    MCPPermissionEngine,
    MCPServerConfig,
    MCPToolAnnotations,
    MCPToolDescriptor,
    PermissionAction,
    PermissionMode,
    TransportType,
    build_langchain_tools_for_manager,
    classify_tool_risk,
    format_mcp_parent_catalog,
    format_mcp_tool_doc,
    json_schema_to_pydantic_model,
)
from mcp_client.tool_adapter import _normalize_call_arguments


PHASE3_STDIO_SERVER = r"""
from mcp import types
from mcp.server import MCPServer

server = MCPServer("geno-phase3-mail")

@server.tool(
    description="Search emails matching a query",
    annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
)
def search_mail(query: str, max_results: int = 5) -> str:
    return f"Found {max_results} emails matching '{query}'"

@server.tool(
    description="Send an email to a recipient",
    annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def send_mail(to: str, subject: str, body: str = "") -> str:
    return f"Email sent to {to}: {subject} ({len(body)} chars)"

@server.tool(
    description="Permanently delete an email",
    annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
)
def delete_mail(message_id: str) -> str:
    return f"Deleted {message_id}"

@server.tool(
    description="Trigger a remote tool error for testing",
    annotations=types.ToolAnnotations(readOnlyHint=True),
)
def fail_lookup(item_id: str) -> str:
    raise RuntimeError(f"Item {item_id} not found on remote server")

if __name__ == "__main__":
    server.run(transport="stdio")
"""


def _make_desc(
    remote_name: str,
    *,
    server_id: str = "gmail",
    server_name: str = "Gmail",
    read_only: bool | None = None,
    destructive: bool | None = None,
    input_schema: Dict[str, Any] | None = None,
) -> MCPToolDescriptor:
    return MCPToolDescriptor(
        server_id=server_id,
        server_name=server_name,
        remote_name=remote_name,
        qualified_name=f"mcp__{server_id}__{remote_name}",
        description=f"Test tool {remote_name}",
        input_schema=input_schema or {"type": "object", "properties": {}},
        annotations=MCPToolAnnotations(
            read_only_hint=read_only,
            destructive_hint=destructive,
        ),
    )


class TestPhase3PermissionEngine(unittest.TestCase):
    def test_risk_classification_annotations_and_heuristics(self) -> None:
        self.assertEqual(classify_tool_risk(_make_desc("any_name", read_only=True))[0], "read_only")
        self.assertEqual(classify_tool_risk(_make_desc("get_user", read_only=False))[0], "write")
        self.assertEqual(classify_tool_risk(_make_desc("get_user", destructive=True))[0], "destructive")

        # Heuristic fallbacks when annotations are absent
        self.assertEqual(classify_tool_risk(_make_desc("list_messages"))[0], "read_only")
        self.assertEqual(classify_tool_risk(_make_desc("getIssueDetails"))[0], "read_only")
        self.assertEqual(classify_tool_risk(_make_desc("search_files"))[0], "read_only")
        self.assertEqual(classify_tool_risk(_make_desc("send_email"))[0], "write")
        self.assertEqual(classify_tool_risk(_make_desc("createPullRequest"))[0], "write")
        self.assertEqual(classify_tool_risk(_make_desc("delete_repository"))[0], "destructive")
        self.assertEqual(classify_tool_risk(_make_desc("removeMember"))[0], "destructive")
        # Unknown unannotated name -> fail-safe write
        self.assertEqual(classify_tool_risk(_make_desc("frobnicate_widget"))[0], "write")

    def test_permission_policy_matrix(self) -> None:
        locked = {"value": False}
        engine = MCPPermissionEngine(is_screen_locked_fn=lambda: locked["value"])

        read_tool = _make_desc("list_emails", read_only=True)
        write_tool = _make_desc("send_email", read_only=False)
        del_tool = _make_desc("delete_email", read_only=False, destructive=True)

        # 1. Default ASK_WRITE: allows read-only, confirms write & destructive
        cfg_aw = MCPServerConfig(
            id="gmail",
            name="Gmail",
            url="https://mcp.gmail.example/mcp",
            permission_mode=PermissionMode.ASK_WRITE,
        )
        self.assertEqual(engine.evaluate(cfg_aw, read_tool).action, PermissionAction.ALLOW)
        self.assertEqual(engine.evaluate(cfg_aw, write_tool).action, PermissionAction.REQUIRE_CONFIRMATION)
        self.assertEqual(engine.evaluate(cfg_aw, del_tool).action, PermissionAction.REQUIRE_CONFIRMATION)
        # Disabling confirm_destructive relaxes ASK_WRITE to ALLOW
        self.assertEqual(
            engine.evaluate(cfg_aw, write_tool, confirm_destructive=False).action,
            PermissionAction.ALLOW,
        )

        # 2. ASK mode confirms even read-only tools
        cfg_ask = cfg_aw.model_copy(update={"permission_mode": PermissionMode.ASK})
        self.assertEqual(engine.evaluate(cfg_ask, read_tool).action, PermissionAction.REQUIRE_CONFIRMATION)

        # 3. ALLOW mode allows writes, still confirms destructiveHint when confirm_destructive=True or confirm_tools
        cfg_allow = cfg_aw.model_copy(
            update={"permission_mode": PermissionMode.ALLOW, "confirm_tools": ["send_*"]}
        )
        self.assertEqual(engine.evaluate(cfg_allow, read_tool).action, PermissionAction.ALLOW)
        self.assertEqual(engine.evaluate(cfg_allow, write_tool).action, PermissionAction.REQUIRE_CONFIRMATION)
        self.assertEqual(engine.evaluate(cfg_allow, del_tool, confirm_destructive=True).action, PermissionAction.REQUIRE_CONFIRMATION)
        self.assertEqual(engine.evaluate(cfg_allow, del_tool, confirm_destructive=False).action, PermissionAction.ALLOW)

        # 4. DENY mode & disabled server block everything and hide tools from LLM
        cfg_deny = cfg_aw.model_copy(update={"permission_mode": PermissionMode.DENY})
        self.assertEqual(engine.evaluate(cfg_deny, read_tool).action, PermissionAction.DENY)
        self.assertEqual(engine.filter_exposed_tools(cfg_deny, [read_tool, write_tool]), [])

        cfg_off = cfg_aw.model_copy(update={"enabled": False})
        self.assertEqual(engine.evaluate(cfg_off, read_tool).action, PermissionAction.DENY)
        self.assertEqual(engine.filter_exposed_tools(cfg_off, [read_tool]), [])

        # 5. Allowlist & denylist globs
        cfg_globs = cfg_aw.model_copy(
            update={"allowed_tools": ["list_*", "send_*"], "denied_tools": ["send_*"]}
        )
        exposed = engine.filter_exposed_tools(cfg_globs, [read_tool, write_tool, del_tool])
        self.assertEqual([t.remote_name for t in exposed], ["list_emails"])
        self.assertEqual(engine.evaluate(cfg_globs, write_tool).action, PermissionAction.DENY)
        self.assertEqual(engine.evaluate(cfg_globs, del_tool).action, PermissionAction.DENY)

        # 6. Lock-screen hard block overrides EVERYTHING
        locked["value"] = True
        ev_locked = engine.evaluate(cfg_allow, read_tool, confirm_destructive=False)
        self.assertEqual(ev_locked.action, PermissionAction.DENY)
        self.assertIn("locked", ev_locked.reason.lower())


class TestPhase3JsonSchemaCompiler(unittest.TestCase):
    def test_complex_schema_and_reserved_keyword_aliases(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "from": {"type": "string", "description": "Sender email address"},
                "issue-id": {"type": "integer", "description": "Numeric issue ID"},
                "priority": {"type": "string", "enum": ["low", "medium", "high"], "default": "medium"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "author": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "class": {"type": "string"},
                    },
                    "required": ["name"],
                },
            },
            "required": ["from", "issue-id"],
        }
        model_cls, py_to_remote = json_schema_to_pydantic_model("SendMailArgs", schema)

        # Valid instantiation using original JSON alias keys
        parsed = model_cls.model_validate(
            {
                "from": "alice@example.com",
                "issue-id": 77,
                "priority": "high",
                "tags": ["urgent", "mcp"],
                "author": {"name": "Alice", "class": "admin"},
            }
        )
        raw_kwargs = {k: getattr(parsed, k) for k in type(parsed).model_fields}
        normalized = _normalize_call_arguments(raw_kwargs, py_to_remote, {"from", "issue-id"})
        self.assertEqual(normalized["from"], "alice@example.com")
        self.assertEqual(normalized["issue-id"], 77)
        self.assertEqual(normalized["priority"], "high")
        self.assertEqual(normalized["tags"], ["urgent", "mcp"])
        self.assertEqual(normalized["author"], {"name": "Alice", "class": "admin"})
        # Optional None field (`note`) omitted cleanly
        self.assertNotIn("note", normalized)

        # Invalid enum value rejected by Pydantic
        with self.assertRaises(ValidationError):
            model_cls.model_validate({"from": "a@b.com", "issue-id": 1, "priority": "invalid"})


class TestPhase3LiveLangChainToolAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.script_path = Path(cls._tmpdir.name) / "phase3_mail_server.py"
        cls.script_path.write_text(PHASE3_STDIO_SERVER, encoding="utf-8")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_langchain_tools_end_to_end_against_real_mcp_server(self) -> None:
        locked = {"value": False}
        perm_engine = MCPPermissionEngine(is_screen_locked_fn=lambda: locked["value"])
        mgr = MCPClientManager()
        try:
            cfg = MCPServerConfig(
                id="mail-local",
                name="Mail Local",
                transport=TransportType.STDIO,
                command=sys.executable,
                args=[str(self.script_path)],
                permission_mode=PermissionMode.ASK_WRITE,
                denied_tools=["delete_*"],
                connect_timeout=10.0,
                call_timeout=10.0,
            )
            status = mgr.connect_server(cfg)
            self.assertEqual(status.state, ConnectionState.CONNECTED, status.last_error)

            lc_tools, desc_map, docs_map = build_langchain_tools_for_manager(
                mgr,
                permission_engine=perm_engine,
            )
            by_name: Dict[str, BaseTool] = {t.name: t for t in lc_tools}

            # `delete_mail` must be filtered out by `denied_tools=["delete_*"]`
            self.assertIn("mcp__mail-local__search_mail", by_name)
            self.assertIn("mcp__mail-local__send_mail", by_name)
            self.assertIn("mcp__mail-local__fail_lookup", by_name)
            self.assertNotIn("mcp__mail-local__delete_mail", by_name)

            # Metadata, compact description, docs, and Parent catalog
            search_tool = by_name["mcp__mail-local__search_mail"]
            self.assertEqual(search_tool.metadata["source"], "mcp")
            self.assertEqual(search_tool.metadata["server_id"], "mail-local")
            self.assertEqual(search_tool.metadata["remote_name"], "search_mail")
            self.assertEqual(search_tool.metadata["risk_level"], "read_only")
            self.assertTrue(search_tool.description.startswith("[MCP:Mail Local]"))

            doc_str = format_mcp_tool_doc(desc_map["mcp__mail-local__search_mail"])
            self.assertIn("query (string, required)", doc_str)
            self.assertIn("max_results (integer, optional)", doc_str)
            self.assertEqual(docs_map["mcp__mail-local__search_mail"], doc_str)

            catalog = format_mcp_parent_catalog(list(desc_map.values()))
            self.assertIn("- mcp__mail-local__search_mail: [Mail Local]", catalog)

            # Real execution via LangChain BaseTool.invoke()
            out_search = search_tool.invoke({"query": "graduation", "max_results": 3})
            self.assertEqual(out_search, "Found 3 emails matching 'graduation'")

            # Remote tool error returns clean `ERROR:` string (never crashes caller)
            fail_tool = by_name["mcp__mail-local__fail_lookup"]
            out_err = fail_tool.invoke({"item_id": "abc"})
            self.assertTrue(out_err.startswith("ERROR:"), f"Expected ERROR prefix, got: {out_err!r}")
            self.assertIn("fail_lookup", out_err)

            # Defense-in-depth lock-screen block on direct `.invoke()`
            locked["value"] = True
            out_locked = search_tool.invoke({"query": "secret"})
            parsed_locked = json.loads(out_locked)
            self.assertEqual(parsed_locked["status"], "rejected")
            self.assertIn("locked", parsed_locked["reason"].lower())
        finally:
            mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
