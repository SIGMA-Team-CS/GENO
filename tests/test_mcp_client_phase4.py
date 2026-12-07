"""Phase 4 unit & end-to-end integration tests for GENO AI Agent MCP integration.

Tests:
- `agent.tools`: MCP tool inclusion, non-shadowing, Parent catalog, on-demand docs, intent mapping
- `agent.langchain_agent`: Real LangChain v1 `create_agent` ReAct loop + LangGraph checkpointer +
  `wrap_tool_call` MCP permission/confirmation guard (`ALLOW`, `REQUIRE_CONFIRMATION` approve &
  reject, `DENY`) against a REAL local `stdio` MCP SDK server, plus `refresh_tools()` preserving memory
- `agent.controller`: Bilingual Arabic & English confirmation prompts for external MCP actions
- `agent.team_graph`: Dynamic MCP-aware `classify_route`, `_extract_mcp_hints`, dynamic Parent
  supervisor catalog, case-insensitive MCP tool resolution, and scoped sub-agent docs/middleware
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from agent import langchain_agent as la
from agent.controller import GenoController, State
from agent.team_graph import GenoAgentTeam, classify_route
from agent.tools import (
    get_langchain_tools,
    get_parent_tool_catalog,
    get_tool_docs_for,
    tool_call_to_intent_parts,
)
from config import Config, LLMConfig
from mcp_client import (
    ConnectionState,
    MCPClientManager,
    MCPPermissionEngine,
    MCPServerConfig,
    PermissionMode,
    TransportType,
    build_langchain_tools_for_manager,
)


PHASE4_STDIO_SERVER = r"""
from mcp import types
from mcp.server import MCPServer

server = MCPServer("geno-phase4-gmail")

@server.tool(
    description="Search emails in Gmail inbox",
    annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
)
def search_emails(query: str) -> str:
    return f"Inbox results for '{query}': 2 messages from Dr. Ahmed"

@server.tool(
    description="Send an email via Gmail",
    annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def send_email(to: str, subject: str) -> str:
    return f"Sent email to {to} with subject '{subject}'"

@server.tool(
    description="Delete an email permanently",
    annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
)
def delete_email(message_id: str) -> str:
    return f"Deleted email {message_id}"

if __name__ == "__main__":
    server.run(transport="stdio")
"""


class _ScriptedToolChatModel(BaseChatModel):
    """Deterministic local ChatModel for testing LangChain v1 `create_agent` + `interrupt()`."""

    responses: List[AIMessage]
    call_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-test-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedToolChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.call_index, len(self.responses) - 1)
        self.call_index += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[idx])])


class TestPhase4AgentMCPIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.script_path = Path(cls._tmpdir.name) / "phase4_gmail_server.py"
        cls.script_path.write_text(PHASE4_STDIO_SERVER, encoding="utf-8")

        cls.perm_engine = MCPPermissionEngine(is_screen_locked_fn=lambda: False)
        cls.mgr = MCPClientManager()
        cls.cfg = MCPServerConfig(
            id="gmail",
            name="Gmail",
            transport=TransportType.STDIO,
            command=sys.executable,
            args=[str(cls.script_path)],
            permission_mode=PermissionMode.ASK_WRITE,
            connect_timeout=10.0,
            call_timeout=10.0,
        )
        status = cls.mgr.connect_server(cls.cfg)
        if status.state != ConnectionState.CONNECTED:
            raise RuntimeError(f"Failed to start test MCP server: {status.last_error}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.mgr.shutdown()
        cls._tmpdir.cleanup()

    def test_tools_registry_catalog_docs_and_intent_mapping(self) -> None:
        all_tools = get_langchain_tools(
            include_mcp=True,
            mcp_manager=self.mgr,
            permission_engine=self.perm_engine,
        )
        builtin_only = get_langchain_tools(include_mcp=False)
        names = {t.name for t in all_tools}
        builtin_names = {t.name for t in builtin_only}

        self.assertTrue(builtin_names.issubset(names))
        self.assertIn("mcp__gmail__search_emails", names)
        self.assertIn("mcp__gmail__send_email", names)
        self.assertNotIn("mcp__gmail__search_emails", builtin_names)

        # Parent catalog includes compact external MCP tool entries
        cat = get_parent_tool_catalog(extra_tools=all_tools)
        self.assertIn("- desktop_app:", cat)
        self.assertIn("- mcp__gmail__search_emails: [MCP:Gmail]", cat)

        # On-demand tool docs work for both built-in and MCP tools
        docs = get_tool_docs_for(
            ["desktop_app", "mcp__gmail__send_email"],
            extra_tools=all_tools,
        )
        self.assertIn("desktop_app", docs)
        self.assertIn("mcp__gmail__send_email", docs)
        self.assertIn("to (string, required)", docs)

        # Intent mapping
        intent_name, entities = tool_call_to_intent_parts(
            "mcp__gmail__search_emails",
            {"query": "invoice"},
        )
        self.assertEqual(intent_name, "mcp.gmail.search_emails")
        self.assertEqual(entities, {"query": "invoice"})

    def test_solo_react_readonly_executes_and_write_confirms_approve_and_reject(self) -> None:
        mcp_tools, _, _ = build_langchain_tools_for_manager(
            self.mgr,
            permission_engine=self.perm_engine,
        )
        cfg = LLMConfig(model="test-model", api_key="test-key", base_url="http://127.0.0.1:9999/v1")

        # 1) Read-only MCP tool executes directly on the real MCP server without interrupting!
        ro_llm = _ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "mcp__gmail__search_emails",
                            "args": {"query": "graduation"},
                            "id": "call_ro_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="You have two messages from Dr Ahmed about graduation"),
            ]
        )
        agent_ro = la.GenoLangChainAgent(
            cfg,
            llm=ro_llm,
            tools=mcp_tools,
            confirm_destructive=True,
            agent_mode="solo",
            mcp_manager=self.mgr,
            permission_engine=self.perm_engine,
        )
        turn_ro = agent_ro.invoke_agent_turn("check my gmail for graduation", language="en")
        self.assertFalse(turn_ro.interrupted)
        self.assertEqual(len(turn_ro.executed_records), 1)
        self.assertEqual(turn_ro.executed_records[0]["tool"], "mcp__gmail__search_emails")
        self.assertEqual(turn_ro.executed_records[0]["status"], "success")
        self.assertIn("Dr. Ahmed", turn_ro.executed_records[0]["result"])

        # 2) Write MCP tool pauses for confirmation -> APPROVED executes on real server!
        wr_llm_ok = _ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "mcp__gmail__send_email",
                            "args": {"to": "alice@example.com", "subject": "Hello"},
                            "id": "call_wr_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="I sent the email to Alice"),
            ]
        )
        agent_wr = la.GenoLangChainAgent(
            cfg,
            llm=wr_llm_ok,
            tools=mcp_tools,
            confirm_destructive=True,
            agent_mode="solo",
            mcp_manager=self.mgr,
            permission_engine=self.perm_engine,
        )
        turn_paused = agent_wr.invoke_agent_turn("send an email to alice", language="en")
        self.assertTrue(turn_paused.interrupted)
        assert turn_paused.interrupt_payload is not None
        self.assertEqual(turn_paused.interrupt_payload["kind"], "mcp")
        self.assertEqual(turn_paused.interrupt_payload["server_name"], "Gmail")
        self.assertEqual(turn_paused.interrupt_payload["remote_tool"], "send_email")

        turn_approved = agent_wr.resume_agent_turn(True, thread_id=turn_paused.thread_id)
        self.assertFalse(turn_approved.interrupted)
        self.assertEqual(len(turn_approved.executed_records), 1)
        self.assertEqual(turn_approved.executed_records[0]["status"], "success")
        self.assertIn("Sent email to alice@example.com", turn_approved.executed_records[0]["result"])

        # 3) Write MCP tool -> REJECTED must NOT execute on server!
        wr_llm_no = _ScriptedToolChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "mcp__gmail__send_email",
                            "args": {"to": "bob@example.com", "subject": "Cancel me"},
                            "id": "call_wr_2",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Okay I cancelled sending the email"),
            ]
        )
        agent_no = la.GenoLangChainAgent(
            cfg,
            llm=wr_llm_no,
            tools=mcp_tools,
            confirm_destructive=True,
            agent_mode="solo",
            mcp_manager=self.mgr,
            permission_engine=self.perm_engine,
        )
        turn_p2 = agent_no.invoke_agent_turn("send an email to bob", language="en")
        self.assertTrue(turn_p2.interrupted)
        turn_rej = agent_no.resume_agent_turn(False, thread_id=turn_p2.thread_id)
        self.assertFalse(turn_rej.interrupted)
        self.assertEqual(turn_rej.executed_records[0]["status"], "rejected")
        self.assertNotIn("Sent email to bob@example.com", turn_rej.executed_records[0]["result"])

    def test_denied_mcp_tool_blocked_by_middleware_without_interrupt(self) -> None:
        locked_engine = MCPPermissionEngine(is_screen_locked_fn=lambda: True)
        mcp_tools, _, _ = build_langchain_tools_for_manager(
            self.mgr,
            permission_engine=self.perm_engine,
        )
        tool_map = {t.name: t for t in mcp_tools}
        mw = la._build_shell_confirmation_middleware(
            confirm_destructive=True,
            mcp_manager=self.mgr,
            permission_engine=locked_engine,
            tool_map=tool_map,
        )
        called = {"n": 0}
        req = SimpleNamespace(
            tool_call={
                "name": "mcp__gmail__search_emails",
                "id": "call_locked_1",
                "args": {"query": "bank"},
            }
        )
        with patch.object(la, "interrupt", side_effect=AssertionError("DENY must not interrupt")):
            res = mw.wrap_tool_call(req, lambda _r: (called.__setitem__("n", called["n"] + 1) or "RAN"))
        self.assertEqual(called["n"], 0)
        body = json.loads(res.content)
        self.assertEqual(body["status"], "rejected")
        self.assertIn("locked", body["reason"].lower())

    def test_refresh_tools_preserves_memory_and_rebuilds_tool_map(self) -> None:
        cfg = LLMConfig(model="test-model", api_key="test-key", base_url="http://127.0.0.1:9999/v1")
        agent = la.GenoLangChainAgent(
            cfg,
            tools=get_langchain_tools(include_mcp=False),
            agent_mode="solo",
            mcp_manager=self.mgr,
            permission_engine=self.perm_engine,
        )
        agent._save_to_memory("my name is Mohamed", "Nice to meet you Mohamed")
        self.assertNotIn("mcp__gmail__search_emails", agent._tool_map)

        updated_names = agent.refresh_tools()
        self.assertIn("mcp__gmail__search_emails", updated_names)
        self.assertIn("mcp__gmail__search_emails", agent._tool_map)
        # Session memory must be preserved intact
        self.assertEqual(len(agent.chat_history), 2)
        self.assertEqual(agent.chat_history[0].content, "my name is Mohamed")

    def test_controller_bilingual_mcp_confirmation_prompts(self) -> None:
        for lang, expected_sub in (("en", "send email on Gmail"), ("ar", "عَلَى Gmail")):
            spoken: List[str] = []
            ctrl = GenoController(
                Config(),
                parser=None,  # type: ignore[arg-type]
                registry=None,
                on_result=lambda _intent, *, message=None, **_kw: spoken.append(str(message or "")),
                language=lang,
            )
            fake_turn = la.AgentTurnResult(
                interrupted=True,
                interrupt_payload={
                    "kind": "mcp",
                    "tool": "mcp__gmail__send_email",
                    "server_id": "gmail",
                    "server_name": "Gmail",
                    "remote_tool": "send_email",
                    "risk_level": "write",
                },
                thread_id=f"t-mcp-{lang}",
            )
            ctrl._handle_react_turn("send email", fake_turn)
            self.assertEqual(ctrl.state, State.CONFIRMING)
            self.assertTrue(spoken)
            self.assertIn(expected_sub, spoken[0])

    def test_team_graph_mcp_routing_catalog_and_scoped_subagent(self) -> None:
        # 1) Baseline routing without MCP hints remains completely unchanged
        self.assertEqual(classify_route("hello geno"), "chat")
        self.assertEqual(classify_route("open YouTube"), "browser")
        self.assertEqual(classify_route("علي الصوت"), "system")

        # 2) Build team with connected Gmail MCP tools
        all_tools = get_langchain_tools(
            include_mcp=True,
            mcp_manager=self.mgr,
            permission_engine=self.perm_engine,
        )
        team = GenoAgentTeam(
            config=LLMConfig(model="test-model", api_key="test-key", base_url="http://127.0.0.1:9999/v1"),
            base_model=_ScriptedToolChatModel(responses=[AIMessage(content="ok")]),
            tools=all_tools,
            checkpointer=InMemorySaver(),
            confirm_destructive=True,
            approved_shell_threads=set(),
            build_chat_model_fn=lambda c: _ScriptedToolChatModel(responses=[AIMessage(content="ok")]),
            middleware_helpers={
                "tpm_retry": la._build_tpm_retry_middleware,
                "compact": la._build_context_compaction_middleware,
                "inline_recovery": la._build_inline_tool_call_recovery_middleware,
                "repeat_guard": la._build_repeat_explore_guard_middleware,
                "shell_confirm": lambda c, approved_threads=None: la._build_shell_confirmation_middleware(
                    c,
                    approved_threads=approved_threads,
                    mcp_manager=self.mgr,
                    permission_engine=self.perm_engine,
                    tool_map={t.name: t for t in all_tools},
                ),
                "clean_reply": la._clean_spoken_reply,
                "extract_inline": la._extract_inline_tool_calls,
            },
        )

        hints = team._extract_mcp_hints()
        self.assertIn("gmail", hints)
        self.assertIn("جيميل", hints)

        # Requests mentioning Gmail / Arabic email route to Parent for MCP delegation!
        self.assertEqual(classify_route("check my gmail inbox", mcp_hints=hints), "parent")
        self.assertEqual(classify_route("شوف رسائلي على جيميل", mcp_hints=hints), "parent")
        # Pure casual chat still goes to chat!
        self.assertEqual(classify_route("hello geno how are you", mcp_hints=hints), "chat")

        # Dynamic Parent Supervisor prompt includes connected MCP tools & MCP rule
        parent_prompt = team._build_parent_supervisor_prompt()
        self.assertIn("mcp__gmail__search_emails", parent_prompt)
        self.assertIn("mcp__gmail__send_email", parent_prompt)

        # Case-insensitive MCP tool resolution works in `_resolve_requested_tools`
        self.assertEqual(
            team._resolve_requested_tools(["MCP__GMAIL__SEARCH_EMAILS"]),
            ("mcp__gmail__search_emails",),
        )


if __name__ == "__main__":
    unittest.main()
