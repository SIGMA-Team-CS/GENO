"""Phase 6 tests: Settings GUI MCP Client helpers + Full End-to-End multi-transport verification.

Verifies:
- `src/gui/settings_page.py` syntax integrity and MCP Client helper functions
  (permission mapping, env-pair parsing, HTTP/stdio endpoint formatting)
- Full end-to-end stack across ALL 6 phases simultaneously:
  SQLite Config Store + OS Keyring Credentials + Live `stdio` MCP Server +
  Live Bearer-Protected Streamable HTTP MCP Server + `GenoBackgroundService` Daemon +
  `GenoIPCClient` hot-reload & status/tools IPC + `GenoLangChainAgent` ReAct +
  `MCPPermissionEngine` + `GenoController` confirmation approve flow + clean teardown.
"""

from __future__ import annotations

import ast
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import uvicorn
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from mcp import types as mcp_types
from mcp.server import MCPServer

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import mcp_registry as mr
import secrets_store
from agent.controller import GenoController, State
from agent.langchain_agent import GenoLangChainAgent
from config import Config, LLMConfig
from daemon import GenoBackgroundService
from database.db_manager import DatabaseManager
from database.user_preference import UserPreferenceManager
from ipc import GenoIPCClient
from mcp_client import MCPClientManager, MCPPermissionEngine


E2E_STDIO_GMAIL_SERVER = r"""
from mcp import types
from mcp.server import MCPServer

server = MCPServer("geno-e2e-gmail")

@server.tool(
    description="Search Gmail inbox",
    annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
)
def search_emails(query: str) -> str:
    return f"Gmail found 1 email for '{query}'"

@server.tool(
    description="Send an email via Gmail",
    annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def send_email(to: str, subject: str) -> str:
    return f"Gmail sent email to {to}: {subject}"

if __name__ == "__main__":
    server.run(transport="stdio")
"""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _BearerASGI:
    def __init__(self, app: Any, token: str) -> None:
        self.app = app
        self.token = token

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
            if headers.get("authorization", "") != f"Bearer {self.token}":
                body = b'{"error":"unauthorized"}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode("ascii")),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


class _LiveHTTPGitHubServer:
    def __init__(self, token: str) -> None:
        self.token = token
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self._server: Optional[uvicorn.Server] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> str:
        srv = MCPServer("geno-e2e-github")

        @srv.tool(
            description="List open pull requests",
            annotations=mcp_types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def list_prs(repo: str) -> str:
            return f"Open PRs for {repo}: #101 Integrate MCP Client"

        @srv.tool(
            description="Merge a pull request",
            annotations=mcp_types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
        )
        def merge_pr(repo: str, pr_number: int) -> str:
            return f"Merged PR #{pr_number} on {repo}"

        raw_app = srv.streamable_http_app(streamable_http_path="/mcp", stateless_http=True)
        cfg = uvicorn.Config(
            _BearerASGI(raw_app, self.token),
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            lifespan="on",
        )
        self._server = uvicorn.Server(cfg)
        self._thread = threading.Thread(target=self._server.run, name="e2e-mcp-http", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and not self._server.started:
            time.sleep(0.05)
        if not self._server.started:
            raise RuntimeError("E2E HTTP MCP server failed to start.")
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=4.0)


class _ScriptedE2EChatModel(BaseChatModel):
    responses: List[AIMessage]
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-e2e-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_ScriptedE2EChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        pos = min(self.idx, len(self.responses) - 1)
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[pos])])


class TestPhase6SettingsGUIHelpers(unittest.TestCase):
    def test_settings_page_parses_cleanly_and_mcp_helpers_work(self) -> None:
        settings_path = Path(SRC_DIR) / "gui" / "settings_page.py"
        src_text = settings_path.read_text(encoding="utf-8")
        tree = ast.parse(src_text, filename=str(settings_path))

        # Verify key MCP Client methods exist on GenoSettingsPage and `_build_mcp_section` is untouched
        settings_cls = next(
            node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "GenoSettingsPage"
        )
        method_names = {n.name for n in settings_cls.body if isinstance(n, ast.FunctionDef)}
        for required in (
            "_build_mcp_section",
            "_build_mcp_client_section",
            "_mcp_client_on_transport_change",
            "_mcp_client_toggle_enabled",
            "_mcp_client_start_oauth",
            "_mcp_client_refresh_live_status",
            "_mcp_perm_label_to_mode",
            "_mcp_perm_mode_to_label",
            "_mcp_parse_env_pairs",
            "_mcp_format_endpoint",
        ):
            self.assertIn(required, method_names)

        # Exercise pure static helpers without requiring a live Tk display (even if customtkinter isn't installed)
        # Extract & evaluate the 4 pure staticmethods directly from AST so test is 100% headless-safe
        ns: Dict[str, Any] = {}
        for fn_node in settings_cls.body:
            if isinstance(fn_node, ast.FunctionDef) and fn_node.name in (
                "_mcp_perm_label_to_mode",
                "_mcp_perm_mode_to_label",
                "_mcp_parse_env_pairs",
                "_mcp_format_endpoint",
            ):
                fn_copy = ast.FunctionDef(
                    name=fn_node.name,
                    args=fn_node.args,
                    body=fn_node.body,
                    decorator_list=[],
                    returns=None,
                )
                mod = ast.Module(body=[fn_copy], type_ignores=[])
                ast.fix_missing_locations(mod)
                exec(compile(mod, str(settings_path), "exec"), ns)

        self.assertEqual(ns["_mcp_perm_label_to_mode"]("Ask Writes"), "ask_write")
        self.assertEqual(ns["_mcp_perm_label_to_mode"]("Ask All"), "ask")
        self.assertEqual(ns["_mcp_perm_label_to_mode"]("Allow All"), "allow")
        self.assertEqual(ns["_mcp_perm_label_to_mode"]("Deny"), "deny")
        self.assertEqual(ns["_mcp_perm_mode_to_label"]("ask_write"), "Ask Writes")
        self.assertEqual(
            ns["_mcp_parse_env_pairs"]("GITHUB_TOKEN=ghp_abc, LOG_LEVEL=info\nEMPTY="),
            {"GITHUB_TOKEN": "ghp_abc", "LOG_LEVEL": "info"},
        )
        self.assertEqual(
            ns["_mcp_format_endpoint"]({"transport": "stdio", "command": "npx", "args": ["-y", "srv"]}),
            "stdio://npx -y srv",
        )
        self.assertEqual(
            ns["_mcp_format_endpoint"]({"transport": "streamable_http", "url": "https://mcp.figma.com/mcp"}),
            "https://mcp.figma.com/mcp",
        )


class TestPhase6FullEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        root = Path(cls._tmpdir.name)
        cls.stdio_script = root / "e2e_gmail.py"
        cls.stdio_script.write_text(E2E_STDIO_GMAIL_SERVER, encoding="utf-8")
        cls.http_token = "ghp_e2e_bearer_secret_token_2026"
        cls.http_server = _LiveHTTPGitHubServer(cls.http_token)
        cls.http_url = cls.http_server.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.http_server.stop()
        cls._tmpdir.cleanup()

    def setUp(self) -> None:
        self._prev_db = DatabaseManager.get_db_path()
        self._was_conn = DatabaseManager.is_connected()
        self._run_dir = tempfile.TemporaryDirectory()
        root = Path(self._run_dir.name)
        self._db_path = root / "e2e.db"
        self._sock_path = root / "daemon.sock"
        self._pid_path = root / "daemon.pid"
        if DatabaseManager.is_connected():
            DatabaseManager.close()
        DatabaseManager.configure(self._db_path)
        DatabaseManager.connect()

    def tearDown(self) -> None:
        if DatabaseManager.is_connected():
            DatabaseManager.close()
        DatabaseManager.configure(self._prev_db)
        if self._was_conn:
            DatabaseManager.connect()
        self._run_dir.cleanup()

    def test_full_end_to_end_stdio_and_http_daemon_agent_controller_flow(self) -> None:
        api_keys: Dict[str, str] = {}
        bundles: Dict[str, Dict[str, Any]] = {}
        spoken_events: List[Dict[str, Any]] = []

        scripted_llm = _ScriptedE2EChatModel(
            responses=[
                # Turn 1: Read-only HTTP GitHub tool -> executes immediately!
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "mcp__github__list_prs",
                            "args": {"repo": "SIGMA-Team-CS/GENO"},
                            "id": "e2e_call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Pull request 101 Integrate MCP Client is open on GENO"),
                # Turn 2: Write stdio Gmail tool -> pauses for confirmation, then executes on "yes"!
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "mcp__gmail__send_email",
                            "args": {"to": "sarah@example.com", "subject": "Status Update"},
                            "id": "e2e_call_2",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="I sent the status update email to Sarah"),
            ]
        )

        mgr = MCPClientManager()
        perm = MCPPermissionEngine(is_screen_locked_fn=lambda: False)
        llm_cfg = LLMConfig(model="e2e-model", api_key="test-key", base_url="http://127.0.0.1:9999/v1")
        agent = GenoLangChainAgent(
            llm_cfg,
            llm=scripted_llm,
            tools=[],
            confirm_destructive=True,
            agent_mode="solo",
            mcp_manager=mgr,
            permission_engine=perm,
        )

        def _capture_result(_intent: Any, **kwargs: Any) -> None:
            spoken_events.append(dict(kwargs))

        ctrl = GenoController(
            Config(llm=llm_cfg),
            parser=None,  # type: ignore[arg-type]
            registry=None,
            on_result=_capture_result,
            language="en",
            agent=agent,
        )

        service = GenoBackgroundService(
            Config(llm=llm_cfg),
            enable_voice=False,
            enable_tts=False,
            enable_tray=False,
            socket_path=self._sock_path,
            pid_path=self._pid_path,
            mcp_manager=mgr,
        )

        with (
            patch.object(secrets_store, "is_keyring_available", return_value=True),
            patch.object(
                secrets_store,
                "get_mcp_client_secret",
                side_effect=lambda sid: api_keys.get(sid.strip().lower(), ""),
            ),
            patch.object(
                secrets_store,
                "set_mcp_client_secret",
                side_effect=lambda sid, sec: (api_keys.__setitem__(sid.strip().lower(), sec.strip()) or True),
            ),
            patch.object(
                secrets_store,
                "get_mcp_client_secret_bundle",
                side_effect=lambda sid: dict(bundles.get(sid.strip().lower(), {})),
            ),
            patch.object(
                secrets_store,
                "set_mcp_client_secret_bundle",
                side_effect=lambda sid, b: (bundles.__setitem__(sid.strip().lower(), dict(b)) or True),
            ),
            patch.object(
                secrets_store,
                "delete_mcp_client_secret",
                side_effect=lambda sid: (api_keys.pop(sid.strip().lower(), None), bundles.pop(sid.strip().lower(), None)),
            ),
            patch.object(service, "_init_controller", return_value=ctrl),
            patch.object(service, "_is_screen_locked_for_mcp", return_value=False),
            patch("tools.reminder_tool.start_reminder_watcher"),
            patch("tools.reminder_tool.stop_reminder_watcher"),
            patch("backend_client.sync_backend_production_url", return_value=(False, "", False)),
            patch("mcp_client.permissions.get_permission_engine", return_value=perm),
            patch("llm_providers.diagnose_llm_preflight", return_value=None),
        ):
            # 1) Persist BOTH a stdio server (Gmail) and a Bearer HTTP server (GitHub)
            ok1, _, err1 = mr.upsert_mcp_server(
                name="Gmail",
                server_id="gmail",
                transport="stdio",
                command=sys.executable,
                args=[str(self.stdio_script)],
                permission_mode="ask_write",
                notify_daemon=False,
            )
            ok2, _, err2 = mr.upsert_mcp_server(
                name="GitHub",
                server_id="github",
                transport="streamable_http",
                url=self.http_url,
                auth_type="api_key",
                api_key=self.http_token,
                permission_mode="ask_write",
                notify_daemon=False,
            )
            self.assertTrue(ok1, err1)
            self.assertTrue(ok2, err2)

            # Verify zero plaintext secret in SQLite
            raw_pref = UserPreferenceManager.get_value("mcp_client_servers", "") or ""
            self.assertNotIn(self.http_token, raw_pref)

            service.start(blocking=False)
            try:
                self.assertTrue(service._worker_ready.wait(timeout=8.0))
                ipc = GenoIPCClient(socket_path=self._sock_path)

                # Wait for startup sync to connect BOTH stdio + Streamable HTTP servers (4 tools total)
                deadline = time.monotonic() + 12.0
                while time.monotonic() < deadline:
                    st = ipc.get_mcp_status()
                    if st and st.get("ok") and st.get("tool_count") == 4:
                        break
                    time.sleep(0.1)

                st_final = ipc.get_mcp_status()
                self.assertIsNotNone(st_final)
                assert st_final is not None
                self.assertEqual(st_final["tool_count"], 4, st_final)
                self.assertIn("mcp__github__list_prs", agent._tool_map)
                self.assertIn("mcp__gmail__send_email", agent._tool_map)

                # 2) Turn 1: Read-only Streamable HTTP tool executes immediately without confirmation
                ctrl.handle_text("list open github pull requests")
                self.assertEqual(ctrl.state, State.IDLE)
                self.assertEqual(len(spoken_events), 1)
                self.assertIn("101", spoken_events[0]["message"])
                self.assertEqual(spoken_events[0]["result"][0]["tool"], "mcp__github__list_prs")
                self.assertEqual(spoken_events[0]["result"][0]["status"], "success")
                self.assertIn("#101 Integrate MCP Client", spoken_events[0]["result"][0]["result"])

                # 3) Turn 2: Write stdio tool pauses for confirmation, then executes on "yes"
                ctrl.handle_text("send an email to sarah")
                self.assertEqual(ctrl.state, State.CONFIRMING)
                self.assertEqual(len(spoken_events), 2)
                self.assertTrue(spoken_events[1].get("awaiting_confirmation"))
                self.assertIn("send email on Gmail", spoken_events[1]["message"])

                ctrl.handle_text("yes")
                self.assertEqual(ctrl.state, State.IDLE)
                self.assertEqual(len(spoken_events), 3)
                self.assertEqual(spoken_events[2]["result"][0]["tool"], "mcp__gmail__send_email")
                self.assertEqual(spoken_events[2]["result"][0]["status"], "success")
                self.assertIn("Gmail sent email to sarah@example.com", spoken_events[2]["result"][0]["result"])
            finally:
                service.stop()

        self.assertTrue(mgr._shutting_down)


if __name__ == "__main__":
    unittest.main()
