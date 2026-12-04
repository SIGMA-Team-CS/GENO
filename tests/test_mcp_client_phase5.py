"""Phase 5 integration tests for GENO Daemon MCP lifecycle, IPC commands & hot-reload.

Exercises a REAL `GenoBackgroundService` + `GenoIPCServer` + `GenoIPCClient` over an
isolated `AF_UNIX` socket connected to a REAL local `stdio` MCP SDK server:
- Non-blocking startup & live `reload_settings` hot-reload syncing connections + agent tools
- IPC commands: `mcp_status`, `mcp_list_tools`, `mcp_test_server`, `mcp_reconnect`
- Lock-screen isolation blocking MCP sync and IPC commands while locked
- Clean MCP manager & subprocess teardown on `daemon.stop()`
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import mcp_registry as mr
from agent.langchain_agent import GenoLangChainAgent
from config import Config, LLMConfig
from daemon import GenoBackgroundService
from database.db_manager import DatabaseManager
from ipc import GenoIPCClient
from mcp_client import MCPClientManager, MCPPermissionEngine


PHASE5_STDIO_SERVER = r"""
from mcp import types
from mcp.server import MCPServer

server = MCPServer("geno-phase5-notes")

@server.tool(
    description="List saved notes",
    annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
)
def list_notes() -> str:
    return "Notes: roadmap, mcp_plan"

@server.tool(
    description="Create a new note",
    annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=False),
)
def create_note(title: str, body: str = "") -> str:
    return f"Created note '{title}' ({len(body)} chars)"

if __name__ == "__main__":
    server.run(transport="stdio")
"""


class TestPhase5DaemonAndIPC(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_db = DatabaseManager.get_db_path()
        self._was_conn = DatabaseManager.is_connected()
        self._tmpdir = tempfile.TemporaryDirectory()
        root = Path(self._tmpdir.name)
        self._db_path = root / "test_phase5.db"
        self._sock_path = root / "daemon.sock"
        self._pid_path = root / "daemon.pid"
        self._script_path = root / "phase5_notes_server.py"
        self._script_path.write_text(PHASE5_STDIO_SERVER, encoding="utf-8")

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
        self._tmpdir.cleanup()

    def test_daemon_mcp_hot_reload_ipc_commands_lock_isolation_and_shutdown(self) -> None:
        locked_state = {"locked": False}
        mgr = MCPClientManager()
        perm = MCPPermissionEngine(is_screen_locked_fn=lambda: locked_state["locked"])

        fake_agent = GenoLangChainAgent(
            LLMConfig(model="test-model", api_key="test-key", base_url="http://127.0.0.1:9999/v1"),
            tools=[],
            mcp_manager=mgr,
            permission_engine=perm,
        )
        fake_ctrl = SimpleNamespace(agent=fake_agent, current_language="en")

        service = GenoBackgroundService(
            Config(),
            enable_voice=False,
            enable_tts=False,
            enable_tray=False,
            socket_path=self._sock_path,
            pid_path=self._pid_path,
            mcp_manager=mgr,
        )

        # Avoid touching global reminder watcher or real LLM providers during unit test
        with (
            patch.object(service, "_init_controller", return_value=fake_ctrl),
            patch.object(service, "_is_screen_locked_for_mcp", side_effect=lambda: locked_state["locked"]),
            patch("tools.reminder_tool.start_reminder_watcher"),
            patch("tools.reminder_tool.stop_reminder_watcher"),
            patch("backend_client.sync_backend_production_url", return_value=(False, "", False)),
            patch("mcp_client.permissions.get_permission_engine", return_value=perm),
        ):
            service.start(blocking=False)
            try:
                self.assertTrue(service._worker_ready.wait(timeout=8.0), "Daemon worker did not become ready")
                client = GenoIPCClient(socket_path=self._sock_path)
                self.assertTrue(client.is_daemon_running())

                # 1) Initial status: 0 servers, 0 tools
                st0 = client.get_mcp_status()
                self.assertIsNotNone(st0)
                assert st0 is not None
                self.assertTrue(st0["ok"])
                self.assertEqual(st0["servers"], [])
                self.assertEqual(st0["tool_count"], 0)

                # 2) Persist a real stdio MCP server & trigger hot-reload via IPC `reload_settings`
                ok, rec, err = mr.upsert_mcp_server(
                    name="Notes MCP",
                    server_id="notes",
                    transport="stdio",
                    command=sys.executable,
                    args=[str(self._script_path)],
                    notify_daemon=False,
                )
                self.assertTrue(ok, err)
                reload_reply = client.reload_settings({"mcp_client_servers": 1})
                self.assertIsNotNone(reload_reply)
                assert reload_reply is not None
                self.assertTrue(reload_reply["ok"])

                # Poll briefly until background hot-reload connects the real stdio server
                deadline = time.monotonic() + 10.0
                connected_status = None
                while time.monotonic() < deadline:
                    st = client.get_mcp_status()
                    if st and st.get("ok") and st.get("tool_count", 0) == 2:
                        connected_status = st
                        break
                    time.sleep(0.1)

                self.assertIsNotNone(connected_status, f"MCP server did not connect after hot-reload; last={client.get_mcp_status()}")
                assert connected_status is not None
                self.assertEqual(len(connected_status["servers"]), 1)
                self.assertEqual(connected_status["servers"][0]["server_id"], "notes")
                self.assertEqual(connected_status["servers"][0]["state"], "connected")
                self.assertEqual(connected_status["servers"][0]["tool_count"], 2)

                # Agent tool map inside daemon must be hot-refreshed with the new MCP tools!
                self.assertIn("mcp__notes__list_notes", fake_agent._tool_map)
                self.assertIn("mcp__notes__create_note", fake_agent._tool_map)

                # 3) `mcp_list_tools` IPC command
                tools_reply = client.list_mcp_tools(server_id="notes")
                self.assertIsNotNone(tools_reply)
                assert tools_reply is not None
                self.assertTrue(tools_reply["ok"])
                by_remote = {t["remote_name"]: t for t in tools_reply["tools"]}
                self.assertEqual(set(by_remote.keys()), {"list_notes", "create_note"})
                self.assertEqual(by_remote["list_notes"]["risk_level"], "read_only")
                self.assertEqual(by_remote["create_note"]["risk_level"], "write")

                # 4) `mcp_test_server` IPC command (both by server_id and raw config dict)
                test_reply = client.test_mcp_server(server_id="notes", timeout=10.0)
                self.assertIsNotNone(test_reply)
                assert test_reply is not None
                self.assertTrue(test_reply["ok"], test_reply)
                self.assertEqual(test_reply["tool_count"], 2)
                self.assertIn("list_notes", test_reply["tools"])

                test_raw = client.test_mcp_server(server=rec, timeout=10.0)
                self.assertIsNotNone(test_raw)
                assert test_raw is not None
                self.assertTrue(test_raw["ok"], test_raw)

                # 5) `mcp_reconnect` IPC command
                rec_reply = client.reconnect_mcp_server(server_id="notes", timeout=10.0)
                self.assertIsNotNone(rec_reply)
                assert rec_reply is not None
                self.assertTrue(rec_reply["ok"], rec_reply)
                self.assertEqual(rec_reply["status"]["state"], "connected")

                # 6) Lock-screen isolation: MCP IPC & sync must refuse while locked
                locked_state["locked"] = True
                locked_st = client.get_mcp_status()
                self.assertIsNotNone(locked_st)
                assert locked_st is not None
                self.assertFalse(locked_st["ok"])
                self.assertEqual(locked_st["error"], "screen_locked")
                self.assertEqual(service._sync_mcp_servers(reason="locked_test"), {})
                locked_state["locked"] = False

                # 7) Removal hot-reload disconnects server & clears MCP tools from agent
                self.assertTrue(mr.remove_mcp_server("notes", notify_daemon=False))
                client.reload_settings({"mcp_client_servers": 0})
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    st_after = client.get_mcp_status()
                    if (
                        st_after
                        and st_after.get("ok")
                        and st_after.get("tool_count") == 0
                        and not st_after.get("servers")
                        and "mcp__notes__list_notes" not in fake_agent._tool_map
                    ):
                        break
                    time.sleep(0.1)
                st_final = client.get_mcp_status()
                assert st_final is not None
                self.assertEqual(st_final["tool_count"], 0)
                self.assertNotIn("mcp__notes__list_notes", fake_agent._tool_map)
            finally:
                service.stop()

        # Verify MCPClientManager was cleanly shut down by `daemon.stop()`
        self.assertTrue(mgr._shutting_down)


if __name__ == "__main__":
    unittest.main()
