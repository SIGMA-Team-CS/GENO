"""Phase 2 integration & unit tests for GENO's MCP Client transports, OAuth & manager.

Exercises REAL official MCP Python SDK servers over BOTH:
- `stdio` transport (live child process running `mcp.server.MCPServer`)
- Streamable HTTP transport (live `uvicorn` + `MCPServer.streamable_http_app()` with Bearer auth)

Also verifies:
- Multi-server concurrent sync & per-server fault isolation
- Secret env injection + secret redaction in tool outputs
- Clean child process termination on disconnect & manager shutdown
- OAuth 2.0 PKCE `KeyringTokenStorage`, `LoopbackOAuthCallbackServer`, and non-interactive guard
"""

from __future__ import annotations

import asyncio
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import mcp_registry as mr
import secrets_store
import uvicorn
from mcp import types as mcp_types
from mcp.server import MCPServer
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from mcp_client import (
    AuthType,
    ConnectionState,
    KeyringTokenStorage,
    LoopbackOAuthCallbackServer,
    MCPClientManager,
    MCPCredentialStore,
    MCPServerConfig,
    OAuthInteractionRequiredError,
    TransportType,
    build_oauth_provider,
    make_qualified_tool_name,
    reset_mcp_client_manager,
)


STDIO_TEST_SERVER_CODE = r"""
import os
from mcp import types
from mcp.server import MCPServer

server = MCPServer("geno-test-stdio")

@server.tool(
    description="Add two integers",
    annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
)
def add(a: int, b: int) -> int:
    return a + b

@server.tool(
    description="Echo injected env secret and PID for testing",
    annotations=types.ToolAnnotations(readOnlyHint=True),
)
def inspect_runtime() -> str:
    sec = os.environ.get("TEST_MCP_SECRET", "")
    tag = os.environ.get("TEST_PUBLIC_TAG", "")
    return f"pid={os.getpid()} tag={tag} secret={sec}"

@server.tool(
    description="Send a message to a channel",
    annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
)
def send_message(channel: str, text: str) -> str:
    return f"sent to #{channel}: {text}"

if __name__ == "__main__":
    server.run(transport="stdio")
"""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _BearerProtectedASGI:
    """Minimal ASGI middleware enforcing Bearer auth on a real Streamable HTTP MCP server."""

    def __init__(self, app: Any, required_token: str) -> None:
        self.app = app
        self.required_token = required_token

    async def __call__(self, scope: Dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
            auth = headers.get("authorization", "")
            if auth != f"Bearer {self.required_token}":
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


class _LocalStreamableHTTPServer:
    """Runs a real official MCP SDK Streamable HTTP server on an ephemeral localhost port."""

    def __init__(self, required_token: str) -> None:
        self.required_token = required_token
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        mcp_srv = MCPServer("geno-test-http")

        @mcp_srv.tool(
            description="Fetch a GitHub issue by ID",
            annotations=mcp_types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )
        def get_issue(issue_id: int) -> str:
            return f"Issue #{issue_id}: Integrate MCP Client"

        @mcp_srv.tool(
            description="Create a new GitHub issue",
            annotations=mcp_types.ToolAnnotations(readOnlyHint=False, destructiveHint=False),
        )
        def create_issue(title: str, body: str = "") -> str:
            return f"Created issue: {title} ({len(body)} chars)"

        raw_app = mcp_srv.streamable_http_app(streamable_http_path="/mcp", stateless_http=True)
        protected_app = _BearerProtectedASGI(raw_app, self.required_token)

        uv_config = uvicorn.Config(
            protected_app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            lifespan="on",
        )
        self._server = uvicorn.Server(uv_config)
        self._thread = threading.Thread(target=self._server.run, name="test-mcp-http", daemon=True)
        self._thread.start()

        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if self._server.started:
                break
            time.sleep(0.05)
        if not self._server.started:
            raise RuntimeError("Local test Streamable HTTP MCP server failed to start.")
        return self.url

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=4.0)


class _InMemoryKeyring:
    def __init__(self) -> None:
        self.api_keys: Dict[str, str] = {}
        self.bundles: Dict[str, Dict[str, Any]] = {}
        self._patches = []

    def __enter__(self) -> "_InMemoryKeyring":
        self._patches = [
            patch.object(secrets_store, "is_keyring_available", return_value=True),
            patch.object(
                secrets_store,
                "get_mcp_client_secret",
                side_effect=lambda sid: self.api_keys.get(sid.strip().lower(), ""),
            ),
            patch.object(
                secrets_store,
                "set_mcp_client_secret",
                side_effect=lambda sid, sec: (
                    self.api_keys.__setitem__(sid.strip().lower(), sec.strip())
                    if sec.strip()
                    else self.api_keys.pop(sid.strip().lower(), None)
                ) or True,
            ),
            patch.object(
                secrets_store,
                "get_mcp_client_secret_bundle",
                side_effect=lambda sid: dict(self.bundles.get(sid.strip().lower(), {})),
            ),
            patch.object(
                secrets_store,
                "set_mcp_client_secret_bundle",
                side_effect=lambda sid, b: (
                    self.bundles.__setitem__(sid.strip().lower(), dict(b))
                    if b
                    else self.bundles.pop(sid.strip().lower(), None)
                ) or True,
            ),
            patch.object(
                secrets_store,
                "delete_mcp_client_secret_bundle",
                side_effect=lambda sid: self.bundles.pop(sid.strip().lower(), None),
            ),
            patch.object(
                secrets_store,
                "delete_mcp_client_secret",
                side_effect=lambda sid: (
                    self.api_keys.pop(sid.strip().lower(), None),
                    self.bundles.pop(sid.strip().lower(), None),
                ),
            ),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *args: Any) -> None:
        for p in reversed(self._patches):
            p.stop()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class TestPhase2TransportsAndManager(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.stdio_script = Path(cls._tmpdir.name) / "stdio_mcp_server.py"
        cls.stdio_script.write_text(STDIO_TEST_SERVER_CODE, encoding="utf-8")

        cls.http_token = "geno_test_bearer_tok_9988776655"
        cls.http_server = _LocalStreamableHTTPServer(required_token=cls.http_token)
        cls.http_url = cls.http_server.start()

    @classmethod
    def tearDownClass(cls) -> None:
        reset_mcp_client_manager()
        cls.http_server.stop()
        cls._tmpdir.cleanup()

    def test_stdio_lifecycle_tool_discovery_execution_redaction_and_teardown(self) -> None:
        creds = MCPCredentialStore()
        mgr = MCPClientManager(credential_store=creds)
        try:
            with _InMemoryKeyring():
                secret_val = "xoxb-super-secret-token-777777"
                creds.set_secret_env("stdio-demo", {"TEST_MCP_SECRET": secret_val})

                cfg = MCPServerConfig(
                    id="stdio-demo",
                    name="Stdio Demo",
                    transport=TransportType.STDIO,
                    command=sys.executable,
                    args=[str(self.stdio_script)],
                    env={"TEST_PUBLIC_TAG": "geno-v1"},
                    secret_env_keys=["TEST_MCP_SECRET"],
                    connect_timeout=10.0,
                    call_timeout=10.0,
                )

                # Isolated SDK connection test
                ok_probe, probe_msg, probe_tools = mgr.test_server_connection(cfg, timeout=10.0)
                self.assertTrue(ok_probe, probe_msg)
                self.assertEqual(len(probe_tools), 3)
                self.assertIn("3 tools", probe_msg)

                # Persistent connection via manager
                status = mgr.connect_server(cfg)
                self.assertEqual(status.state, ConnectionState.CONNECTED, status.last_error)
                self.assertEqual(status.tool_count, 3)
                self.assertTrue(bool(status.protocol_version))

                tools = mgr.list_server_tools("stdio-demo")
                by_remote = {t.remote_name: t for t in tools}
                self.assertEqual(set(by_remote.keys()), {"add", "inspect_runtime", "send_message"})
                self.assertIs(by_remote["add"].annotations.read_only_hint, True)
                self.assertIs(by_remote["send_message"].annotations.destructive_hint, True)
                self.assertEqual(
                    by_remote["add"].qualified_name,
                    make_qualified_tool_name("stdio-demo", "add"),
                )

                # Ping health check
                self.assertTrue(mgr.ping_server("stdio-demo"))

                # Tool execution
                res_add = mgr.call_tool("stdio-demo", "add", {"a": 17, "b": 25})
                self.assertFalse(res_add.is_error)
                self.assertEqual(res_add.text.strip(), "42")
                self.assertGreater(res_add.duration_ms, 0.0)

                # Qualified tool execution + verify secret env injected AND scrubbed from output!
                res_env = mgr.call_qualified_tool(by_remote["inspect_runtime"].qualified_name)
                self.assertFalse(res_env.is_error)
                self.assertIn("tag=geno-v1", res_env.text)
                self.assertNotIn(secret_val, res_env.text)
                self.assertIn("[REDACTED]", res_env.text)

                # Capture child PID and verify clean termination on disconnect
                child_pid = int(res_env.text.split("pid=")[1].split()[0])
                self.assertTrue(_pid_alive(child_pid))

                mgr.disconnect_server("stdio-demo")
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and _pid_alive(child_pid):
                    time.sleep(0.05)
                self.assertFalse(_pid_alive(child_pid), f"Child stdio PID {child_pid} leaked after disconnect!")
        finally:
            mgr.shutdown()

    def test_streamable_http_auth_enforcement_discovery_and_execution(self) -> None:
        creds = MCPCredentialStore()
        mgr = MCPClientManager(credential_store=creds)
        try:
            with _InMemoryKeyring():
                cfg = MCPServerConfig(
                    id="gh-http",
                    name="GitHub Local",
                    transport=TransportType.STREAMABLE_HTTP,
                    url=self.http_url,
                    auth_type=AuthType.API_KEY,
                    connect_timeout=8.0,
                    call_timeout=8.0,
                )

                # 1. Missing token -> must fail cleanly with unwrapped 401 message
                bad_status = mgr.connect_server(cfg)
                self.assertEqual(bad_status.state, ConnectionState.ERROR)
                self.assertTrue(bool(bad_status.last_error))
                self.assertNotIn("TaskGroup", bad_status.last_error)

                # 2. Store valid Bearer token in Keyring -> connects cleanly!
                creds.set_api_key("gh-http", self.http_token)
                good_status = mgr.connect_server(cfg, force_reconnect=True)
                self.assertEqual(good_status.state, ConnectionState.CONNECTED, good_status.last_error)
                self.assertEqual(good_status.tool_count, 2)

                tools = mgr.list_server_tools("gh-http")
                self.assertEqual({t.remote_name for t in tools}, {"get_issue", "create_issue"})

                res = mgr.call_tool("gh-http", "get_issue", {"issue_id": 42})
                self.assertFalse(res.is_error)
                self.assertIn("Issue #42", res.text)

                # 3. Registry facade test_mcp_server_connection uses real SDK handshake
                ok_reg, msg_reg = mr.test_mcp_server_connection(cfg, timeout=8.0)
                self.assertTrue(ok_reg, msg_reg)
                self.assertIn("2 tools", msg_reg)

                # 4. Reconnect works cleanly
                rec_status = mgr.reconnect_server("gh-http")
                self.assertEqual(rec_status.state, ConnectionState.CONNECTED, rec_status.last_error)
                res2 = mgr.call_tool("gh-http", "create_issue", {"title": "Phase 2 Done", "body": "All green"})
                self.assertFalse(res2.is_error)
                self.assertIn("Created issue: Phase 2 Done", res2.text)
        finally:
            mgr.shutdown()

    def test_multi_server_concurrent_sync_and_fault_isolation(self) -> None:
        creds = MCPCredentialStore()
        mgr = MCPClientManager(credential_store=creds)
        try:
            with _InMemoryKeyring():
                creds.set_api_key("http-ok", self.http_token)
                dead_port = _find_free_port()

                cfg_stdio = MCPServerConfig(
                    id="stdio-ok",
                    name="Stdio OK",
                    transport=TransportType.STDIO,
                    command=sys.executable,
                    args=[str(self.stdio_script)],
                )
                cfg_http = MCPServerConfig(
                    id="http-ok",
                    name="HTTP OK",
                    transport=TransportType.STREAMABLE_HTTP,
                    url=self.http_url,
                    auth_type=AuthType.API_KEY,
                )
                cfg_broken = MCPServerConfig(
                    id="http-broken",
                    name="Broken Server",
                    transport=TransportType.STREAMABLE_HTTP,
                    url=f"http://127.0.0.1:{dead_port}/mcp",
                    auth_type=AuthType.NONE,
                    connect_timeout=2.0,
                )
                cfg_disabled = MCPServerConfig(
                    id="stdio-disabled",
                    name="Disabled Server",
                    transport=TransportType.STDIO,
                    command=sys.executable,
                    args=[str(self.stdio_script)],
                    enabled=False,
                )

                statuses = mgr.sync_configs([cfg_stdio, cfg_http, cfg_broken, cfg_disabled])
                self.assertEqual(statuses["stdio-ok"].state, ConnectionState.CONNECTED)
                self.assertEqual(statuses["http-ok"].state, ConnectionState.CONNECTED)
                self.assertEqual(statuses["http-broken"].state, ConnectionState.ERROR)
                self.assertEqual(statuses["stdio-disabled"].state, ConnectionState.DISABLED)

                all_tools = mgr.list_all_tools()
                self.assertEqual(len(all_tools), 5)

                # Re-sync removing `http-ok` -> only `stdio-ok` tools remain
                statuses2 = mgr.sync_configs([cfg_stdio])
                self.assertEqual(set(statuses2.keys()), {"stdio-ok"})
                self.assertEqual(len(mgr.list_all_tools()), 3)
        finally:
            mgr.shutdown()


class TestPhase2OAuthPKCE(unittest.TestCase):
    def test_keyring_token_storage_roundtrip(self) -> None:
        creds = MCPCredentialStore()
        storage = KeyringTokenStorage("figma", creds)

        async def _exercise() -> None:
            self.assertIsNone(await storage.get_tokens())
            self.assertIsNone(await storage.get_client_info())

            tok = OAuthToken(
                access_token="fig_acc_123456",
                token_type="Bearer",
                expires_in=3600,
                refresh_token="fig_ref_654321",
                scope="files:read",
            )
            await storage.set_tokens(tok)
            loaded_tok = await storage.get_tokens()
            self.assertIsNotNone(loaded_tok)
            assert loaded_tok is not None
            self.assertEqual(loaded_tok.access_token, "fig_acc_123456")
            self.assertEqual(loaded_tok.refresh_token, "fig_ref_654321")

            client_info = OAuthClientInformationFull(
                client_id="geno_client_1",
                client_secret="geno_secret_1",
                redirect_uris=["http://127.0.0.1:8765/oauth/callback"],  # type: ignore[list-item]
            )
            await storage.set_client_info(client_info)
            loaded_ci = await storage.get_client_info()
            self.assertIsNotNone(loaded_ci)
            assert loaded_ci is not None
            self.assertEqual(loaded_ci.client_id, "geno_client_1")
            self.assertEqual(loaded_ci.client_secret, "geno_secret_1")

        with _InMemoryKeyring():
            asyncio.run(_exercise())

    def test_loopback_callback_server_and_non_interactive_guard(self) -> None:
        cb = LoopbackOAuthCallbackServer()
        uri = cb.start()
        try:
            self.assertTrue(uri.startswith("http://127.0.0.1:"))
            self.assertTrue(uri.endswith("/oauth/callback"))

            def _simulate_browser_redirect() -> None:
                time.sleep(0.05)
                with urllib.request.urlopen(
                    f"{uri}?code=pkce_code_999&state=csrf_abc&iss=https://auth.example"
                ) as resp:
                    self.assertEqual(resp.status, 200)

            t = threading.Thread(target=_simulate_browser_redirect, daemon=True)
            t.start()
            result = asyncio.run(cb.wait_for_code(timeout=5.0))
            t.join(timeout=2.0)

            self.assertEqual(result.code, "pkce_code_999")
            self.assertEqual(result.state, "csrf_abc")
            self.assertEqual(result.iss, "https://auth.example")
        finally:
            cb.stop()

        # Non-interactive OAuth provider must raise cleanly instead of hanging headless daemon
        cfg = MCPServerConfig(
            id="notion",
            name="Notion",
            transport=TransportType.STREAMABLE_HTTP,
            url="https://mcp.notion.com/mcp",
            auth_type=AuthType.OAUTH,
        )
        provider = build_oauth_provider(cfg, interactive=False)
        self.assertEqual(provider.context.client_metadata.token_endpoint_auth_method, "none")
        redirect_fn = getattr(provider, "redirect_handler", None) or provider.context.redirect_handler
        with self.assertRaises(OAuthInteractionRequiredError):
            asyncio.run(redirect_fn("https://auth.notion.so/authorize"))

    def test_client_secret_basic_omits_client_id_from_token_body(self) -> None:
        """RFC 6749 §2.3: client_secret_basic must not send client_id in both Basic header and form body."""
        import base64
        import urllib.parse

        cfg = MCPServerConfig(
            id="notion",
            name="Notion",
            transport=TransportType.STREAMABLE_HTTP,
            url="https://mcp.notion.com/mcp",
            auth_type=AuthType.OAUTH,
        )
        cb = LoopbackOAuthCallbackServer()
        cb.start()
        try:
            provider = build_oauth_provider(cfg, interactive=True, callback_server=cb)
            provider.context.client_info = OAuthClientInformationFull(
                client_id="cid_notion_123",
                client_secret="csec_notion_456",
                token_endpoint_auth_method="client_secret_basic",
                redirect_uris=[cb.redirect_uri],  # type: ignore[list-item]
            )
            provider.context.current_tokens = OAuthToken(
                access_token="old_tok",
                refresh_token="ref_tok_789",
            )

            async def _build_requests():
                exch = await provider._exchange_token_authorization_code("code_abc", "verifier_xyz_" + "a" * 35)
                refr = await provider._refresh_token()
                return exch, refr

            exch_req, refr_req = asyncio.run(_build_requests())
            expected_basic = base64.b64encode(b"cid_notion_123:csec_notion_456").decode()
            for req in (exch_req, refr_req):
                self.assertEqual(req.headers.get("Authorization"), f"Basic {expected_basic}")
                form = urllib.parse.parse_qs(req.content.decode("utf-8"))
                self.assertNotIn("client_id", form)
                self.assertNotIn("client_secret", form)

            # Verify client_secret_post still puts client_id & client_secret in body without Basic header
            provider.context.client_info.token_endpoint_auth_method = "client_secret_post"
            exch_post, _ = asyncio.run(_build_requests())
            self.assertNotIn("Authorization", exch_post.headers)
            post_form = urllib.parse.parse_qs(exch_post.content.decode("utf-8"))
            self.assertEqual(post_form.get("client_id"), ["cid_notion_123"])
            self.assertEqual(post_form.get("client_secret"), ["csec_notion_456"])
        finally:
            cb.stop()

    def test_metadata_adapts_auth_method_when_server_disallows_none(self) -> None:
        from mcp.shared.auth import OAuthMetadata

        cfg = MCPServerConfig(
            id="strict-as",
            name="Strict AS",
            transport=TransportType.STREAMABLE_HTTP,
            url="https://mcp.strict.example/mcp",
            auth_type=AuthType.OAUTH,
        )
        provider = build_oauth_provider(cfg, interactive=False)
        self.assertEqual(provider.context.client_metadata.token_endpoint_auth_method, "none")

        provider.context.oauth_metadata = OAuthMetadata(
            issuer="https://mcp.strict.example",  # type: ignore[arg-type]
            authorization_endpoint="https://mcp.strict.example/authorize",  # type: ignore[arg-type]
            token_endpoint="https://mcp.strict.example/token",  # type: ignore[arg-type]
            token_endpoint_auth_methods_supported=["client_secret_basic"],
        )
        self.assertEqual(
            provider.context.client_metadata.token_endpoint_auth_method,
            "client_secret_basic",
        )

    def test_strict_rfc6749_token_exchange_and_non_interactive_no_dcr(self) -> None:
        """End-to-end check against a strict Notion-like OAuth server rejecting multi-auth token requests."""
        import json
        import urllib.parse

        import httpx2

        cfg = MCPServerConfig(
            id="notion-e2e",
            name="Notion E2E",
            transport=TransportType.STREAMABLE_HTTP,
            url="https://mcp.notion.example/mcp",
            auth_type=AuthType.OAUTH,
        )
        register_calls: list[dict[str, Any]] = []
        token_calls: list[tuple[str | None, dict[str, list[str]]]] = []
        server_issued_token = "notion_access_tok_ok"

        def _mock_handler(request: httpx2.Request) -> httpx2.Response:
            path = request.url.path
            if path == "/.well-known/oauth-protected-resource":
                return httpx2.Response(
                    200,
                    json={
                        "resource": "https://mcp.notion.example",
                        "authorization_servers": ["https://mcp.notion.example"],
                        "scopes_supported": ["default"],
                    },
                )
            if path == "/.well-known/oauth-authorization-server":
                return httpx2.Response(
                    200,
                    json={
                        "issuer": "https://mcp.notion.example",
                        "authorization_endpoint": "https://mcp.notion.example/authorize",
                        "token_endpoint": "https://mcp.notion.example/token",
                        "registration_endpoint": "https://mcp.notion.example/register",
                        "response_types_supported": ["code"],
                        "grant_types_supported": ["authorization_code", "refresh_token"],
                        "token_endpoint_auth_methods_supported": ["client_secret_basic", "none"],
                    },
                )
            if path == "/register":
                payload = json.loads(request.content.decode("utf-8"))
                register_calls.append(payload)
                # Simulate a server that substitutes client_secret_basic + issues a secret (RFC 7591 §3.2.1)
                return httpx2.Response(
                    201,
                    json={
                        "client_id": "dyn_cid_1",
                        "client_secret": "dyn_csec_1",
                        "token_endpoint_auth_method": "client_secret_basic",
                        "redirect_uris": payload["redirect_uris"],
                    },
                )
            if path == "/token":
                auth_hdr = request.headers.get("Authorization")
                form = urllib.parse.parse_qs(request.content.decode("utf-8"))
                token_calls.append((auth_hdr, form))
                # Strict RFC 6749 §2.3 check (mirrors Notion MCP server behavior)
                if auth_hdr and auth_hdr.startswith("Basic ") and ("client_id" in form or "client_secret" in form):
                    return httpx2.Response(
                        400,
                        json={
                            "error": "invalid_request",
                            "error_description": "Client must not use multiple authentication methods",
                        },
                    )
                return httpx2.Response(
                    200,
                    json={
                        "access_token": server_issued_token,
                        "token_type": "Bearer",
                        "expires_in": 3600,
                        "refresh_token": "notion_refresh_ok",
                    },
                )
            if path == "/mcp":
                if request.headers.get("Authorization") == f"Bearer {server_issued_token}":
                    return httpx2.Response(200, json={"ok": True})
                return httpx2.Response(401, json={"error": "unauthorized"})
            return httpx2.Response(404)

        with _InMemoryKeyring():
            creds = MCPCredentialStore()

            # 1) Non-interactive 401 must raise OAuthInteractionRequiredError WITHOUT hitting /register
            async def _run_non_interactive() -> None:
                provider = build_oauth_provider(cfg, creds, interactive=False)
                async with httpx2.AsyncClient(transport=httpx2.MockTransport(_mock_handler), auth=provider) as client:
                    await client.post(cfg.url, json={"jsonrpc": "2.0", "method": "ping", "id": 1})

            with self.assertRaises(OAuthInteractionRequiredError):
                asyncio.run(_run_non_interactive())
            self.assertEqual(register_calls, [])
            self.assertIsNone(creds.get_oauth_client_info(cfg.id))

            # Seed a legacy stale `:0` client registration (no tokens) to verify interactive mode discards it
            creds.set_oauth_client_info(
                cfg.id,
                {
                    "client_id": "stale_port0_cid",
                    "client_secret": "stale_secret",
                    "token_endpoint_auth_method": "client_secret_basic",
                    "redirect_uris": ["http://127.0.0.1:0/oauth/callback"],
                },
            )

            # 2) Interactive OAuth flow completes cleanly even when server assigns client_secret_basic
            cb = LoopbackOAuthCallbackServer()
            cb_uri = cb.start()
            try:
                def _auto_approve(auth_url: str) -> None:
                    qs = urllib.parse.parse_qs(urllib.parse.urlparse(auth_url).query)
                    state = qs["state"][0]
                    redirect_uri = qs["redirect_uri"][0]
                    threading.Thread(
                        target=lambda: urllib.request.urlopen(
                            f"{redirect_uri}?code=auth_code_ok&state={urllib.parse.quote(state)}"
                        ).read(),
                        daemon=True,
                    ).start()

                async def _run_interactive() -> int:
                    provider = build_oauth_provider(
                        cfg,
                        creds,
                        interactive=True,
                        callback_server=cb,
                        on_authorize_url=_auto_approve,
                        callback_timeout=5.0,
                    )
                    async with httpx2.AsyncClient(
                        transport=httpx2.MockTransport(_mock_handler), auth=provider
                    ) as client:
                        resp = await client.post(cfg.url, json={"jsonrpc": "2.0", "method": "ping", "id": 2})
                        return resp.status_code

                status = asyncio.run(_run_interactive())
                self.assertEqual(status, 200)
                self.assertEqual(len(register_calls), 1)
                self.assertEqual(register_calls[0]["redirect_uris"], [cb_uri])
                self.assertEqual(register_calls[0]["token_endpoint_auth_method"], "none")
                self.assertEqual(len(token_calls), 1)
                auth_hdr, form = token_calls[0]
                self.assertIsNotNone(auth_hdr)
                assert auth_hdr is not None
                self.assertTrue(auth_hdr.startswith("Basic "))
                self.assertNotIn("client_id", form)
                self.assertNotIn("client_secret", form)
                stored_tok = creds.get_oauth_tokens(cfg.id)
                self.assertIsNotNone(stored_tok)
                assert stored_tok is not None
                self.assertEqual(stored_tok.get("access_token"), server_issued_token)
            finally:
                cb.stop()


if __name__ == "__main__":
    unittest.main()
