"""Phase 1 unit tests for GENO's MCP Client foundation.

Covers:
- Official `mcp` Python SDK availability & non-shadowing package layout (`mcp_client`)
- `MCPServerConfig` validation & normalization (`streamable_http` and `stdio`)
- `MCPCredentialStore` & `secrets_store` OS Keyring isolation + secret redaction
- `MCPConfigStore` SQLite persistence, zero plaintext secret leakage, import/export
- `UserPreferenceManager` reservation of `mcp_client_servers`
- `mcp_registry` backwards compatibility
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest.mock import patch

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import mcp_registry as mr
import secrets_store
from database.db_manager import DatabaseManager
from database.user_preference import SYSTEM_PREFERENCE_KEYS, UserPreferenceManager
from mcp_client import (
    AuthType,
    MCPConfigStore,
    MCPCredentialStore,
    MCPServerConfig,
    MCPToolAnnotations,
    PermissionMode,
    TransportType,
    derive_mcp_name,
    is_sensitive_key_name,
    is_valid_mcp_url,
    redact_secrets,
    sanitize_identifier,
    validate_stdio_command,
)


class _InMemoryKeyringPatches:
    """Context manager patching `secrets_store` MCP functions with in-memory dicts."""

    def __init__(self) -> None:
        self.api_keys: Dict[str, str] = {}
        self.bundles: Dict[str, Dict[str, Any]] = {}
        self._patches = []

    def __enter__(self) -> "_InMemoryKeyringPatches":
        def _get_key(sid: str) -> str:
            return self.api_keys.get(sid.strip().lower(), "")

        def _set_key(sid: str, secret: str) -> bool:
            k = sid.strip().lower()
            clean = (secret or "").strip()
            if clean:
                self.api_keys[k] = clean
            else:
                self.api_keys.pop(k, None)
            return True

        def _get_bundle(sid: str) -> Dict[str, Any]:
            return dict(self.bundles.get(sid.strip().lower(), {}))

        def _set_bundle(sid: str, bundle: Dict[str, Any]) -> bool:
            k = sid.strip().lower()
            if bundle:
                self.bundles[k] = dict(bundle)
            else:
                self.bundles.pop(k, None)
            return True

        def _del_bundle(sid: str) -> None:
            self.bundles.pop(sid.strip().lower(), None)

        def _del_all(sid: str) -> None:
            k = sid.strip().lower()
            self.api_keys.pop(k, None)
            self.bundles.pop(k, None)

        self._patches = [
            patch.object(secrets_store, "is_keyring_available", return_value=True),
            patch.object(secrets_store, "get_mcp_client_secret", side_effect=_get_key),
            patch.object(secrets_store, "set_mcp_client_secret", side_effect=_set_key),
            patch.object(secrets_store, "get_mcp_client_secret_bundle", side_effect=_get_bundle),
            patch.object(secrets_store, "set_mcp_client_secret_bundle", side_effect=_set_bundle),
            patch.object(secrets_store, "delete_mcp_client_secret_bundle", side_effect=_del_bundle),
            patch.object(secrets_store, "delete_mcp_client_secret", side_effect=_del_all),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *args: Any) -> None:
        for p in reversed(self._patches):
            p.stop()


class TestPhase1SDKAndModels(unittest.TestCase):
    def test_official_mcp_sdk_importable_and_not_shadowed(self) -> None:
        import mcp
        import mcp.client.auth as mcp_auth
        import mcp.client.session as mcp_session
        import mcp.client.stdio as mcp_stdio
        import mcp.client.streamable_http as mcp_http
        import mcp.types as mcp_types

        self.assertNotIn(str(Path(SRC_DIR)), str(Path(mcp.__file__).resolve()))
        self.assertTrue(hasattr(mcp_session, "ClientSession"))
        self.assertTrue(hasattr(mcp_stdio, "stdio_client"))
        self.assertTrue(hasattr(mcp_stdio, "StdioServerParameters"))
        self.assertTrue(
            hasattr(mcp_http, "streamable_http_client")
            or hasattr(mcp_http, "streamablehttp_client")
        )
        self.assertTrue(hasattr(mcp_auth, "OAuthClientProvider"))
        self.assertTrue(hasattr(mcp_auth, "TokenStorage"))

        sdk_ann = mcp_types.ToolAnnotations(
            title="Send Email",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=True,
        )
        norm_ann = MCPToolAnnotations.from_sdk(sdk_ann)
        self.assertEqual(norm_ann.title, "Send Email")
        self.assertIs(norm_ann.read_only_hint, False)
        self.assertIs(norm_ann.destructive_hint, True)
        self.assertIs(norm_ann.open_world_hint, True)

    def test_http_and_stdio_config_validation(self) -> None:
        self.assertTrue(is_valid_mcp_url("https://mcp.figma.com/mcp"))
        self.assertTrue(is_valid_mcp_url("http://127.0.0.1:8000/mcp"))
        self.assertFalse(is_valid_mcp_url("ftp://example.com/mcp"))
        self.assertFalse(is_valid_mcp_url("not-a-url"))

        self.assertTrue(validate_stdio_command("npx"))
        self.assertTrue(validate_stdio_command("/usr/bin/python3"))
        self.assertFalse(validate_stdio_command(""))
        self.assertFalse(validate_stdio_command("python\nrm -rf /"))
        self.assertFalse(validate_stdio_command("python\x00evil"))

        http_cfg = MCPServerConfig(
            id="github",
            name="GitHub",
            transport=TransportType.STREAMABLE_HTTP,
            url="https://api.githubcopilot.com/mcp/",
            auth_type=AuthType.OAUTH,
            permission_mode=PermissionMode.ASK_WRITE,
            allowed_tools=["list_*", "get_*"],
            denied_tools=["delete_repo"],
        )
        self.assertEqual(http_cfg.transport, TransportType.STREAMABLE_HTTP)
        self.assertEqual(http_cfg.effective_prefix(), "github")
        self.assertEqual(http_cfg.display_endpoint(), "https://api.githubcopilot.com/mcp/")

        stdio_cfg = MCPServerConfig(
            id="local-slack",
            name="",
            transport="stdio",
            command="npx",
            args="-y @modelcontextprotocol/server-slack",
            env={"SLACK_LOG_LEVEL": "info"},
            secret_env_keys=["SLACK_BOT_TOKEN"],
        )
        self.assertEqual(stdio_cfg.transport, TransportType.STDIO)
        self.assertEqual(stdio_cfg.name, "npx")
        self.assertEqual(stdio_cfg.args, ["-y", "@modelcontextprotocol/server-slack"])
        self.assertEqual(stdio_cfg.display_endpoint(), "stdio://npx -y @modelcontextprotocol/server-slack")

        # Auto-infer transport from raw dicts
        inferred_stdio = MCPServerConfig.from_raw({"id": "fs", "command": "python3", "args": ["srv.py"]})
        self.assertIsNotNone(inferred_stdio)
        assert inferred_stdio is not None
        self.assertEqual(inferred_stdio.transport, TransportType.STDIO)

        inferred_http = MCPServerConfig.from_raw({"id": "fig", "url": "https://mcp.figma.com/mcp"})
        self.assertIsNotNone(inferred_http)
        assert inferred_http is not None
        self.assertEqual(inferred_http.transport, TransportType.STREAMABLE_HTTP)

        # Invalid configs rejected cleanly
        self.assertIsNone(MCPServerConfig.from_raw({"id": "bad", "url": "ftp://nope"}))
        self.assertIsNone(MCPServerConfig.from_raw({"id": "bad2", "transport": "stdio", "command": ""}))

        self.assertEqual(derive_mcp_name("", "https://mcp.notion.com/mcp"), "mcp.notion.com")
        self.assertEqual(sanitize_identifier("My Cool Server!"), "My_Cool_Server")


class TestPhase1CredentialsAndRedaction(unittest.TestCase):
    def test_credential_store_isolation_and_materialization(self) -> None:
        creds = MCPCredentialStore()
        with _InMemoryKeyringPatches() as kr:
            self.assertTrue(creds.set_api_key("github", "ghp_1234567890abcdefghij12345"))
            self.assertTrue(creds.set_secret_headers("github", {"X-Custom-Secret": "hdr_sec_999"}))
            self.assertTrue(creds.set_secret_env("github", {"GITHUB_PERSONAL_ACCESS_TOKEN": "ghp_env_secret_value"}))
            self.assertTrue(
                creds.set_oauth_tokens(
                    "figma",
                    {"access_token": "fig_oauth_access_123456", "refresh_token": "fig_refresh_789", "token_type": "Bearer"},
                )
            )
            self.assertTrue(creds.set_oauth_client_info("figma", {"client_id": "cid_1", "client_secret": "csec_987654"}))

            self.assertTrue(creds.has_any_secret("github"))
            self.assertTrue(creds.has_any_secret("figma"))

            gh_cfg = MCPServerConfig(
                id="github",
                url="https://api.githubcopilot.com/mcp/",
                auth_type=AuthType.API_KEY,
                headers={"X-Client": "GENO"},
                env={"GITHUB_HOST": "github.com"},
            )
            hdrs = creds.build_auth_headers(gh_cfg)
            self.assertEqual(hdrs["X-Client"], "GENO")
            self.assertEqual(hdrs["X-Custom-Secret"], "hdr_sec_999")
            self.assertEqual(hdrs["Authorization"], "Bearer ghp_1234567890abcdefghij12345")

            env = creds.build_stdio_env(gh_cfg)
            self.assertEqual(env["GITHUB_HOST"], "github.com")
            self.assertEqual(env["GITHUB_PERSONAL_ACCESS_TOKEN"], "ghp_env_secret_value")

            fig_cfg = MCPServerConfig(id="figma", url="https://mcp.figma.com/mcp", auth_type=AuthType.OAUTH)
            fig_hdrs = creds.build_auth_headers(fig_cfg)
            self.assertEqual(fig_hdrs["Authorization"], "Bearer fig_oauth_access_123456")

            # Redaction scrubs explicit & pattern-matched secrets
            leaked = (
                "Failed calling Authorization: Bearer fig_oauth_access_123456 "
                "with key ghp_1234567890abcdefghij12345 and hdr_sec_999 and xoxb-1234567890-abcdef"
            )
            scrubbed = redact_secrets(leaked, creds.collect_secret_values("github") + creds.collect_secret_values("figma"))
            self.assertNotIn("fig_oauth_access_123456", scrubbed)
            self.assertNotIn("ghp_1234567890abcdefghij12345", scrubbed)
            self.assertNotIn("hdr_sec_999", scrubbed)
            self.assertNotIn("xoxb-1234567890-abcdef", scrubbed)
            self.assertIn("[REDACTED]", scrubbed)

            # Deleting credentials clears BOTH api_key and bundle
            creds.delete_credentials("github")
            self.assertFalse(creds.has_any_secret("github"))
            self.assertNotIn("github", kr.api_keys)
            self.assertNotIn("github", kr.bundles)

        self.assertTrue(is_sensitive_key_name("GITHUB_PERSONAL_ACCESS_TOKEN"))
        self.assertTrue(is_sensitive_key_name("Authorization"))
        self.assertTrue(is_sensitive_key_name("X-API-Key"))
        self.assertFalse(is_sensitive_key_name("X-Client-Name"))
        self.assertFalse(is_sensitive_key_name("SLACK_LOG_LEVEL"))


class TestPhase1ConfigStoreAndRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._prev_db = DatabaseManager.get_db_path()
        self._was_conn = DatabaseManager.is_connected()
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = Path(self._tmpdir.name) / "test_phase1_mcp.db"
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

    def test_mcp_client_servers_is_reserved_system_preference(self) -> None:
        self.assertIn("mcp_client_servers", SYSTEM_PREFERENCE_KEYS)
        with self.assertRaises(PermissionError):
            UserPreferenceManager.create_preference("mcp_client_servers", "[]")
        UserPreferenceManager.set_preference("mcp_client_servers", "[]", allow_system=True)
        with self.assertRaises(PermissionError):
            UserPreferenceManager.delete_preference("mcp_client_servers")

    def test_store_crud_stdio_and_http_zero_plaintext_secrets(self) -> None:
        store = MCPConfigStore()
        with _InMemoryKeyringPatches() as kr:
            ok, cfg_http, err = store.upsert_server(
                name="GitHub",
                server_id="github",
                transport="streamable_http",
                url="https://api.githubcopilot.com/mcp/",
                auth_type="api_key",
                api_key="ghp_super_secret_token_999999",
                headers={"X-Client": "GENO", "X-API-Key": "leak_attempt_header_123"},
                permission_mode="ask_write",
                denied_tools=["delete_repository"],
                notify_daemon=False,
            )
            self.assertTrue(ok, err)
            assert cfg_http is not None
            self.assertTrue(cfg_http.has_secret)
            self.assertEqual(cfg_http.headers, {"X-Client": "GENO"})
            self.assertEqual(kr.api_keys.get("github"), "ghp_super_secret_token_999999")
            self.assertEqual(kr.bundles["github"]["headers"].get("X-API-Key"), "leak_attempt_header_123")

            ok2, cfg_stdio, err2 = store.upsert_server(
                name="Slack Local",
                server_id="slack-local",
                transport="stdio",
                command="npx",
                args=["-y", "@modelcontextprotocol/server-slack"],
                env={"NODE_ENV": "production", "SLACK_BOT_TOKEN": "xoxb-secret-99999"},
                permission_mode="ask",
                notify_daemon=False,
            )
            self.assertTrue(ok2, err2)
            assert cfg_stdio is not None
            self.assertEqual(cfg_stdio.transport, TransportType.STDIO)
            self.assertEqual(cfg_stdio.env, {"NODE_ENV": "production"})
            self.assertIn("SLACK_BOT_TOKEN", cfg_stdio.secret_env_keys)
            self.assertEqual(kr.bundles["slack-local"]["env"].get("SLACK_BOT_TOKEN"), "xoxb-secret-99999")

            # Verify raw SQLite value NEVER contains any secret!
            raw_sql = UserPreferenceManager.get_value("mcp_client_servers", "") or ""
            self.assertNotIn("ghp_super_secret_token_999999", raw_sql)
            self.assertNotIn("leak_attempt_header_123", raw_sql)
            self.assertNotIn("xoxb-secret-99999", raw_sql)

            # Reload & verify both configs persisted accurately
            loaded = store.load_configs()
            self.assertEqual([c.id for c in loaded], ["github", "slack-local"])
            self.assertEqual(loaded[0].denied_tools, ["delete_repository"])
            self.assertEqual(loaded[1].command, "npx")

            # Enable / disable toggle
            self.assertTrue(store.set_enabled("slack-local", False, notify_daemon=False))
            disabled = store.get_config("slack-local")
            assert disabled is not None
            self.assertFalse(disabled.enabled)

            # Export JSON must never leak secrets
            exported = store.export_mcp_json()
            exported_str = json.dumps(exported)
            self.assertIn("mcpServers", exported)
            self.assertIn("github", exported["mcpServers"])
            self.assertIn("slack-local", exported["mcpServers"])
            self.assertNotIn("ghp_super_secret_token_999999", exported_str)
            self.assertNotIn("xoxb-secret-99999", exported_str)

            # Remove server purges SQLite AND Keyring
            self.assertTrue(store.remove_server("github", notify_daemon=False))
            self.assertIsNone(store.get_config("github"))
            self.assertNotIn("github", kr.api_keys)
            self.assertNotIn("github", kr.bundles)

    def test_import_standard_mcp_json(self) -> None:
        store = MCPConfigStore()
        sample_json = {
            "mcpServers": {
                "gmail-local": {
                    "command": "npx",
                    "args": ["-y", "@gongrzhe/server-gmail-autoauth-mcp"],
                    "env": {"GMAIL_OAUTH_TOKEN": "tok_gmail_secret_123", "LOG_LEVEL": "warn"},
                },
                "figma-remote": {
                    "url": "https://mcp.figma.com/mcp",
                    "auth_type": "oauth",
                },
                "invalid-entry": {"args": ["missing-cmd-and-url"]},
            }
        }
        with _InMemoryKeyringPatches() as kr:
            count, errs = store.import_mcp_json(sample_json, merge=False, notify_daemon=False)
            self.assertEqual(count, 2)
            self.assertEqual(len(errs), 1)

            gmail = store.get_config("gmail-local")
            figma = store.get_config("figma-remote")
            assert gmail is not None and figma is not None
            self.assertEqual(gmail.transport, TransportType.STDIO)
            self.assertEqual(gmail.env, {"LOG_LEVEL": "warn"})
            self.assertEqual(kr.bundles["gmail-local"]["env"].get("GMAIL_OAUTH_TOKEN"), "tok_gmail_secret_123")
            self.assertEqual(figma.transport, TransportType.STREAMABLE_HTTP)
            self.assertEqual(figma.auth_type, AuthType.OAUTH)

    def test_mcp_registry_backwards_compatibility(self) -> None:
        self.assertEqual(len(mr.MCP_APP_CATALOG), 6)
        for item in mr.MCP_APP_CATALOG:
            for key in ("id", "name", "hint", "url", "auth_type"):
                self.assertIn(key, item)
                self.assertTrue(str(item[key]).strip())

        with _InMemoryKeyringPatches() as kr:
            ok, rec, err = mr.upsert_mcp_server(
                name="Notion",
                url="https://mcp.notion.example/mcp",
                server_id="notion",
                auth_type="api_key",
                api_key="secret_tok_999",
                custom=False,
                notify_daemon=False,
            )
            self.assertTrue(ok, err)
            self.assertEqual(rec["id"], "notion")
            self.assertEqual(kr.api_keys.get("notion"), "secret_tok_999")

            loaded = mr.load_mcp_servers()
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["name"], "Notion")
            self.assertNotIn("secret_tok_999", str(loaded))

            ok_t, msg_t = mr.test_mcp_server_connection(loaded[0])
            self.assertTrue(ok_t, msg_t)

            # Test stdio server via facade (a non-MCP script must fail real SDK handshake)
            ok_s, rec_s, err_s = mr.upsert_mcp_server(
                name="Python Echo",
                server_id="py-echo",
                transport="stdio",
                command=sys.executable,
                args=["-c", "print('not-an-mcp-server')"],
                notify_daemon=False,
            )
            self.assertTrue(ok_s, err_s)
            self.assertEqual(rec_s["transport"], "stdio")
            ok_ts, msg_ts = mr.test_mcp_server_connection(rec_s, timeout=3.0)
            self.assertFalse(ok_ts)
            self.assertTrue(bool(msg_ts))

            self.assertTrue(mr.remove_mcp_server("notion", notify_daemon=False))
            self.assertNotIn("notion", kr.api_keys)


if __name__ == "__main__":
    unittest.main()
