"""Official MCP SDK OAuth 2.0 PKCE integration backed by OS Keyring for GENO.

Implements:
- `KeyringTokenStorage`: MCP SDK `TokenStorage` backed strictly by `MCPCredentialStore`
  (OS Keyring — zero plaintext OAuth tokens on disk).
- `LoopbackOAuthCallbackServer`: Ephemeral `127.0.0.1` HTTP callback listener for
  interactive browser OAuth 2.0 PKCE authorization code capture.
- `build_oauth_provider(...)`: Creates an official `mcp.client.auth.OAuthClientProvider`
  in either non-interactive daemon mode or interactive user sign-in mode.
"""

from __future__ import annotations

import asyncio
import html
import logging
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Optional

from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.client.auth.oauth2 import OAuthContext
from mcp.client.auth.utils import extract_field_from_www_auth
from mcp.shared.auth import (
    AuthorizationCodeResult,
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)

from mcp_client.credentials import MCPCredentialStore, get_credential_store
from mcp_client.models import MCPServerConfig

log = logging.getLogger("geno.mcp.oauth")

_CALLBACK_PATH = "/oauth/callback"


class OAuthInteractionRequiredError(RuntimeError):
    """Raised when an OAuth MCP server needs interactive browser sign-in."""


def _has_only_placeholder_port_zero_redirect(client_info: OAuthClientInformationFull) -> bool:
    """Return True if a stored DCR record only registered the non-interactive `:0` placeholder."""
    uris = client_info.redirect_uris or []
    if not uris:
        return False
    for uri in uris:
        parsed = urllib.parse.urlparse(str(uri))
        if parsed.port != 0:
            return False
    return True


class _RFC6749OAuthContext(OAuthContext):
    """`OAuthContext` enforcing RFC 6749 §2.3 single client authentication method.

    Fixes two interoperability issues with strict OAuth 2.0 MCP servers (e.g. Notion MCP):
    1. Upstream `mcp` SDK's `prepare_token_auth()` sets the HTTP Basic `Authorization` header
       for `client_secret_basic` while leaving `client_id` in the POST form body, causing
       strict RFC 6749 servers to reject token exchange/refresh with:
       `invalid_request: Client must not use multiple authentication methods`.
    2. When requesting `token_endpoint_auth_method="none"` (RFC 8252 native PKCE), adapt
       automatically if a server's discovered metadata only supports secret-based methods.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name == "oauth_metadata" and value is not None:
            supported = getattr(value, "token_endpoint_auth_methods_supported", None)
            if isinstance(supported, list) and supported:
                current = self.client_metadata.token_endpoint_auth_method
                if current and current not in supported:
                    for candidate in ("none", "client_secret_post", "client_secret_basic"):
                        if candidate in supported:
                            self.client_metadata.token_endpoint_auth_method = candidate
                            break
                    else:
                        self.client_metadata.token_endpoint_auth_method = None

    def prepare_token_auth(
        self, data: dict[str, str], headers: dict[str, str] | None = None
    ) -> tuple[dict[str, str], dict[str, str]]:
        updated_data, updated_headers = super().prepare_token_auth(data, headers)
        if (
            self.client_info
            and self.client_info.token_endpoint_auth_method == "client_secret_basic"
            and self.client_info.client_secret
            and "Authorization" in updated_headers
        ):
            # RFC 6749 §2.3 & §4.1.3: when authenticating via HTTP Basic header,
            # omit both client_id and client_secret from the form-encoded body.
            updated_data = {
                k: v
                for k, v in updated_data.items()
                if k not in ("client_id", "client_secret")
            }
        return updated_data, updated_headers


class GenoOAuthClientProvider(OAuthClientProvider):
    """`OAuthClientProvider` with RFC 6749 §2.3 token auth fix and non-interactive DCR guard."""

    def __init__(
        self,
        *args: Any,
        interactive: bool = False,
        server_name: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._interactive = bool(interactive)
        self._server_name = server_name or self.context.server_url
        self.context = _RFC6749OAuthContext(
            server_url=self.context.server_url,
            client_metadata=self.context.client_metadata,
            storage=self.context.storage,
            redirect_handler=self.context.redirect_handler,
            callback_handler=self.context.callback_handler,
            client_metadata_url=self.context.client_metadata_url,
        )

    async def async_auth_flow(self, request: Any) -> Any:
        inner = super().async_auth_flow(request)
        try:
            outgoing = await inner.__anext__()
            while True:
                response = yield outgoing
                if not self._interactive and outgoing is request:
                    step_up = (
                        response.status_code == 403
                        and extract_field_from_www_auth(response, "error") == "insufficient_scope"
                    )
                    if response.status_code == 401 or step_up:
                        raise OAuthInteractionRequiredError(
                            f"MCP server '{self._server_name}' requires OAuth browser sign-in in Settings -> MCP Client."
                        )
                outgoing = await inner.asend(response)
        except StopAsyncIteration:
            return
        finally:
            await inner.aclose()


class KeyringTokenStorage(TokenStorage):
    """MCP SDK `TokenStorage` persisting tokens & DCR client info strictly in OS Keyring."""

    def __init__(
        self,
        server_id: str,
        credential_store: Optional[MCPCredentialStore] = None,
        *,
        discard_placeholder_registration: bool = False,
    ) -> None:
        self.server_id = server_id
        self._creds = credential_store or get_credential_store()
        self._discard_placeholder_registration = discard_placeholder_registration

    async def get_tokens(self) -> Optional[OAuthToken]:
        raw = self._creds.get_oauth_tokens(self.server_id)
        if not raw:
            return None
        try:
            return OAuthToken.model_validate(raw)
        except Exception as exc:
            log.debug("Could not deserialize stored OAuth tokens for %s: %s", self.server_id, exc)
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        payload = tokens.model_dump(mode="json", exclude_none=True)
        if not self._creds.set_oauth_tokens(self.server_id, payload):
            raise RuntimeError(
                f"Failed to persist OAuth tokens for MCP server '{self.server_id}' in OS Keyring."
            )

    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        raw = self._creds.get_oauth_client_info(self.server_id)
        if not raw:
            return None
        try:
            info = OAuthClientInformationFull.model_validate(raw)
        except Exception as exc:
            log.debug("Could not deserialize stored OAuth client info for %s: %s", self.server_id, exc)
            return None
        if (
            self._discard_placeholder_registration
            and not self._creds.get_oauth_tokens(self.server_id)
            and _has_only_placeholder_port_zero_redirect(info)
        ):
            log.info(
                "Discarding stale port-0 OAuth client registration for '%s' so interactive sign-in re-registers cleanly.",
                self.server_id,
            )
            return None
        return info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        payload = client_info.model_dump(mode="json", exclude_none=True)
        if not self._creds.set_oauth_client_info(self.server_id, payload):
            raise RuntimeError(
                f"Failed to persist OAuth client registration for '{self.server_id}' in OS Keyring."
            )


class LoopbackOAuthCallbackServer:
    """Short-lived `127.0.0.1` loopback HTTP server capturing OAuth 2.0 PKCE callbacks."""

    def __init__(self, *, host: str = "127.0.0.1", port: int = 0) -> None:
        self._host = host
        self._port = port
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._done = threading.Event()
        self._code: str = ""
        self._state: Optional[str] = None
        self._iss: Optional[str] = None
        self._error: str = ""

    @property
    def redirect_uri(self) -> str:
        if self._httpd is None:
            raise RuntimeError("LoopbackOAuthCallbackServer has not been started.")
        actual_port = self._httpd.server_address[1]
        return f"http://{self._host}:{actual_port}{_CALLBACK_PATH}"

    def start(self) -> str:
        """Bind loopback socket on an ephemeral port and start serving in a daemon thread."""
        parent = self

        class _CallbackHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != _CALLBACK_PATH:
                    self.send_response(404)
                    self.end_headers()
                    return

                qs = urllib.parse.parse_qs(parsed.query)
                err = (qs.get("error") or [""])[0].strip()
                err_desc = (qs.get("error_description") or [""])[0].strip()
                code = (qs.get("code") or [""])[0].strip()
                state = (qs.get("state") or [None])[0]
                iss = (qs.get("iss") or [None])[0]

                if err:
                    parent._error = f"{err}: {err_desc}".strip(": ")
                    status_code = 400
                    body = (
                        "<html><body style='font-family:sans-serif;padding:32px;'>"
                        "<h2>GENO Authorization Failed</h2>"
                        f"<p>{html.escape(parent._error)}</p>"
                        "<p>You may close this tab and return to GENO.</p>"
                        "</body></html>"
                    )
                elif code:
                    parent._code = code
                    parent._state = str(state) if state is not None else None
                    parent._iss = str(iss) if iss is not None else None
                    status_code = 200
                    body = (
                        "<html><body style='font-family:sans-serif;padding:32px;'>"
                        "<h2>Connected to GENO</h2>"
                        "<p>Authorization succeeded. You may close this tab and return to GENO.</p>"
                        "<script>setTimeout(function(){window.close();}, 1200);</script>"
                        "</body></html>"
                    )
                else:
                    parent._error = "Missing authorization code in OAuth callback."
                    status_code = 400
                    body = (
                        "<html><body style='font-family:sans-serif;padding:32px;'>"
                        "<h2>GENO Authorization Incomplete</h2>"
                        "<p>No authorization code was received.</p>"
                        "</body></html>"
                    )

                encoded = body.encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                parent._done.set()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                # Suppress default stderr HTTP access logs (which could include `code` query param!)
                return

        self._httpd = ThreadingHTTPServer((self._host, self._port), _CallbackHandler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            name="geno-mcp-oauth-cb",
            daemon=True,
        )
        self._thread.start()
        return self.redirect_uri

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    async def wait_for_code(self, *, timeout: float = 180.0) -> AuthorizationCodeResult:
        """Asynchronously wait for the browser OAuth callback and return `AuthorizationCodeResult`."""
        loop = asyncio.get_running_loop()
        received = await loop.run_in_executor(None, self._done.wait, timeout)
        if not received:
            raise TimeoutError("Timed out waiting for OAuth browser sign-in callback.")
        if self._error:
            raise RuntimeError(f"OAuth authorization rejected: {self._error}")
        if not self._code:
            raise RuntimeError("OAuth callback completed without an authorization code.")
        return AuthorizationCodeResult(
            code=self._code,
            state=self._state,
            iss=self._iss,
        )


def build_oauth_provider(
    config: MCPServerConfig,
    credential_store: Optional[MCPCredentialStore] = None,
    *,
    interactive: bool = False,
    callback_server: Optional[LoopbackOAuthCallbackServer] = None,
    on_authorize_url: Optional[Callable[[str], Any]] = None,
    callback_timeout: float = 180.0,
) -> OAuthClientProvider:
    """Create an official MCP SDK `OAuthClientProvider` wired to GENO's Keyring storage.

    - In non-interactive mode (`interactive=False`), stored/refreshable tokens work
      silently in the background, while a missing token raises `OAuthInteractionRequiredError`
      rather than blocking the daemon.
    - In interactive mode (`interactive=True`), launches the browser (or invokes
      `on_authorize_url`) and awaits the loopback callback on `127.0.0.1`.
    """
    creds = credential_store or get_credential_store()
    storage = KeyringTokenStorage(
        config.id,
        creds,
        discard_placeholder_registration=interactive,
    )
    scope_str = " ".join(config.oauth_scopes) if config.oauth_scopes else None

    if interactive:
        if callback_server is None:
            raise ValueError("interactive=True requires a started LoopbackOAuthCallbackServer.")
        redirect_uri = callback_server.redirect_uri

        async def _redirect_handler(auth_url: str) -> None:
            log.info("Opening OAuth authorization URL for MCP server '%s'", config.name)
            if on_authorize_url is not None:
                res = on_authorize_url(auth_url)
                if asyncio.iscoroutine(res):
                    await res
            else:
                await asyncio.to_thread(webbrowser.open, auth_url)

        async def _callback_handler() -> AuthorizationCodeResult:
            return await callback_server.wait_for_code(timeout=callback_timeout)
    else:
        redirect_uri = f"http://127.0.0.1:0{_CALLBACK_PATH}"

        async def _redirect_handler(_auth_url: str) -> None:
            raise OAuthInteractionRequiredError(
                f"MCP server '{config.name}' requires OAuth browser sign-in in Settings -> MCP Client."
            )

        async def _callback_handler() -> AuthorizationCodeResult:
            raise OAuthInteractionRequiredError(
                f"MCP server '{config.name}' requires OAuth browser sign-in."
            )

    metadata = OAuthClientMetadata(
        client_name="GENO",
        redirect_uris=[redirect_uri],  # type: ignore[list-item]
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
        scope=scope_str,
        application_type="native",
    )

    return GenoOAuthClientProvider(
        server_url=config.url,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=_redirect_handler,
        callback_handler=_callback_handler,
        interactive=interactive,
        server_name=config.name,
    )
