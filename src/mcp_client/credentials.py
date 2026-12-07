"""Secure OS Keyring credential storage & secret redaction for GENO's MCP Client.

All sensitive credentials (API keys, Bearer tokens, OAuth 2.0 tokens & client
registrations, secret HTTP headers, and secret `stdio` environment variables)
are persisted strictly in the operating system Keyring via `secrets_store`.
No plaintext secrets are ever written to SQLite, JSON config files, or logs.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Iterable, List, Optional

import secrets_store
from mcp_client.models import AuthType, MCPServerConfig

log = logging.getLogger("geno.mcp.credentials")

_SENSITIVE_KEY_TOKENS = (
    "secret",
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "auth",
    "credential",
    "private_key",
    "access_key",
    "client_secret",
    "cookie",
    "bearer",
)

_GENERIC_SECRET_PATTERNS = (
    re.compile(r"(Authorization\s*:\s*Bearer\s+)[^\s\"',;]+", re.IGNORECASE),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/=]{12,}", re.IGNORECASE),
    re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9\-]{10,}|sk-[A-Za-z0-9\-_]{16,})\b"),
)


def is_sensitive_key_name(key: str) -> bool:
    """Return True if an env var or HTTP header name appears to hold a secret."""
    low = (key or "").strip().lower().replace("-", "_")
    if not low:
        return False
    return any(tok in low for tok in _SENSITIVE_KEY_TOKENS)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub known secret values and common credential token patterns from text."""
    if not text:
        return ""
    out = str(text)
    for sec in extra_secrets:
        s = (sec or "").strip()
        if len(s) >= 6:
            out = out.replace(s, "[REDACTED]")
    for pat in _GENERIC_SECRET_PATTERNS:
        if pat.groups >= 1 and pat.pattern.startswith("("):
            # Preserve prefix like "Bearer " when present
            if "Bearer" in pat.pattern:
                out = pat.sub(r"\1[REDACTED]", out)
            else:
                out = pat.sub("[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


class MCPCredentialStore:
    """OS Keyring-backed credential manager for external MCP servers."""

    def is_available(self) -> bool:
        return secrets_store.is_keyring_available()

    # ------------------------------------------------------------------
    # Primary API key / Bearer token (backwards-compatible with mcp_client::<id>)
    # ------------------------------------------------------------------

    def get_api_key(self, server_id: str) -> str:
        sid = (server_id or "").strip()
        if not sid:
            return ""
        return secrets_store.get_mcp_client_secret(sid)

    def set_api_key(self, server_id: str, secret: str) -> bool:
        sid = (server_id or "").strip()
        if not sid:
            return False
        return secrets_store.set_mcp_client_secret(sid, secret)

    # ------------------------------------------------------------------
    # Structured bundle (secret headers, stdio secret env vars, OAuth tokens/client info)
    # ------------------------------------------------------------------

    def get_bundle(self, server_id: str) -> Dict[str, Any]:
        sid = (server_id or "").strip()
        if not sid:
            return {}
        return secrets_store.get_mcp_client_secret_bundle(sid)

    def _save_bundle(self, server_id: str, bundle: Dict[str, Any]) -> bool:
        sid = (server_id or "").strip()
        if not sid:
            return False
        cleaned = {k: v for k, v in bundle.items() if v}
        return secrets_store.set_mcp_client_secret_bundle(sid, cleaned)

    def get_secret_headers(self, server_id: str) -> Dict[str, str]:
        raw = self.get_bundle(server_id).get("headers")
        if not isinstance(raw, dict):
            return {}
        return {str(k).strip(): str(v) for k, v in raw.items() if str(k).strip() and v is not None}

    def set_secret_headers(self, server_id: str, headers: Dict[str, str]) -> bool:
        bundle = self.get_bundle(server_id)
        cleaned = {str(k).strip(): str(v).strip() for k, v in (headers or {}).items() if str(k).strip() and str(v or "").strip()}
        if cleaned:
            bundle["headers"] = cleaned
        else:
            bundle.pop("headers", None)
        return self._save_bundle(server_id, bundle)

    def get_secret_env(self, server_id: str) -> Dict[str, str]:
        raw = self.get_bundle(server_id).get("env")
        if not isinstance(raw, dict):
            return {}
        return {str(k).strip(): str(v) for k, v in raw.items() if str(k).strip() and v is not None}

    def set_secret_env(self, server_id: str, env_vars: Dict[str, str]) -> bool:
        bundle = self.get_bundle(server_id)
        cleaned = {str(k).strip(): str(v) for k, v in (env_vars or {}).items() if str(k).strip() and str(v or "") != ""}
        if cleaned:
            bundle["env"] = cleaned
        else:
            bundle.pop("env", None)
        return self._save_bundle(server_id, bundle)

    def get_oauth_tokens(self, server_id: str) -> Optional[Dict[str, Any]]:
        raw = self.get_bundle(server_id).get("oauth_tokens")
        return dict(raw) if isinstance(raw, dict) and raw else None

    def set_oauth_tokens(self, server_id: str, tokens: Optional[Dict[str, Any]]) -> bool:
        bundle = self.get_bundle(server_id)
        if tokens and isinstance(tokens, dict):
            bundle["oauth_tokens"] = dict(tokens)
        else:
            bundle.pop("oauth_tokens", None)
        return self._save_bundle(server_id, bundle)

    def get_oauth_client_info(self, server_id: str) -> Optional[Dict[str, Any]]:
        raw = self.get_bundle(server_id).get("oauth_client_info")
        return dict(raw) if isinstance(raw, dict) and raw else None

    def set_oauth_client_info(self, server_id: str, client_info: Optional[Dict[str, Any]]) -> bool:
        bundle = self.get_bundle(server_id)
        if client_info and isinstance(client_info, dict):
            bundle["oauth_client_info"] = dict(client_info)
        else:
            bundle.pop("oauth_client_info", None)
        return self._save_bundle(server_id, bundle)

    def has_any_secret(self, server_id: str) -> bool:
        if self.get_api_key(server_id):
            return True
        bundle = self.get_bundle(server_id)
        return bool(
            bundle.get("headers")
            or bundle.get("env")
            or bundle.get("oauth_tokens")
            or bundle.get("oauth_client_info")
        )

    def delete_credentials(self, server_id: str) -> None:
        sid = (server_id or "").strip()
        if not sid:
            return
        secrets_store.delete_mcp_client_secret(sid)

    # ------------------------------------------------------------------
    # Runtime secret materialization (kept in memory only at transport connect time)
    # ------------------------------------------------------------------

    def build_auth_headers(self, config: MCPServerConfig) -> Dict[str, str]:
        """Build HTTP headers merging non-secret static headers with Keyring secrets."""
        headers: Dict[str, str] = dict(config.headers)
        headers.update(self.get_secret_headers(config.id))

        if config.auth_type in (AuthType.API_KEY, AuthType.BEARER):
            token = self.get_api_key(config.id)
            if token and not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"Bearer {token}"
        elif config.auth_type == AuthType.OAUTH:
            oauth = self.get_oauth_tokens(config.id) or {}
            access_token = str(oauth.get("access_token") or "").strip()
            token_type = str(oauth.get("token_type") or "Bearer").strip() or "Bearer"
            if access_token and not any(k.lower() == "authorization" for k in headers):
                headers["Authorization"] = f"{token_type} {access_token}"
            else:
                # Fallback if user manually supplied an OAuth bearer token via api_key slot
                fallback = self.get_api_key(config.id)
                if fallback and not any(k.lower() == "authorization" for k in headers):
                    headers["Authorization"] = f"Bearer {fallback}"

        return headers

    def build_stdio_env(self, config: MCPServerConfig) -> Dict[str, str]:
        """Build child-process env dict merging non-secret config env and Keyring secret env."""
        env: Dict[str, str] = dict(config.env)
        env.update(self.get_secret_env(config.id))
        return env

    def collect_secret_values(self, server_id: str) -> List[str]:
        """Return all stored secret string values for `server_id` (used strictly for redaction)."""
        values: List[str] = []
        api_key = self.get_api_key(server_id)
        if api_key:
            values.append(api_key)
        bundle = self.get_bundle(server_id)
        for mapping_key in ("headers", "env"):
            sub = bundle.get(mapping_key)
            if isinstance(sub, dict):
                for val in sub.values():
                    if isinstance(val, str) and val.strip():
                        values.append(val.strip())
        oauth = bundle.get("oauth_tokens")
        if isinstance(oauth, dict):
            for field in ("access_token", "refresh_token"):
                val = oauth.get(field)
                if isinstance(val, str) and val.strip():
                    values.append(val.strip())
        client_info = bundle.get("oauth_client_info")
        if isinstance(client_info, dict):
            val = client_info.get("client_secret")
            if isinstance(val, str) and val.strip():
                values.append(val.strip())
        return values


_DEFAULT_CREDENTIAL_STORE = MCPCredentialStore()


def get_credential_store() -> MCPCredentialStore:
    """Return the shared OS Keyring-backed MCP credential store."""
    return _DEFAULT_CREDENTIAL_STORE
