"""Google Apps Script Web App backend client for GENO.

Supports:
- Email + password authentication (`action: "signup"` / `action: "signin"`) via Supabase
- Audio transcription (`action: "transcribe"`) via Base64 JSON -> OpenAI Transcriptions API
- OpenAI-compatible LangChain ChatOpenAI `httpx.Client` hook rewriting `/chat/completions`
  to the Apps Script `/exec` URL with `follow_redirects=True` (Apps Script returns HTTP 302).
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import logging
import os
import secrets
import threading
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import httpx

log = logging.getLogger(__name__)

_DEFAULT_TIMEOUT = 25.0


def get_backend_url() -> str:
    """Resolve the Google Apps Script `/exec` Web App URL from env/dotenv or SQLite preferences."""
    try:
        from config import load_env_file
        from dotenv import load_dotenv
        from paths import PROJECT_ROOT

        load_env_file()
        env_path = PROJECT_ROOT / ".env"
        if env_path.is_file():
            load_dotenv(env_path)
    except Exception:
        pass

    for env_key in ("GENO_BACKEND_URL", "GENO_WEB_APP_URL", "APPS_SCRIPT_URL"):
        val = (os.getenv(env_key) or "").strip()
        if val:
            return val

    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        saved = (UserPreferenceManager.get_value("backend_url", "") or "").strip()
        if saved:
            return saved
    except Exception:
        pass

    return ""


def _post_apps_script(payload: Dict[str, Any], *, timeout: float = _DEFAULT_TIMEOUT) -> Tuple[bool, Dict[str, Any], str]:
    """Send a JSON POST to the Apps Script `/exec` endpoint, following 302 redirects."""
    url = get_backend_url()
    if not url:
        return (
            False,
            {},
            "Backend URL is not configured. Set GENO_BACKEND_URL in .env (or run `geno config set backend_url <URL>`).",
        )

    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.post(
                url,
                json=payload,
                headers={"Content-Type": "application/json", "Accept": "application/json"},
            )
    except httpx.TimeoutException:
        return False, {}, "Request timed out. Please check your internet connection and try again."
    except httpx.RequestError as exc:
        return False, {}, f"Network error: {exc}"

    raw_text = (resp.text or "").strip()
    try:
        data = resp.json()
    except ValueError:
        log.warning(
            "Apps Script returned non-JSON response (HTTP %s, url=%s): %s",
            resp.status_code,
            str(resp.url),
            raw_text[:200],
        )
        if resp.status_code == 401:
            return (
                False,
                {},
                "HTTP 401 Unauthorized — set Apps Script Deploy 'Who has access' to 'Anyone'.",
            )
        if resp.status_code >= 400:
            return False, {}, f"Server error (HTTP {resp.status_code})."
        return False, {}, "Unexpected non-JSON response from backend. Verify the /exec deployment URL."

    if not isinstance(data, dict):
        return False, {}, "Invalid response format from backend."

    # Apps Script often returns HTTP 200 with logical status inside JSON (`status: 400/401/409/500`)
    logical_status = data.get("status")
    if isinstance(logical_status, str) and logical_status.isdigit():
        logical_status = int(logical_status)

    explicit_error = data.get("error") or data.get("err")
    is_http_err = resp.status_code >= 400
    is_logical_err = (isinstance(logical_status, int) and logical_status >= 400) or (
        data.get("ok") is False or data.get("success") is False
    )

    if is_http_err or is_logical_err or (explicit_error and not (isinstance(logical_status, int) and 200 <= logical_status < 300)):
        msg = (
            str(explicit_error or data.get("message") or "").strip()
            or f"Request failed (status {logical_status or resp.status_code})."
        )
        return False, data, msg

    return True, data, ""


def _extract_user_info(data: Dict[str, Any], *, fallback_email: str = "", fallback_fname: str = "", fallback_lname: str = "") -> Dict[str, str]:
    user_obj = data.get("user") if isinstance(data.get("user"), dict) else data
    if isinstance(data.get("data"), dict):
        inner = data["data"]
        user_obj = inner.get("user") if isinstance(inner.get("user"), dict) else inner

    fname = str(
        user_obj.get("fname")
        or user_obj.get("first_name")
        or user_obj.get("firstName")
        or fallback_fname
        or ""
    ).strip()
    lname = str(
        user_obj.get("lname")
        or user_obj.get("last_name")
        or user_obj.get("lastName")
        or fallback_lname
        or ""
    ).strip()
    email = str(user_obj.get("email") or fallback_email or "").strip()
    full_name = str(user_obj.get("name") or f"{fname} {lname}".strip()).strip()
    display_name = fname or full_name or (email.split("@")[0] if "@" in email else "Visionary")
    return {
        "fname": fname,
        "lname": lname,
        "email": email,
        "display_name": display_name,
    }


def _extract_token(data: Dict[str, Any]) -> str:
    """Extract a signed JWT / session token from Apps Script response."""
    for key in ("token", "jwt", "access_token"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    inner = data.get("data")
    if isinstance(inner, dict):
        for key in ("token", "jwt", "access_token"):
            val = inner.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _decode_jwt_payload_unverified(token: str) -> Dict[str, Any]:
    """Decode JWT payload locally ONLY for expiry / display inspection (real verification is server-side)."""
    try:
        parts = (token or "").split(".")
        if len(parts) != 3:
            return {}
        b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        raw = base64.urlsafe_b64decode(b64.encode("ascii"))
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _is_jwt_expired(token: str) -> bool:
    payload = _decode_jwt_payload_unverified(token)
    exp = payload.get("exp")
    if isinstance(exp, (int, float)) and exp > 0:
        return time.time() >= float(exp)
    return False


def signup_user(fname: str, lname: str, email: str, password: str) -> Tuple[bool, Dict[str, str], str]:
    """Register a new account via Google Apps Script (`action: 'signup'`)."""
    clean_fname = (fname or "").strip()
    clean_lname = (lname or "").strip()
    clean_email = (email or "").strip().lower()
    if not clean_fname:
        return False, {}, "Please enter your first name."
    if not clean_email or "@" not in clean_email:
        return False, {}, "Please enter a valid email address."
    if not password or len(password) < 6:
        return False, {}, "Password must be at least 6 characters."

    ok, data, err = _post_apps_script(
        {
            "action": "signup",
            "fname": clean_fname,
            "lname": clean_lname,
            "email": clean_email,
            "password": password,
        }
    )
    if not ok:
        return False, {}, err

    user = _extract_user_info(
        data,
        fallback_email=clean_email,
        fallback_fname=clean_fname,
        fallback_lname=clean_lname,
    )
    token = _extract_token(data)
    save_auth_session(user, token=token)
    return True, user, ""


def signin_user(email: str, password: str) -> Tuple[bool, Dict[str, str], str]:
    """Authenticate an existing account via Google Apps Script (`action: 'signin'`)."""
    clean_email = (email or "").strip().lower()
    if not clean_email or "@" not in clean_email:
        return False, {}, "Please enter a valid email address."
    if not password:
        return False, {}, "Please enter your password."

    ok, data, err = _post_apps_script(
        {
            "action": "signin",
            "email": clean_email,
            "password": password,
        }
    )
    if not ok:
        return False, {}, err

    user = _extract_user_info(data, fallback_email=clean_email)
    token = _extract_token(data)
    save_auth_session(user, token=token)
    return True, user, ""


def save_auth_session(user: Dict[str, str], *, token: str = "") -> None:
    """Store signed JWT strictly in OS Keyring; store only non-authoritative display cache in SQLite."""
    if token:
        try:
            from secrets_store import set_auth_token

            set_auth_token(token)
        except Exception as exc:
            log.warning("Could not store auth token in Keyring: %s", exc)

    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        # Keep only display metadata in SQLite; actual auth validity comes from the Keyring JWT!
        UserPreferenceManager.update_preference("auth_logged_in", bool(token))
        UserPreferenceManager.update_preference("auth_email", user.get("email", ""))
        UserPreferenceManager.update_preference("auth_fname", user.get("fname", ""))
        UserPreferenceManager.update_preference("auth_lname", user.get("lname", ""))
        disp = user.get("display_name") or user.get("fname") or ""
        if disp and disp != "Visionary":
            UserPreferenceManager.update_preference("name", disp)
    except Exception as exc:
        log.debug("Could not persist display profile cache: %s", exc)


def clear_auth_session() -> None:
    """Delete JWT from OS Keyring and clear cached display fields."""
    try:
        from secrets_store import delete_auth_token

        delete_auth_token()
    except Exception:
        pass
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("auth_logged_in", False)
        UserPreferenceManager.update_preference("auth_email", "")
        UserPreferenceManager.update_preference("auth_fname", "")
        UserPreferenceManager.update_preference("auth_lname", "")
    except Exception as exc:
        log.debug("Could not clear auth session: %s", exc)


def get_auth_session() -> Optional[Dict[str, str]]:
    """Return active session ONLY if a valid, non-expired JWT exists in OS Keyring.

    Never trusts SQLite `auth_logged_in` alone (which could be tampered with locally).
    """
    try:
        from secrets_store import get_auth_token

        token = get_auth_token()
        if not token or _is_jwt_expired(token):
            return None

        claims = _decode_jwt_payload_unverified(token)
        email = str(claims.get("email") or "").strip()
        fname = str(claims.get("fname") or claims.get("first_name") or "").strip()
        lname = str(claims.get("lname") or claims.get("last_name") or "").strip()

        # Fill missing display name/email from non-authoritative SQLite cache only when JWT is present
        try:
            from database.db_manager import DatabaseManager
            from database.user_preference import UserPreferenceManager

            if not DatabaseManager.is_connected():
                DatabaseManager.connect()
            email = email or (UserPreferenceManager.get_value("auth_email", "") or "").strip()
            fname = fname or (UserPreferenceManager.get_value("auth_fname", "") or "").strip()
            lname = lname or (UserPreferenceManager.get_value("auth_lname", "") or "").strip()
        except Exception:
            pass

        display_name = fname or (email.split("@")[0] if "@" in email else "Visionary")
        return {
            "fname": fname,
            "lname": lname,
            "email": email,
            "display_name": display_name,
            "has_token": "true",
        }
    except Exception:
        return None


def verify_auth_session() -> Optional[Dict[str, Any]]:
    """Verify the Keyring JWT against Apps Script (`action: 'me'`) and return authoritative user + plan.

    - If no JWT is in Keyring -> returns None.
    - If server explicitly rejects the token (401/403) -> clears Keyring JWT and returns None.
    - If offline / network timeout -> falls back to local non-expired JWT claims for display only.
    """
    from secrets_store import get_auth_token

    token = get_auth_token()
    if not token:
        return None
    if _is_jwt_expired(token):
        clear_auth_session()
        return None

    ok, data, err = _post_apps_script({"action": "me", "token": token}, timeout=12.0)
    if ok:
        user = _extract_user_info(data)
        sub_obj = data.get("subscription") if isinstance(data.get("subscription"), dict) else {}
        plan_raw = str(
            sub_obj.get("plan_name") or sub_obj.get("plan") or sub_obj.get("plan_id") or ""
        ).strip().lower()
        plan_key = "echo" if "echo" in plan_raw else ("free" if plan_raw else "")
        save_auth_session(user, token=_extract_token(data) or token)
        return {**user, "subscription": sub_obj, "plan_key": plan_key, "verified": True}

    # Explicit invalid/expired token from backend -> force logout locally
    low_err = (err or "").lower()
    logical_status = data.get("status") if isinstance(data, dict) else None
    if logical_status in (401, 403) or any(tok in low_err for tok in ("401", "403", "expired", "invalid token", "unauthorized")):
        clear_auth_session()
        return None

    # Offline / backend unreachable (or `me` action not yet deployed) -> keep non-expired Keyring session
    return get_auth_session()


def build_apps_script_http_client(web_app_url: str, *, timeout: float = 45.0) -> httpx.Client:
    """Build an httpx.Client that rewrites `/chat/completions` to Apps Script `/exec` & follows 302."""
    target_url = web_app_url.strip()

    def _rewrite_to_exec(request: httpx.Request) -> None:
        if request.url.path.endswith("/chat/completions"):
            request.url = httpx.URL(target_url)

    return httpx.Client(
        follow_redirects=True,
        timeout=timeout,
        event_hooks={"request": [_rewrite_to_exec]},
    )


def transcribe_via_backend(
    audio_path: str,
    *,
    language: str = "ar",
    model: str = "whisper-1",
) -> Tuple[bool, str, str]:
    """Send an audio file as Base64 JSON to Apps Script (`action: 'transcribe'`)."""
    p = Path(audio_path)
    if not p.is_file():
        return False, "", f"Audio file not found: {audio_path}"

    suffix = p.suffix.lower()
    mime = "audio/wav" if suffix == ".wav" else "audio/mpeg"
    encoded = base64.b64encode(p.read_bytes()).decode("ascii")

    from secrets_store import get_auth_token

    payload: Dict[str, Any] = {
        "action": "transcribe",
        "audioBase64": encoded,
        "fileName": p.name,
        "mimeType": mime,
        "model": model,
        "language": language,
    }
    tok = get_auth_token()
    if tok:
        payload["token"] = tok

    ok, data, err = _post_apps_script(
        payload,
        timeout=45.0,
    )
    if not ok:
        return False, "", err
    return True, str(data.get("text") or "").strip(), ""


# ==============================================================================
#  GOOGLE OAUTH 2.0 (DESKTOP LOOPBACK + PKCE -> GOOGLE APPS SCRIPT)
# ==============================================================================

_GOOGLE_AUTH_ENDPOINT = "https://accounts.google.com/o/oauth2/v2/auth"

_CALLBACK_HTML_OK = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GENO — Signed In</title>
<style>
  body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
         background:#0B0B0D; color:#F5F5F7; font-family:system-ui,-apple-system,sans-serif; }
  .card { background:#141418; border:1px solid #2A2A32; border-radius:16px; padding:32px 36px;
          text-align:center; max-width:400px; box-shadow:0 16px 48px rgba(0,0,0,.55); }
  .dot { width:44px; height:44px; border-radius:22px; background:#14281E; color:#4ADE80;
         display:inline-flex; align-items:center; justify-content:center; font-size:22px; margin-bottom:14px; }
  h1 { font-size:20px; margin:0 0 8px; }
  p { font-size:14px; color:#9E9EA8; margin:0; line-height:1.5; }
</style>
</head>
<body>
  <div class="card">
    <div class="dot">✓</div>
    <h1>Signed in to GENO</h1>
    <p>Authentication received. You can close this browser tab and return to GENO.</p>
  </div>
</body>
</html>"""

_CALLBACK_HTML_ERR = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GENO — Sign-In Cancelled</title>
<style>
  body { margin:0; min-height:100vh; display:flex; align-items:center; justify-content:center;
         background:#0B0B0D; color:#F5F5F7; font-family:system-ui,-apple-system,sans-serif; }
  .card { background:#141418; border:1px solid #4A1E22; border-radius:16px; padding:32px 36px;
          text-align:center; max-width:420px; }
  .dot { width:44px; height:44px; border-radius:22px; background:#2A1214; color:#FF5D58;
         display:inline-flex; align-items:center; justify-content:center; font-size:22px; margin-bottom:14px; }
  h1 { font-size:20px; margin:0 0 8px; }
  p { font-size:14px; color:#9E9EA8; margin:0; line-height:1.5; }
</style>
</head>
<body>
  <div class="card">
    <div class="dot">✕</div>
    <h1>Google Sign-In Failed</h1>
    <p>{reason}</p>
  </div>
</body>
</html>"""


def _generate_pkce_pair() -> Tuple[str, str]:
    """Return `(code_verifier, code_challenge)` using RFC 7636 S256."""
    verifier = secrets.token_urlsafe(64)[:96]
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def fetch_google_oauth_config(*, timeout: float = 15.0) -> Tuple[bool, Dict[str, Any], str]:
    """Fetch public Google OAuth config (`client_id`, `scopes`) from Apps Script `?action=google_config`."""
    url = get_backend_url()
    if not url:
        return (
            False,
            {},
            "Backend URL is not configured. Set GENO_BACKEND_URL in .env first.",
        )

    sep = "&" if "?" in url else "?"
    config_url = f"{url}{sep}action=google_config"
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.get(config_url, headers={"Accept": "application/json"})
    except httpx.TimeoutException:
        return False, {}, "Timed out fetching Google sign-in config from backend."
    except httpx.RequestError as exc:
        return False, {}, f"Network error fetching Google config: {exc}"

    try:
        data = resp.json()
    except ValueError:
        if resp.status_code == 401:
            return False, {}, "HTTP 401 — set Apps Script Deploy 'Who has access' to 'Anyone'."
        return False, {}, f"Unexpected response from google_config (HTTP {resp.status_code})."

    if not isinstance(data, dict):
        return False, {}, "Invalid google_config response format."

    logical_status = data.get("status")
    if (isinstance(logical_status, int) and logical_status >= 400) or resp.status_code >= 400:
        err = str(data.get("error") or data.get("message") or f"HTTP {logical_status or resp.status_code}")
        return False, {}, err

    client_id = str(data.get("client_id") or os.getenv("GENO_GOOGLE_CLIENT_ID") or "").strip()
    if not client_id:
        return False, {}, "GOOGLE_CLIENT_ID is not configured in Apps Script Script Properties."

    raw_scopes = data.get("scopes")
    if isinstance(raw_scopes, list) and raw_scopes:
        scopes = [str(s).strip() for s in raw_scopes if str(s).strip()]
    else:
        scopes = ["openid", "email", "profile"]

    return True, {"client_id": client_id, "scopes": scopes}, ""


def _cache_google_avatar(picture_url: str) -> str:
    """Best-effort download of the user's Google profile image to local cache."""
    if not picture_url or not picture_url.startswith(("http://", "https://")):
        return ""
    try:
        from paths import get_cache_dir

        with httpx.Client(follow_redirects=True, timeout=10.0) as client:
            resp = client.get(picture_url)
            if resp.status_code == 200 and resp.content and len(resp.content) > 256:
                dest = get_cache_dir(create=True) / "google_avatar.jpg"
                dest.write_bytes(resp.content)
                return str(dest)
    except Exception:
        pass
    return ""


def _start_loopback_oauth_server(expected_state: str):
    """Create a temporary `127.0.0.1:<random_port>` HTTP server to capture Google's OAuth callback."""
    result: Dict[str, Any] = {"received": False, "code": "", "error": ""}

    class _OAuthCallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return  # keep console clean

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path not in ("/callback", "/", ""):
                self.send_response(404)
                self.end_headers()
                return

            qs = urllib.parse.parse_qs(parsed.query)
            err = (qs.get("error") or [""])[0].strip()
            code = (qs.get("code") or [""])[0].strip()
            state = (qs.get("state") or [""])[0].strip()

            if err:
                result["error"] = "Google sign-in was cancelled." if err == "access_denied" else f"Google error: {err}"
                result["received"] = True
                body = _CALLBACK_HTML_ERR.format(reason=html.escape(result["error"])).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if not code or state != expected_state:
                result["error"] = "Invalid OAuth state or missing authorization code."
                result["received"] = True
                body = _CALLBACK_HTML_ERR.format(reason=html.escape(result["error"])).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            result["code"] = code
            result["received"] = True
            body = _CALLBACK_HTML_OK.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), _OAuthCallbackHandler)
    server.timeout = 0.25
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/callback"
    return server, redirect_uri, result


def authenticate_with_google(
    *,
    cancel_event: Optional[threading.Event] = None,
    timeout_sec: float = 180.0,
    open_browser: bool = True,
    on_auth_url: Optional[Callable[[str], None]] = None,
) -> Tuple[bool, Dict[str, Any], str]:
    """Run full Desktop Google OAuth 2.0 (Loopback + PKCE) and exchange code via Apps Script."""
    ok_cfg, cfg, cfg_err = fetch_google_oauth_config()
    if not ok_cfg:
        return False, {}, cfg_err

    client_id = cfg["client_id"]
    scopes = cfg["scopes"]
    code_verifier, code_challenge = _generate_pkce_pair()
    state = secrets.token_urlsafe(32)

    try:
        server, redirect_uri, cb_result = _start_loopback_oauth_server(state)
    except OSError as exc:
        return False, {}, f"Could not start local OAuth callback server: {exc}"

    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(scopes),
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
        "prompt": "select_account",
    }
    auth_url = f"{_GOOGLE_AUTH_ENDPOINT}?{urllib.parse.urlencode(params)}"

    if callable(on_auth_url):
        try:
            on_auth_url(auth_url)
        except Exception:
            pass

    if open_browser:
        try:
            webbrowser.open(auth_url, new=1, autoraise=True)
        except Exception as exc:
            log.debug("webbrowser.open failed: %s", exc)

    # Wait for the single callback while honoring cancellation and timeout cleanly
    deadline = time.monotonic() + max(10.0, float(timeout_sec))
    try:
        while not cb_result["received"]:
            if cancel_event is not None and cancel_event.is_set():
                return False, {}, "Google sign-in cancelled."
            if time.monotonic() >= deadline:
                return False, {}, "Google sign-in timed out waiting for browser confirmation."
            server.handle_request()
    finally:
        try:
            server.server_close()
        except Exception:
            pass

    if cb_result.get("error"):
        return False, {}, str(cb_result["error"])

    auth_code = str(cb_result.get("code") or "").strip()
    if not auth_code:
        return False, {}, "Missing Google authorization code."

    ok_post, data, post_err = _post_apps_script(
        {
            "action": "google_auth",
            "code": auth_code,
            "code_verifier": code_verifier,
            "redirect_uri": redirect_uri,
        },
        timeout=30.0,
    )
    if not ok_post:
        return False, {}, post_err

    user = _extract_user_info(data)
    user_obj = data.get("user") if isinstance(data.get("user"), dict) else {}
    picture_url = str(user_obj.get("picture") or data.get("picture") or "").strip()
    avatar_local_path = _cache_google_avatar(picture_url) if picture_url else ""

    token = _extract_token(data)
    save_auth_session(user, token=token)

    # Sync subscription plan returned by backend (if any)
    sub_obj = data.get("subscription") if isinstance(data.get("subscription"), dict) else {}
    plan_raw = str(sub_obj.get("plan") or sub_obj.get("plan_id") or "").strip().lower()
    plan_key = "echo" if "echo" in plan_raw else ("free" if plan_raw else "")

    return (
        True,
        {
            **user,
            "picture": picture_url,
            "avatar_path": avatar_local_path,
            "is_new_user": bool(data.get("is_new_user", False)),
            "subscription": sub_obj,
            "plan_key": plan_key,
        },
        "",
    )
