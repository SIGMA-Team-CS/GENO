"""Google Apps Script Web App backend client for GENO.

Supports:
- Automatic `backend_url` bootstrap (default URL -> SQLite) & startup `production_url` sync
- Email + password & Google OAuth authentication (`signup` / `signin` / `google_auth`) via Supabase
- Audio transcription (`action: "transcribe"`) via Base64 JSON -> Groq Audio Transcriptions API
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
import shutil
import subprocess
import sys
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

# Default Google Apps Script Web App `/exec` URL used to seed SQLite `backend_url`
# when the database is created for the first time (or when `backend_url` is empty).
# Paste your initial deployed `/exec` URL here (e.g. copied from `.env`).
DEFAULT_BACKEND_URL: str = "https://script.google.com/macros/s/AKfycbw0rtuxVpkjEuyjVLzfRE5UvcMWTo6k7zr10ThxrICQvVRjvkE8FMQxe6i9j3FnMJU1bw/exec"


def _is_valid_backend_url(url: str) -> bool:
    """Return True if `url` is a clean HTTPS URL suitable for the GENO GAS backend."""
    clean = (url or "").strip()
    if not clean or any(ch.isspace() for ch in clean):
        return False
    try:
        parsed = urllib.parse.urlparse(clean)
        return parsed.scheme.lower() == "https" and bool(parsed.netloc)
    except Exception:
        return False


def get_default_backend_url() -> str:
    """Return the bootstrap GAS `/exec` URL from `DEFAULT_BACKEND_URL` or `.env`/env vars."""
    hardcoded = (DEFAULT_BACKEND_URL or "").strip()
    if _is_valid_backend_url(hardcoded):
        return hardcoded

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
        if _is_valid_backend_url(val):
            return val

    return ""


def _open_url_in_existing_window(url: str) -> None:
    """Open a URL as a new tab in the user's existing browser window (never a new window)."""
    clean_url = (url or "").strip()
    if not clean_url:
        return
    try:
        if sys.platform.startswith("linux"):
            xdg = shutil.which("xdg-open")
            if xdg:
                subprocess.Popen(
                    [xdg, clean_url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return
        webbrowser.open_new_tab(clean_url)
    except Exception as exc:
        log.debug("Failed opening URL in existing browser window: %s", exc)


def get_backend_url() -> str:
    """Resolve the active Google Apps Script `/exec` URL.

    Precedence:
    1. SQLite `preferences.backend_url` (kept up-to-date automatically via GAS `production_url`).
    2. First-run bootstrap from `DEFAULT_BACKEND_URL` (or `.env` fallback), immediately persisted
       into SQLite `preferences.backend_url`.
    """
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        saved = (UserPreferenceManager.get_value("backend_url", "") or "").strip()
        if _is_valid_backend_url(saved):
            return saved

        bootstrap = get_default_backend_url()
        if bootstrap:
            try:
                UserPreferenceManager.update_preference("backend_url", bootstrap)
            except Exception:
                pass
            return bootstrap
    except Exception:
        bootstrap = get_default_backend_url()
        if bootstrap:
            return bootstrap

    return ""


def _extract_production_url_from_response(resp: httpx.Response) -> str:
    """Parse a GAS JSON response and return a validated `production_url` (or empty string)."""
    if resp.status_code >= 400:
        return ""
    try:
        data = resp.json()
    except ValueError:
        return ""
    if not isinstance(data, dict):
        return ""
    logical_status = data.get("status")
    if isinstance(logical_status, str) and logical_status.isdigit():
        logical_status = int(logical_status)
    if isinstance(logical_status, int) and logical_status >= 400:
        return ""
    if data.get("ok") is False or data.get("success") is False:
        return ""
    candidate = str(data.get("production_url") or data.get("url") or "").strip()
    return candidate if _is_valid_backend_url(candidate) else ""


def sync_backend_production_url(
    *,
    timeout: float = 10.0,
    notify_daemon: bool = True,
) -> Tuple[bool, str, bool]:
    """Fetch the latest GAS `production_url` on startup and update SQLite `backend_url` if changed.

    Calls `GET <current_url>?action=production_url` (falling back to POST `{"action": "production_url"}`),
    compares the returned `production_url` against the URL stored in SQLite, and updates the DB
    if a newer deployment URL is advertised.

    Returns `(ok, active_url, changed)`. Never raises on network/offline errors.
    """
    current_url = get_backend_url()
    if not current_url:
        return False, "", False

    latest_url = ""
    try:
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            resp = client.get(
                current_url,
                params={"action": "production_url"},
                headers={"Accept": "application/json"},
            )
            latest_url = _extract_production_url_from_response(resp)

            if not latest_url:
                post_resp = client.post(
                    current_url,
                    json={"action": "production_url"},
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                )
                latest_url = _extract_production_url_from_response(post_resp)
    except Exception as exc:
        log.debug("Could not sync GAS production_url (keeping current URL): %s", exc)
        return False, current_url, False

    if not latest_url:
        return False, current_url, False

    if latest_url == current_url:
        return True, current_url, False

    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("backend_url", latest_url)
        log.info("Updated SQLite backend_url to latest GAS production_url: %s", latest_url)
    except Exception as exc:
        log.warning("Failed persisting updated backend_url to SQLite: %s", exc)
        return False, current_url, False

    if notify_daemon:
        try:
            from ipc import GenoIPCClient

            GenoIPCClient().reload_settings({"backend_url": latest_url})
        except Exception:
            pass

    return True, latest_url, True


def _post_apps_script(payload: Dict[str, Any], *, timeout: float = _DEFAULT_TIMEOUT) -> Tuple[bool, Dict[str, Any], str]:
    """Send a JSON POST to the Apps Script `/exec` endpoint, following 302 redirects."""
    url = get_backend_url()
    if not url:
        return (
            False,
            {},
            "Backend URL is not configured. Set DEFAULT_BACKEND_URL in src/backend_client.py, GENO_BACKEND_URL in .env, or run `geno config set backend_url <URL>`.",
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


def _extract_prelogin_token(data: Dict[str, Any]) -> str:
    """Extract optional device-bound pre-login JWT (`prelogin_token`) from Apps Script response."""
    for key in ("prelogin_token", "preloginToken", "prelogin_jwt"):
        val = data.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    inner = data.get("data")
    if isinstance(inner, dict):
        for key in ("prelogin_token", "preloginToken", "prelogin_jwt"):
            val = inner.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _current_device_auth_fields() -> Dict[str, str]:
    """Return `device_fingerprint` and `device_label` to bind pre-login tokens to this PC."""
    try:
        from device_identity import get_device_fingerprint, get_device_label

        return {
            "device_fingerprint": get_device_fingerprint(),
            "device_label": get_device_label(),
        }
    except Exception:
        return {}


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
            **_current_device_auth_fields(),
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
    prelogin_tok = _extract_prelogin_token(data)
    save_auth_session(user, token=token, prelogin_token=prelogin_tok)
    if token and not prelogin_tok:
        issue_prelogin_token(token)
    return True, user, ""


def get_subscription_expiry_state(ends_at: str) -> Dict[str, Any]:
    """Evaluate ISO-8601 `ends_at` against current UTC time."""
    raw = str(ends_at or "").strip()
    if not raw:
        return {"has_date": False, "expired": False, "expiring_soon": False, "days_left": None, "date_label": ""}
    try:
        from datetime import datetime, timezone

        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        delta_sec = (dt - now).total_seconds()
        date_label = dt.strftime("%b %d, %Y")
        if delta_sec <= 0:
            return {"has_date": True, "expired": True, "expiring_soon": False, "days_left": 0, "date_label": date_label}
        days_left = max(1, int((delta_sec + 86399) // 86400))
        return {
            "has_date": True,
            "expired": False,
            "expiring_soon": days_left <= 3,
            "days_left": days_left,
            "date_label": date_label,
        }
    except Exception:
        return {
            "has_date": bool(raw),
            "expired": False,
            "expiring_soon": False,
            "days_left": None,
            "date_label": raw[:10] if len(raw) >= 10 else raw,
        }


def _extract_subscription_info(data: Dict[str, Any]) -> Tuple[Dict[str, Any], str, str]:
    """Return `(sub_obj, plan_key ('echo'|'free'|''), ends_at_iso)` from a backend payload.

    Automatically downgrades `echo` -> `free` if `status` is not active OR `ends_at` is in the past.
    """
    sub_obj = data.get("subscription") if isinstance(data.get("subscription"), dict) else {}
    if not sub_obj and isinstance(data.get("data"), dict):
        inner = data["data"]
        if isinstance(inner.get("subscription"), dict):
            sub_obj = inner["subscription"]
    plan_raw = str(
        sub_obj.get("plan_name") or sub_obj.get("plan") or sub_obj.get("plan_id") or ""
    ).strip().lower()
    status_raw = str(sub_obj.get("status") or "active").strip().lower()
    ends_at = str(sub_obj.get("ends_at") or sub_obj.get("expires_at") or "").strip()
    exp_state = get_subscription_expiry_state(ends_at)
    is_active = status_raw in ("active", "paid", "trialing", "") and not exp_state["expired"]
    if "echo" in plan_raw and is_active:
        plan_key = "echo"
    elif plan_raw:
        plan_key = "free"
    else:
        plan_key = ""
    return sub_obj, plan_key, ends_at


def format_subscription_expiry(ends_at: str) -> str:
    """Format an ISO-8601 `ends_at` timestamp into a readable date like `Expires Dec 29, 2026`."""
    st = get_subscription_expiry_state(ends_at)
    if not st["has_date"]:
        return ""
    if st["expired"]:
        return f"Expired {st['date_label']}"
    if st["expiring_soon"] and st["days_left"] is not None:
        unit = "day" if st["days_left"] == 1 else "days"
        return f"Expires {st['date_label']} ({st['days_left']} {unit} left)"
    return f"Expires {st['date_label']}"


def enforce_local_subscription_expiry() -> Tuple[bool, str]:
    """Downgrade local `echo_plan` -> `free_plan` automatically if `subscription_ends_at` has passed.

    Returns `(was_downgraded, expired_date_label)`.
    """
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        cur_plan = (UserPreferenceManager.get_value("plan", "free_plan") or "free_plan").strip()
        ends_at = (UserPreferenceManager.get_value("subscription_ends_at", "") or "").strip()
        if cur_plan == "echo_plan" and ends_at:
            st = get_subscription_expiry_state(ends_at)
            if st["expired"]:
                UserPreferenceManager.update_preference("plan", "free_plan")
                UserPreferenceManager.update_preference("subscription_plan", "Free")
                try:
                    from ipc import GenoIPCClient
                    GenoIPCClient().reload_settings({"plan": "free_plan", "llm_reconfigure": True})
                except Exception:
                    pass
                return True, str(st.get("date_label") or "")
    except Exception:
        pass
    return False, ""


def signin_user(email: str, password: str) -> Tuple[bool, Dict[str, Any], str]:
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
            **_current_device_auth_fields(),
        }
    )
    if not ok:
        return False, {}, err

    user = _extract_user_info(data, fallback_email=clean_email)
    token = _extract_token(data)
    prelogin_tok = _extract_prelogin_token(data)
    save_auth_session(user, token=token, prelogin_token=prelogin_tok)
    if token and not prelogin_tok:
        issue_prelogin_token(token)
    sub_obj, plan_key, ends_at = _extract_subscription_info(data)
    if plan_key:
        _persist_verified_plan(plan_key, ends_at=ends_at, activate_mode=False)
    return True, {**user, "subscription": sub_obj, "plan_key": plan_key, "ends_at": ends_at}, ""


def save_auth_session(user: Dict[str, str], *, token: str = "", prelogin_token: str = "") -> None:
    """Store signed JWT strictly in OS Keyring; store scoped pre-login JWT & display cache in SQLite."""
    if token:
        try:
            from secrets_store import set_auth_token

            set_auth_token(token)
        except Exception as exc:
            log.warning("Could not store auth token in Keyring: %s", exc)

    if prelogin_token:
        try:
            from device_identity import save_prelogin_token

            save_prelogin_token(prelogin_token)
        except Exception as exc:
            log.debug("Could not store prelogin_token in SQLite: %s", exc)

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
    """Delete JWT from OS Keyring, revoke & erase pre-login device token, and clear display cache."""
    # Best-effort server revocation of the device-bound pre-login token so a stolen DB copy is immediately dead
    try:
        from device_identity import clear_prelogin_token, get_device_fingerprint, get_prelogin_token

        old_pre = get_prelogin_token()
        clear_prelogin_token()
        if old_pre:
            _post_apps_script(
                {
                    "action": "revoke_prelogin_token",
                    "prelogin_token": old_pre,
                    "device_fingerprint": get_device_fingerprint(),
                },
                timeout=6.0,
            )
    except Exception:
        pass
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
        UserPreferenceManager.update_preference("plan", "free_plan")
        UserPreferenceManager.update_preference("subscription_plan", "Free")
        UserPreferenceManager.update_preference("subscription_ends_at", "")
        UserPreferenceManager.update_preference("pending_payment_invoice_id", "")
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
        sub_obj, plan_key, ends_at = _extract_subscription_info(data)
        exp_state = get_subscription_expiry_state(ends_at)
        was_echo_expired = bool(
            exp_state["expired"]
            and "echo" in str(sub_obj.get("plan_name") or sub_obj.get("plan") or "").lower()
        )
        new_main = _extract_token(data) or token
        new_pre = _extract_prelogin_token(data)
        save_auth_session(user, token=new_main, prelogin_token=new_pre)
        if not new_pre:
            try:
                from device_identity import get_prelogin_token

                if not get_prelogin_token():
                    issue_prelogin_token(new_main)
            except Exception:
                pass
        if plan_key == "echo":
            _set_pending_invoice_id("")
        if plan_key:
            _persist_verified_plan(
                plan_key,
                ends_at=ends_at if (plan_key == "echo" or was_echo_expired) else "",
                activate_mode=False,
            )
        # If user had a pending async payment (e.g. Fawry/Aman) while GENO was closed, check it once
        if plan_key != "echo":
            pending_id = _get_pending_invoice_id()
            if pending_id:
                ok_v, v_info, _ = verify_fawaterak_payment(pending_id)
                if ok_v and v_info.get("paid"):
                    plan_key = "echo"
                    ends_at = str(v_info.get("ends_at") or ends_at)
                    sub_obj = v_info.get("subscription") or sub_obj
                    was_echo_expired = False
        return {
            **user,
            "subscription": sub_obj,
            "plan_key": plan_key,
            "ends_at": ends_at,
            "subscription_expired": was_echo_expired,
            "daily_usage": (
                data.get("daily_usage")
                or data.get("quota")
                or (data.get("user") or {}).get("daily_usage")
                or {}
            ),
            "verified": True,
        }

    # Explicit invalid/expired token from backend -> force logout locally
    low_err = (err or "").lower()
    logical_status = data.get("status") if isinstance(data, dict) else None
    if logical_status in (401, 403) or any(tok in low_err for tok in ("401", "403", "expired", "invalid token", "unauthorized")):
        clear_auth_session()
        return None

    # Offline / backend unreachable (or `me` action not yet deployed) -> keep non-expired Keyring session
    return get_auth_session()


def build_apps_script_http_client(
    web_app_url: str,
    *,
    timeout: float = 45.0,
    transport: Optional[httpx.BaseTransport] = None,
) -> httpx.Client:
    """Build an httpx.Client that proxies OpenAI `/chat/completions` to Apps Script `/exec`.

    - Rewrites `/chat/completions` URL to the GAS Web App `/exec` URL.
    - Injects `"action": "chat"` and the user's live `"token"` from OS Keyring so GAS
      verifies identity and accounts against `user_daily_usage` (Free / Echo quota).
    - Translates GAS logical error payloads (`{"status": 429, "error": "daily_limit_reached"}`
      or `401`) returned over HTTP 200 into real HTTP 4xx status codes so OpenAI/LangChain
      raises `RateLimitError` / `AuthenticationError` cleanly.
    """
    target_url = web_app_url.strip()

    def _inject_chat_action_and_token(request: httpx.Request) -> None:
        if not request.url.path.endswith("/chat/completions"):
            return
        request.url = httpx.URL(target_url)
        try:
            raw = request.read()
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if isinstance(body, dict):
                body.setdefault("action", "chat")
                if not body.get("token"):
                    try:
                        from secrets_store import get_auth_token

                        tok = get_auth_token()
                    except Exception:
                        tok = ""
                    if not tok:
                        auth_hdr = (request.headers.get("authorization") or "").strip()
                        if auth_hdr.lower().startswith("bearer "):
                            tok = auth_hdr[7:].strip()
                    if tok:
                        body["token"] = tok
                new_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
                request._content = new_bytes
                request.stream = httpx.ByteStream(new_bytes)
                request.headers["content-length"] = str(len(new_bytes))
                request.headers["content-type"] = "application/json"
        except Exception:
            pass

    def _translate_gas_logical_errors(response: httpx.Response) -> None:
        try:
            raw = response.read()
            if not raw:
                return
            data = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            return
        if not isinstance(data, dict):
            return
        logical_status = data.get("status")
        if isinstance(logical_status, int) and logical_status >= 400 and response.status_code < 400:
            err_code = str(data.get("error") or f"http_{logical_status}")
            err_msg = str(data.get("message") or err_code)
            err_payload = json.dumps(
                {"error": {"message": err_msg, "code": err_code, "type": err_code}},
                ensure_ascii=False,
            ).encode("utf-8")
            response.status_code = logical_status
            response._content = err_payload

    client_kwargs: Dict[str, Any] = {
        "follow_redirects": True,
        "timeout": timeout,
        "event_hooks": {
            "request": [_inject_chat_action_and_token],
            "response": [_translate_gas_logical_errors],
        },
    }
    if transport is not None:
        client_kwargs["transport"] = transport
    return httpx.Client(**client_kwargs)


def issue_prelogin_token(main_token: str = "") -> Tuple[bool, str, str]:
    """Request a low-limit, device-bound `prelogin_stt` JWT from GAS and persist it in SQLite."""
    tok = (main_token or "").strip()
    if not tok:
        try:
            from secrets_store import get_auth_token

            tok = get_auth_token()
        except Exception:
            tok = ""
    if not tok:
        return False, "", "Not signed in."

    fields = _current_device_auth_fields()
    if not fields.get("device_fingerprint"):
        return False, "", "Could not compute device fingerprint."

    ok, data, err = _post_apps_script(
        {
            "action": "issue_prelogin_token",
            "token": tok,
            **fields,
        },
        timeout=15.0,
    )
    if not ok:
        return False, "", err
    pre_tok = _extract_prelogin_token(data)
    if not pre_tok:
        return False, "", "Backend did not return a prelogin_token."
    try:
        from device_identity import save_prelogin_token

        save_prelogin_token(pre_tok)
    except Exception:
        pass
    return True, pre_tok, ""


def transcribe_via_prelogin_backend(
    audio_path: str,
    *,
    language: Optional[str] = None,
    model: str = "whisper-large-v3-turbo",
) -> Tuple[bool, str, str]:
    """Transcribe voice BEFORE OS Keyring unlocks using the device-bound, low-limit `prelogin_jwt`."""
    p = Path(audio_path)
    if not p.is_file():
        return False, "", f"Audio file not found: {audio_path}"

    from device_identity import clear_prelogin_token, get_device_fingerprint, get_prelogin_token

    pre_tok = get_prelogin_token()
    if not pre_tok:
        return False, "", "No valid pre-login device token stored."

    suffix = p.suffix.lower()
    mime = "audio/wav" if suffix == ".wav" else "audio/mpeg"
    encoded = base64.b64encode(p.read_bytes()).decode("ascii")

    payload: Dict[str, Any] = {
        "action": "prelogin_transcribe",
        "prelogin_token": pre_tok,
        "device_fingerprint": get_device_fingerprint(),
        "audioBase64": encoded,
        "fileName": p.name,
        "mimeType": mime,
        "model": model,
    }
    if language and language.strip().lower() not in ("auto", "bilingual", "both"):
        payload["language"] = language.strip()

    ok, data, err = _post_apps_script(payload, timeout=45.0)
    if not ok:
        low = (err or "").lower()
        logical_status = data.get("status") if isinstance(data, dict) else None
        if logical_status in (401, 403) and any(
            k in low for k in ("revoked", "invalid", "mismatch", "expired")
        ):
            clear_prelogin_token()
        return False, "", err
    return True, str(data.get("text") or "").strip(), ""


def prelogin_llm_extract_password(
    transcript: str,
    *,
    language: str = "ar",
) -> Tuple[bool, Dict[str, Any], str]:
    """Use the scoped, device-bound `prelogin_jwt` to extract a spoken login password via GAS (`action: 'prelogin_llm'`).

    ONLY used when the device is locked/GDM AND no local Ollama model is installed.
    """
    clean_text = (transcript or "").strip()
    if not clean_text:
        return False, {}, "Empty transcript."

    from device_identity import clear_prelogin_token, get_device_fingerprint, get_prelogin_token

    pre_tok = get_prelogin_token()
    if not pre_tok:
        return False, {}, "No valid pre-login device token stored."

    ok, data, err = _post_apps_script(
        {
            "action": "prelogin_llm",
            "prelogin_token": pre_tok,
            "device_fingerprint": get_device_fingerprint(),
            "transcript": clean_text[:400],
            "language": (language or "ar").strip().lower(),
        },
        timeout=25.0,
    )
    if not ok:
        low = (err or "").lower()
        logical_status = data.get("status") if isinstance(data, dict) else None
        if logical_status in (401, 403) and any(
            k in low for k in ("revoked", "invalid", "mismatch", "expired")
        ):
            clear_prelogin_token()
        return False, {}, err

    inner = data.get("result") if isinstance(data.get("result"), dict) else data
    return (
        True,
        {
            "is_login": bool(inner.get("is_login")),
            "password": str(inner.get("password") or ""),
            "reply": str(inner.get("reply") or "").strip(),
        },
        "",
    )


def transcribe_via_backend(
    audio_path: str,
    *,
    language: Optional[str] = None,
    model: str = "whisper-large-v3-turbo",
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
    }
    if language and language.strip().lower() not in ("auto", "bilingual", "both"):
        payload["language"] = language.strip()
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
        _open_url_in_existing_window(auth_url)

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
            **_current_device_auth_fields(),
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
    prelogin_tok = _extract_prelogin_token(data)
    save_auth_session(user, token=token, prelogin_token=prelogin_tok)
    if token and not prelogin_tok:
        issue_prelogin_token(token)

    # Sync subscription plan returned by backend (if any)
    sub_obj, plan_key, ends_at = _extract_subscription_info(data)
    if plan_key:
        _persist_verified_plan(plan_key, ends_at=ends_at, activate_mode=False)

    return (
        True,
        {
            **user,
            "picture": picture_url,
            "avatar_path": avatar_local_path,
            "is_new_user": bool(data.get("is_new_user", False)),
            "subscription": sub_obj,
            "plan_key": plan_key,
            "ends_at": ends_at,
        },
        "",
    )


# ==============================================================================
#  FAWATERAK PAYMENT CHECKOUT & VERIFICATION (SERVER-SIDE REDIRECT VIA GAS)
# ==============================================================================

_FAILED_PAYMENT_TOKENS = ("fail", "declin", "reject", "cancel", "expir", "unsuccessful", "denied", "error")
_VERIFY_RATE_LOCK = threading.Lock()
_VERIFY_TIMESTAMPS: list[float] = []


def check_verify_payment_cooldown(
    *,
    max_per_minute: int = 2,
    min_gap_sec: float = 25.0,
    consume: bool = True,
) -> Tuple[bool, int]:
    """Rate-limit manual payment verification to at most `max_per_minute` calls / 60s.

    Returns `(allowed, wait_seconds)`. When `allowed` is True and `consume` is True,
    records the call timestamp.
    """
    now = time.monotonic()
    with _VERIFY_RATE_LOCK:
        # Drop entries older than 60 seconds
        cutoff = now - 60.0
        _VERIFY_TIMESTAMPS[:] = [ts for ts in _VERIFY_TIMESTAMPS if ts > cutoff]

        if len(_VERIFY_TIMESTAMPS) >= max_per_minute:
            wait = max(1, int(round(60.0 - (now - _VERIFY_TIMESTAMPS[0]) + 0.5)))
            return False, wait

        if _VERIFY_TIMESTAMPS and (now - _VERIFY_TIMESTAMPS[-1]) < min_gap_sec:
            wait = max(1, int(round(min_gap_sec - (now - _VERIFY_TIMESTAMPS[-1]) + 0.5)))
            return False, wait

        if consume:
            _VERIFY_TIMESTAMPS.append(now)
        return True, 0


def check_existing_echo_subscription() -> Tuple[bool, Dict[str, Any], str]:
    """Query Apps Script (`me` + any pending invoice) BEFORE creating a new checkout.

    Prevents duplicate checkouts if the user already paid (e.g. via Fawry/Webhook)
    while `Upgrade` was still shown on screen.
    """
    from secrets_store import get_auth_token

    token = get_auth_token()
    if not token or _is_jwt_expired(token):
        return False, {}, "Please sign in first before upgrading to GENO Echo."

    sess = verify_auth_session()
    if not sess:
        return False, {}, "Your session expired. Please sign in again."

    if sess.get("plan_key") == "echo" and not sess.get("subscription_expired"):
        return (
            True,
            {
                "active_echo": True,
                "paid": True,
                "ends_at": str(sess.get("ends_at") or ""),
                "subscription": sess.get("subscription") or {},
            },
            "",
        )
    return True, {"active_echo": False, "paid": False}, ""


def start_fawaterak_checkout_session(
    *,
    plan_name: str = "echo",
    open_browser: bool = True,
) -> Tuple[bool, Dict[str, Any], str]:
    """Interactive GUI checkout starter:
    1. First checks live backend status (`me` + pending invoice) — if already active Echo,
       returns `already_active=True` without creating a new invoice!
    2. Otherwise creates a Fawaterak checkout with GAS `payment_return` URLs, persists
       `pending_payment_invoice_id`, and opens the checkout URL in the user's browser.
    """
    ok_chk, chk_info, chk_err = check_existing_echo_subscription()
    if not ok_chk:
        return False, {}, chk_err
    if chk_info.get("active_echo"):
        return True, {**chk_info, "already_active": True}, ""

    ok_co, co_info, co_err = create_fawaterak_checkout(plan_name=plan_name)
    if not ok_co:
        return False, co_info, co_err

    invoice_id = co_info["invoice_id"]
    checkout_url = co_info["checkout_url"]
    _set_pending_invoice_id(invoice_id)

    if open_browser:
        _open_url_in_existing_window(checkout_url)

    return True, {**co_info, "already_active": False}, ""


def _is_failed_payment_status(status: str) -> bool:
    low = str(status or "").strip().lower()
    if not low or low in ("pending", "processing", "open", "paid", "success", "succeeded", "completed"):
        return False
    return any(tok in low for tok in _FAILED_PAYMENT_TOKENS)


def _get_pending_invoice_id() -> str:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        return (UserPreferenceManager.get_value("pending_payment_invoice_id", "") or "").strip()
    except Exception:
        return ""


def _set_pending_invoice_id(invoice_id: str) -> None:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("pending_payment_invoice_id", str(invoice_id or "").strip())
    except Exception:
        pass


def _build_gas_payment_return_urls() -> Dict[str, str]:
    """Build permanent Google Apps Script `doGet` return URLs (works even if GENO is closed)."""
    base = get_backend_url().strip()
    if not base:
        return {}
    sep = "&" if "?" in base else "?"
    return {
        "redirect_url": f"{base}{sep}action=payment_return&result=success",
        "success_url": f"{base}{sep}action=payment_return&result=success",
        "fail_url": f"{base}{sep}action=payment_return&result=failed",
        "pending_url": f"{base}{sep}action=payment_return&result=pending",
    }


def _persist_verified_plan(plan_key: str, *, ends_at: str = "", activate_mode: bool = True) -> None:
    """Persist server-verified subscription plan & expiry to SQLite and notify running daemon."""
    plan_id = "echo_plan" if plan_key == "echo" else "free_plan"
    plan_display = "Echo" if plan_key == "echo" else "Free"
    clean_ends = str(ends_at or "").strip()
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("plan", plan_id)
        UserPreferenceManager.update_preference("subscription_plan", plan_display)
        UserPreferenceManager.update_preference("subscription_ends_at", clean_ends)
        if activate_mode:
            UserPreferenceManager.update_preference("ai_mode", "subscription")
    except Exception as exc:
        log.debug("Could not persist verified subscription plan: %s", exc)
    try:
        from ipc import GenoIPCClient

        reload_payload: Dict[str, Any] = {"plan": plan_id, "llm_reconfigure": True}
        if activate_mode:
            reload_payload["ai_mode"] = "subscription"
        GenoIPCClient().reload_settings(reload_payload)
    except Exception:
        pass


def create_fawaterak_checkout(
    plan_name: str = "echo",
    *,
    redirect_url: str = "",
    success_url: str = "",
    fail_url: str = "",
    pending_url: str = "",
) -> Tuple[bool, Dict[str, Any], str]:
    """Request a Fawaterak API v3 checkout URL from Apps Script (`action: 'create_checkout'`)."""
    from secrets_store import get_auth_token

    token = get_auth_token()
    if not token or _is_jwt_expired(token):
        return False, {}, "Please sign in first before upgrading to GENO Echo."

    gas_urls = _build_gas_payment_return_urls()
    eff_redirect = (redirect_url or gas_urls.get("redirect_url") or "").strip()
    eff_success = (success_url or gas_urls.get("success_url") or eff_redirect).strip()
    eff_fail = (fail_url or gas_urls.get("fail_url") or eff_redirect).strip()
    eff_pending = (pending_url or gas_urls.get("pending_url") or eff_redirect).strip()

    payload: Dict[str, Any] = {
        "action": "create_checkout",
        "token": token,
        "plan_name": (plan_name or "echo").strip().lower(),
    }
    if eff_redirect:
        payload["redirect_url"] = eff_redirect
    if eff_success:
        payload["success_url"] = eff_success
    if eff_fail:
        payload["fail_url"] = eff_fail
    if eff_pending:
        payload["pending_url"] = eff_pending

    ok, data, err = _post_apps_script(payload, timeout=30.0)
    if not ok:
        return False, data, err

    inner = data.get("data") if isinstance(data.get("data"), dict) else data
    checkout_url = str(
        inner.get("checkout_url")
        or inner.get("url")
        or inner.get("payment_url")
        or data.get("checkout_url")
        or ""
    ).strip()
    invoice_id = str(
        inner.get("invoice_id")
        or inner.get("invoiceId")
        or data.get("invoice_id")
        or ""
    ).strip()

    if not checkout_url or not invoice_id:
        return False, data, "Backend did not return a valid Fawaterak checkout URL or invoice ID."

    return (
        True,
        {
            "invoice_id": invoice_id,
            "invoice_key": str(inner.get("invoice_key") or data.get("invoice_key") or "").strip(),
            "checkout_url": checkout_url,
            "amount": inner.get("amount", data.get("amount")),
            "currency": str(inner.get("currency") or data.get("currency") or "").strip(),
            "status": str(inner.get("status") or data.get("status") or "pending").strip().lower(),
        },
        "",
    )


def verify_fawaterak_payment(invoice_id: str) -> Tuple[bool, Dict[str, Any], str]:
    """Verify a Fawaterak invoice via Apps Script (`action: 'verify_payment'`) and activate Echo if paid."""
    from secrets_store import get_auth_token

    clean_inv = str(invoice_id or "").strip()
    if not clean_inv:
        return False, {}, "Missing invoice ID."

    token = get_auth_token()
    if not token or _is_jwt_expired(token):
        return False, {}, "Your session expired. Please sign in again to verify payment."

    ok, data, err = _post_apps_script(
        {
            "action": "verify_payment",
            "token": token,
            "invoice_id": clean_inv,
        },
        timeout=25.0,
    )
    if not ok:
        return False, data, err

    inner = data.get("data") if isinstance(data.get("data"), dict) else data
    raw_status = str(
        inner.get("payment_status")
        or data.get("payment_status")
        or inner.get("invoice_status")
        or data.get("invoice_status")
        or inner.get("status")
        or data.get("status")
        or ""
    ).strip().lower()
    if raw_status.isdigit():
        # Guard against Apps Script returning HTTP status `200` in `"status"`
        pay_obj = inner.get("payment") if isinstance(inner.get("payment"), dict) else {}
        raw_status = str(pay_obj.get("status") or ("paid" if data.get("paid") else "pending")).strip().lower()

    raw_paid = inner.get("paid", data.get("paid", False))
    paid_flag = (
        raw_paid is True
        or raw_paid == 1
        or str(raw_paid).strip().lower() in ("1", "true", "yes", "paid")
    )
    paid = paid_flag or raw_status in ("paid", "success", "completed")
    sub_obj = inner.get("subscription") if isinstance(inner.get("subscription"), dict) else data.get("subscription")
    pay_obj = inner.get("payment") if isinstance(inner.get("payment"), dict) else data.get("payment")
    ends_at = str(
        (sub_obj.get("ends_at") or sub_obj.get("expires_at") or "") if isinstance(sub_obj, dict) else ""
    ).strip()

    if paid:
        _set_pending_invoice_id("")
        _persist_verified_plan("echo", ends_at=ends_at, activate_mode=True)
    elif _is_failed_payment_status(raw_status):
        if _get_pending_invoice_id() == clean_inv:
            _set_pending_invoice_id("")

    return (
        True,
        {
            "paid": paid,
            "status": "paid" if paid else (raw_status or "pending"),
            "invoice_id": clean_inv,
            "ends_at": ends_at,
            "payment": pay_obj if isinstance(pay_obj, dict) else {},
            "subscription": sub_obj if isinstance(sub_obj, dict) else {},
            "raw": data,
        },
        "",
    )


def run_fawaterak_checkout_flow(
    *,
    plan_name: str = "echo",
    open_browser: bool = True,
    timeout_sec: float = 300.0,
    poll_interval_sec: float = 15.0,
    cancel_event: Optional[threading.Event] = None,
    wake_event: Optional[threading.Event] = None,
    on_checkout_url: Optional[Callable[[str, str], None]] = None,
    on_status: Optional[Callable[[str], None]] = None,
) -> Tuple[bool, Dict[str, Any], str]:
    """Server-directed Fawaterak checkout flow (NO local HTTP server needed):
    1. Call `create_checkout` on Apps Script with GAS `payment_return` URLs (works even if GENO closes
       or user pays asynchronously via Fawry/Aman hours later).
    2. Persist `pending_payment_invoice_id` so startup/focus sync activates Echo automatically later.
    3. Open checkout URL in the user's existing browser window.
    4. Gently poll `verify_payment` (and verify immediately when `wake_event` fires on window focus).
    """
    def _emit_status(msg: str) -> None:
        if callable(on_status):
            try:
                on_status(msg)
            except Exception:
                pass

    _emit_status("Creating secure Fawaterak checkout...")

    ok_co, co_info, co_err = create_fawaterak_checkout(plan_name=plan_name)
    if not ok_co:
        return False, co_info, co_err

    invoice_id = co_info["invoice_id"]
    checkout_url = co_info["checkout_url"]
    _set_pending_invoice_id(invoice_id)

    if callable(on_checkout_url):
        try:
            on_checkout_url(checkout_url, invoice_id)
        except Exception:
            pass

    if open_browser:
        _open_url_in_existing_window(checkout_url)

    amt = co_info.get("amount")
    cur = co_info.get("currency") or ""
    price_hint = f" ({amt} {cur})".strip() if amt is not None and cur else ""
    _emit_status(f"Complete payment in your browser{price_hint} — waiting for confirmation...")

    deadline = time.monotonic() + max(30.0, float(timeout_sec))
    interval = max(8.0, float(poll_interval_sec))
    next_poll = time.monotonic() + interval
    consecutive_errors = 0
    max_polls = 15
    poll_count = 0

    while time.monotonic() < deadline and poll_count < max_polls:
        if cancel_event is not None and cancel_event.is_set():
            return False, {"paid": False, "invoice_id": invoice_id, "status": "cancelled"}, "Payment checkout cancelled."

        # Wait up to 0.4s at a time so cancel_event and wake_event respond immediately
        if wake_event is not None:
            woke = wake_event.wait(timeout=0.4)
            if woke:
                wake_event.clear()
        else:
            time.sleep(0.4)
            woke = False

        now = time.monotonic()
        if woke or now >= next_poll:
            if woke:
                _emit_status("Checking payment status with Fawaterak...")
            next_poll = now + interval
            poll_count += 1

            ok_v, v_info, v_err = verify_fawaterak_payment(invoice_id)
            log.info(
                "Fawaterak verify_payment(%s) [poll %d/%d, focus=%s]: ok=%s paid=%s status=%s err=%s",
                invoice_id,
                poll_count,
                max_polls,
                woke,
                ok_v,
                v_info.get("paid") if isinstance(v_info, dict) else False,
                v_info.get("status") if isinstance(v_info, dict) else "",
                v_err,
            )
            if ok_v:
                consecutive_errors = 0
                if v_info.get("paid"):
                    _emit_status("Payment confirmed! GENO Echo is now active.")
                    return True, {**co_info, **v_info, "plan": "echo_plan"}, ""
                st = str(v_info.get("status") or "pending").lower()
                if _is_failed_payment_status(st):
                    return (
                        False,
                        {**co_info, **v_info},
                        f"Payment was declined or failed ({st}, Invoice #{invoice_id}).",
                    )
            else:
                consecutive_errors += 1
                if consecutive_errors >= 2:
                    return (
                        False,
                        {"paid": False, "invoice_id": invoice_id, "status": "error"},
                        f"Verification error (Invoice #{invoice_id}): {v_err}",
                    )

    return (
        False,
        {"paid": False, "invoice_id": invoice_id, "status": "pending"},
        f"Payment pending (Invoice #{invoice_id}) — Fawry/kiosk payments activate GENO Echo automatically once paid.",
    )
