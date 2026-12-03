"""Stable Linux device fingerprinting, lock-screen detection, and pre-login token storage.

Purpose:
  Before the user signs into their Linux desktop (GDM / lock screen), GNOME Keyring
  is locked, so neither Cloud API keys nor the primary Membership JWT can be read.
  GENO solves hands-free voice sign-in with a strict 2-tier pre-login fallback:
    1. Local Offline Whisper (if installed — 100% offline, zero network)
    2. Scoped, low-limit, device-bound `prelogin_jwt` stored in SQLite (`chmod 0600`)
       and validated on every request against the server-hashed device fingerprint.

Security notes:
  - Uses stable, non-root hardware/OS signals (`/etc/machine-id`, DMI board/product,
    non-randomized wired MAC, CPU model, Linux UID) — NEVER volatile values like `$PWD`
    or randomized Wi-Fi MACs.
  - The raw fingerprint hash is sent to GAS during login/token issuance and on every
    `prelogin_transcribe` call; GAS computes `SHA-256(SERVER_SALT + fingerprint)` and
    verifies it matches the signed `dev_fp` claim inside the JWT.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import platform
import socket
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

_CACHED_FINGERPRINT: Optional[str] = None

_VIRTUAL_NET_PREFIXES = (
    "lo",
    "docker",
    "br-",
    "veth",
    "virbr",
    "tailscale",
    "wg",
    "tun",
    "tap",
    "vbox",
    "vmnet",
    "zt",
)


def _read_first_line(path: Path) -> str:
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0].strip()
    except Exception:
        pass
    return ""


def _read_stable_wired_mac() -> str:
    """Return the first permanent (non-randomized) physical NIC MAC address on Linux."""
    net_dir = Path("/sys/class/net")
    if not net_dir.is_dir():
        return ""

    wired_cands: list[str] = []
    other_cands: list[str] = []
    try:
        for iface in sorted(net_dir.iterdir(), key=lambda p: p.name):
            name = iface.name
            if any(name.startswith(pref) for pref in _VIRTUAL_NET_PREFIXES):
                continue
            # Only trust real hardware devices (have a `device` symlink in sysfs)
            if not (iface / "device").exists():
                continue
            # `addr_assign_type == 0` means permanent hardware MAC (not OS-randomized!)
            assign_type = _read_first_line(iface / "addr_assign_type")
            if assign_type and assign_type != "0":
                continue
            mac = _read_first_line(iface / "address").lower()
            if not mac or mac == "00:00:00:00:00:00":
                continue
            if name.startswith(("en", "eth")):
                wired_cands.append(mac)
            else:
                other_cands.append(mac)
    except OSError:
        return ""

    if wired_cands:
        return wired_cands[0]
    if other_cands:
        return other_cands[0]
    return ""


def _read_cpu_model() -> str:
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    _, _, val = line.partition(":")
                    return val.strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def get_device_fingerprint_components() -> Dict[str, str]:
    """Collect stable, non-root-readable hardware/OS identifiers for this Linux machine."""
    machine_id = (
        _read_first_line(Path("/etc/machine-id"))
        or _read_first_line(Path("/var/lib/dbus/machine-id"))
    )
    dmi_root = Path("/sys/class/dmi/id")
    components = {
        "machine_id": machine_id,
        "board_vendor": _read_first_line(dmi_root / "board_vendor"),
        "board_name": _read_first_line(dmi_root / "board_name"),
        "product_name": _read_first_line(dmi_root / "product_name"),
        "mac": _read_stable_wired_mac(),
        "cpu": _read_cpu_model(),
        "uid": str(getattr(os, "getuid", lambda: 0)()),
    }
    return components


def get_device_fingerprint(*, force_refresh: bool = False) -> str:
    """Return a stable 64-char SHA-256 hex fingerprint representing this device + Linux user."""
    global _CACHED_FINGERPRINT
    if _CACHED_FINGERPRINT and not force_refresh:
        return _CACHED_FINGERPRINT
    comps = get_device_fingerprint_components()
    canonical = json.dumps(comps, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    _CACHED_FINGERPRINT = digest
    return digest


def get_device_label() -> str:
    """Short human-readable device name stored in Supabase for token management."""
    host = (socket.gethostname() or "linux-pc").strip()
    return host[:64]


def _decode_jwt_payload(token: str) -> Dict[str, Any]:
    parts = (token or "").strip().split(".")
    if len(parts) < 2:
        return {}
    payload_b64 = parts[1]
    pad = "=" * ((4 - len(payload_b64) % 4) % 4)
    try:
        raw = base64.urlsafe_b64decode(payload_b64 + pad)
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def is_prelogin_token_expired(token: str, *, skew_seconds: int = 30) -> bool:
    claims = _decode_jwt_payload(token)
    exp = claims.get("exp")
    if exp is None:
        return False
    try:
        return float(exp) <= (time.time() + skew_seconds)
    except (TypeError, ValueError):
        return False


def _harden_db_permissions() -> None:
    """Ensure the local SQLite database file is readable only by its owner (`chmod 0600`)."""
    try:
        from database.db_manager import DatabaseManager

        db_path = Path(DatabaseManager.get_db_path())
        if db_path.is_file():
            os.chmod(db_path, 0o600)
    except Exception:
        pass


def save_prelogin_token(token: str) -> bool:
    """Persist the low-limit, device-bound pre-login JWT in SQLite (`chmod 0600`)."""
    clean = (token or "").strip()
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("prelogin_jwt", clean)
        _harden_db_permissions()
        return True
    except Exception as exc:
        log.debug("Could not store prelogin_jwt in SQLite: %s", exc)
        return False


def get_prelogin_token() -> str:
    """Read the scoped pre-login JWT from SQLite; returns '' if absent or expired."""
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        tok = (UserPreferenceManager.get_value("prelogin_jwt", "") or "").strip()
        if not tok or is_prelogin_token_expired(tok):
            return ""
        return tok
    except Exception as exc:
        log.debug("Could not read prelogin_jwt from SQLite: %s", exc)
        return ""


def clear_prelogin_token() -> None:
    """Erase the scoped pre-login JWT from SQLite (called on logout or revocation)."""
    save_prelogin_token("")


def is_screen_locked_or_gdm() -> bool:
    """Return True if the machine is currently on GDM login greeter or a locked desktop session."""
    if not os.name == "posix":
        return False

    # 1. Check systemd-logind sessions for this user + greeter state
    try:
        uid = str(os.getuid())
        proc = subprocess.run(
            ["loginctl", "list-sessions", "--no-legend"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            user_sessions: list[str] = []
            greeter_active = False
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                sid, s_uid, s_user = parts[0], parts[1], parts[2]
                if s_user in ("gdm", "gdm-greeter", "lightdm", "sddm"):
                    greeter_active = True
                elif s_uid == uid:
                    user_sessions.append(sid)

            # No graphical session yet, or only greeter is active -> pre-login!
            if greeter_active and not user_sessions:
                return True

            has_unlocked_graphical = False
            for sid in user_sessions:
                info = subprocess.run(
                    [
                        "loginctl",
                        "show-session",
                        sid,
                        "-p",
                        "Type",
                        "-p",
                        "Active",
                        "-p",
                        "LockedHint",
                        "-p",
                        "Class",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                )
                if info.returncode != 0:
                    continue
                kv: Dict[str, str] = {}
                for row in info.stdout.splitlines():
                    if "=" in row:
                        k, _, v = row.partition("=")
                        kv[k.strip()] = v.strip().lower()
                if kv.get("Class") == "greeter":
                    greeter_active = True
                    continue
                if kv.get("Type") in ("wayland", "x11"):
                    if kv.get("LockedHint") == "yes":
                        return True
                    if kv.get("Active") == "yes":
                        has_unlocked_graphical = True

            if greeter_active and not has_unlocked_graphical:
                return True
            if has_unlocked_graphical:
                return False
    except Exception:
        pass

    # 2. Fallback heuristic: no graphical display socket yet (booted via systemd linger before login)
    rt_dir = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if not has_display:
        has_display = (
            os.path.exists(os.path.join(rt_dir, "wayland-0"))
            or os.path.exists("/tmp/.X11-unix/X0")
        )
    return not has_display


def is_keyring_locked_or_prelogin() -> bool:
    """Return True when the session is on GDM/lock screen OR OS Keyring cannot unlock secrets."""
    if is_screen_locked_or_gdm():
        return True
    try:
        from secrets_store import get_auth_token, is_keyring_available

        if not is_keyring_available():
            return True
        # If SQLite says the user logged in AND we have a prelogin_jwt, yet Keyring returns empty
        # (locked GNOME Keyring), treat as pre-login/locked keyring state.
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        logged_flag = (UserPreferenceManager.get_value("auth_logged_in", "false") or "false").strip().lower() == "true"
        if logged_flag and not get_auth_token() and bool(get_prelogin_token()):
            return True
    except Exception:
        pass
    return False
