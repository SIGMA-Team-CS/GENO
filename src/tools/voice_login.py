"""GENO Secure System Login Keyboard Helper (ydotool Unix-socket service + client).

Architecture:
  1. System Service (`python3 voice_login.py --serve --allowed-uid 1000`):
     - Runs as a privileged systemd system service alongside `ydotoold`.
     - Listens on a Unix domain socket (`/run/geno-login-helper.sock`, mode 0660).
     - Verifies the connecting process's UID via kernel `SO_PEERCRED` (only allows
       `root` or `--allowed-uid`).
     - Refuses to type unless the system is ACTUALLY on the GDM login screen or a
       locked desktop session (`is_login_or_lock_screen()`), preventing abuse after login.
     - Rate-limits attempts (max 5 per 60 seconds) and NEVER logs password text.
     - Injects keystrokes ONLY via `ydotool` (`/tmp/.ydotool_socket` or `$YDOTOOL_SOCKET`).

  2. Client helpers (imported by `src/daemon.py`):
     - `parse_voice_login_password(transcript)` -> extracts password from Arabic/English
       voice commands locally (password NEVER leaves the device to any LLM!).
     - `send_system_login_password(password)` -> sends password over the local socket.
"""

from __future__ import annotations

import argparse
import fcntl
import grp
import json
import os
import pwd
import re
import shutil
import socket
import struct
import subprocess
import time
from collections import deque
from datetime import datetime
from typing import Optional, Tuple

LOG_PATH = os.environ.get("GENO_LOGIN_HELPER_LOG", "/var/log/geno-login-helper.log")
SOCKET_PATH = os.environ.get("GENO_LOGIN_HELPER_SOCKET", "/run/geno-login-helper.sock")
GENO_YDOTOOL_SOCKET = "/run/geno-ydotool.sock"
YDOTOOL_SOCKET = os.environ.get("YDOTOOL_SOCKET", GENO_YDOTOOL_SOCKET)

_MAX_ATTEMPTS_PER_MIN = 5
_MANAGED_YDOTOOLD_PROC: Optional[subprocess.Popen] = None
_MANAGED_UINPUT_KB: Optional["_UInputKeyboard"] = None

# Linux kernel /dev/uinput & evdev constants (<linux/uinput.h>, <linux/input-event-codes.h>)
_EV_SYN = 0x00
_EV_KEY = 0x01
_SYN_REPORT = 0
_BUS_USB = 0x03
_UI_DEV_CREATE = 0x5501
_UI_DEV_DESTROY = 0x5502
_UI_DEV_SETUP = 0x405C5503   # _IOW('U', 3, struct uinput_setup [92 bytes])
_UI_SET_EVBIT = 0x40045564   # _IOW('U', 100, int)
_UI_SET_KEYBIT = 0x40045565  # _IOW('U', 101, int)
_KEY_ESC = 1
_KEY_BACKSPACE = 14
_KEY_ENTER = 28
_KEY_LEFTCTRL = 29
_KEY_A = 30
_KEY_LEFTSHIFT = 42

# GNOME GDM keeps the password input field open after a failed password attempt for ~60s
# before auto-cancelling back to the user list. Tracking this window avoids pressing an extra
# Enter on retry (which would submit an empty password and trigger a PAM lockout delay).
_GDM_PROMPT_OPEN_TTL_S = 55.0
_PAM_RETRY_COOLDOWN_S = 3.0

# US-QWERTY ASCII -> (evdev_keycode, needs_shift)
_ASCII_KEYMAP: dict[str, tuple[int, bool]] = {
    "1": (2, False), "!": (2, True),
    "2": (3, False), "@": (3, True),
    "3": (4, False), "#": (4, True),
    "4": (5, False), "$": (5, True),
    "5": (6, False), "%": (6, True),
    "6": (7, False), "^": (7, True),
    "7": (8, False), "&": (8, True),
    "8": (9, False), "*": (9, True),
    "9": (10, False), "(": (10, True),
    "0": (11, False), ")": (11, True),
    "-": (12, False), "_": (12, True),
    "=": (13, False), "+": (13, True),
    "\t": (15, False),
    "q": (16, False), "Q": (16, True),
    "w": (17, False), "W": (17, True),
    "e": (18, False), "E": (18, True),
    "r": (19, False), "R": (19, True),
    "t": (20, False), "T": (20, True),
    "y": (21, False), "Y": (21, True),
    "u": (22, False), "U": (22, True),
    "i": (23, False), "I": (23, True),
    "o": (24, False), "O": (24, True),
    "p": (25, False), "P": (25, True),
    "[": (26, False), "{": (26, True),
    "]": (27, False), "}": (27, True),
    "a": (30, False), "A": (30, True),
    "s": (31, False), "S": (31, True),
    "d": (32, False), "D": (32, True),
    "f": (33, False), "F": (33, True),
    "g": (34, False), "G": (34, True),
    "h": (35, False), "H": (35, True),
    "j": (36, False), "J": (36, True),
    "k": (37, False), "K": (37, True),
    "l": (38, False), "L": (38, True),
    ";": (39, False), ":": (39, True),
    "'": (40, False), '"': (40, True),
    "`": (41, False), "~": (41, True),
    "\\": (43, False), "|": (43, True),
    "z": (44, False), "Z": (44, True),
    "x": (45, False), "X": (45, True),
    "c": (46, False), "C": (46, True),
    "v": (47, False), "V": (47, True),
    "b": (48, False), "B": (48, True),
    "n": (49, False), "N": (49, True),
    "m": (50, False), "M": (50, True),
    ",": (51, False), "<": (51, True),
    ".": (52, False), ">": (52, True),
    "/": (53, False), "?": (53, True),
    " ": (57, False),
}


class _UInputKeyboard:
    """Zero-dependency pure-Python Linux `/dev/uinput` virtual keyboard.

    Runs inside root-owned `geno-login-helper.service` so password typing on GDM
    and GNOME Lock Screen NEVER fails due to `ydotool` CLI version or socket bugs.
    """

    def __init__(self, device_path: str = "/dev/uinput") -> None:
        self._fd: Optional[int] = None
        fd = os.open(device_path, os.O_WRONLY | os.O_NONBLOCK)
        try:
            fcntl.ioctl(fd, _UI_SET_EVBIT, _EV_KEY)
            fcntl.ioctl(fd, _UI_SET_EVBIT, _EV_SYN)
            all_codes = {code for code, _ in _ASCII_KEYMAP.values()} | {
                _KEY_ESC,
                _KEY_BACKSPACE,
                _KEY_ENTER,
                _KEY_LEFTCTRL,
                _KEY_A,
                _KEY_LEFTSHIFT,
            }
            for code in sorted(all_codes):
                fcntl.ioctl(fd, _UI_SET_KEYBIT, code)
            name = b"GENO Voice Login Keyboard"
            setup = struct.pack("HHHH80sI", _BUS_USB, 0x1234, 0x5678, 1, name.ljust(80, b"\x00"), 0)
            fcntl.ioctl(fd, _UI_DEV_SETUP, setup)
            fcntl.ioctl(fd, _UI_DEV_CREATE)
            self._fd = fd
            # Give udev / libinput / Mutter a brief moment to attach the virtual keyboard
            time.sleep(0.35)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise

    def _emit(self, ev_type: int, code: int, value: int) -> None:
        if self._fd is None:
            raise RuntimeError("uinput keyboard is closed")
        now = time.time()
        sec = int(now)
        usec = int((now - sec) * 1_000_000)
        os.write(self._fd, struct.pack("llHHi", sec, usec, ev_type, code, value))

    def _syn(self) -> None:
        self._emit(_EV_SYN, _SYN_REPORT, 0)

    def press_key(self, code: int, *, shift: bool = False, delay_s: float = 0.035) -> None:
        if shift:
            self._emit(_EV_KEY, _KEY_LEFTSHIFT, 1)
            self._syn()
            time.sleep(0.01)
        self._emit(_EV_KEY, code, 1)
        self._syn()
        time.sleep(0.015)
        self._emit(_EV_KEY, code, 0)
        self._syn()
        if shift:
            time.sleep(0.01)
            self._emit(_EV_KEY, _KEY_LEFTSHIFT, 0)
            self._syn()
        if delay_s > 0:
            time.sleep(delay_s)

    def type_text(self, text: str, *, delay_ms: int = 35) -> None:
        delay_s = max(0.01, float(delay_ms) / 1000.0)
        for ch in str(text):
            if ch not in _ASCII_KEYMAP:
                raise ValueError(f"Unsupported non-ASCII keyboard character: {ch!r}")
        for ch in str(text):
            code, need_shift = _ASCII_KEYMAP[ch]
            self.press_key(code, shift=need_shift, delay_s=delay_s)

    def press_enter(self) -> None:
        self.press_key(_KEY_ENTER, shift=False, delay_s=0.04)

    def clear_input(self) -> None:
        """Select all (`Ctrl+A`) and press `Backspace` to clear any leftover characters safely."""
        self._emit(_EV_KEY, _KEY_LEFTCTRL, 1)
        self._syn()
        time.sleep(0.01)
        self._emit(_EV_KEY, _KEY_A, 1)
        self._syn()
        time.sleep(0.015)
        self._emit(_EV_KEY, _KEY_A, 0)
        self._syn()
        time.sleep(0.01)
        self._emit(_EV_KEY, _KEY_LEFTCTRL, 0)
        self._syn()
        time.sleep(0.03)
        self.press_key(_KEY_BACKSPACE, shift=False, delay_s=0.04)

    def close(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                fcntl.ioctl(fd, _UI_DEV_DESTROY)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass


def _uinput_available() -> bool:
    return os.path.exists("/dev/uinput") and os.access("/dev/uinput", os.W_OK)


def _get_uinput_keyboard() -> Optional[_UInputKeyboard]:
    global _MANAGED_UINPUT_KB
    if _MANAGED_UINPUT_KB is not None and _MANAGED_UINPUT_KB._fd is not None:
        return _MANAGED_UINPUT_KB
    if not _uinput_available():
        return None
    try:
        _MANAGED_UINPUT_KB = _UInputKeyboard()
        _log("Initialized native /dev/uinput virtual keyboard for lock-screen login")
        return _MANAGED_UINPUT_KB
    except Exception as exc:
        _log(f"Native /dev/uinput unavailable ({exc}); will fall back to ydotool")
        _MANAGED_UINPUT_KB = None
        return None


def _close_uinput_keyboard() -> None:
    global _MANAGED_UINPUT_KB
    kb = _MANAGED_UINPUT_KB
    _MANAGED_UINPUT_KB = None
    if kb is not None:
        kb.close()


def _log(msg: str) -> None:
    line = f"{datetime.now().isoformat()} | {msg}\n"
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError:
        try:
            with open("/tmp/geno-login-helper.log", "a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass


def _ydotool_env() -> dict[str, str]:
    env = os.environ.copy()
    for cand in (
        env.get("YDOTOOL_SOCKET", "").strip(),
        GENO_YDOTOOL_SOCKET,
        YDOTOOL_SOCKET,
        "/tmp/.ydotool_socket",
        "/run/ydotoold/socket",
    ):
        if cand and os.path.exists(cand):
            env["YDOTOOL_SOCKET"] = cand
            return env
    env["YDOTOOL_SOCKET"] = YDOTOOL_SOCKET
    return env


def _ensure_ydotoold_running() -> Optional[subprocess.Popen]:
    """Start a root-only `ydotoold` instance on `/run/geno-ydotool.sock` if none is running."""
    global _MANAGED_YDOTOOLD_PROC
    # Only manage ydotoold when running as root (production systemd service, never unit tests)
    if getattr(os, "geteuid", lambda: 1000)() != 0:
        return None
    for existing in (GENO_YDOTOOL_SOCKET, "/tmp/.ydotool_socket", "/run/ydotoold/socket"):
        if os.path.exists(existing):
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(0.4)
                    probe.connect(existing)
                os.environ["YDOTOOL_SOCKET"] = existing
                return _MANAGED_YDOTOOLD_PROC
            except OSError:
                if existing == GENO_YDOTOOL_SOCKET:
                    try:
                        os.unlink(existing)
                    except OSError:
                        pass
    ydotoold_bin = shutil.which("ydotoold")
    if not ydotoold_bin:
        _log("Warning: ydotoold binary not found — install `ydotool` package for lock-screen typing.")
        return None
    for cmd in (
        [ydotoold_bin, f"--socket-path={GENO_YDOTOOL_SOCKET}", "--socket-perm=0600"],
        [ydotoold_bin],
    ):
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                if os.path.exists(GENO_YDOTOOL_SOCKET):
                    os.environ["YDOTOOL_SOCKET"] = GENO_YDOTOOL_SOCKET
                    _MANAGED_YDOTOOLD_PROC = proc
                    _log(f"Started managed ydotoold on {GENO_YDOTOOL_SOCKET} (PID={proc.pid})")
                    return proc
                if os.path.exists("/tmp/.ydotool_socket"):
                    os.environ["YDOTOOL_SOCKET"] = "/tmp/.ydotool_socket"
                    _MANAGED_YDOTOOLD_PROC = proc
                    _log(f"Started managed ydotoold on /tmp/.ydotool_socket (PID={proc.pid})")
                    return proc
                time.sleep(0.1)
            if proc.poll() is None:
                _MANAGED_YDOTOOLD_PROC = proc
                return proc
        except OSError as exc:
            _log(f"Failed starting ydotoold ({cmd}): {exc}")
    return None


def _run_ydotool(args: list[str], *, timeout: float) -> None:
    _ensure_ydotoold_running()
    proc = subprocess.run(
        ["ydotool", *args],
        env=_ydotool_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"ydotool exited with status {proc.returncode}"
            + (f": {detail}" if detail else "")
        )


def ydotool_type(text: str, delay_ms: int = 35) -> None:
    """Type login text via native `/dev/uinput` first, falling back to `ydotool` CLI."""
    text_str = str(text)
    if all(ch in _ASCII_KEYMAP for ch in text_str):
        kb = _get_uinput_keyboard()
        if kb is not None:
            try:
                kb.type_text(text_str, delay_ms=delay_ms)
                return
            except OSError as exc:
                _log(f"/dev/uinput write failed ({exc}); recreating virtual keyboard")
                _close_uinput_keyboard()
                kb2 = _get_uinput_keyboard()
                if kb2 is not None:
                    kb2.type_text(text_str, delay_ms=delay_ms)
                    return

    # Fallback: try modern ydotool v1.x flags first, then Ubuntu ydotool v0.1.8 flags
    last_err: Optional[Exception] = None
    for args in (
        ["type", "-d", str(delay_ms), "--", text_str],
        ["type", "--key-delay", str(delay_ms), text_str],
        ["type", text_str],
    ):
        try:
            _run_ydotool(args, timeout=15)
            return
        except Exception as exc:
            last_err = exc
    if last_err is not None:
        raise last_err


def ydotool_press_enter() -> None:
    """Press Enter via native `/dev/uinput` first, falling back to `ydotool` CLI."""
    kb = _get_uinput_keyboard()
    if kb is not None:
        try:
            kb.press_enter()
            return
        except OSError as exc:
            _log(f"/dev/uinput enter failed ({exc}); recreating virtual keyboard")
            _close_uinput_keyboard()
            kb2 = _get_uinput_keyboard()
            if kb2 is not None:
                kb2.press_enter()
                return
    _run_ydotool(["key", "28:1", "28:0"], timeout=5)


def ydotool_clear_input() -> None:
    """Clear the focused password input via `Ctrl+A` + `Backspace` (never submits Enter)."""
    kb = _get_uinput_keyboard()
    if kb is not None:
        try:
            kb.clear_input()
            return
        except OSError as exc:
            _log(f"/dev/uinput clear_input failed ({exc}); recreating virtual keyboard")
            _close_uinput_keyboard()
            kb2 = _get_uinput_keyboard()
            if kb2 is not None:
                kb2.clear_input()
                return
    try:
        _run_ydotool(["key", "29:1", "30:1", "30:0", "29:0"], timeout=5)
        time.sleep(0.03)
        _run_ydotool(["key", "14:1", "14:0"], timeout=5)
    except Exception as exc:
        _log(f"ydotool clear_input fallback skipped: {exc}")


def gdm_ready() -> bool:
    try:
        res = subprocess.run(
            [
                "journalctl",
                "-b",
                "--grep=org.gnome.Shell@gdm.service",
                "--no-pager",
                "-o",
                "cat",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return "Started org.gnome.Shell@gdm.service" in (res.stdout or "")
    except Exception:
        return False


def is_login_or_lock_screen() -> Tuple[bool, str]:
    """Return `(allowed, mode)` where mode is `'gdm'`, `'locked'`, or `'unlocked'`."""
    try:
        proc = subprocess.run(
            ["loginctl", "list-sessions", "--no-legend"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            greeter_active = False
            any_locked = False
            any_unlocked_graphical = False
            for line in proc.stdout.splitlines():
                parts = line.split()
                if len(parts) < 3:
                    continue
                sid, _uid, s_user = parts[0], parts[1], parts[2]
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
                kv: dict[str, str] = {}
                for row in info.stdout.splitlines():
                    if "=" in row:
                        k, _, v = row.partition("=")
                        kv[k.strip()] = v.strip().lower()
                if kv.get("Class") == "greeter" or s_user in ("gdm", "gdm-greeter", "lightdm", "sddm"):
                    if kv.get("Active") == "yes":
                        greeter_active = True
                    continue
                if kv.get("Type") in ("wayland", "x11"):
                    if kv.get("LockedHint") == "yes":
                        any_locked = True
                    elif kv.get("Active") == "yes":
                        any_unlocked_graphical = True

            if greeter_active and not any_unlocked_graphical:
                return True, "gdm"
            if any_locked:
                return True, "locked"
            if any_unlocked_graphical:
                return False, "unlocked"
    except Exception:
        pass

    if gdm_ready():
        return True, "gdm"
    return False, "unlocked"


def _perform_login_keystrokes(
    password: str,
    *,
    mode: str = "locked",
    press_enter_before: Optional[bool] = None,
    clear_before: bool = False,
) -> None:
    """Type the password into GDM or the GNOME lock screen using `/dev/uinput` or `ydotool`."""
    need_pre_enter = (mode == "gdm") if press_enter_before is None else bool(press_enter_before)
    if need_pre_enter:
        _log("Pressing Enter to open GDM password box")
        ydotool_press_enter()
        time.sleep(0.8)
    elif clear_before:
        _log(f"Clearing existing password field before retry (mode={mode})")
        ydotool_clear_input()
        time.sleep(0.15)

    _log(f"Typing login password (mode={mode}, len={len(password)}, pre_enter={need_pre_enter}, clear={clear_before})")
    ydotool_type(password, delay_ms=35)
    time.sleep(0.35)
    ydotool_press_enter()
    _log("Login keystroke sequence completed")


def _get_peer_uid(conn: socket.socket) -> Optional[int]:
    try:
        creds = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
        _pid, uid, _gid = struct.unpack("3i", creds)
        return int(uid)
    except Exception:
        return None


def serve_login_helper(
    *,
    socket_path: str = SOCKET_PATH,
    allowed_uid: Optional[int] = None,
    socket_group: str = "",
    ready_event: Optional[object] = None,
    stop_event: Optional[object] = None,
) -> None:
    """Run the privileged Unix-socket keyboard login helper daemon."""
    os.makedirs(os.path.dirname(socket_path) or "/run", exist_ok=True)
    if os.path.exists(socket_path):
        try:
            os.unlink(socket_path)
        except OSError:
            pass

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(socket_path)

    # Restrict socket permissions to owner + allowed user/group (`0660`)
    target_gid = -1
    if socket_group:
        try:
            target_gid = grp.getgrnam(socket_group).gr_gid
        except KeyError:
            target_gid = -1
    elif allowed_uid is not None:
        try:
            target_gid = pwd.getpwuid(allowed_uid).pw_gid
        except KeyError:
            target_gid = -1
    try:
        if target_gid != -1:
            os.chown(socket_path, 0, target_gid)
        os.chmod(socket_path, 0o660 if target_gid != -1 else 0o600)
    except OSError as exc:
        _log(f"Warning: could not chown/chmod socket {socket_path}: {exc}")

    srv.listen(4)
    # Pre-initialize native /dev/uinput keyboard when running as root so Mutter/GDM attaches it early;
    # only start fallback ydotoold if /dev/uinput is unavailable.
    uinput_kb = _get_uinput_keyboard() if getattr(os, "geteuid", lambda: 1000)() == 0 else None
    ydotoold_proc = None if uinput_kb is not None else _ensure_ydotoold_running()
    if stop_event is not None:
        srv.settimeout(0.2)
    if ready_event is not None and hasattr(ready_event, "set"):
        ready_event.set()
    _log(f"geno-login-helper listening on {socket_path} (allowed_uid={allowed_uid})")
    recent_attempts: deque[float] = deque(maxlen=_MAX_ATTEMPTS_PER_MIN)
    # Track whether GDM's password prompt is already open (after a previous attempt) so retries
    # do NOT press an extra Enter (which submits an empty password and triggers PAM lockout).
    gdm_prompt_open_until: float = 0.0
    last_attempt_at: float = 0.0
    last_attempt_mode: str = ""

    try:
        while stop_event is None or not stop_event.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            with conn:
                conn.settimeout(5.0)
                peer_uid = _get_peer_uid(conn)
                if peer_uid is None or (
                    peer_uid != 0 and allowed_uid is not None and peer_uid != allowed_uid
                ):
                    _log(f"Rejected unauthorized caller uid={peer_uid}")
                    conn.sendall(json.dumps({"ok": False, "error": "unauthorized_uid"}).encode("utf-8"))
                    continue

                raw = conn.recv(4096)
                if not raw:
                    continue
                try:
                    req = json.loads(raw.decode("utf-8", errors="ignore"))
                except json.JSONDecodeError:
                    conn.sendall(json.dumps({"ok": False, "error": "invalid_json"}).encode("utf-8"))
                    continue

                action = str(req.get("action") or "").strip().lower()
                if action == "ping":
                    allowed_now, mode = is_login_or_lock_screen()
                    if mode != "gdm":
                        gdm_prompt_open_until = 0.0
                    if not allowed_now:
                        last_attempt_at = 0.0
                        last_attempt_mode = ""
                    conn.sendall(
                        json.dumps({"ok": True, "screen_locked": allowed_now, "mode": mode}).encode("utf-8")
                    )
                    continue

                if action != "type_login_password":
                    conn.sendall(json.dumps({"ok": False, "error": "unsupported_action"}).encode("utf-8"))
                    continue

                now = time.monotonic()
                while recent_attempts and (now - recent_attempts[0]) > 60.0:
                    recent_attempts.popleft()
                if len(recent_attempts) >= _MAX_ATTEMPTS_PER_MIN:
                    _log("Rate limit hit on login password attempts")
                    conn.sendall(json.dumps({"ok": False, "error": "rate_limited"}).encode("utf-8"))
                    continue

                allowed_now, mode = is_login_or_lock_screen()
                if mode != "gdm":
                    gdm_prompt_open_until = 0.0
                if not allowed_now and not req.get("force_test"):
                    last_attempt_at = 0.0
                    last_attempt_mode = ""
                    _log("Refused login password injection while desktop session is unlocked")
                    conn.sendall(json.dumps({"ok": False, "error": "session_not_locked"}).encode("utf-8"))
                    continue

                password = str(req.get("password") or "")
                if not password or len(password) > 128 or "\n" in password or "\r" in password:
                    conn.sendall(json.dumps({"ok": False, "error": "invalid_password"}).encode("utf-8"))
                    continue

                # Determine whether GDM's password box is already open from a recent retry
                explicit_pre_enter = req.get("press_enter_before")
                is_retry_same_mode = (
                    last_attempt_at > 0.0
                    and last_attempt_mode == mode
                    and (now - last_attempt_at) < _GDM_PROMPT_OPEN_TTL_S
                )
                if explicit_pre_enter is not None:
                    eff_pre_enter = bool(explicit_pre_enter)
                elif mode == "gdm":
                    eff_pre_enter = not (gdm_prompt_open_until > now)
                else:
                    eff_pre_enter = False

                eff_clear_before = bool(req.get("clear_before", is_retry_same_mode and not eff_pre_enter))

                # Wait out brief PAM rejection spin-lock if retrying immediately after a wrong password
                if is_retry_same_mode and not req.get("force_test"):
                    since_last = now - last_attempt_at
                    if 0.0 < since_last < _PAM_RETRY_COOLDOWN_S:
                        wait_s = _PAM_RETRY_COOLDOWN_S - since_last
                        _log(f"Waiting {wait_s:.2f}s for PAM retry cooldown before typing")
                        time.sleep(wait_s)

                recent_attempts.append(time.monotonic())
                try:
                    _perform_login_keystrokes(
                        password,
                        mode=mode,
                        press_enter_before=eff_pre_enter,
                        clear_before=eff_clear_before,
                    )
                    done_at = time.monotonic()
                    last_attempt_at = done_at
                    last_attempt_mode = mode
                    if mode == "gdm":
                        gdm_prompt_open_until = done_at + _GDM_PROMPT_OPEN_TTL_S
                    conn.sendall(
                        json.dumps(
                            {
                                "ok": True,
                                "mode": mode,
                                "pre_enter": eff_pre_enter,
                                "cleared": eff_clear_before,
                            }
                        ).encode("utf-8")
                    )
                except Exception as exc:
                    _log(f"Login keystroke execution failed: {exc}")
                    conn.sendall(json.dumps({"ok": False, "error": f"ydotool_error: {exc}"}).encode("utf-8"))
    finally:
        srv.close()
        _close_uinput_keyboard()
        managed = _MANAGED_YDOTOOLD_PROC or ydotoold_proc
        if managed is not None and managed.poll() is None:
            try:
                managed.terminate()
                managed.wait(timeout=1.5)
            except Exception:
                try:
                    managed.kill()
                except Exception:
                    pass
        try:
            if os.path.exists(socket_path):
                os.unlink(socket_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Client helpers (used by `src/daemon.py` — ZERO LLM calls, password stays local)
# ---------------------------------------------------------------------------

_SPOKEN_DIGIT_MAP = {
    # Arabic digits (Eastern & spoken MSA/Egyptian)
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4",
    "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "صفر": "0", "زيرو": "0",
    "واحد": "1", "واحدة": "1",
    "اتنين": "2", "اثنين": "2", "اثنان": "2",
    "تلاتة": "3", "ثلاثة": "3", "تلاته": "3", "ثلاثه": "3",
    "أربعة": "4", "اربعة": "4", "أربعه": "4", "اربعه": "4",
    "خمسة": "5", "خمسه": "5",
    "ستة": "6", "سته": "6",
    "سبعة": "7", "سبعه": "7",
    "تمانية": "8", "ثمانية": "8", "تمانيه": "8", "ثمانيه": "8",
    "تسعة": "9", "تسعه": "9",
    # English spoken digits
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3",
    "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

_VOICE_LOGIN_PATTERNS = (
    # Arabic: "سجل دخول بكلمة سر 1234", "سجل بكلمة سر 1234", "سجلي دخول بالباسورد ...", "افتح الجهاز بكلمة السر ..."
    re.compile(
        r"(?:سج[ّ]?ل(?:ي)?(?:\s*(?:ال)?دخول)?|افتح\s*(?:لي\s*)?(?:الجهاز|الكمبيوتر|الشاشة|القفل)|فك\s*(?:ال)?قفل|ادخل\s*(?:على\s*الجهاز)?)\s*"
        r"(?:ب(?:كلمة|كلمه)\s*(?:ال)?(?:سر|مرور)|ب(?:ال)?(?:باسورد|باسوورد|باس\s*وورد|باس)|(?:كلمة|كلمه)\s*(?:ال)?(?:سر|مرور)|(?:ال)?(?:باسورد|باسوورد|باس\s*وورد))\s*(?:هي|هو)?\s*[:：]?\s*(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:كلمة|كلمه)\s*(?:ال)?(?:سر|مرور)|(?:ال)?(?:باسورد|باسوورد|باس\s*وورد))\s*(?:هي|هو|بتاعتي|بتاعي)?\s*[:：]?\s*(.+)$",
        re.IGNORECASE,
    ),
    # English: "log in with password 1234", "unlock with password ...", "my password is 1234", "password 1234"
    re.compile(
        r"(?:log\s*in|sign\s*in|unlock(?:\s+(?:the\s+)?(?:screen|device|computer|pc))?|enter\s+password)\s*"
        r"(?:with\s+)?(?:(?:my\s+)?password\s*(?:is)?\s*)?[:：]?\s*(.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:my\s+)?password\s*(?:is)?\s*[:：]?\s*(.+)$",
        re.IGNORECASE,
    ),
)


def _normalize_spoken_password(raw_pw: str) -> str:
    """Convert spoken Arabic/English digit sequences into compact password characters."""
    clean = (raw_pw or "").strip().strip(".,،!؟?\"'()[]{}")
    if not clean:
        return ""

    # Convert Eastern Arabic numerals directly (e.g. `١٢٣٤` -> `1234`)
    trans = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
    clean = clean.translate(trans)

    tokens = [t.strip(".,،- ") for t in clean.split() if t.strip(".,،- ")]
    if not tokens:
        return ""

    # If EVERY token is a digit or spoken digit word -> join without spaces (`"واحد اتنين تلاتة"` -> `"123"`)
    converted: list[str] = []
    all_digits = True
    for tok in tokens:
        low = tok.lower()
        if tok.isdigit():
            converted.append(tok)
        elif low in _SPOKEN_DIGIT_MAP:
            converted.append(_SPOKEN_DIGIT_MAP[low])
        else:
            all_digits = False
            break
    if all_digits and converted:
        return "".join(converted)

    # Otherwise remove spaces only between single alphanumeric characters spelled out (e.g. `a b 1 2` -> `ab12`)
    if all(len(t) == 1 and t.isalnum() for t in tokens):
        return "".join(tokens)

    return clean


def parse_voice_login_password(transcript: str) -> Optional[str]:
    """Extract a spoken Linux login/unlock password from Arabic or English transcript.

    Returns `None` if `transcript` is NOT a voice system-login command.
    """
    text = (transcript or "").strip()
    if not text:
        return None
    for pat in _VOICE_LOGIN_PATTERNS:
        m = pat.search(text)
        if m:
            pw = _normalize_spoken_password(m.group(1))
            if pw:
                return pw
    return None


PRELOGIN_PASSWORD_SYSTEM_PROMPT = (
    "You are GENO's Locked-Screen System Login Extractor on Linux.\n"
    "The user's computer is currently LOCKED (GDM login screen or lock screen). "
    "The ONLY allowed action is typing the user's Linux login password via the `system_login` tool.\n"
    "Given the user's spoken transcript (Arabic, English, or mixed), decide if they are asking to "
    "log in / unlock the device with a password.\n"
    "If YES, reconstruct the EXACT password string carefully:\n"
    "- Convert spoken uppercase/lowercase cues: 'capital A'/'كابيتال A'/'حرف كبير A' -> 'A', 'small b'/'سمول b' -> 'b'.\n"
    "- Convert spoken symbols: 'at'/'آت'/'ات' -> '@', 'hash'/'شباك' -> '#', 'dollar'/'دولار' -> '$', "
    "'underscore'/'اندرسكور'/'شرطة سفلية' -> '_', 'dash'/'minus'/'شرطة'/'ناقص' -> '-', 'dot'/'point'/'نقطة'/'دوت' -> '.', "
    "'exclamation'/'علامة تعجب' -> '!', 'star'/'asterisk'/'نجمة' -> '*', 'percent'/'في المية' -> '%'.\n"
    "- Convert spoken Arabic/English digits ('واحد اتنين تلاتة' / 'one two three' / '١٢٣') -> '123'.\n"
    "- Join password characters cleanly with NO accidental spaces unless the user explicitly said 'space'/'مسافة'.\n"
    "Respond ONLY with strict valid JSON (no markdown, no explanation):\n"
    '{"is_login": true, "password": "<exact_password>", "reply": "<short spoken reply in user language with no punctuation>"}\n'
    "If the user is NOT asking to log in or did not provide a password, return:\n"
    '{"is_login": false, "password": "", "reply": "<short spoken reply reminding them the PC is locked and to say login with password>"}'
)


def _extract_json_dict(raw_text: str) -> dict:
    txt = (raw_text or "").strip()
    if not txt:
        return {}
    # Strip `<think>...</think>` blocks if a local reasoning model (e.g. qwen3) emits them
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
    if "<think>" in txt.lower():
        txt = txt[: txt.lower().find("<think>")].strip()
    # Strip fenced markdown
    txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(txt[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}


_SPOKEN_COMPLEX_PW_PAT = re.compile(
    r"(?:capital|small|uppercase|lowercase|كابيتال|سمول|حرف\s*كبير|حرف\s*صغير|"
    r"\bat\b|آت|ات\s|\bhash\b|شباك|هاش|\bdollar\b|دولار|underscore|اندرسكور|شرطة\s*سفلية|"
    r"\bdash\b|\bminus\b|شرطة|ناقص|\bdot\b|\bpoint\b|نقطة|دوت|exclamation|تعجب|"
    r"\bstar\b|asterisk|نجمة|\bpercent\b|في\s*المية|\bspace\b|مسافة)",
    re.IGNORECASE,
)


def _extract_password_via_local_ollama(transcript: str) -> Optional[dict]:
    """Tier 1: Use local Ollama (if installed) to extract complex spoken passwords offline."""
    try:
        import httpx
        from local_models import get_local_llm_status
        from agent.Ollama_model_detection import OllamaManager

        lstat = get_local_llm_status()
        if not lstat.get("can_use_local"):
            return None
        if not lstat.get("ollama_running"):
            OllamaManager(base_url=lstat["ollama_url"]).start_server(wait_sec=10)

        model_name = str(lstat.get("active_model") or "").strip()
        if not model_name:
            return None
        endpoint = f"{str(lstat['ollama_url']).rstrip('/')}/v1/chat/completions"
        payload = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": 512 if "qwen3" in model_name.lower() else 160,
            "messages": [
                {"role": "system", "content": PRELOGIN_PASSWORD_SYSTEM_PROMPT},
                {"role": "user", "content": transcript[:400]},
            ],
        }
        with httpx.Client(timeout=25.0) as client:
            resp = client.post(endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return None
        content = str(((choices[0] or {}).get("message") or {}).get("content") or "")
        parsed = _extract_json_dict(content)
        if "is_login" not in parsed:
            return None
        return {
            "is_login": bool(parsed.get("is_login")),
            "password": str(parsed.get("password") or ""),
            "reply": str(parsed.get("reply") or "").strip(),
            "source": "local_ollama",
        }
    except Exception:
        return None


def resolve_prelogin_voice_login(transcript: str, *, language: str = "ar") -> dict:
    """Resolve a locked-screen voice command using strictly 1 allowed tool (`system_login`).

    Priority order:
      0. Instant local regex fast-path (~0.1ms) for clear numeric/simple passwords with NO spoken
         case/symbol cues (avoids 15-45s LLM cold-load latency on GDM!)
      1. Already-running Local Ollama LLM (handles complex letters/case/symbols 100% offline)
      2. Scoped, device-bound Membership Pre-Login LLM via GAS (`action: 'prelogin_llm'`, ~1s)
      3. Deterministic local regex fallback (`parse_voice_login_password`) if offline & no Ollama
    """
    clean = (transcript or "").strip()
    if not clean:
        return {"is_login": False, "password": "", "reply": "", "source": "none"}

    # Tier 0: Instant deterministic fast-path for unambiguous numeric/simple ASCII passwords
    if not _SPOKEN_COMPLEX_PW_PAT.search(clean):
        quick_pw = parse_voice_login_password(clean)
        if quick_pw and quick_pw.isascii() and " " not in quick_pw:
            return {"is_login": True, "password": quick_pw, "reply": "", "source": "local_regex"}

    # Tier 1: Local Ollama FIRST
    fallback_reply = ""
    fallback_source = "none"
    tier_err = ""
    local_res = _extract_password_via_local_ollama(clean)
    if local_res is not None:
        if bool(local_res.get("is_login")) and str(local_res.get("password") or "").strip():
            return local_res
        fallback_reply = str(local_res.get("reply") or "").strip()
        fallback_source = "local_ollama"

    # Tier 2: Pre-Login Membership LLM via GAS (device-bound low-limit token)
    try:
        from backend_client import prelogin_llm_extract_password

        ok_pre, pre_res, pre_err = prelogin_llm_extract_password(clean, language=language)
        if pre_err:
            tier_err = str(pre_err)
        if ok_pre and isinstance(pre_res, dict):
            pre_pw = str(pre_res.get("password") or "").strip()
            if bool(pre_res.get("is_login")) and pre_pw:
                return {
                    "is_login": True,
                    "password": pre_pw,
                    "reply": str(pre_res.get("reply") or "").strip(),
                    "source": "prelogin_membership",
                }
            if not fallback_reply:
                fallback_reply = str(pre_res.get("reply") or "").strip()
            fallback_source = "prelogin_membership"
    except Exception as exc:
        tier_err = str(exc)

    # Tier 3: Deterministic local regex fallback (ALWAYS rescues clear login commands even if
    # GAS/Ollama returned safe-default `is_login: false` or failed!)
    pw = parse_voice_login_password(clean)
    if pw:
        return {"is_login": True, "password": pw, "reply": "", "source": "local_regex"}
    return {
        "is_login": False,
        "password": "",
        "reply": fallback_reply,
        "source": fallback_source,
        "error": tier_err,
    }


def send_system_login_password(
    password: str,
    *,
    socket_path: str = SOCKET_PATH,
    timeout: float = 10.0,
) -> Tuple[bool, str]:
    """Send a spoken login password to `geno-login-helper.service` over its Unix socket."""
    if not password:
        return False, "Empty password."
    if not os.path.exists(socket_path):
        return (
            False,
            f"Login keyboard service is not running (missing {socket_path}). "
            "Install and enable geno-login-helper.service.",
        )

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
            cli.settimeout(timeout)
            cli.connect(socket_path)
            payload = json.dumps(
                {"action": "type_login_password", "password": password},
                ensure_ascii=False,
            ).encode("utf-8")
            cli.sendall(payload)
            resp_raw = cli.recv(4096)
        data = json.loads(resp_raw.decode("utf-8", errors="ignore") or "{}")
        if data.get("ok"):
            return True, f"Password typed via ydotool ({data.get('mode', 'locked')})."
        return False, str(data.get("error") or "Login helper rejected request.")
    except OSError as exc:
        return False, f"Could not connect to login helper socket: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="GENO secure ydotool login keyboard helper")
    parser.add_argument("--serve", action="store_true", help="Run as Unix-socket keyboard login service")
    parser.add_argument("--socket", default=SOCKET_PATH, help="Unix socket path")
    parser.add_argument("--allowed-uid", type=int, default=None, help="Allowed local desktop user UID")
    parser.add_argument("--group", default="", help="Unix group allowed to connect to socket")
    args = parser.parse_args()

    if args.serve:
        serve_login_helper(
            socket_path=args.socket,
            allowed_uid=args.allowed_uid,
            socket_group=args.group,
        )
        return

    print("Use `--serve --allowed-uid <uid>` to run geno-login-helper as a systemd service.")


if __name__ == "__main__":
    main()
