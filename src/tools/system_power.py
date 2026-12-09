"""TOOL: system_power

Safe, passwordless Linux power & session control (works on Ubuntu GNOME/Wayland
and systemd desktops WITHOUT blocking on `sudo` passwords).

Supported actions:
    - lock     : Lock the current desktop session immediately (`loginctl lock-session`).
    - suspend  : Put the computer to sleep (`systemctl suspend`) — requires confirmation.
    - reboot   : Restart the computer (`systemctl reboot`) — requires confirmation.
    - shutdown : Power off the computer (`systemctl poweroff`) — requires confirmation.
    - logout   : Log out of the current desktop session — requires confirmation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from typing import Callable, Optional

ConfirmCallback = Callable[[str], bool]

DESTRUCTIVE_POWER_ACTIONS = frozenset({"suspend", "reboot", "restart", "shutdown", "poweroff", "logout"})

_ACTION_ALIASES: dict[str, str] = {
    "lock": "lock",
    "lock_screen": "lock",
    "lock screen": "lock",
    "sleep": "suspend",
    "suspend": "suspend",
    "reboot": "reboot",
    "restart": "reboot",
    "shutdown": "shutdown",
    "shut down": "shutdown",
    "shut_down": "shutdown",
    "poweroff": "shutdown",
    "power off": "shutdown",
    "power_off": "shutdown",
    "logout": "logout",
    "log out": "logout",
    "log_out": "logout",
    "sign_out": "logout",
}


def _run_cmd(cmd: list[str], timeout: int = 8) -> tuple[bool, str]:
    if not shutil.which(cmd[0]):
        return False, f"Required command '{cmd[0]}' is not installed."
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, f"Command '{' '.join(cmd)}' timed out."
    except Exception as exc:
        return False, str(exc)


def normalize_power_action(action: str) -> str:
    raw = (action or "").strip().lower().replace("-", "_")
    return _ACTION_ALIASES.get(raw, raw)


def system_power(
    action: str,
    confirm: Optional[ConfirmCallback] = None,
) -> str:
    """Control PC power & session state (`lock`, `suspend`, `reboot`, `shutdown`, `logout`)."""
    act = normalize_power_action(action)

    if act == "lock":
        for cmd in (
            ["loginctl", "lock-session"],
            ["dbus-send", "--type=method_call", "--dest=org.gnome.ScreenSaver", "/org/gnome/ScreenSaver", "org.gnome.ScreenSaver.Lock"],
            ["xdg-screensaver", "lock"],
        ):
            if shutil.which(cmd[0]):
                ok, out = _run_cmd(cmd)
                if ok:
                    return "Screen locked."
        return "Error: Could not lock screen (loginctl/gnome-screensaver unavailable)."

    prompts = {
        "suspend": "Put the computer to sleep (suspend)?",
        "reboot": "Restart (reboot) the computer?",
        "shutdown": "Shut down (power off) the computer?",
        "logout": "Log out of the current desktop session?",
    }

    if act in prompts:
        if confirm is None:
            return f"Needs confirmation: {prompts[act]}"
        if not confirm(prompts[act]):
            return f"Cancelled: {act} rejected by user."

        if act == "suspend":
            ok, out = _run_cmd(["systemctl", "suspend"])
            if not ok and "inhibitor" in out.lower():
                ok, out = _run_cmd(["systemctl", "suspend", "-i"])
            return "Suspending computer..." if ok else f"Error: {out}"

        if act == "reboot":
            if shutil.which("gnome-session-quit"):
                ok_g, _ = _run_cmd(["gnome-session-quit", "--reboot", "--no-prompt"])
                if ok_g:
                    return "Restarting computer..."
            ok, out = _run_cmd(["systemctl", "reboot"])
            if not ok and "inhibitor" in out.lower():
                ok, out = _run_cmd(["systemctl", "reboot", "-i"])
            return "Restarting computer..." if ok else f"Error: {out}"

        if act == "shutdown":
            if shutil.which("gnome-session-quit"):
                ok_g, _ = _run_cmd(["gnome-session-quit", "--power-off", "--no-prompt"])
                if ok_g:
                    return "Shutting down computer..."
            ok, out = _run_cmd(["systemctl", "poweroff"])
            if not ok and "inhibitor" in out.lower():
                ok, out = _run_cmd(["systemctl", "poweroff", "-i"])
            return "Shutting down computer..." if ok else f"Error: {out}"

        if act == "logout":
            if shutil.which("gnome-session-quit"):
                ok, out = _run_cmd(["gnome-session-quit", "--logout", "--no-prompt"])
                if ok:
                    return "Logging out of GNOME session..."
            user = os.environ.get("USER") or ""
            if user and shutil.which("loginctl"):
                ok, out = _run_cmd(["loginctl", "terminate-user", user])
                if ok:
                    return f"Logging out user '{user}'..."
                return f"Error: {out}"
            return "Error: Could not log out (gnome-session-quit / loginctl unavailable)."

    return (
        f"Error: Unknown power action '{action}'. "
        "Valid actions: lock, suspend, reboot, shutdown, logout."
    )


if __name__ == "__main__":
    print("=== Running system_power self-tests (100% safe — will NOT shut down your PC) ===")
    # 1. Alias normalization
    assert normalize_power_action("shut down") == "shutdown"
    assert normalize_power_action("restart") == "reboot"
    assert normalize_power_action("sleep") == "suspend"
    assert normalize_power_action("lock_screen") == "lock"
    assert normalize_power_action("log out") == "logout"
    print("[PASS] 1. Power action alias normalization")

    # 2. Mandatory confirmation guards for all destructive power actions
    for act in ("shutdown", "reboot", "suspend", "logout"):
        res_no_cb = system_power(act)
        assert "Needs confirmation" in res_no_cb, (act, res_no_cb)
        res_deny = system_power(act, confirm=lambda _: False)
        assert "Cancelled" in res_deny, (act, res_deny)
    print("[PASS] 2. Confirmation guards block shutdown/reboot/suspend/logout unless approved")

    # 3. Invalid action validation
    assert "Unknown power action" in system_power("fly_to_mars")
    print("[PASS] 3. Invalid action error handling")
    print("=== system_power self-tests complete! ===")
