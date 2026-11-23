"""TOOL: window_and_display

Controls Ubuntu / GNOME display, brightness, theme, focus mode (Do Not Disturb),
Night Light, desktop notifications, and screen lock / suspend using built-in
Linux tools (`brightnessctl`, `gsettings`, `loginctl`, `systemctl`, `xrandr`,
`notify-send`). Zero external Python dependencies.

Supported actions:
    - status              : Report brightness, theme (dark/light), Do Not Disturb,
                            and Night Light in one summary.
    - brightness_get      : Get current screen brightness percentage.
    - brightness_set      : Set brightness to `value` (0..100).
    - brightness_up       : Increase brightness by `value`% (default: 10).
    - brightness_down     : Decrease brightness by `value`% (default: 10).
    - theme_get           : Get GNOME theme (`dark` or `light`).
    - theme_dark          : Switch Ubuntu GNOME to Dark Mode.
    - theme_light         : Switch Ubuntu GNOME to Light Mode.
    - theme_toggle        : Toggle between Dark and Light Mode.
    - dnd_get             : Check Do Not Disturb status.
    - dnd_on              : Enable Do Not Disturb (hide desktop notification banners).
    - dnd_off             : Disable Do Not Disturb (show notification banners).
    - dnd_toggle          : Toggle Do Not Disturb.
    - night_light_get     : Check GNOME Night Light status.
    - night_light_on      : Turn ON Night Light (warmer screen colors).
    - night_light_off     : Turn OFF Night Light.
    - night_light_toggle  : Toggle Night Light.
    - display_info        : Show connected monitors & resolutions (`xrandr`).
    - notify              : Show an Ubuntu desktop notification (`title`, `message`).
    - lock_screen         : Lock the current Ubuntu session (`loginctl lock-session`).
    - suspend             : Suspend/sleep the PC (requires `confirm` callback).

Parameters:
    action  (str)       : One of the supported actions above.
    value   (int | None): Percentage value for brightness actions (0..100).
    title   (str)       : Notification title (for `notify`).
    message (str)       : Notification body (for `notify`).
    confirm (Callable)  : Optional `confirm(action_desc) -> bool` required for `suspend`.

Returns:
    str : Human- and LLM-readable status or result message.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Callable, Optional


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> tuple[bool, str]:
    if not shutil.which(cmd[0]):
        return False, f"Required utility '{cmd[0]}' is not installed."
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
        )
        output = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode == 0, output
    except Exception as exc:
        return False, str(exc)


def _gsettings_get(schema: str, key: str) -> tuple[bool, str]:
    ok, out = _run_cmd(["gsettings", "get", schema, key])
    return ok, out.strip().strip("'\"")


def _gsettings_set(schema: str, key: str, value: str) -> tuple[bool, str]:
    return _run_cmd(["gsettings", "set", schema, key, value])


def _get_brightness_pct() -> tuple[bool, str]:
    ok_cur, cur = _run_cmd(["brightnessctl", "get"])
    ok_max, mx = _run_cmd(["brightnessctl", "max"])
    if ok_cur and ok_max and cur.isdigit() and mx.isdigit() and int(mx) > 0:
        pct = round(int(cur) * 100 / int(mx))
        return True, f"{pct}%"
    return False, cur or mx or "No controllable backlight device found."


def window_and_display(
    action: str,
    value: Optional[int] = None,
    title: str = "GENO",
    message: str = "",
    confirm: Optional[Callable[[str], bool]] = None,
) -> str:
    """Control Ubuntu/GNOME display, brightness, theme, DND, Night Light, and session."""
    act = action.strip().lower()

    # STATUS SUMMARY
    if act == "status":
        b_ok, b_val = _get_brightness_pct()
        t_ok, t_val = _gsettings_get("org.gnome.desktop.interface", "color-scheme")
        d_ok, d_val = _gsettings_get("org.gnome.desktop.notifications", "show-banners")
        n_ok, n_val = _gsettings_get("org.gnome.settings-daemon.plugins.color", "night-light-enabled")
        theme = "dark" if t_val == "prefer-dark" else ("light" if t_ok else "unknown")
        dnd = "ON" if (d_ok and d_val == "false") else ("OFF" if d_ok else "unknown")
        night = "ON" if (n_ok and n_val == "true") else ("OFF" if n_ok else "unknown")
        return (
            "Display & Desktop Status:\n"
            f"- Brightness: {b_val if b_ok else 'Unavailable'}\n"
            f"- Theme: {theme}\n"
            f"- Do Not Disturb: {dnd}\n"
            f"- Night Light: {night}"
        )

    # BRIGHTNESS
    if act == "brightness_get":
        ok, res = _get_brightness_pct()
        return f"Current brightness: {res}" if ok else f"Error: {res}"

    if act == "brightness_set":
        if value is None or not (0 <= int(value) <= 100):
            return "Error: 'value' must be an integer between 0 and 100."
        ok, out = _run_cmd(["brightnessctl", "set", f"{int(value)}%"])
        return f"Brightness set to {int(value)}%." if ok else f"Error: {out}"

    if act in {"brightness_up", "brightness_down"}:
        step = max(1, min(int(value if value is not None else 10), 100))
        arg = f"+{step}%" if act == "brightness_up" else f"{step}%-"
        ok, out = _run_cmd(["brightnessctl", "set", arg])
        if not ok:
            return f"Error: {out}"
        _, current = _get_brightness_pct()
        return f"Brightness adjusted ({arg}). Current brightness: {current}"

    # THEME (DARK / LIGHT)
    if act == "theme_get":
        ok, val = _gsettings_get("org.gnome.desktop.interface", "color-scheme")
        if not ok:
            return f"Error: {val}"
        return "Current theme: dark" if val == "prefer-dark" else "Current theme: light"

    if act in {"theme_dark", "theme_light", "theme_toggle"}:
        if act == "theme_toggle":
            _, cur = _gsettings_get("org.gnome.desktop.interface", "color-scheme")
            target = "default" if cur == "prefer-dark" else "prefer-dark"
        else:
            target = "prefer-dark" if act == "theme_dark" else "default"
        ok, out = _gsettings_set("org.gnome.desktop.interface", "color-scheme", f"'{target}'")
        mode = "Dark" if target == "prefer-dark" else "Light"
        return f"Switched theme to {mode} Mode." if ok else f"Error: {out}"

    # DO NOT DISTURB
    if act == "dnd_get":
        ok, val = _gsettings_get("org.gnome.desktop.notifications", "show-banners")
        if not ok:
            return f"Error: {val}"
        return f"Do Not Disturb is {'ON' if val == 'false' else 'OFF'}."

    if act in {"dnd_on", "dnd_off", "dnd_toggle"}:
        if act == "dnd_toggle":
            _, cur = _gsettings_get("org.gnome.desktop.notifications", "show-banners")
            show_banners = "true" if cur == "false" else "false"
        else:
            show_banners = "false" if act == "dnd_on" else "true"
        ok, out = _gsettings_set("org.gnome.desktop.notifications", "show-banners", show_banners)
        state = "ON" if show_banners == "false" else "OFF"
        return f"Do Not Disturb turned {state}." if ok else f"Error: {out}"

    # NIGHT LIGHT
    if act == "night_light_get":
        ok, val = _gsettings_get("org.gnome.settings-daemon.plugins.color", "night-light-enabled")
        if not ok:
            return f"Error: {val}"
        return f"Night Light is {'ON' if val == 'true' else 'OFF'}."

    if act in {"night_light_on", "night_light_off", "night_light_toggle"}:
        if act == "night_light_toggle":
            _, cur = _gsettings_get("org.gnome.settings-daemon.plugins.color", "night-light-enabled")
            enabled = "false" if cur == "true" else "true"
        else:
            enabled = "true" if act == "night_light_on" else "false"
        ok, out = _gsettings_set("org.gnome.settings-daemon.plugins.color", "night-light-enabled", enabled)
        state = "ON" if enabled == "true" else "OFF"
        return f"Night Light turned {state}." if ok else f"Error: {out}"

    # DISPLAY INFO
    if act == "display_info":
        ok, out = _run_cmd(["xrandr", "--query"])
        if not ok:
            return f"Error: {out}"
        monitors = [
            line for line in out.splitlines()
            if " connected" in line or re.search(r"\d+x\d+.*\*", line)
        ]
        return "Connected Displays:\n" + ("\n".join(monitors) if monitors else out[:500])

    # NOTIFICATION
    if act == "notify":
        if not message.strip():
            return "Error: 'message' is required for 'notify'."
        ok, out = _run_cmd(["notify-send", title or "GENO", message.strip()])
        return f"Notification sent: {title} — {message.strip()}" if ok else f"Error: {out}"

    # LOCK SCREEN
    if act == "lock_screen":
        ok, out = _run_cmd(["loginctl", "lock-session"])
        return "Screen locked." if ok else f"Error: {out}"

    # SUSPEND (requires user confirmation)
    if act == "suspend":
        if confirm is None:
            return "Needs confirmation: suspend will put the computer to sleep."
        if not confirm("Put the computer to sleep (suspend)?"):
            return "Cancelled: suspend rejected by user."
        ok, out = _run_cmd(["systemctl", "suspend"])
        return "Suspending system..." if ok else f"Error: {out}"

    return (
        f"Error: Unknown action '{action}'. "
        "Valid actions: status, brightness_get/set/up/down, theme_get/dark/light/toggle, "
        "dnd_get/on/off/toggle, night_light_get/on/off/toggle, display_info, notify, lock_screen, suspend."
    )


if __name__ == "__main__":
    print("=== Running window_and_display self-tests ===")

    # 1. Validation & safety checks (always safe)
    assert "Error:" in window_and_display("brightness_set", value=150)
    assert "Error:" in window_and_display("notify", message="")
    assert "Needs confirmation" in window_and_display("suspend")
    assert "Cancelled" in window_and_display("suspend", confirm=lambda _: False)
    assert "Unknown action" in window_and_display("nonexistent_action")
    print("[PASS] 1. Validation & suspend confirmation guard")

    # 2. Non-destructive status read
    print("\n--- Current Desktop Status ---")
    print(window_and_display("status"))
    print("\n=== Self-tests complete! ===")
