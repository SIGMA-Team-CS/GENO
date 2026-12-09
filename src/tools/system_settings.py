"""TOOL: system_settings

Unified Linux/Ubuntu desktop settings, connectivity, clipboard, screenshot,
and live hardware status tool.

Supported actions:
    Status & Info:
        - system_status      : Time/date, battery (any BAT* or Desktop), CPU, RAM,
                               disk, volume, brightness, Wi-Fi & Bluetooth status.
        - display_info       : Connected displays (Wayland-safe + xrandr fallback).
    Display & GNOME Settings:
        - brightness_get / brightness_set / brightness_up / brightness_down (value: 0..100)
        - theme_get / theme_dark / theme_light / theme_toggle
        - dnd_get / dnd_on / dnd_off / dnd_toggle
        - night_light_get / night_light_on / night_light_off / night_light_toggle
        - notify             : Desktop notification (`title`, `text` / `message`).
        - screenshot         : Save a timestamped screenshot to `~/Pictures/Screenshots`.
    Connectivity:
        - wifi_on / wifi_off / wifi_status
        - bluetooth_on / bluetooth_off / bluetooth_status / bluetooth_connect (`text` = MAC or name)
    Clipboard (Wayland `wl-copy`/`wl-paste` + X11 `xclip`/`xsel` fallback):
        - clipboard_get
        - clipboard_set (`text` required)
"""

from __future__ import annotations

import datetime
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import psutil

try:
    from .audio_media import _get_volume_state
except ImportError:
    from audio_media import _get_volume_state  # type: ignore[no-redef]


def _run(cmd: list[str], timeout: int = 8, input_text: Optional[str] = None) -> tuple[bool, str]:
    if not isinstance(cmd, (list, tuple)) or not cmd:
        return False, "Error: Command must be a non-empty list."
    exe = str(cmd[0] or "").strip()
    if not exe:
        return False, "Error: Executable name cannot be empty."
    if not shutil.which(exe):
        return False, f"Required command '{exe}' is not installed."
    safe_cmd = [str(part) for part in cmd]
    safe_timeout = max(1, int(timeout)) if isinstance(timeout, (int, float)) else 8
    try:
        proc = subprocess.run(
            safe_cmd,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=safe_timeout,
            check=False,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        return proc.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, f"Command '{exe}' timed out after {safe_timeout}s."
    except FileNotFoundError:
        return False, f"Required command '{exe}' was not found."
    except PermissionError:
        return False, f"Permission denied while executing '{exe}'."
    except OSError as exc:
        return False, f"OS error running '{exe}': {exc}"
    except Exception as exc:
        return False, f"Unexpected error running '{exe}': {exc}"


def _parse_int_value(
    value: object,
    *,
    min_val: int = 0,
    max_val: int = 100,
    default: Optional[int] = None,
) -> tuple[bool, int | str]:
    """Safely parse an integer within `[min_val, max_val]` without crashing on bad inputs."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if default is not None:
            return True, max(min_val, min(max_val, int(default)))
        return False, f"Error: 'value' must be an integer between {min_val} and {max_val}."
    if isinstance(value, bool):
        return False, f"Error: 'value' must be an integer between {min_val} and {max_val}."
    try:
        cleaned = value.strip().rstrip("%").strip() if isinstance(value, str) else value
        parsed = int(round(float(cleaned)))
    except (TypeError, ValueError, OverflowError):
        return False, f"Error: Invalid integer value {value!r}; expected {min_val}..{max_val}."
    if not (min_val <= parsed <= max_val):
        return False, f"Error: 'value' ({parsed}) must be between {min_val} and {max_val}."
    return True, parsed


def _gsettings_get(schema: str, key: str) -> tuple[bool, str]:
    ok, out = _run(["gsettings", "get", schema, key])
    return ok, out.strip().strip("'\"")


def _gsettings_set(schema: str, key: str, value: str) -> tuple[bool, str]:
    return _run(["gsettings", "set", schema, key, value])


def _get_brightness_pct() -> tuple[bool, str]:
    """Read real display brightness (NEVER keyboard/LAN LEDs).

    Order:
    1. `brightnessctl -c backlight` (laptop / built-in panels in `/sys/class/backlight`)
    2. GNOME Settings Daemon Power Screen D-Bus property (returns >=0 when supported)
    3. `ddcutil getvcp 10` (external desktop monitors supporting DDC/CI)
    """
    if shutil.which("brightnessctl"):
        ok_cur, cur = _run(["brightnessctl", "-c", "backlight", "get"])
        ok_max, mx = _run(["brightnessctl", "-c", "backlight", "max"])
        if ok_cur and ok_max:
            try:
                pct = round((int(cur) / max(int(mx), 1)) * 100)
                return True, f"{pct}%"
            except ValueError:
                pass

    if shutil.which("gdbus"):
        ok_g, out_g = _run(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.gnome.SettingsDaemon.Power",
                "--object-path",
                "/org/gnome/SettingsDaemon/Power",
                "--method",
                "org.freedesktop.DBus.Properties.Get",
                "org.gnome.SettingsDaemon.Power.Screen",
                "Brightness",
            ],
            timeout=3,
        )
        if ok_g:
            # gdbus prints variants like `(<int32 50>,)`, `(<uint32 50>,)`, `(<50>,)`, or `(<-1>,)`.
            # Match the numeric value inside `<...>` so type prefixes like `int32` are never captured.
            m = re.search(r"<\s*(?:[A-Za-z0-9_]+\s+)?(-?\d+)\s*>", out_g)
            if m:
                val = int(m.group(1))
                if 0 <= val <= 100:
                    return True, f"{val}%"

    if shutil.which("ddcutil"):
        ok_d, out_d = _run(["ddcutil", "--terse", "getvcp", "10"], timeout=5)
        if ok_d:
            # Terse format: `VCP 10 C <current> <max>`
            m = re.search(r"\bVCP\s+10\s+\S+\s+(\d+)\s+(\d+)", out_d)
            if m:
                cur_v, max_v = int(m.group(1)), max(int(m.group(2)), 1)
                pct = round((cur_v / max_v) * 100)
                return True, f"{pct}%"

    return (
        False,
        "No controllable backlight device found (desktop/external monitor without DDC/CI; install `ddcutil` for external monitor brightness).",
    )


def _set_brightness_pct(value: Optional[int] = None, *, delta: Optional[int] = None) -> tuple[bool, str]:
    """Set or adjust real display brightness (strictly `-c backlight`, GNOME D-Bus, or `ddcutil`)."""
    if shutil.which("brightnessctl"):
        ok_chk, _ = _run(["brightnessctl", "-c", "backlight", "max"])
        if ok_chk:
            if delta is not None:
                arg = f"+{delta}%" if delta >= 0 else f"{abs(delta)}%-"
            else:
                arg = f"{int(value or 0)}%"
            ok, out = _run(["brightnessctl", "-c", "backlight", "set", arg])
            if ok:
                _, cur = _get_brightness_pct()
                return True, f"Brightness set to {cur}."
            return False, out

    if delta is not None:
        ok_cur, cur_s = _get_brightness_pct()
        if not ok_cur:
            return False, cur_s
        try:
            base = int(cur_s.rstrip("%"))
        except ValueError:
            base = 50
        target = max(0, min(100, base + int(delta)))
    else:
        target = max(0, min(100, int(value or 0)))

    if shutil.which("gdbus"):
        ok_g, _ = _run(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.gnome.SettingsDaemon.Power",
                "--object-path",
                "/org/gnome/SettingsDaemon/Power",
                "--method",
                "org.freedesktop.DBus.Properties.Set",
                "org.gnome.SettingsDaemon.Power.Screen",
                "Brightness",
                f"<int32 {target}>",
            ],
            timeout=3,
        )
        if ok_g:
            ok_chk, cur_s = _get_brightness_pct()
            if ok_chk:
                return True, f"Brightness set to {cur_s}."

    if shutil.which("ddcutil"):
        ok_d, out_d = _run(["ddcutil", "setvcp", "10", str(target)], timeout=5)
        if ok_d:
            return True, f"Brightness set to {target}%."
        return False, out_d

    return (
        False,
        "No controllable backlight device found (desktop/external monitor without DDC/CI; install `ddcutil` for external monitor brightness).",
    )


def _read_battery_summary() -> str:
    """Read battery status from psutil or any `/sys/class/power_supply/BAT*` node."""
    try:
        bat = psutil.sensors_battery()
        if bat is not None:
            pct = int(round(bat.percent))
            plugged = "Charging/Plugged" if bat.power_plugged else "Discharging"
            return f"{pct}% ({plugged})"
    except Exception:
        pass

    ps_root = Path("/sys/class/power_supply")
    if ps_root.exists():
        for entry in sorted(ps_root.iterdir()):
            if entry.name.upper().startswith("BAT"):
                cap_file = entry / "capacity"
                stat_file = entry / "status"
                if cap_file.exists():
                    cap = cap_file.read_text(encoding="utf-8", errors="ignore").strip()
                    st = (
                        stat_file.read_text(encoding="utf-8", errors="ignore").strip()
                        if stat_file.exists()
                        else "Unknown"
                    )
                    return f"{cap}% ({st})"
    return "Desktop / AC Power (no battery)"


def _wifi_status() -> str:
    if not shutil.which("nmcli"):
        return "nmcli unavailable"
    ok, state = _run(["nmcli", "radio", "wifi"])
    if not ok:
        return state
    if state.strip().lower() != "enabled":
        return "OFF"
    ok_c, conns = _run(["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"])
    if ok_c:
        for line in conns.splitlines():
            if line.startswith("yes:"):
                ssid = line.split(":", 1)[1].strip()
                if ssid:
                    return f"ON (connected to {ssid})"
    return "ON (not connected)"


def _bluetooth_status() -> str:
    if shutil.which("bluetoothctl"):
        ok, out = _run(["bluetoothctl", "show"])
        if ok:
            powered = "Powered: yes" in out
            return "ON" if powered else "OFF"
    if shutil.which("rfkill"):
        ok, out = _run(["rfkill", "list", "bluetooth"])
        if ok:
            return "OFF" if "Soft blocked: yes" in out else "ON"
    return "unavailable"


def _bluetooth_set(on: bool) -> str:
    if shutil.which("bluetoothctl"):
        ok, out = _run(["bluetoothctl", "power", "on" if on else "off"])
        if ok:
            return f"Bluetooth turned {'ON' if on else 'OFF'}."
    if shutil.which("rfkill"):
        ok, out = _run(["rfkill", "unblock" if on else "block", "bluetooth"])
        if ok:
            return f"Bluetooth turned {'ON' if on else 'OFF'}."
        return f"Error: {out}"
    return "Error: Neither 'bluetoothctl' nor 'rfkill' is installed."


def _bluetooth_connect(target: str) -> str:
    target = (target or "").strip()
    if not target:
        return "Error: 'text' (Bluetooth MAC address or paired device name) is required."
    if not shutil.which("bluetoothctl"):
        return "Error: 'bluetoothctl' is not installed."

    mac = target
    matched_label = target
    if not re.fullmatch(r"([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}", target):
        ok_d, devices = _run(["bluetoothctl", "devices"])
        if not ok_d:
            return f"Error: Could not list Bluetooth devices ({devices})."

        parsed_devices: list[tuple[str, str]] = []
        for line in devices.splitlines():
            m = re.match(r"^\s*Device\s+((?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2})\s+(.+?)\s*$", line)
            if m:
                parsed_devices.append((m.group(1), m.group(2).strip()))

        low = target.lower()
        exact = [(m_addr, name) for m_addr, name in parsed_devices if name.lower() == low]
        prefix = [(m_addr, name) for m_addr, name in parsed_devices if name.lower().startswith(low)]
        partial = [(m_addr, name) for m_addr, name in parsed_devices if low in name.lower()]

        candidates = exact or prefix or partial
        if not candidates:
            return f"Error: No paired Bluetooth device matching '{target}'."
        if len(candidates) > 1:
            choices = ", ".join(f"{name} ({m_addr})" for m_addr, name in candidates[:5])
            return (
                f"Error: Multiple Bluetooth devices match '{target}': {choices}. "
                "Please specify the exact device name or MAC address."
            )
        mac, matched_label = candidates[0]

    ok, out = _run(["bluetoothctl", "connect", mac], timeout=12)
    return f"Bluetooth connected to {matched_label} ({mac})." if ok else f"Error: {out}"


def _clipboard_get() -> str:
    is_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
    cmds = (
        [["wl-paste", "--no-newline"], ["xclip", "-o", "-selection", "clipboard"], ["xsel", "-ob"]]
        if is_wayland
        else [["xclip", "-o", "-selection", "clipboard"], ["xsel", "-ob"], ["wl-paste", "--no-newline"]]
    )
    for cmd in cmds:
        if shutil.which(cmd[0]):
            ok, out = _run(cmd, timeout=3)
            if ok:
                return f"Clipboard contents:\n{out}" if out else "Clipboard is empty."
    try:
        import pyperclip

        val = pyperclip.paste()
        return f"Clipboard contents:\n{val}" if val else "Clipboard is empty."
    except Exception as exc:
        return f"Error: Could not read clipboard ({exc})."


def _clipboard_set(text: str) -> str:
    if not text:
        return "Error: 'text' is required for 'clipboard_set'."
    is_wayland = bool(os.environ.get("WAYLAND_DISPLAY"))
    cmds = (
        [["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]]
        if is_wayland
        else [["xclip", "-selection", "clipboard"], ["xsel", "-ib"], ["wl-copy"]]
    )
    for cmd in cmds:
        if shutil.which(cmd[0]):
            ok, out = _run(cmd, timeout=3, input_text=text)
            if ok:
                return "Copied text to clipboard."
    try:
        import pyperclip

        pyperclip.copy(text)
        return "Copied text to clipboard."
    except Exception as exc:
        return f"Error: Could not write clipboard ({exc})."


def _take_screenshot(save_path: str = "") -> str:
    if save_path.strip():
        target = Path(save_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        shots_dir = Path.home() / "Pictures" / "Screenshots"
        shots_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        target = shots_dir / f"GENO_Screenshot_{stamp}.png"

    is_wayland = (
        bool(os.environ.get("WAYLAND_DISPLAY"))
        or (os.environ.get("XDG_SESSION_TYPE") or "").strip().lower() == "wayland"
    )

    # On Wayland (Ubuntu GNOME / KDE / wlroots), prefer GENO's Wayland-native portal capture first
    # because X11 tools (`scrot`, `import`, `PIL.ImageGrab`) fail or capture black screens on Wayland.
    if is_wayland:
        try:
            try:
                from .screen_gui import capture_screenshot as _wayland_capture
            except ImportError:
                from screen_gui import capture_screenshot as _wayland_capture  # type: ignore[no-redef]

            saved, _dims = _wayland_capture(output_path=str(target))
            if Path(saved).is_file() and Path(saved).stat().st_size > 0:
                return f"Screenshot saved to {saved}"
        except Exception:
            pass

    cmds = (
        (
            ["grim", str(target)],
            ["spectacle", "-b", "-n", "-o", str(target)],
            ["gnome-screenshot", "-f", str(target)],
        )
        if is_wayland
        else (
            ["gnome-screenshot", "-f", str(target)],
            ["scrot", str(target)],
            ["import", "-window", "root", str(target)],
            ["grim", str(target)],
        )
    )
    for cmd in cmds:
        if shutil.which(cmd[0]):
            ok, _ = _run(cmd, timeout=8)
            if ok and target.is_file() and target.stat().st_size > 0:
                return f"Screenshot saved to {target}"

    if not is_wayland:
        try:
            from PIL import ImageGrab

            img = ImageGrab.grab()
            img.save(target)
            if target.is_file() and target.stat().st_size > 0:
                return f"Screenshot saved to {target}"
        except Exception as exc:
            return f"Error: Could not capture screenshot ({exc})."

    return "Error: Could not capture screenshot (no compatible Wayland/X11 screenshot backend succeeded)."


def _display_info() -> str:
    for cmd in (["gnome-randr", "query"], ["wlr-randr"], ["xrandr", "--query"]):
        if shutil.which(cmd[0]):
            ok, out = _run(cmd)
            if ok and out:
                if cmd[0] == "xrandr":
                    monitors = [
                        line for line in out.splitlines()
                        if " connected" in line or re.search(r"\d+x\d+.*\*", line)
                    ]
                    if monitors:
                        return "Connected Displays:\n" + "\n".join(monitors)
                return "Connected Displays:\n" + out[:600]

    drm = Path("/sys/class/drm")
    if drm.exists():
        connected = []
        for status_file in sorted(drm.glob("card*-*/status")):
            if status_file.read_text(encoding="utf-8", errors="ignore").strip() == "connected":
                connected.append(status_file.parent.name)
        if connected:
            return "Connected Displays: " + ", ".join(connected)
    return "Error: Unable to query connected displays."


def _safe_status_call(fn, fallback: str = "unavailable"):
    try:
        return fn()
    except Exception:
        return fallback


def _system_status() -> str:
    now = _safe_status_call(
        lambda: datetime.datetime.now().strftime("%Y-%m-%d %H:%M (%A)"),
        "unavailable",
    )
    battery = _safe_status_call(_read_battery_summary, "unavailable")
    cpu_str = _safe_status_call(lambda: f"{psutil.cpu_percent(interval=0.1):.0f}%", "unavailable")
    mem_str = _safe_status_call(
        lambda: (
            lambda m: f"{m.percent:.0f}% ({m.used / (1024**3):.1f}/{m.total / (1024**3):.1f} GB)"
        )(psutil.virtual_memory()),
        "unavailable",
    )
    disk_str = _safe_status_call(lambda: f"{psutil.disk_usage('/').percent:.0f}%", "unavailable")
    vol = _safe_status_call(lambda: _get_volume_state()[1], "unavailable")
    bright = _safe_status_call(
        lambda: (lambda res: res[1] if res[0] else "unavailable")(_get_brightness_pct()),
        "unavailable",
    )
    wifi = _safe_status_call(_wifi_status, "unavailable")
    bt = _safe_status_call(_bluetooth_status, "unavailable")
    theme_str = _safe_status_call(
        lambda: (
            lambda res: "Dark" if res[0] and res[1] == "prefer-dark" else "Light"
        )(_gsettings_get("org.gnome.desktop.interface", "color-scheme")),
        "unavailable",
    )

    return "\n".join(
        [
            f"Time: {now}",
            f"Battery: {battery}",
            f"CPU: {cpu_str} | RAM: {mem_str} | Disk: {disk_str}",
            f"Audio: {vol}",
            f"Brightness: {bright} | Theme: {theme_str}",
            f"Wi-Fi: {wifi} | Bluetooth: {bt}",
        ]
    )


def system_settings(
    action: str = "system_status",
    value: Optional[int] = None,
    text: str = "",
    title: str = "GENO",
) -> str:
    """Control Linux display/GNOME settings, Wi-Fi/Bluetooth, clipboard, screenshots & status."""
    act = (action or "system_status").strip().lower().replace("-", "_")

    if act in {"status", "system_status"}:
        return _system_status()

    # BRIGHTNESS
    if act == "brightness_get":
        ok, res = _get_brightness_pct()
        return f"Current brightness: {res}" if ok else f"Error: {res}"
    if act == "brightness_set":
        ok_v, parsed = _parse_int_value(value, min_val=0, max_val=100)
        if not ok_v:
            return str(parsed)
        ok, out = _set_brightness_pct(value=int(parsed))
        return out if ok else f"Error: {out}"
    if act in {"brightness_up", "brightness_down"}:
        ok_v, parsed = _parse_int_value(value, min_val=1, max_val=100, default=10)
        if not ok_v:
            return str(parsed)
        signed = int(parsed) if act == "brightness_up" else -int(parsed)
        ok, out = _set_brightness_pct(delta=signed)
        return out if ok else f"Error: {out}"

    # THEME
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
        return f"Switched theme to {'Dark' if target == 'prefer-dark' else 'Light'} Mode." if ok else f"Error: {out}"

    # DO NOT DISTURB
    if act == "dnd_get":
        ok, val = _gsettings_get("org.gnome.desktop.notifications", "show-banners")
        return f"Do Not Disturb is {'ON' if val == 'false' else 'OFF'}." if ok else f"Error: {val}"
    if act in {"dnd_on", "dnd_off", "dnd_toggle"}:
        if act == "dnd_toggle":
            _, cur = _gsettings_get("org.gnome.desktop.notifications", "show-banners")
            show_banners = "true" if cur == "false" else "false"
        else:
            show_banners = "false" if act == "dnd_on" else "true"
        ok, out = _gsettings_set("org.gnome.desktop.notifications", "show-banners", show_banners)
        return f"Do Not Disturb turned {'ON' if show_banners == 'false' else 'OFF'}." if ok else f"Error: {out}"

    # NIGHT LIGHT
    if act == "night_light_get":
        ok, val = _gsettings_get("org.gnome.settings-daemon.plugins.color", "night-light-enabled")
        return f"Night Light is {'ON' if val == 'true' else 'OFF'}." if ok else f"Error: {val}"
    if act in {"night_light_on", "night_light_off", "night_light_toggle"}:
        if act == "night_light_toggle":
            _, cur = _gsettings_get("org.gnome.settings-daemon.plugins.color", "night-light-enabled")
            enabled = "false" if cur == "true" else "true"
        else:
            enabled = "true" if act == "night_light_on" else "false"
        ok, out = _gsettings_set("org.gnome.settings-daemon.plugins.color", "night-light-enabled", enabled)
        return f"Night Light turned {'ON' if enabled == 'true' else 'OFF'}." if ok else f"Error: {out}"

    # DISPLAY / NOTIFY / SCREENSHOT
    if act == "display_info":
        return _display_info()
    if act == "notify":
        if not text.strip():
            return "Error: 'text' is required for 'notify'."
        ok, out = _run(["notify-send", title or "GENO", text.strip()])
        return f"Notification sent: {title} — {text.strip()}" if ok else f"Error: {out}"
    if act == "screenshot":
        return _take_screenshot(save_path=text)

    # WI-FI & BLUETOOTH
    if act == "wifi_status":
        return f"Wi-Fi: {_wifi_status()}."
    if act in {"wifi_on", "wifi_off"}:
        state = "on" if act == "wifi_on" else "off"
        ok, out = _run(["nmcli", "radio", "wifi", state])
        return f"Wi-Fi turned {state.upper()}." if ok else f"Error: {out}"
    if act == "bluetooth_status":
        return f"Bluetooth: {_bluetooth_status()}."
    if act == "bluetooth_on":
        return _bluetooth_set(True)
    if act == "bluetooth_off":
        return _bluetooth_set(False)
    if act == "bluetooth_connect":
        return _bluetooth_connect(text)

    # CLIPBOARD
    if act in {"clipboard_get", "get_clipboard"}:
        return _clipboard_get()
    if act in {"clipboard_set", "set_clipboard"}:
        return _clipboard_set(text)

    return (
        f"Error: Unknown setting action '{action}'. "
        "Valid actions: system_status, brightness_get/set/up/down, theme_get/dark/light/toggle, "
        "dnd_get/on/off/toggle, night_light_get/on/off/toggle, display_info, notify, screenshot, "
        "wifi_on/off/status, bluetooth_on/off/status/connect, clipboard_get/set."
    )


if __name__ == "__main__":
    import sys

    print("=== Running system_settings self-tests ===")
    # 1. Validation checks (100% non-destructive)
    assert "Error:" in system_settings("brightness_set", value=150)
    assert "Error:" in system_settings("notify", text="")
    assert "Error:" in system_settings("clipboard_set", text="")
    assert "Unknown setting action" in system_settings("nonexistent_action")
    print("[PASS] 1. Validation & unknown-action checks")

    # 2. Live non-destructive status reads
    print("\n--- Live System Status ---")
    print(system_settings("system_status"))
    print("\n--- Display Info ---")
    print(system_settings("display_info"))
    print("\n--- Theme / DND / Night Light ---")
    print(system_settings("theme_get"))
    print(system_settings("dnd_get"))
    print(system_settings("night_light_get"))

    if "--live" in sys.argv:
        print("\n--- Live Notification Test ---")
        print(system_settings("notify", title="GENO Test", text="system_settings self-test OK!"))
    else:
        print("\n(Run with `--live` to send a test desktop notification.)")
    print("=== system_settings self-tests complete! ===")
