"""GNOME / Wayland helpers: .desktop lookup, MPRIS media players, brightness via D-Bus."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from geno.desktop import shell

log = logging.getLogger(__name__)

_HOME = Path.home()
DESKTOP_DIRS: List[Path] = [
    Path("/usr/share/applications"),
    Path("/usr/local/share/applications"),
    Path("/var/lib/snapd/desktop/applications"),
    Path("/var/lib/flatpak/exports/share/applications"),
    _HOME / ".local/share/flatpak/exports/share/applications",
    _HOME / ".local/share/applications",
]

_FIELD_CODE = re.compile(r"%[a-zA-Z]")
_MPRIS_PREFIX = "org.mpris.MediaPlayer2."


@dataclass(frozen=True)
class DesktopEntry:
    desktop_id: str  # e.g. "firefox.desktop"
    path: str
    name: str  # human readable name, e.g. "Firefox Web Browser"
    exec_name: str  # executable basename, e.g. "firefox"


def _exec_basename(exec_line: str) -> str:
    """Extract the executable basename from a .desktop Exec= line."""
    for token in _FIELD_CODE.sub("", exec_line).split():
        token = token.strip('"')
        if token == "env" or ("=" in token and not token.startswith("/")):
            continue
        return os.path.basename(token)
    return ""


def _parse_desktop_file(path: Path) -> Optional[DesktopEntry]:
    name = ""
    exec_line = ""
    in_main = False
    try:
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if line.startswith("["):
                in_main = line == "[Desktop Entry]"
                continue
            if not in_main or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key == "Name" and not name:
                name = value.strip()
            elif key == "Exec" and not exec_line:
                exec_line = value.strip()
            elif key in ("NoDisplay", "Hidden") and value.strip().lower() == "true":
                return None
            elif key == "Type" and value.strip() != "Application":
                return None
    except OSError:
        return None
    if not name or not exec_line:
        return None
    return DesktopEntry(
        desktop_id=path.name,
        path=str(path),
        name=name,
        exec_name=_exec_basename(exec_line),
    )


def list_desktop_entries(dirs: Optional[List[Path]] = None) -> List[DesktopEntry]:
    entries: dict[str, DesktopEntry] = {}
    for directory in dirs if dirs is not None else DESKTOP_DIRS:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.desktop")):
            entry = _parse_desktop_file(path)
            if entry:
                entries[entry.desktop_id] = entry  # later dirs (user) override
    return list(entries.values())


def find_desktop_entry(query: str, dirs: Optional[List[Path]] = None) -> Optional[DesktopEntry]:
    """Find the best matching application: exact > prefix > substring."""
    q = query.strip().lower()
    if not q:
        return None
    entries = list_desktop_entries(dirs)

    def keys(e: DesktopEntry) -> List[str]:
        stem = e.desktop_id.removesuffix(".desktop").lower()
        return [e.name.lower(), stem, stem.split(".")[-1], e.exec_name.lower()]

    for e in entries:
        if q in keys(e):
            return e
    for e in entries:
        if any(k.startswith(q) for k in keys(e)):
            return e
    for e in entries:
        if q in e.name.lower() or q in e.desktop_id.lower():
            return e
    return None


def launch_desktop_entry(entry: DesktopEntry) -> bool:
    if shell.tool_exists("gtk-launch"):
        res = shell.run(["gtk-launch", entry.desktop_id], timeout=10)
        if res.ok:
            return True
    if shell.tool_exists("gio"):
        res = shell.run(["gio", "launch", entry.path], timeout=10)
        if res.ok:
            return True
    if entry.exec_name and shell.tool_exists(entry.exec_name):
        return shell.spawn_detached([entry.exec_name])
    return False


# --------------------------------------------------------------------- MPRIS

def _gdbus_session(dest: str, path: str, method: str, *args: str, timeout: float = 5.0) -> shell.ShellResult:
    return shell.run(
        ["gdbus", "call", "--session", "--dest", dest, "--object-path", path, "--method", method, *args],
        timeout=timeout,
    )


def list_mpris_players() -> List[str]:
    res = _gdbus_session(
        "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus.ListNames"
    )
    if not res.ok:
        return []
    return re.findall(r"'(" + re.escape(_MPRIS_PREFIX) + r"[^']+)'", res.stdout)


def mpris_playback_status(player: str) -> str:
    res = _gdbus_session(
        player,
        "/org/mpris/MediaPlayer2",
        "org.freedesktop.DBus.Properties.Get",
        "org.mpris.MediaPlayer2.Player",
        "PlaybackStatus",
    )
    match = re.search(r"'(Playing|Paused|Stopped)'", res.stdout)
    return match.group(1) if match else ""


def pick_mpris_player() -> Optional[str]:
    """Prefer a player that is currently playing, else the first available."""
    players = list_mpris_players()
    for player in players:
        if mpris_playback_status(player) == "Playing":
            return player
    return players[0] if players else None


def mpris_call(player: str, method: str) -> shell.ShellResult:
    return _gdbus_session(player, "/org/mpris/MediaPlayer2", f"org.mpris.MediaPlayer2.Player.{method}")


# ---------------------------------------------------------------- Brightness

_POWER_DEST = "org.gnome.SettingsDaemon.Power"
_POWER_PATH = "/org/gnome/SettingsDaemon/Power"
_POWER_SCREEN_IFACE = "org.gnome.SettingsDaemon.Power.Screen"


def get_brightness() -> Optional[int]:
    res = _gdbus_session(
        _POWER_DEST,
        _POWER_PATH,
        "org.freedesktop.DBus.Properties.Get",
        _POWER_SCREEN_IFACE,
        "Brightness",
    )
    if not res.ok:
        return None
    match = re.search(r"(-?\d+)", res.stdout)
    if not match:
        return None
    value = int(match.group(1))
    return value if value >= 0 else None


def set_brightness(level: int) -> bool:
    level = max(0, min(100, int(level)))
    res = _gdbus_session(
        _POWER_DEST,
        _POWER_PATH,
        "org.freedesktop.DBus.Properties.Set",
        _POWER_SCREEN_IFACE,
        "Brightness",
        f"<int32 {level}>",
    )
    return res.ok
