"""Open and close desktop applications."""

from __future__ import annotations

import re

from geno.actions.base import ActionResult, fail, ok
from geno.desktop import gnome, shell

# Spoken names -> names that match installed .desktop entries.
ALIASES = {
    "browser": "firefox",
    "web browser": "firefox",
    "internet": "firefox",
    "files": "files",
    "file manager": "files",
    "file explorer": "files",
    "terminal": "terminal",
    "console": "terminal",
    "text editor": "text editor",
    "editor": "text editor",
    "settings": "settings",
    "calculator": "calculator",
    "code": "visual studio code",
    "vs code": "visual studio code",
    "vscode": "visual studio code",
    "chrome": "google chrome",
}

# Never kill these by voice.
PROTECTED_PROCESSES = frozenset(
    {
        "systemd", "init", "gnome-shell", "gdm", "gdm3", "xorg", "xwayland",
        "pipewire", "wireplumber", "pulseaudio", "dbus-daemon", "dbus-broker",
        "networkmanager", "sshd", "login", "gnome-session", "gnome-session-b",
        "python", "python3", "bash", "zsh", "sh",
    }
)

_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+-]{0,63}$")
_COMM_MAX = 15  # /proc/<pid>/comm is truncated to 15 characters


def _normalise(name: str) -> str:
    cleaned = " ".join(str(name).strip().lower().split())
    return ALIASES.get(cleaned, cleaned)


def open_app(app_name: str) -> ActionResult:
    query = _normalise(app_name)
    if not query or not _SAFE_NAME.match(query):
        return fail("I didn't catch a valid application name.")

    entry = gnome.find_desktop_entry(query)
    if entry and gnome.launch_desktop_entry(entry):
        return ok(f"Opening {entry.name}.", app=entry.name)

    binary = query.replace(" ", "-")
    if shell.tool_exists(binary) and shell.spawn_detached([binary]):
        return ok(f"Opening {query}.", app=query)
    return fail(f"I couldn't find an application called {query}.")


def close_app(app_name: str) -> ActionResult:
    query = _normalise(app_name)
    if not query or not _SAFE_NAME.match(query):
        return fail("I didn't catch a valid application name.")

    entry = gnome.find_desktop_entry(query)
    process = (entry.exec_name if entry and entry.exec_name else query.replace(" ", "-")).lower()
    process = process[:_COMM_MAX]

    if process in PROTECTED_PROCESSES:
        return fail(f"I won't close {process}; it's a protected system process.")

    res = shell.run(["pkill", "-x", "-i", "--", process], timeout=5)
    if res.ok:
        return ok(f"Closed {entry.name if entry else query}.", process=process)
    if res.returncode == 1:
        return fail(f"{entry.name if entry else query} doesn't seem to be running.")
    return fail(f"I couldn't close {query}.", error=res.stderr.strip())
