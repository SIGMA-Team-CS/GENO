"""Notifications, clipboard, lock screen, time and suspend."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from geno.actions.base import ActionResult, fail, ok
from geno.desktop import shell

MAX_CLIPBOARD_CHARS = 2000


def notify(message: str = "", title: str = "Geno", body: Optional[str] = None) -> ActionResult:
    text = (message or body or "").strip()
    if not text:
        return fail("There is no notification message to send.")
    if not shell.tool_exists("notify-send"):
        return fail("notify-send is not installed.")
    res = shell.run(["notify-send", "--app-name=Geno", "--", title or "Geno", text], timeout=5)
    if res.ok:
        return ok("Notification sent.")
    return fail("I couldn't send the notification.", error=res.stderr.strip())


def clipboard_write(text: str) -> ActionResult:
    text = str(text)[:MAX_CLIPBOARD_CHARS]
    if not text:
        return fail("There is nothing to copy.")
    writers = (
        ["wl-copy"],
        ["xclip", "-selection", "clipboard"],
        ["xsel", "--clipboard", "--input"],
    )
    for cmd in writers:
        if shell.tool_exists(cmd[0]) and shell.run(cmd, timeout=5, input_text=text).ok:
            return ok("Copied to the clipboard.")
    return fail("I couldn't access the clipboard. Try installing wl-clipboard.")


def clipboard_read() -> ActionResult:
    readers = (
        ["wl-paste", "--no-newline"],
        ["xclip", "-selection", "clipboard", "-o"],
        ["xsel", "--clipboard", "--output"],
    )
    for cmd in readers:
        if not shell.tool_exists(cmd[0]):
            continue
        res = shell.run(cmd, timeout=5)
        if res.ok:
            text = res.stdout.strip()
            if not text:
                return ok("The clipboard is empty.", text="")
            return ok(f"The clipboard says: {text[:200]}", text=text)
    return fail("I couldn't read the clipboard.")


def lock_screen() -> ActionResult:
    if shell.tool_exists("loginctl") and shell.run(["loginctl", "lock-session"], timeout=5).ok:
        return ok("Locking the screen.")
    if shell.tool_exists("gdbus"):
        res = shell.run(
            [
                "gdbus", "call", "--session",
                "--dest", "org.gnome.ScreenSaver",
                "--object-path", "/org/gnome/ScreenSaver",
                "--method", "org.gnome.ScreenSaver.Lock",
            ],
            timeout=5,
        )
        if res.ok:
            return ok("Locking the screen.")
    return fail("I couldn't lock the screen.")


def suspend() -> ActionResult:
    if shell.tool_exists("systemctl") and shell.run(["systemctl", "suspend"], timeout=10).ok:
        return ok("Suspending.")
    return fail("I couldn't suspend the system.")


def get_time() -> ActionResult:
    now = datetime.now().strftime("%I:%M %p").lstrip("0")
    return ok(f"The time is {now}.", time=now)
