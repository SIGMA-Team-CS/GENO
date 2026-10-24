"""Screen brightness and screenshots."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Optional

from geno.actions.base import ActionResult, fail, ok
from geno.desktop import gnome, shell


def _clamp(level: int) -> int:
    return max(0, min(100, int(level)))


def _brightnessctl_percent() -> Optional[int]:
    res = shell.run(["brightnessctl", "-m"], timeout=5)
    match = re.search(r",(\d+)%,", res.stdout)
    return int(match.group(1)) if res.ok and match else None


def _current_brightness() -> Optional[int]:
    if shell.tool_exists("brightnessctl"):
        value = _brightnessctl_percent()
        if value is not None:
            return value
    if shell.tool_exists("gdbus"):
        return gnome.get_brightness()
    return None


def get_brightness() -> ActionResult:
    level = _current_brightness()
    if level is None:
        return fail("I couldn't read the brightness.")
    return ok(f"Brightness is {level} percent.", level=level)


def set_brightness(level: int) -> ActionResult:
    level = _clamp(level)
    if shell.tool_exists("brightnessctl"):
        if shell.run(["brightnessctl", "set", f"{level}%"], timeout=5).ok:
            return ok(f"Brightness set to {level} percent.", level=level)
    if shell.tool_exists("gdbus") and gnome.set_brightness(level):
        return ok(f"Brightness set to {level} percent.", level=level)
    return fail("I couldn't change the brightness.")


def adjust_brightness(delta: int) -> ActionResult:
    current = _current_brightness()
    if current is None:
        return fail("I couldn't read the brightness.")
    target = _clamp(current + int(delta))
    result = set_brightness(target)
    if result.success:
        word = "up" if delta > 0 else "down"
        return ok(f"Brightness turned {word} to {target} percent.", level=target)
    return result


def screenshot_dir() -> Path:
    pictures = Path.home() / "Pictures" / "Screenshots"
    try:
        pictures.mkdir(parents=True, exist_ok=True)
        return pictures
    except OSError:
        return Path.home()


def take_screenshot(directory: Optional[Path] = None) -> ActionResult:
    target_dir = directory or screenshot_dir()
    path = target_dir / f"geno-{time.strftime('%Y%m%d-%H%M%S')}.png"
    attempts = []
    if shell.tool_exists("gnome-screenshot"):
        attempts.append(["gnome-screenshot", "-f", str(path)])
    if shell.tool_exists("grim"):
        attempts.append(["grim", str(path)])
    if shell.tool_exists("gdbus"):
        attempts.append(
            [
                "gdbus", "call", "--session",
                "--dest", "org.gnome.Shell.Screenshot",
                "--object-path", "/org/gnome/Shell/Screenshot",
                "--method", "org.gnome.Shell.Screenshot.Screenshot",
                "false", "true", str(path),
            ]
        )
    for cmd in attempts:
        if shell.run(cmd, timeout=15).ok and path.exists():
            return ok("Screenshot saved.", path=str(path))
    return fail("I couldn't take a screenshot. Try installing gnome-screenshot.")
