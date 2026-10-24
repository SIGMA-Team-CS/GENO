"""System volume control. Prefers wpctl (PipeWire), falls back to amixer."""

from __future__ import annotations

import re
from typing import Optional, Tuple

from geno.actions.base import ActionResult, fail, ok
from geno.desktop import shell

_SINK = "@DEFAULT_AUDIO_SINK@"


def _clamp(level: int) -> int:
    return max(0, min(100, int(level)))


def _amixer_cmds(*args: str):
    # "-D pulse" targets PulseAudio/PipeWire-pulse; the plain call targets ALSA.
    return (["amixer", "-D", "pulse", *args], ["amixer", *args])


def _read_volume() -> Optional[Tuple[int, bool]]:
    """Return (percent, muted) or None if no backend works."""
    if shell.tool_exists("wpctl"):
        res = shell.run(["wpctl", "get-volume", _SINK], timeout=5)
        match = re.search(r"Volume:\s*([0-9.]+)", res.stdout)
        if res.ok and match:
            return round(float(match.group(1)) * 100), "[MUTED]" in res.stdout
    if shell.tool_exists("amixer"):
        for cmd in _amixer_cmds("sget", "Master"):
            res = shell.run(cmd, timeout=5)
            match = re.search(r"\[(\d+)%\]", res.stdout)
            if res.ok and match:
                return int(match.group(1)), "[off]" in res.stdout
    return None


def get_volume() -> ActionResult:
    state = _read_volume()
    if state is None:
        return fail("I couldn't read the volume.")
    level, muted = state
    suffix = " and muted" if muted else ""
    return ok(f"Volume is {level} percent{suffix}.", level=level, muted=muted)


def set_volume(level: int) -> ActionResult:
    level = _clamp(level)
    if shell.tool_exists("wpctl"):
        if shell.run(["wpctl", "set-volume", _SINK, f"{level / 100:.2f}"], timeout=5).ok:
            return ok(f"Volume set to {level} percent.", level=level)
    if shell.tool_exists("amixer"):
        for cmd in _amixer_cmds("sset", "Master", f"{level}%"):
            if shell.run(cmd, timeout=5).ok:
                return ok(f"Volume set to {level} percent.", level=level)
    return fail("I couldn't change the volume.")


def adjust_volume(delta: int) -> ActionResult:
    """Raise (delta > 0) or lower (delta < 0) the volume by a percentage."""
    state = _read_volume()
    if state is None:
        return fail("I couldn't read the volume.")
    target = _clamp(state[0] + int(delta))
    result = set_volume(target)
    if result.success:
        word = "up" if delta > 0 else "down"
        return ok(f"Volume turned {word} to {target} percent.", level=target)
    return result


def set_mute(muted: bool) -> ActionResult:
    word = "Muted." if muted else "Unmuted."
    if shell.tool_exists("wpctl"):
        if shell.run(["wpctl", "set-mute", _SINK, "1" if muted else "0"], timeout=5).ok:
            return ok(word, muted=muted)
    if shell.tool_exists("amixer"):
        for cmd in _amixer_cmds("sset", "Master", "mute" if muted else "unmute"):
            if shell.run(cmd, timeout=5).ok:
                return ok(word, muted=muted)
    return fail("I couldn't change the mute state.")
