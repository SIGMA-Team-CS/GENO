"""TOOL: audio_media

Unified Linux audio volume & media playback controller.
Uses PipeWire (`wpctl`) first, falling back to PulseAudio (`pactl`), so audio
changes actually apply immediately on modern Ubuntu/Linux systems.
Media playback uses MPRIS (`playerctl`).

Supported actions:
    Audio (0..100 percent scale):
        - volume_get  : Get current speaker volume percentage & mute state.
        - volume_set  : Set speaker volume to `value` (0..100).
        - volume_up   : Increase speaker volume by `value` (default 10%).
        - volume_down : Decrease speaker volume by `value` (default 10%).
        - mute        : Mute speaker audio.
        - unmute      : Unmute speaker audio.
        - toggle_mute : Toggle speaker mute state.
        - mic_mute    : Mute microphone input.
        - mic_unmute  : Unmute microphone input.
        - mic_toggle  : Toggle microphone mute state.
    Media playback (Spotify, YouTube, VLC, Rhythmbox, etc.):
        - play        : Resume media playback.
        - pause       : Pause media playback.
        - play_pause  : Toggle play/pause.
        - stop        : Stop media playback.
        - next        : Skip to next track/video.
        - previous    : Go back to previous track/video.
        - now_playing : Show what media is currently playing (title, artist, status).
"""

from __future__ import annotations

import re
import shutil
import subprocess
from typing import Optional


def _run(cmd: list[str], timeout: int = 5) -> tuple[bool, str]:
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
        return False, f"Command '{cmd[0]}' timed out."
    except Exception as exc:
        return False, str(exc)


def _normalize_percent(value: Optional[float], default: int = 10) -> int:
    """Convert either 0..100 integers OR legacy 0.0..1.0 floats into 0..100 percent."""
    if value is None:
        return default
    val = float(value)
    if 0.0 < val <= 1.0:
        val = round(val * 100)
    return max(0, min(100, int(round(val))))


def _get_volume_state() -> tuple[bool, str]:
    """Return `(ok, 'Volume: XX% (muted|unmuted)')`."""
    last_err = ""
    if shutil.which("wpctl"):
        ok, out = _run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
        if ok:
            m = re.search(r"Volume:\s*([0-9.]+)", out)
            pct = int(round(float(m.group(1)) * 100)) if m else 0
            muted = "[MUTED]" in out.upper()
            return True, f"Volume: {pct}% ({'muted' if muted else 'unmuted'})."
        last_err = out or "wpctl failed"

    if shutil.which("pactl"):
        ok_v, out_v = _run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
        ok_m, out_m = _run(["pactl", "get-sink-mute", "@DEFAULT_SINK@"])
        if ok_v:
            m = re.search(r"(\d+)%", out_v)
            pct = int(m.group(1)) if m else 0
            muted = ok_m and "yes" in out_m.lower()
            return True, f"Volume: {pct}% ({'muted' if muted else 'unmuted'})."
        last_err = out_v or last_err

    if shutil.which("amixer"):
        ok, out = _run(["amixer", "get", "Master"])
        if ok:
            m = re.search(r"\[(\d+)%\]", out)
            pct = int(m.group(1)) if m else 0
            muted = "[off]" in out.lower()
            return True, f"Volume: {pct}% ({'muted' if muted else 'unmuted'})."
        last_err = out or last_err

    if last_err:
        return False, f"Error querying audio volume: {last_err}"
    return False, "Error: Neither 'wpctl', 'pactl', nor 'amixer' is available to query audio volume."


def _set_volume(pct: int) -> tuple[bool, str]:
    pct = max(0, min(100, pct))
    if shutil.which("wpctl"):
        ok, out = _run(["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", f"{pct}%"])
        if ok:
            _, status = _get_volume_state()
            return True, f"Speaker volume set to {pct}%. {status}"
        return False, f"Error: {out}"

    if shutil.which("pactl"):
        ok, out = _run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{pct}%"])
        if ok:
            _, status = _get_volume_state()
            return True, f"Speaker volume set to {pct}%. {status}"
        return False, f"Error: {out}"

    return False, "Error: Neither 'wpctl' nor 'pactl' is available."


def _step_volume(delta_pct: int, increase: bool) -> tuple[bool, str]:
    step = max(1, min(100, delta_pct))
    if shutil.which("wpctl"):
        arg = f"{step}%+" if increase else f"{step}%-"
        ok, out = _run(["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", arg])
        if ok:
            _, status = _get_volume_state()
            return True, f"Volume {'increased' if increase else 'decreased'} by {step}%. {status}"
        return False, f"Error: {out}"

    if shutil.which("pactl"):
        arg = f"+{step}%" if increase else f"-{step}%"
        ok, out = _run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", arg])
        if ok:
            _, status = _get_volume_state()
            return True, f"Volume {'increased' if increase else 'decreased'} by {step}%. {status}"
        return False, f"Error: {out}"

    return False, "Error: Neither 'wpctl' nor 'pactl' is available."


def _set_mute(target: str, state: str) -> tuple[bool, str]:
    """Set mute on speaker (`sink`) or microphone (`source`) to `'1'|'0'|'toggle'`."""
    wp_node = "@DEFAULT_AUDIO_SINK@" if target == "sink" else "@DEFAULT_AUDIO_SOURCE@"
    pa_cmd = "set-sink-mute" if target == "sink" else "set-source-mute"
    pa_node = "@DEFAULT_SINK@" if target == "sink" else "@DEFAULT_SOURCE@"
    label = "Speaker" if target == "sink" else "Microphone"

    if shutil.which("wpctl"):
        ok, out = _run(["wpctl", "set-mute", wp_node, state])
        if ok:
            if target == "sink":
                _, status = _get_volume_state()
                return True, f"{label} mute updated. {status}"
            verb = {"1": "muted", "0": "unmuted", "toggle": "mute toggled"}[state]
            return True, f"{label} {verb}."
        return False, f"Error: {out}"

    if shutil.which("pactl"):
        ok, out = _run(["pactl", pa_cmd, pa_node, state])
        if ok:
            verb = {"1": "muted", "0": "unmuted", "toggle": "mute toggled"}[state]
            return True, f"{label} {verb}."
        return False, f"Error: {out}"

    return False, "Error: Neither 'wpctl' nor 'pactl' is available."


def _media_action(act: str) -> str:
    if not shutil.which("playerctl"):
        return "Error: 'playerctl' is not installed (install with `sudo apt install playerctl`)."

    if act == "now_playing":
        ok_s, status = _run(["playerctl", "status"])
        if not ok_s:
            return "No active media player is running right now."
        ok_m, meta = _run(
            ["playerctl", "metadata", "--format", "{{playerName}} | {{title}} — {{artist}}"]
        )
        detail = meta if ok_m and meta else "Unknown track"
        return f"Media status: {status} ({detail})."

    cmd_map = {
        "play": "play",
        "pause": "pause",
        "play_pause": "play-pause",
        "stop": "stop",
        "next": "next",
        "previous": "previous",
    }
    subcmd = cmd_map[act]
    ok, out = _run(["playerctl", subcmd])
    if not ok:
        if "no players found" in out.lower():
            return "No active media player was found."
        return f"Error: {out}"
    return f"Media playback: {subcmd} executed."


_ACTION_ALIASES: dict[str, str] = {
    "get": "volume_get",
    "status": "volume_get",
    "volume": "volume_get",
    "volume_get": "volume_get",
    "set": "volume_set",
    "volume_set": "volume_set",
    "up": "volume_up",
    "volume up": "volume_up",
    "volume_up": "volume_up",
    "down": "volume_down",
    "volume down": "volume_down",
    "volume_down": "volume_down",
    "mute": "mute",
    "unmute": "unmute",
    "toggle_mute": "toggle_mute",
    "mic_mute": "mic_mute",
    "mute_mic": "mic_mute",
    "mic_unmute": "mic_unmute",
    "unmute_mic": "mic_unmute",
    "mic_toggle": "mic_toggle",
    "play": "play",
    "pause": "pause",
    "play-pause": "play_pause",
    "play_pause": "play_pause",
    "toggle": "play_pause",
    "stop": "stop",
    "next": "next",
    "previous": "previous",
    "prev": "previous",
    "now_playing": "now_playing",
    "media_status": "now_playing",
}


def audio_media(
    action: str = "volume_get",
    value: Optional[float] = None,
) -> str:
    """Control Linux speaker/mic volume (0..100%) and MPRIS media playback."""
    raw = (action or "volume_get").strip().lower().replace("-", "_")
    act = _ACTION_ALIASES.get(raw) or _ACTION_ALIASES.get((action or "").strip().lower()) or raw

    if act == "volume_get":
        _, msg = _get_volume_state()
        return msg
    if act == "volume_set":
        if value is None:
            return "Error: 'value' (0..100) is required for 'volume_set'."
        _, msg = _set_volume(_normalize_percent(value))
        return msg
    if act == "volume_up":
        _, msg = _step_volume(_normalize_percent(value, default=10), increase=True)
        return msg
    if act == "volume_down":
        _, msg = _step_volume(_normalize_percent(value, default=10), increase=False)
        return msg
    if act == "mute":
        _, msg = _set_mute("sink", "1")
        return msg
    if act == "unmute":
        _, msg = _set_mute("sink", "0")
        return msg
    if act == "toggle_mute":
        _, msg = _set_mute("sink", "toggle")
        return msg
    if act == "mic_mute":
        _, msg = _set_mute("source", "1")
        return msg
    if act == "mic_unmute":
        _, msg = _set_mute("source", "0")
        return msg
    if act == "mic_toggle":
        _, msg = _set_mute("source", "toggle")
        return msg

    if act in {"play", "pause", "play_pause", "stop", "next", "previous", "now_playing"}:
        return _media_action(act)

    return (
        f"Error: Unknown audio/media action '{action}'. "
        "Valid actions: volume_get, volume_set, volume_up, volume_down, mute, unmute, "
        "toggle_mute, mic_mute, mic_unmute, mic_toggle, play, pause, play_pause, stop, "
        "next, previous, now_playing."
    )


if __name__ == "__main__":
    import sys

    print("=== Running audio_media self-tests ===")
    # 1. Percent normalization (accepts both 0..100 and legacy 0.0..1.0)
    assert _normalize_percent(50) == 50
    assert _normalize_percent(0.25) == 25
    assert _normalize_percent(150) == 100
    assert _normalize_percent(None, default=10) == 10
    print("[PASS] 1. Volume percentage normalization (0..100 & 0.0..1.0)")

    # 2. Input validation
    assert "Error:" in audio_media("volume_set")
    assert "Error:" in audio_media("nonexistent_action")
    print("[PASS] 2. Action & parameter validation")

    # 3. Non-destructive live reads
    print("\n--- Current Audio & Media State ---")
    print("Speaker:", audio_media("volume_get"))
    print("Media:  ", audio_media("now_playing"))

    if "--live" in sys.argv:
        print("\n--- Live Volume Step Test (+5% then -5%) ---")
        print(audio_media("volume_up", value=5))
        print(audio_media("volume_down", value=5))
    else:
        print("\n(Run with `--live` to test live volume +5% / -5% adjustment.)")
    print("=== audio_media self-tests complete! ===")
