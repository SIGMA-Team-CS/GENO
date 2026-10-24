"""Media playback control via playerctl or MPRIS over D-Bus."""

from __future__ import annotations

from geno.actions.base import ActionResult, fail, ok
from geno.desktop import gnome, shell

# action -> (playerctl command, MPRIS method, spoken confirmation)
_COMMANDS = {
    "play": ("play", "Play", "Playing."),
    "pause": ("pause", "Pause", "Paused."),
    "play_pause": ("play-pause", "PlayPause", "Toggled playback."),
    "next": ("next", "Next", "Next track."),
    "previous": ("previous", "Previous", "Previous track."),
    "stop": ("stop", "Stop", "Stopped."),
}


def media_command(action: str) -> ActionResult:
    if action not in _COMMANDS:
        return fail(f"Unknown media command {action}.")
    playerctl_cmd, mpris_method, message = _COMMANDS[action]

    if shell.tool_exists("playerctl"):
        if shell.run(["playerctl", playerctl_cmd], timeout=5).ok:
            return ok(message)

    if shell.tool_exists("gdbus"):
        player = gnome.pick_mpris_player()
        if player is None:
            return fail("No media player is running.")
        if gnome.mpris_call(player, mpris_method).ok:
            return ok(message, player=player)
    return fail("I couldn't control the media player.")
