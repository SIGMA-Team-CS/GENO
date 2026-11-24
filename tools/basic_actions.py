from __future__ import annotations

import subprocess as sp
from typing import Any

# action types = set, volume up, volume down, mute, unmute, shut down
action_type = "volume down"
v = 20

_pulse_client: Any = None


def _get_pulse() -> Any:
    global _pulse_client
    if _pulse_client is None:
        try:
            import pulsectl as pulse
        except ImportError as exc:
            raise RuntimeError(
                "Audio control requires 'pulsectl'. Install it with: pip install pulsectl"
            ) from exc
        _pulse_client = pulse.Pulse()
    return _pulse_client


def Basic_Actions(action_type: str, v: float = 20) -> None:
    if action_type == "shut down":
        sp.run(["sudo", "poweroff"])
        return

    puls = _get_pulse()
    sink = puls.sink_list()[0]
    if action_type == "volume up":
        sink.volume.value_flat += v
    elif action_type == "volume down":
        sink.volume.value_flat -= v
    elif action_type == "mute" or action_type == "unmute":
        sink.mute = not sink.mute
    elif action_type == "set":
        sink.volume.value_flat = v


if __name__ == "__main__":
    Basic_Actions(action_type, v)
