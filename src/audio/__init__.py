"""GENO audio package (lazy exports to avoid import-time PortAudio/Vosk side effects)."""

from __future__ import annotations

from audio.portaudio_loader import ensure_portaudio_findable

ensure_portaudio_findable()

__all__ = ["Engine", "Listener", "Player"]


def __getattr__(name: str):
    if name == "Engine":
        from audio.engine import Engine

        return Engine
    if name == "Listener":
        from audio.listener import Listener

        return Listener
    if name == "Player":
        from audio.player import Player

        return Player
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
