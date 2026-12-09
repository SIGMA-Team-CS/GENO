"""GENO voice wake-word & recording engine (powered by sherpa-onnx KWS + WebRTC VAD)."""

from __future__ import annotations

from audio.sherpa_kws_engine import SAMPLE_RATE as rate, SherpaKwsEngine as Engine
from paths import get_cache_dir

path = str(get_cache_dir() / "command.wav")

__all__ = ["Engine", "rate", "path"]
