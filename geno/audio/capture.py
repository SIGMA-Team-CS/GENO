"""Microphone capture with an initial noise-profile pass (from read_audio.py)."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Callable, Optional

import numpy as np
import noisereduce as nr

try:
    import sounddevice as sd
except Exception:  # pragma: no cover - headless / no-audio environments
    sd = None  # type: ignore[assignment]

from geno.config import AudioConfig

log = logging.getLogger(__name__)

NoiseCallback = Callable[[np.ndarray], None]


def float_to_int16_bytes(audio_float: np.ndarray) -> bytes:
    clean_int16 = np.clip(audio_float * 32767, -32768, 32767).astype(np.int16)
    return clean_int16.tobytes()


class AudioCapture:
    def __init__(self, config: AudioConfig):
        self.config = config
        self._stream: Optional[Any] = None
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._lock = threading.Lock()
        self._noise_profile: Optional[np.ndarray] = None

    @staticmethod
    def _require_sd() -> Any:
        global sd
        if sd is None:
            import sounddevice as _sd

            sd = _sd
        return sd

    # ------------------------------------------------------------- noise profile

    def capture_noise_profile(self) -> np.ndarray:
        """Record a short sample of room noise for noisereduce."""
        backend = self._require_sd()
        log.info("capturing noise profile (%ss)", self.config.noise_profile_seconds)
        frames = int(self.config.rate * self.config.noise_profile_seconds)
        profile = backend.rec(
            frames,
            samplerate=self.config.rate,
            channels=1,
            dtype="float32",
        )
        backend.wait()
        self._noise_profile = profile.flatten()
        return self._noise_profile

    # ------------------------------------------------------------- live stream

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            log.warning("stream status: %s", status)
        self._q.put(indata.copy())

    def start_stream(self) -> None:
        backend = self._require_sd()
        self._stream = backend.InputStream(
            samplerate=self.config.rate,
            channels=1,
            dtype="float32",
            blocksize=self.config.blocksize,
            callback=self._callback,
        )
        self._stream.start()
        log.info("audio stream started")

    def stop_stream(self) -> None:
        with self._lock:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None
        log.info("audio stream stopped")

    def read_clean_block(self) -> Optional[np.ndarray]:
        """Return denoised float32 mono block, or None if nothing is ready."""
        try:
            data_float = self._q.get_nowait()
        except queue.Empty:
            return None
        audio_float = data_float.flatten()
        if self._noise_profile is not None:
            audio_float = nr.reduce_noise(
                y=audio_float,
                sr=self.config.rate,
                y_noise=self._noise_profile,
                stationary=True,
                prop_decrease=self.config.prop_decrease,
            )
        return audio_float

    def flush(self) -> None:
        with self._lock:
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break

    # context-manager sugar
    def __enter__(self) -> "AudioCapture":
        self.start_stream()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop_stream()
