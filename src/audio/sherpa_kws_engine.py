"""Lightweight offline wake-word + VAD voice engine powered by `sherpa-onnx` KWS.

Drop-in replacement candidate for `audio.engine.Engine` (zero Vosk dependency):
- Uses `sherpa_onnx.KeywordSpotter` with the compact ~6 MB GigaSpeech 3.3M Zipformer ONNX model
  for low-CPU, low-RAM streaming wake-word detection ("GENO" / "جينو" / "Hey Geno").
- Uses `webrtcvad` + adaptive RMS energy gate for speech-end detection during command recording
  and direct-voice mode (when wake word is disabled).

Quick live microphone test (without touching the main daemon):
    PYTHONPATH=src ./venv/bin/python -m audio.sherpa_kws_engine
    PYTHONPATH=src ./venv/bin/python -m audio.sherpa_kws_engine --record
    PYTHONPATH=src ./venv/bin/python -m audio.sherpa_kws_engine --threshold 0.22 --score 1.5
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Callable, Optional

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import sherpa_onnx
import webrtcvad

from audio.listener import Listener
from audio.player import Player
from paths import get_asset_path, get_cache_dir, resolve_model_path
from utilities import log

SAMPLE_RATE: int = 16000
VAD_FRAME_SAMPLES: int = 320  # 20 ms @ 16 kHz (required by webrtcvad)
VAD_FRAME_BYTES: int = VAD_FRAME_SAMPLES * 2

DEFAULT_MODEL_SUBDIR: str = "models/sherpa-kws"
_ENCODER_CANDIDATES = (
    "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "encoder.int8.onnx",
    "encoder.onnx",
)
_DECODER_CANDIDATES = (
    "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "decoder.onnx",
)
_JOINER_CANDIDATES = (
    "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "joiner.int8.onnx",
    "joiner.onnx",
)


def _find_first(model_dir: Path, candidates: tuple[str, ...], glob_fallback: str) -> Path:
    for name in candidates:
        p = model_dir / name
        if p.is_file():
            return p
    matches = sorted(model_dir.glob(glob_fallback))
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Missing sherpa-onnx KWS asset matching '{glob_fallback}' in '{model_dir}'."
    )


def _pcm16_rms(pcm_bytes: bytes) -> float:
    if not pcm_bytes:
        return 0.0
    arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0


class _StreamingSileroVAD:
    """Stateful streaming Silero VAD v6 (ONNX Runtime) for exact speech start/end detection.

    Uses `faster_whisper`'s bundled `silero_vad_v6.onnx` (1.2 MB, ~0.5 ms per 100 ms chunk).
    Unlike energy/GMM VADs, Silero reliably detects quiet/far-field Arabic & English voices
    while ignoring PC fans, 50/60 Hz hum, keyboard clicks, and start chimes (`listening.mp3`).
    """

    def __init__(self, threshold: float = 0.35) -> None:
        from faster_whisper.vad import get_vad_model

        self._sess = get_vad_model().session
        self.threshold = float(threshold)
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((64,), dtype=np.float32)
        self._buf = np.zeros((0,), dtype=np.float32)

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros((64,), dtype=np.float32)
        self._buf = np.zeros((0,), dtype=np.float32)

    def speech_prob(self, audio_float: np.ndarray) -> float:
        x = np.asarray(audio_float, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return 0.0
        self._buf = np.concatenate([self._buf, x])
        max_p = 0.0
        while self._buf.size >= 512:
            frame = self._buf[:512]
            self._buf = self._buf[512:]
            inp = np.concatenate([self._ctx, frame])[None, :]
            self._ctx = frame[-64:].copy()
            out, self._h, self._c = self._sess.run(
                None,
                {"input": inp, "h": self._h, "c": self._c},
            )
            p = float(np.asarray(out).reshape(-1)[0])
            if p > max_p:
                max_p = p
        return max_p

    def is_speech(self, audio_float: np.ndarray) -> bool:
        return self.speech_prob(audio_float) >= self.threshold


class _FarFieldPreprocessor:
    """Stateful 80 Hz high-pass filter + smooth linear-ramp AGC for far-field wake-word detection.

    Uses a per-sample linear gain ramp (no chunk-boundary clicks/steps) and caps gain at
    `max_gain` (default 8x / +18 dB) so distant voices across the room are boosted cleanly
    into sherpa-onnx's optimal range while close-mic speech stays natural and unclipped.
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        cutoff_hz: float = 80.0,
        target_rms: float = 0.14,
        max_gain: float = 8.0,
        min_signal_rms: float = 0.0015,
    ) -> None:
        rc = 1.0 / (2.0 * np.pi * float(cutoff_hz))
        dt = 1.0 / float(sample_rate)
        self._alpha = float(rc / (rc + dt))
        self._prev_x: float = 0.0
        self._prev_y: float = 0.0

        self._target_rms = float(target_rms)
        self._max_gain = float(max_gain)
        self._min_signal_rms = float(min_signal_rms)
        self._gain: float = 1.0

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0
        self._gain = 1.0

    def _highpass(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        try:
            from scipy.signal import lfilter

            b = np.array([self._alpha, -self._alpha], dtype=np.float64)
            a = np.array([1.0, -self._alpha], dtype=np.float64)
            zi = np.array([self._alpha * (self._prev_y - self._prev_x)], dtype=np.float64)
            y, _ = lfilter(b, a, x.astype(np.float64), zi=zi)
            self._prev_x = float(x[-1])
            self._prev_y = float(y[-1])
            return y.astype(np.float32)
        except Exception:
            return (x - np.float32(np.mean(x))).astype(np.float32)

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x

        x = self._highpass(x)
        rms = float(np.sqrt(np.mean(x * x)))

        if rms >= self._min_signal_rms:
            desired_gain = min(self._max_gain, max(1.0, self._target_rms / max(rms, 1e-5)))
            coeff = 0.50 if desired_gain > self._gain else 0.70
            new_gain = (1.0 - coeff) * self._gain + coeff * desired_gain
        else:
            new_gain = 0.90 * self._gain + 0.10 * 1.0

        ramp = np.linspace(self._gain, new_gain, x.size, dtype=np.float32)
        self._gain = float(new_gain)

        y = x * ramp
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak > 0.95:
            y = y * np.float32(0.95 / peak)
        return y.astype(np.float32, copy=False)


class SherpaKwsEngine:
    """Streaming wake-word & VAD engine backed by `sherpa-onnx` KeywordSpotter (no Vosk)."""

    def __init__(
        self,
        caller: Callable[[str], None],
        model: Optional[str | Path] = None,
        silence_timeout: float = 1.5,
        initial_silence_timeout: float = 8.0,
        stop_event: Optional[threading.Event] = None,
        enabled_event: Optional[threading.Event] = None,
        busy_event: Optional[threading.Event] = None,
        manual_start_event: Optional[threading.Event] = None,
        manual_stop_event: Optional[threading.Event] = None,
        wake_word_event: Optional[threading.Event] = None,
        confirmation_sounds_event: Optional[threading.Event] = None,
        volume_getter: Optional[Callable[[], int]] = None,
        on_state_change: Optional[Callable[[str], None]] = None,
        *,
        keywords_file: Optional[str | Path] = None,
        keywords_score: float = 1.4,
        keywords_threshold: float = 0.22,
        num_threads: int = 2,
        vad_aggressiveness: int = 3,
        rms_speech_threshold: float = 0.014,
        far_field_agc: bool = True,
        max_agc_gain: float = 8.0,
    ) -> None:
        model_dir = Path(resolve_model_path(str(model or DEFAULT_MODEL_SUBDIR)))
        if not model_dir.is_dir():
            raise FileNotFoundError(f"sherpa-onnx KWS model directory not found: '{model_dir}'")

        tokens_path = model_dir / "tokens.txt"
        if not tokens_path.is_file():
            raise FileNotFoundError(f"Missing tokens.txt in '{model_dir}'")

        kw_path = Path(keywords_file) if keywords_file else (model_dir / "keywords.txt")
        if not kw_path.is_file():
            raise FileNotFoundError(f"Missing keywords.txt at '{kw_path}'")

        encoder_path = _find_first(model_dir, _ENCODER_CANDIDATES, "*encoder*.onnx")
        decoder_path = _find_first(model_dir, _DECODER_CANDIDATES, "*decoder*.onnx")
        joiner_path = _find_first(model_dir, _JOINER_CANDIDATES, "*joiner*.onnx")

        self._model_dir = model_dir
        self._kws = sherpa_onnx.KeywordSpotter(
            tokens=str(tokens_path),
            encoder=str(encoder_path),
            decoder=str(decoder_path),
            joiner=str(joiner_path),
            keywords_file=str(kw_path),
            num_threads=max(1, int(num_threads)),
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            max_active_paths=8,
            keywords_score=float(keywords_score),
            keywords_threshold=float(keywords_threshold),
            provider="cpu",
        )
        self._stream = self._kws.create_stream()
        try:
            self._silero_vad: Optional[_StreamingSileroVAD] = _StreamingSileroVAD(threshold=0.35)
        except Exception:
            self._silero_vad = None
        self._vad = webrtcvad.Vad(max(0, min(3, int(vad_aggressiveness))))
        self._rms_speech_threshold = float(rms_speech_threshold)
        self._vad_residual = bytearray()
        self._agc = _FarFieldPreprocessor(max_gain=max_agc_gain) if far_field_agc else None

        self._listener: Optional[Listener] = None
        self._player = Player()
        self.caller = caller
        self._silence_timeout = float(silence_timeout)
        self._initial_silence_timeout = float(initial_silence_timeout)
        self._stop_event = stop_event
        self._enabled_event = enabled_event
        self._busy_event = busy_event
        self._manual_start_event = manual_start_event
        self._manual_stop_event = manual_stop_event
        self._wake_word_event = wake_word_event
        self._confirmation_sounds_event = confirmation_sounds_event
        self._volume_getter = volume_getter
        self._on_state_change = on_state_change
        self._listening_sound = str(get_asset_path("sounds/listening.mp3"))
        self._stop_sound = str(get_asset_path("sounds/stop_listening.mp3"))
        self._last_trigger_at: float = 0.0
        self._trigger_cooldown_s: float = 1.0
        self._silent_chunks: int = 0
        self._stream_chunks: int = 0
        self._silence_rms_floor: float = 0.004
        self._ambient_rms: float = 0.006
        self._recording_peak_rms: float = 0.0
        self._vad_hp_prev_x: float = 0.0
        self._vad_hp_prev_y: float = 0.0
        rc = 1.0 / (2.0 * np.pi * 100.0)
        dt = 1.0 / float(SAMPLE_RATE)
        self._vad_hp_alpha: float = float(rc / (rc + dt))

    def _reset_kws_stream(self) -> None:
        self._kws.reset_stream(self._stream)
        self._vad_residual.clear()
        if self._silero_vad is not None:
            self._silero_vad.reset()
        self._silent_chunks = 0
        self._stream_chunks = 0
        if self._agc is not None:
            self._agc.reset()

    def _emit_state(self, state: str) -> None:
        if self._on_state_change is not None:
            try:
                self._on_state_change(state)
            except Exception:
                pass

    def _is_busy(self) -> bool:
        return self._busy_event is not None and self._busy_event.is_set()

    def _ensure_listener(self) -> Listener:
        if self._listener is None:
            # 100 ms chunks (1600 samples @ 16 kHz) give 5x lower latency and smoother far-field AGC
            self._listener = Listener(block_size=1600)
            cal_rms = float(getattr(self._listener, "_Listener__noise_rms", 0.006) or 0.006)
            self._ambient_rms = max(0.003, min(cal_rms, 0.08))
            self._silence_rms_floor = max(0.004, self._ambient_rms * 1.4)
        return self._listener

    def _is_paused(self) -> bool:
        if self._is_busy():
            return True
        if self._enabled_event is not None and not self._enabled_event.is_set():
            if self._manual_start_event is not None and self._manual_start_event.is_set():
                return False
            if self._listener is not None and self._listener.is_recording:
                return False
            return True
        return False

    def _confirmation_sounds_enabled(self) -> bool:
        if self._confirmation_sounds_event is None:
            return True
        return self._confirmation_sounds_event.is_set()

    def _wake_word_required(self) -> bool:
        if self._wake_word_event is None:
            return True
        return self._wake_word_event.is_set()

    def _current_volume(self) -> Optional[int]:
        if callable(self._volume_getter):
            try:
                return int(self._volume_getter())
            except Exception:
                return None
        return None

    def _play_sound_async(self, sound_path: str) -> None:
        if not self._confirmation_sounds_enabled():
            return
        vol = self._current_volume()

        def _worker() -> None:
            try:
                self._player.play_file(sound_path, volume=vol)
            except Exception:
                pass

        threading.Thread(target=_worker, name="geno-sherpa-chime", daemon=True).start()

    def _highpass_for_vad(self, pcm_bytes: bytes) -> tuple[bytes, float]:
        """Strip <100 Hz fan/AC hum before VAD & RMS measurement so room hum never prevents auto-stop."""
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float64) / 32768.0
        if arr.size == 0:
            return b"", 0.0
        try:
            from scipy.signal import lfilter

            a = self._vad_hp_alpha
            b_coef = np.array([a, -a], dtype=np.float64)
            a_coef = np.array([1.0, -a], dtype=np.float64)
            zi = np.array([a * (self._vad_hp_prev_y - self._vad_hp_prev_x)], dtype=np.float64)
            y, _ = lfilter(b_coef, a_coef, arr, zi=zi)
            self._vad_hp_prev_x = float(arr[-1])
            self._vad_hp_prev_y = float(y[-1])
        except Exception:
            y = arr - float(np.mean(arr))
        rms = float(np.sqrt(np.mean(y * y)))
        hp_pcm = np.clip(y * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()
        return hp_pcm, rms

    def _update_ambient_noise(self, audio_float: np.ndarray) -> None:
        """Slowly track quiet room noise floor while IDLE (same high-passed scale as VAD)."""
        arr = np.asarray(audio_float, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        # Remove DC/low hum roughly matching the 100 Hz VAD high-pass
        centered = arr - np.float32(np.mean(arr))
        diff = np.diff(centered, prepend=centered[0])
        # First-difference attenuates <100 Hz hum; estimate high-passed RMS cleanly
        rms = float(np.sqrt(np.mean(centered * centered)))
        hp_est = float(np.sqrt(np.mean(diff * diff)))
        eff_rms = min(rms, hp_est * 1.5) if hp_est > 0 else rms
        if eff_rms < self._ambient_rms * 1.8:
            self._ambient_rms = 0.92 * self._ambient_rms + 0.08 * max(eff_rms, 0.002)
        elif eff_rms < 0.05:
            # Very slow upward drift handles a fan/AC turning on after startup without following speech
            self._ambient_rms = 0.992 * self._ambient_rms + 0.008 * eff_rms
        self._silence_rms_floor = max(0.004, self._ambient_rms * 1.4)

    def _has_speech_in_chunk(self, pcm_bytes: bytes, audio_float: Optional[np.ndarray] = None) -> bool:
        """Return True iff the chunk contains human speech (Silero neural VAD primary, WebRTC fallback)."""
        if self._silero_vad is not None:
            if audio_float is None:
                samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            else:
                samples = np.asarray(audio_float, dtype=np.float32).reshape(-1)
            return self._silero_vad.is_speech(samples)

        hp_pcm, rms = self._highpass_for_vad(pcm_bytes)
        dynamic_floor = max(
            self._rms_speech_threshold,
            self._ambient_rms * 2.2,
            self._recording_peak_rms * 0.22,
        )
        if rms < dynamic_floor:
            self._vad_residual.clear()
            return False

        self._vad_residual.extend(hp_pcm)
        voiced_frames = 0
        total_frames = 0
        while len(self._vad_residual) >= VAD_FRAME_BYTES:
            frame = bytes(self._vad_residual[:VAD_FRAME_BYTES])
            del self._vad_residual[:VAD_FRAME_BYTES]
            total_frames += 1
            try:
                if self._vad.is_speech(frame, SAMPLE_RATE):
                    voiced_frames += 1
            except Exception:
                pass
        if total_frames == 0:
            return False
        is_voiced = voiced_frames >= max(2, (total_frames * 3) // 5)
        if is_voiced:
            self._recording_peak_rms = max(self._recording_peak_rms, rms)
        return is_voiced

    def feed_kws_chunk(self, audio_float: np.ndarray) -> str:
        """Feed a float32 16 kHz audio chunk into sherpa-onnx KWS; return detected keyword or ''."""
        raw = np.asarray(audio_float, dtype=np.float32).reshape(-1)
        if raw.size == 0:
            return ""

        raw_rms = float(np.sqrt(np.mean(raw * raw)))
        self._stream_chunks += 1
        if raw_rms < self._silence_rms_floor:
            self._silent_chunks += 1
        else:
            self._silent_chunks = 0

        # Auto-reset KWS beam state on silence pauses so long ambient chatter never causes
        # beam drift or temporary "blind spots" (where GENO stops triggering for a few seconds).
        # Wait at least ~1.2s of silence (or 0.4s pause after >8s of continuous audio).
        if self._stream_chunks > 12 and (
            self._silent_chunks >= 12 or (self._stream_chunks >= 80 and self._silent_chunks >= 4)
        ):
            self._kws.reset_stream(self._stream)
            self._silent_chunks = 0
            self._stream_chunks = 0
            return ""

        samples = self._agc.process(raw) if self._agc is not None else raw
        self._stream.accept_waveform(SAMPLE_RATE, samples)
        detected = ""
        while self._kws.is_ready(self._stream):
            self._kws.decode_stream(self._stream)
            res = (self._kws.get_result(self._stream) or "").strip()
            if res:
                self._kws.reset_stream(self._stream)
                self._silent_chunks = 0
                self._stream_chunks = 0
                detected = res
        return detected

    def _begin_recording(
        self,
        *,
        initial_chunks: Optional[list[bytes]] = None,
        already_spoken: bool = False,
    ) -> tuple[bool, float, float]:
        self._listener.start_recording(initial_chunks=initial_chunks)
        self._reset_kws_stream()
        self._recording_peak_rms = 0.0
        self._vad_hp_prev_x = 0.0
        self._vad_hp_prev_y = 0.0
        self._emit_state("listening")
        self._play_sound_async(self._listening_sound)
        started_at = time.monotonic()
        return already_spoken, started_at, started_at

    def _finish_recording(self, *, trim_trailing_seconds: float, has_spoken: bool = True) -> bool:
        if not has_spoken and not self._listener.has_recorded_audio(min_seconds=0.35):
            self._listener.cancel_recording()
            self._reset_kws_stream()
            self._emit_state("waiting")
            self._play_sound_async(self._stop_sound)
            return False
        cmd_path = str(get_cache_dir(create=True) / f"command_{int(time.time() * 1000)}.wav")
        self._listener.stop_recording(cmd_path, trim_trailing_seconds=trim_trailing_seconds)
        self.caller(cmd_path)
        self._play_sound_async(self._stop_sound)
        self._listener.clear_queue()
        self._reset_kws_stream()
        return False

    def start_streaming(self) -> None:
        listener = self._ensure_listener()
        with listener.stream():
            has_spoken = False
            recording_started_at = 0.0
            last_speech_time = 0.0
            was_paused = False
            pre_roll: deque[bytes] = deque(maxlen=2)
            last_chunk_at = time.monotonic()

            while self._stop_event is None or not self._stop_event.is_set():
                if self._is_paused():
                    if not was_paused:
                        if self._listener.is_recording:
                            self._listener.cancel_recording()
                        self._listener.clear_queue()
                        self._reset_kws_stream()
                        pre_roll.clear()
                        has_spoken = False
                        was_paused = True
                    if self._manual_stop_event is not None:
                        self._manual_stop_event.clear()
                    last_chunk_at = time.monotonic()
                    time.sleep(0.1)
                    continue

                if was_paused:
                    self._listener.clear_queue()
                    self._reset_kws_stream()
                    last_chunk_at = time.monotonic()
                    was_paused = False

                if self._manual_stop_event is not None and self._manual_stop_event.is_set():
                    self._manual_stop_event.clear()
                    if self._listener.is_recording:
                        if has_spoken:
                            log("\n[Manual Stop -> Processing recorded command]")
                            has_spoken = self._finish_recording(trim_trailing_seconds=0.0, has_spoken=True)
                        else:
                            self._listener.cancel_recording()
                            self._reset_kws_stream()
                            self._emit_state("waiting")
                            self._play_sound_async(self._stop_sound)
                            has_spoken = False
                    else:
                        self._emit_state("waiting")
                    continue

                if self._manual_start_event is not None and self._manual_start_event.is_set():
                    self._manual_start_event.clear()
                    if not self._listener.is_recording and not self._is_busy():
                        log("\n======= MANUAL RECORDING STARTED (GUI/Space)")
                        has_spoken, recording_started_at, last_speech_time = self._begin_recording()
                    continue

                try:
                    audio_float = self._listener.get_chunk(timeout=0.1)
                    last_chunk_at = time.monotonic()
                except queue.Empty:
                    now = time.monotonic()
                    if self._listener.is_recording:
                        if has_spoken and (now - last_speech_time) >= self._silence_timeout:
                            trim_sec = max(0.0, self._silence_timeout - 0.5)
                            has_spoken = self._finish_recording(trim_trailing_seconds=trim_sec)
                        elif not has_spoken and (now - recording_started_at) >= self._initial_silence_timeout:
                            self._listener.cancel_recording()
                            self._reset_kws_stream()
                            self._emit_state("waiting")
                    elif (now - last_chunk_at) >= 12.0:
                        raise RuntimeError("Audio input stream stalled for >12s — reinitializing microphone")
                    continue

                raw_bytes = self._listener.float_to_pcm16_bytes(audio_float)
                now = time.monotonic()

                if self._listener.is_recording:
                    self._listener.add_recorded_chunk(raw_bytes)
                    if self._has_speech_in_chunk(raw_bytes, audio_float):
                        has_spoken = True
                        last_speech_time = now

                    if (now - recording_started_at) >= 40.0:
                        has_spoken = self._finish_recording(trim_trailing_seconds=0.0, has_spoken=True)
                    elif has_spoken and (now - last_speech_time) >= self._silence_timeout:
                        trim_sec = max(0.0, self._silence_timeout - 0.5)
                        has_spoken = self._finish_recording(trim_trailing_seconds=trim_sec)
                    elif not has_spoken and (now - recording_started_at) >= self._initial_silence_timeout:
                        self._listener.cancel_recording()
                        self._reset_kws_stream()
                        self._emit_state("waiting")
                else:
                    self._update_ambient_noise(audio_float)
                    pre_roll.append(raw_bytes)
                    if not self._wake_word_required():
                        if self._has_speech_in_chunk(raw_bytes, audio_float):
                            log("\n======= DIRECT SPEECH DETECTED (wake-word off)")
                            has_spoken, recording_started_at, last_speech_time = self._begin_recording(
                                initial_chunks=list(pre_roll),
                                already_spoken=True,
                            )
                            pre_roll.clear()
                        continue

                    keyword = self.feed_kws_chunk(audio_float)
                    if keyword and (now - self._last_trigger_at) >= self._trigger_cooldown_s:
                        self._last_trigger_at = now
                        log(f"\n======= SHERPA KWS DETECTED: {keyword}")
                        pre_roll.clear()
                        has_spoken, recording_started_at, last_speech_time = self._begin_recording()


def _cli_main() -> int:
    import argparse
    import soundfile as sf

    parser = argparse.ArgumentParser(
        description="Live microphone test for sherpa-onnx GENO wake-word detection (no Vosk)."
    )
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_SUBDIR, help="Path to sherpa-kws model folder")
    parser.add_argument("--score", type=float, default=1.4, help="Keyword boosting score (default: 1.4)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.22,
        help="Detection threshold — lower = more sensitive, higher = fewer false triggers (default: 0.22)",
    )
    parser.add_argument(
        "--max-gain",
        type=float,
        default=8.0,
        help="Max far-field AGC boost multiplier for distant voices (default: 8.0)",
    )
    parser.add_argument(
        "--no-agc",
        action="store_true",
        help="Disable far-field HPF + Automatic Gain Control",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Full test: trigger on GENO -> record command -> auto-stop on silence via WebRTC VAD",
    )
    parser.add_argument("--no-sound", action="store_true", help="Mute start/stop chimes during test")
    args = parser.parse_args()

    t0 = time.perf_counter()
    stop_ev = threading.Event()
    sound_ev = threading.Event()
    if not args.no_sound:
        sound_ev.set()

    def _on_recorded(wav_path: str) -> None:
        try:
            info = sf.info(wav_path)
            print(f"\n✅ Recorded command WAV: {wav_path} ({info.duration:.2f}s @ {info.samplerate}Hz)", flush=True)
        except Exception:
            print(f"\n✅ Recorded command WAV: {wav_path}", flush=True)

    engine = SherpaKwsEngine(
        caller=_on_recorded,
        model=args.model_dir,
        stop_event=stop_ev,
        confirmation_sounds_event=sound_ev,
        keywords_score=args.score,
        keywords_threshold=args.threshold,
        far_field_agc=not args.no_agc,
        max_agc_gain=args.max_gain,
    )
    load_s = time.perf_counter() - t0
    print(
        f"Sherpa-ONNX KWS loaded in {load_s:.2f}s "
        f"(model={args.model_dir}, score={args.score}, threshold={args.threshold}, "
        f"far_field_agc={not args.no_agc}, max_gain={args.max_gain}x)"
    )

    if args.record:
        print("Mode: FULL (Say 'Geno' -> speak a command -> pause 1.5s to auto-stop). Press Ctrl+C to exit.\n", flush=True)
        try:
            engine.start_streaming()
        except KeyboardInterrupt:
            stop_ev.set()
            print("\nStopped.")
        return 0

    # Lightweight KWS-only detection loop so the user can test saying "Geno" / "جينو" repeatedly
    print("Mode: WAKE-WORD TEST (Say 'Geno' / 'Hey Geno' / 'جينو' — talk normally to check false triggers). Press Ctrl+C to exit.\n", flush=True)
    hit_count = 0
    try:
        listener = engine._ensure_listener()
        with listener.stream():
            while True:
                try:
                    chunk = listener.get_chunk(timeout=0.1)
                except queue.Empty:
                    continue
                kw = engine.feed_kws_chunk(chunk)
                now = time.monotonic()
                if kw and (now - engine._last_trigger_at) >= engine._trigger_cooldown_s:
                    engine._last_trigger_at = now
                    hit_count += 1
                    print(f"[{time.strftime('%H:%M:%S')}] ✅ HIT #{hit_count}: {kw}", flush=True)
                    engine._play_sound_async(engine._listening_sound)
    except KeyboardInterrupt:
        print(f"\nStopped (total hits: {hit_count}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
