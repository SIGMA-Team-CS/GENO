"""Wake-word + Voice Activity Detection (VAD) audio engine for GENO.

Replaces Vosk completely using:
    - `openwakeword` (ONNX Runtime) for low-CPU wake-word detection.
    - `webrtcvad` (+ RMS energy floor) for speech detection.
    - Exact silence timeout: once the user stops speaking, waits 3.0 seconds;
      if the user speaks again within 3 seconds, keeps recording seamlessly;
      if 3 full seconds of silence pass, stops recording, saves `command.wav`,
      and invokes `caller(save_path)`.

Requirements:
    ./venv/bin/pip install openwakeword

Usage in `main.py` (drop-in replacement for `audio.engine.Engine`):
    from audio.wake_word_engine import WakeWordEngine

    engine = WakeWordEngine(
        caller=run_voice_mode,
        wakeword_models=["hey_jarvis"],  # or ["models/hey_geno.onnx"]
        silence_timeout=3.0,
    )
    engine.start_streaming()
"""

from __future__ import annotations

import math
import queue
import sys
import threading
import wave
from pathlib import Path
from typing import Callable, Optional, Sequence

import noisereduce as nr
import numpy as np
import webrtcvad
from scipy.signal import lfilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SAMPLE_RATE: int = 16000
CHANNELS: int = 1
# 80 ms = 1280 samples @ 16 kHz -> exact native frame size for openWakeWord
# AND divides cleanly into four 20 ms (320-sample) frames for webrtcvad!
CHUNK_SAMPLES: int = 1280
CHUNK_DURATION_SEC: float = CHUNK_SAMPLES / SAMPLE_RATE  # 0.08s
VAD_FRAME_SAMPLES: int = 320  # 20 ms @ 16 kHz (required by webrtcvad)

DEFAULT_OUTPUT_PATH: str = "command.wav"


class _HighPassFilter:
    """Fast stateful 1st-order high-pass filter (~80 Hz) to strip mic DC offset & low hum."""

    def __init__(self, cutoff_hz: float = 80.0, sample_rate: int = SAMPLE_RATE) -> None:
        rc = 1.0 / (2.0 * math.pi * cutoff_hz)
        dt = 1.0 / float(sample_rate)
        alpha = rc / (rc + dt)
        self._b = np.array([alpha, -alpha], dtype=np.float64)
        self._a = np.array([1.0, -alpha], dtype=np.float64)
        self._zi = np.zeros(1, dtype=np.float64)

    def reset(self) -> None:
        self._zi = np.zeros(1, dtype=np.float64)

    def process(self, chunk_int16: np.ndarray) -> np.ndarray:
        filtered, self._zi = lfilter(
            self._b,
            self._a,
            chunk_int16.astype(np.float64),
            zi=self._zi,
        )
        return np.clip(filtered, -32768.0, 32767.0).astype(np.int16)


class _WakeWordAGC:
    """Smooth Automatic Gain Control keeping speech at openWakeWord's sweet-spot RMS (~300).

    - Attenuates loud close-mic speech quickly (fast attack) so it doesn't saturate
      openWakeWord's unnormalized melspectrogram.
    - Never amplifies pure silence into noise (caps boost at `max_gain` and gates
      below `min_active_rms`).
    """

    def __init__(
        self,
        *,
        target_rms: float = 300.0,
        min_active_rms: float = 120.0,
        min_gain: float = 0.05,
        max_gain: float = 1.5,
        attack: float = 0.65,
        release: float = 0.08,
    ) -> None:
        self.target_rms = float(target_rms)
        self.min_active_rms = float(min_active_rms)
        self.min_gain = float(min_gain)
        self.max_gain = float(max_gain)
        self.attack = float(attack)
        self.release = float(release)
        self.gain: float = 1.0

    def reset(self) -> None:
        self.gain = 1.0

    def process(self, chunk_int16: np.ndarray, *, noise_floor: float = 0.0) -> np.ndarray:
        rms = float(np.sqrt(np.mean(chunk_int16.astype(np.float32) ** 2)))
        gate = max(self.min_active_rms, noise_floor * 1.5)

        if rms >= gate:
            desired_gain = max(self.min_gain, min(self.max_gain, self.target_rms / rms))
        else:
            desired_gain = min(1.0, self.gain)

        # Fast attack when attenuating loud voice; gentle release when relaxing back
        alpha = self.attack if desired_gain < self.gain else self.release
        self.gain = (1.0 - alpha) * self.gain + alpha * desired_gain

        scaled = chunk_int16.astype(np.float32) * self.gain
        return np.clip(scaled, -32768.0, 32767.0).astype(np.int16)


class SpeechRecorder:
    """Tracks speech vs silence on 80 ms int16 PCM chunks using WebRTC VAD.

    - Starts recording after wake word detection.
    - Resets silence timer whenever speech is detected.
    - Signals completion once `silence_timeout` (default 3.0s) of continuous
      silence passes after the user has spoken, or `initial_silence_timeout`
      passes without any speech.
    """

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        vad_aggressiveness: int = 2,
        silence_timeout: float = 3.0,
        initial_silence_timeout: float = 5.0,
        max_record_seconds: float = 30.0,
        min_rms: float = 250.0,
        trailing_silence_keep: float = 0.35,
    ) -> None:
        self.sample_rate = sample_rate
        self.vad = webrtcvad.Vad(max(0, min(int(vad_aggressiveness), 3)))
        self.silence_timeout = float(silence_timeout)
        self.initial_silence_timeout = float(initial_silence_timeout)
        self.max_record_seconds = float(max_record_seconds)
        self.min_rms = float(min_rms)
        self.trailing_silence_keep = float(trailing_silence_keep)

        self.reset()

    def reset(self) -> None:
        self.chunks: list[np.ndarray] = []
        self.has_spoken: bool = False
        self.silence_seconds: float = 0.0
        self.total_seconds: float = 0.0
        self._silent_tail_chunks: int = 0

    def is_speech_chunk(self, chunk_int16: np.ndarray) -> bool:
        """Return True if an 80 ms int16 chunk contains human speech."""
        if chunk_int16.size == 0:
            return False

        rms = float(np.sqrt(np.mean(chunk_int16.astype(np.float32) ** 2)))
        if rms < self.min_rms:
            return False

        speech_frames = 0
        total_frames = chunk_int16.size // VAD_FRAME_SAMPLES
        for idx in range(total_frames):
            start = idx * VAD_FRAME_SAMPLES
            frame_bytes = chunk_int16[start : start + VAD_FRAME_SAMPLES].tobytes()
            if self.vad.is_speech(frame_bytes, self.sample_rate):
                speech_frames += 1

        # Require at least 2 of the 4 (20 ms) frames to be speech to reject brief clicks
        return speech_frames >= max(1, total_frames // 2)

    def feed(self, chunk_int16: np.ndarray) -> str:
        """Feed one 80 ms int16 chunk while recording.

        Returns:
            "recording"   : keep listening/recording.
            "done"        : user spoke and stayed silent for `silence_timeout`s (or hit max).
            "no_speech"   : user never spoke within `initial_silence_timeout`s.
        """
        chunk_sec = chunk_int16.size / float(self.sample_rate)
        self.chunks.append(chunk_int16.copy())
        self.total_seconds += chunk_sec

        if self.is_speech_chunk(chunk_int16):
            self.has_spoken = True
            self.silence_seconds = 0.0
            self._silent_tail_chunks = 0
        else:
            self.silence_seconds += chunk_sec
            self._silent_tail_chunks += 1

        if self.has_spoken and self.silence_seconds >= self.silence_timeout:
            return "done"
        if not self.has_spoken and self.silence_seconds >= self.initial_silence_timeout:
            return "no_speech"
        if self.total_seconds >= self.max_record_seconds:
            return "done" if self.has_spoken else "no_speech"
        return "recording"

    def save_wav(self, save_path: str | Path) -> Path:
        """Trim excess trailing silence and save the recorded PCM audio to WAV."""
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        keep_tail_chunks = max(1, int(round(self.trailing_silence_keep / CHUNK_DURATION_SEC)))
        trim_count = max(0, self._silent_tail_chunks - keep_tail_chunks)
        useful_chunks = self.chunks[:-trim_count] if trim_count > 0 else self.chunks

        audio_bytes = (
            np.concatenate(useful_chunks).astype(np.int16).tobytes()
            if useful_chunks
            else b""
        )

        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(self.sample_rate)
            wf.writeframes(audio_bytes)

        return out_path


class WakeWordEngine:
    """OpenWakeWord + WebRTC VAD streaming engine (no Vosk)."""

    def __init__(
        self,
        caller: Callable[[str], None],
        *,
        wakeword_models: Optional[Sequence[str]] = None,
        wake_threshold: float = 0.5,
        silence_timeout: float = 3.0,
        initial_silence_timeout: float = 5.0,
        max_record_seconds: float = 30.0,
        vad_aggressiveness: int = 2,
        min_rms: float = 250.0,
        save_path: str | Path = DEFAULT_OUTPUT_PATH,
        start_sound: Optional[str] = "public/listening.mp3",
        stop_sound: Optional[str] = "public/stop_listening.mp3",
        use_noise_reduce: bool = True,
        noise_profile_seconds: float = 2.0,
        prop_decrease: float = 0.8,
        use_agc: bool = True,
        agc_target_rms: float = 300.0,
        auto_download_models: bool = True,
        debug: bool = True,
        debug_raw_path: Optional[str | Path] = None,
        debug_clean_path: Optional[str | Path] = None,
    ) -> None:
        self.caller = caller
        self.wake_threshold = float(wake_threshold)
        self.save_path = Path(save_path)
        self.start_sound = start_sound
        self.stop_sound = stop_sound
        self.use_noise_reduce = use_noise_reduce
        self.noise_profile_seconds = float(noise_profile_seconds)
        self.prop_decrease = float(prop_decrease)
        self.use_agc = use_agc
        self.debug = debug
        self.debug_raw_path = Path(debug_raw_path) if debug_raw_path else None
        self.debug_clean_path = Path(debug_clean_path) if debug_clean_path else None

        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stop_event = threading.Event()
        self._is_recording: bool = False
        self._noise_profile: Optional[np.ndarray] = None

        self._recorder = SpeechRecorder(
            sample_rate=SAMPLE_RATE,
            vad_aggressiveness=vad_aggressiveness,
            silence_timeout=silence_timeout,
            initial_silence_timeout=initial_silence_timeout,
            max_record_seconds=max_record_seconds,
            min_rms=min_rms,
        )
        self._oww_model = self._load_openwakeword(
            wakeword_models=wakeword_models,
            auto_download=auto_download_models,
        )
        # Pre-warm with real silence once and cache clean silence buffers for instant zero-lag resets
        silent_chunk = np.zeros(CHUNK_SAMPLES, dtype=np.int16)
        for _ in range(15):
            self._oww_model.predict(silent_chunk)
        prep = getattr(self._oww_model, "preprocessor", None)
        self._blank_melspec_buffer: Optional[np.ndarray] = (
            prep.melspectrogram_buffer.copy()
            if prep is not None and hasattr(prep, "melspectrogram_buffer")
            else None
        )
        self._blank_feature_buffer: Optional[np.ndarray] = (
            prep.feature_buffer.copy()
            if prep is not None and hasattr(prep, "feature_buffer")
            else None
        )
        self._hp_filter = _HighPassFilter(cutoff_hz=80.0, sample_rate=SAMPLE_RATE)
        self._agc = _WakeWordAGC(target_rms=agc_target_rms)
        self._base_min_rms = float(min_rms)
        self._ambient_rms: float = 0.0
        self._player = self._init_player()

    def _reset_wakeword_model(self) -> None:
        """Instantly reset wake-word buffers to clean pre-warmed silence (zero warmup lag)."""
        from collections import deque

        self._oww_model.reset()
        # Pre-fill 5 zero entries so openWakeWord doesn't mute the first 0.4s after reset
        for mdl_name in self._oww_model.models.keys():
            self._oww_model.prediction_buffer[mdl_name] = deque([0.0] * 5, maxlen=30)

        prep = getattr(self._oww_model, "preprocessor", None)
        if prep is not None:
            if hasattr(prep, "raw_data_buffer"):
                prep.raw_data_buffer.clear()
            if hasattr(prep, "accumulated_samples"):
                prep.accumulated_samples = 0
            if self._blank_melspec_buffer is not None and hasattr(prep, "melspectrogram_buffer"):
                prep.melspectrogram_buffer = self._blank_melspec_buffer.copy()
            if self._blank_feature_buffer is not None and hasattr(prep, "feature_buffer"):
                prep.feature_buffer = self._blank_feature_buffer.copy()

    @staticmethod
    def _load_openwakeword(
        *,
        wakeword_models: Optional[Sequence[str]],
        auto_download: bool,
    ):
        try:
            import openwakeword
            from openwakeword.model import Model as OWWModel
        except ImportError as exc:
            raise RuntimeError(
                "openwakeword is not installed. Install it with:\n"
                "  ./venv/bin/pip install openwakeword"
            ) from exc

        model_list = list(wakeword_models) if wakeword_models else []

        # Resolve relative local model paths against PROJECT_ROOT if needed
        resolved_models: list[str] = []
        for m in model_list:
            p = Path(m)
            if p.is_file():
                resolved_models.append(str(p))
            elif (PROJECT_ROOT / p).is_file():
                resolved_models.append(str(PROJECT_ROOT / p))
            else:
                resolved_models.append(m)

        # Ensure openWakeWord's required ONNX feature extractors exist (~2.4 MB only, skip demo models)
        if auto_download:
            try:
                oww_pkg_dir = Path(openwakeword.__file__).resolve().parent / "resources" / "models"
                oww_pkg_dir.mkdir(parents=True, exist_ok=True)
                missing_named = [m for m in resolved_models if not Path(m).is_file()]
                if missing_named and hasattr(openwakeword.utils, "download_models"):
                    openwakeword.utils.download_models(model_names=missing_named)
                elif hasattr(openwakeword, "FEATURE_MODELS") and hasattr(openwakeword.utils, "download_file"):
                    for feat in openwakeword.FEATURE_MODELS.values():
                        url = feat["download_url"].replace(".tflite", ".onnx")
                        fname = url.split("/")[-1]
                        if not (oww_pkg_dir / fname).is_file():
                            openwakeword.utils.download_file(url, str(oww_pkg_dir))
            except Exception:
                pass

        # Support both openWakeWord 0.6+ (`wakeword_models`) and 0.4/0.5 (`wakeword_model_paths`)
        try:
            return OWWModel(
                wakeword_models=resolved_models,
                inference_framework="onnx",
            )
        except TypeError:
            return OWWModel(wakeword_model_paths=resolved_models)

    @staticmethod
    def _init_player():
        try:
            from audio.player import Player
            return Player()
        except Exception:
            return None

    def _play_cue(self, sound_path: Optional[str]) -> None:
        if not sound_path or self._player is None:
            return
        path = Path(sound_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if path.is_file():
            try:
                self._player.play_file(str(path))
            except Exception:
                pass

    def _clear_queue(self) -> None:
        with self._audio_queue.mutex:
            self._audio_queue.queue.clear()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            print(f"[Audio] {status}", file=sys.stderr)
        self._audio_queue.put(indata[:, 0].copy())

    def stop(self) -> None:
        """Stop the streaming loop cleanly."""
        self._stop_event.set()

    def _capture_noise_profile(self, sd_module) -> Optional[np.ndarray]:
        """Record room noise for `noise_profile_seconds` (same approach as `audio/listener.py`)."""
        if not self.use_noise_reduce or self.noise_profile_seconds <= 0:
            return None
        print(f"[GENO] Capturing room noise... be quiet for {self.noise_profile_seconds:.0f} seconds!")
        audio = sd_module.rec(
            int(self.noise_profile_seconds * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="float32",
        )
        sd_module.wait()
        return audio[:, 0]

    def _reduce_noise(self, audio_float: np.ndarray) -> np.ndarray:
        """Apply stationary noise reduction (matching `audio/listener.py`) and return int16 PCM."""
        if self.use_noise_reduce and self._noise_profile is not None:
            reduced = nr.reduce_noise(
                y=audio_float,
                sr=SAMPLE_RATE,
                y_noise=self._noise_profile,
                stationary=True,
                prop_decrease=self.prop_decrease,
            )
        else:
            reduced = audio_float
        clean_int16 = np.clip(reduced * 32767.0, -32768.0, 32767.0).astype(np.int16)
        return self._hp_filter.process(clean_int16)

    @staticmethod
    def _open_debug_wav(path: Optional[Path]) -> Optional[wave.Wave_write]:
        if path is None:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        wf = wave.open(str(path), "wb")
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(SAMPLE_RATE)
        return wf

    def start_streaming(self) -> None:
        """Listen continuously for the wake word, record speech, and save after 3s silence."""
        import sounddevice as sd

        self._stop_event.clear()
        self._noise_profile = self._capture_noise_profile(sd)
        loaded_models = list(self._oww_model.models.keys())
        peak_score = 0.0
        print(f"[GENO] Listening for wake word(s): {loaded_models} (threshold={self.wake_threshold})")

        raw_wav = self._open_debug_wav(self.debug_raw_path)
        clean_wav = self._open_debug_wav(self.debug_clean_path)
        if raw_wav or clean_wav:
            print(
                f"[DEBUG] Recording full session -> raw: {self.debug_raw_path} | "
                f"processed: {self.debug_clean_path}"
            )

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=CHUNK_SAMPLES,
                callback=self._audio_callback,
            ):
                while not self._stop_event.is_set():
                    try:
                        raw_float = self._audio_queue.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    if raw_wav is not None:
                        raw_int16 = np.clip(raw_float * 32767.0, -32768.0, 32767.0).astype(np.int16)
                        raw_wav.writeframes(raw_int16.tobytes())

                    # Apply stationary noise reduction + DC/hum high-pass filter before OWW & VAD
                    chunk = self._reduce_noise(raw_float)
                    if clean_wav is not None:
                        clean_wav.writeframes(chunk.tobytes())

                    rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))

                    if not self._is_recording:
                        # Track ambient room noise floor smoothly when quiet
                        if self._ambient_rms == 0.0:
                            self._ambient_rms = rms
                        elif rms < self._ambient_rms * 2.5:
                            self._ambient_rms = 0.95 * self._ambient_rms + 0.05 * rms

                        oww_chunk = (
                            self._agc.process(chunk, noise_floor=self._ambient_rms)
                            if self.use_agc
                            else chunk
                        )
                        predictions = self._oww_model.predict(oww_chunk)
                        best_name, best_score = max(
                            predictions.items(),
                            key=lambda kv: kv[1],
                            default=("", 0.0),
                        )
                        if best_score > peak_score:
                            peak_score = best_score

                        if self.debug:
                            bars = min(10, int(rms / 300))
                            meter = "#" * bars + "-" * (10 - bars)
                            scores_str = ", ".join(f"{k}: {v:.2f}" for k, v in predictions.items())
                            print(
                                f"[IDLE] Mic [{meter}] RMS:{int(rms):4d} (gain:{self._agc.gain:.2f}) | {scores_str} "
                                f"| peak:{peak_score:.2f} (need>={self.wake_threshold:.2f})   ",
                                end="\r",
                                flush=True,
                            )

                        if best_score >= self.wake_threshold:
                            print(f"\n[GENO] Wake word detected: '{best_name}' ({best_score:.2f})")
                            peak_score = 0.0
                            self._play_cue(self.start_sound)
                            self._clear_queue()
                            self._agc.reset()
                            self._reset_wakeword_model()
                            self._recorder.min_rms = max(self._base_min_rms, self._ambient_rms * 1.8)
                            self._recorder.reset()
                            self._is_recording = True
                            print("[GENO] Recording... speak your command.")
                        continue

                    # Recording state: track speech & 3-second silence timeout
                    state = self._recorder.feed(chunk)
                    if state == "recording":
                        if self.debug:
                            if self._recorder.silence_seconds == 0.0 and self._recorder.has_spoken:
                                status_lbl = "SPEAKING"
                            elif self._recorder.has_spoken:
                                status_lbl = (
                                    f"SILENCE {self._recorder.silence_seconds:.1f}s/"
                                    f"{self._recorder.silence_timeout:.1f}s"
                                )
                            else:
                                status_lbl = f"WAIT SPEECH {self._recorder.silence_seconds:.1f}s"
                            print(
                                f"[REC]  RMS:{int(rms):4d} | {status_lbl} | total:{self._recorder.total_seconds:.1f}s      ",
                                end="\r",
                                flush=True,
                            )
                        continue

                    self._is_recording = False

                    if state == "no_speech":
                        print("\n[GENO] No speech detected. Returning to wake-word mode.")
                        self._recorder.reset()
                        self._clear_queue()
                        self._reset_wakeword_model()
                        continue

                    # state == "done": user stopped speaking for 3 seconds -> save & invoke caller
                    saved = self._recorder.save_wav(self.save_path)
                    print(f"\n[GENO] Speech finished. Saved recording to: {saved}")
                    self._play_cue(self.stop_sound)

                    try:
                        self.caller(str(saved))
                    except Exception as exc:
                        print(f"[GENO] Caller error: {exc}", file=sys.stderr)

                    # Flush stale audio & wake-word feature buffers completely before listening again
                    self._recorder.reset()
                    self._clear_queue()
                    self._hp_filter.reset()
                    self._agc.reset()
                    self._reset_wakeword_model()
                    print(f"[GENO] Listening for wake word(s): {loaded_models}")
        finally:
            if raw_wav is not None:
                raw_wav.close()
                print(f"\n[DEBUG] Saved raw mic recording to: {self.debug_raw_path}")
            if clean_wav is not None:
                clean_wav.close()
                print(f"[DEBUG] Saved processed recording to: {self.debug_clean_path}")


def _run_offline_self_test() -> None:
    """Verify VAD speech tracking, mid-sentence pause handling, 3s silence stop, and WAV saving."""
    import tempfile

    print("=== Running WakeWordEngine / SpeechRecorder offline self-test ===")

    # Generate synthetic 80 ms speech-like voiced audio (multi-harmonic) vs silence
    t = np.arange(CHUNK_SAMPLES, dtype=np.float32) / SAMPLE_RATE
    voiced = (
        6000.0 * np.sin(2 * np.pi * 180 * t)
        + 4000.0 * np.sin(2 * np.pi * 520 * t)
        + 2500.0 * np.sin(2 * np.pi * 1100 * t)
    ).astype(np.int16)
    silence = np.zeros(CHUNK_SAMPLES, dtype=np.int16)

    rec = SpeechRecorder(silence_timeout=3.0, initial_silence_timeout=5.0, vad_aggressiveness=1)
    # 1. User speaks for 0.8s (10 chunks)
    for _ in range(10):
        assert rec.feed(voiced) == "recording"
    assert rec.has_spoken is True

    # 2. User pauses for 1.6s (20 chunks < 3.0s) -> must NOT stop yet!
    for _ in range(20):
        assert rec.feed(silence) == "recording"
    assert 1.5 <= rec.silence_seconds <= 1.7

    # 3. User resumes speaking for 0.4s (5 chunks) -> silence timer MUST reset to 0!
    for _ in range(5):
        assert rec.feed(voiced) == "recording"
    assert rec.silence_seconds == 0.0

    # 4. User stops speaking -> after 3.0s (38 chunks * 0.08s = 3.04s) it MUST return "done"
    final_state = "recording"
    silent_chunks_fed = 0
    for _ in range(45):
        silent_chunks_fed += 1
        final_state = rec.feed(silence)
        if final_state == "done":
            break
    assert final_state == "done", f"Expected 'done', got {final_state}"
    assert 37 <= silent_chunks_fed <= 39, f"Expected ~38 chunks (~3.0s), got {silent_chunks_fed}"

    # 5. Save WAV and verify valid 16 kHz mono 16-bit PCM file with trailing silence trimmed
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = rec.save_wav(Path(tmpdir) / "command.wav")
        assert wav_path.is_file()
        with wave.open(str(wav_path), "rb") as wf:
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2
            assert wf.getframerate() == SAMPLE_RATE
            duration = wf.getnframes() / float(wf.getframerate())
            # Speech (0.8 + 1.6 + 0.4 = 2.8s) + trimmed tail (~0.35s) ≈ 3.1–3.3s (NOT 5.8s!)
            assert 2.8 <= duration <= 3.6, f"Unexpected WAV duration: {duration:.2f}s"

    # 6. No-speech timeout test
    rec.reset()
    state = "recording"
    for _ in range(70):
        state = rec.feed(silence)
        if state != "recording":
            break
    assert state == "no_speech", f"Expected 'no_speech', got {state}"

    print("[PASS] 1. Speech detection + mid-sentence pause (<3s) keeps recording")
    print("[PASS] 2. Exact 3.0s silence stops recording & trims trailing dead air")
    print("[PASS] 3. Valid 16 kHz mono WAV saved & no-speech timeout works")
    print("=== All offline self-tests passed! ===")


if __name__ == "__main__":
    if "--test" in sys.argv:
        _run_offline_self_test()
        sys.exit(0)

    def _on_command_saved(audio_path: str) -> None:
        print(f"[Callback] Ready to transcribe: {audio_path}")

    try:
        engine = WakeWordEngine(
            caller=_on_command_saved,
            wakeword_models=["models/gino.onnx"],
            wake_threshold=0.40,
            silence_timeout=3.0,
            debug_raw_path="debug_raw.wav",
            debug_clean_path="debug_clean.wav",
        )
        engine.start_streaming()
    except KeyboardInterrupt:
        print("\n[GENO] Stopped.")
    except RuntimeError as exc:
        print(f"[Error] {exc}")
