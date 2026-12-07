from vosk import Model, KaldiRecognizer
from audio.listener import Listener as lsn
from audio.player import Player as ply
from paths import get_asset_path, get_cache_dir, resolve_model_path
from utilities import log
from collections import deque
import json
import queue
import re
import threading
import time
from typing import Callable, Optional

rate = 16000
path = str(get_cache_dir() / "command.wav")


class Engine:
    def __init__(
        self,
        caller,
        model=None,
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
    ):
        model_path = resolve_model_path(model or "models/vosk-model-small-en-us-0.15")
        self.__model = Model(str(model_path))
        self.__rec = KaldiRecognizer(self.__model, rate)

        self.__listener = lsn()
        self.__player = ply()
        self.caller = caller
        self.__silence_timeout = silence_timeout
        self.__initial_silence_timeout = initial_silence_timeout
        self.__stop_event = stop_event
        self.__enabled_event = enabled_event
        self.__busy_event = busy_event
        self.__manual_start_event = manual_start_event
        self.__manual_stop_event = manual_stop_event
        self.__wake_word_event = wake_word_event
        self.__confirmation_sounds_event = confirmation_sounds_event
        self.__volume_getter = volume_getter
        self.__on_state_change = on_state_change
        self.__listening_sound = str(get_asset_path("sounds/listening.mp3"))
        self.__stop_sound = str(get_asset_path("sounds/stop_listening.mp3"))
        self.__keyword_variations = [
            "geno", "gino", "gena", "gina", "you know",
            "jeno", "jino", "jena", "jina", "genome", "jean",
        ]

    def _emit_state(self, state: str) -> None:
        if self.__on_state_change is not None:
            try:
                self.__on_state_change(state)
            except Exception:
                pass

    def _is_busy(self) -> bool:
        return self.__busy_event is not None and self.__busy_event.is_set()

    def _is_paused(self) -> bool:
        if self._is_busy():
            return True
        if self.__enabled_event is not None and not self.__enabled_event.is_set():
            # Still allow an explicit manual push-to-talk trigger from the Home orb.
            if self.__manual_start_event is not None and self.__manual_start_event.is_set():
                return False
            if self.__listener.is_recording:
                return False
            return True
        return False

    def _confirmation_sounds_enabled(self) -> bool:
        if self.__confirmation_sounds_event is None:
            return True
        return self.__confirmation_sounds_event.is_set()

    def _wake_word_required(self) -> bool:
        if self.__wake_word_event is None:
            return True
        return self.__wake_word_event.is_set()

    def _current_volume(self) -> Optional[int]:
        if callable(self.__volume_getter):
            try:
                return int(self.__volume_getter())
            except Exception:
                return None
        return None

    def _play_sound_async(self, sound_path: str) -> None:
        """Play UI feedback chime asynchronously if confirmation sounds are enabled."""
        if not self._confirmation_sounds_enabled():
            return
        vol = self._current_volume()

        def _worker() -> None:
            try:
                self.__player.play_file(sound_path, volume=vol)
            except Exception:
                pass

        threading.Thread(target=_worker, name="geno-audio-chime", daemon=True).start()

    def _begin_recording(self, *, initial_chunks=None, already_spoken: bool = False) -> tuple[bool, float, float, str]:
        # Start recording FIRST, then play start chime asynchronously (0ms capture delay)
        self.__listener.start_recording(initial_chunks=initial_chunks)
        self.__rec.Reset()
        self._emit_state("listening")
        self._play_sound_async(self.__listening_sound)
        started_at = time.monotonic()
        return already_spoken, started_at, started_at, ""

    def _finish_recording(self, *, trim_trailing_seconds: float, has_spoken: bool = True) -> tuple[bool, str]:
        if not has_spoken and not self.__listener.has_recorded_audio(min_seconds=0.35):
            self.__listener.cancel_recording()
            self.__rec.Reset()
            self._emit_state("waiting")
            self._play_sound_async(self.__stop_sound)
            return False, ""
        cmd_path = str(get_cache_dir(create=True) / f"command_{int(time.time() * 1000)}.wav")
        self.__listener.stop_recording(cmd_path, trim_trailing_seconds=trim_trailing_seconds)
        # Queue immediately for Whisper, then play stop chime asynchronously
        self.caller(cmd_path)
        self._play_sound_async(self.__stop_sound)
        # Discard audio captured while processing/speaking TTS so
        # Geno never re-triggers wake-word detection on its own echo.
        self.__listener.clear_queue()
        self.__rec.Reset()
        return False, ""

    def start_streaming(self):
        with self.__listener.stream():
            has_spoken = False
            recording_started_at = 0.0
            last_speech_time = 0.0
            last_partial = ""
            was_paused = False
            pre_roll: "deque[bytes]" = deque(maxlen=2)
            last_chunk_at = time.monotonic()

            while self.__stop_event is None or not self.__stop_event.is_set():
                if self._is_paused():
                    if not was_paused:
                        if self.__listener.is_recording:
                            self.__listener.cancel_recording()
                        self.__listener.clear_queue()
                        self.__rec.Reset()
                        pre_roll.clear()
                        has_spoken = False
                        last_partial = ""
                        was_paused = True
                    if self.__manual_stop_event is not None:
                        self.__manual_stop_event.clear()
                    last_chunk_at = time.monotonic()
                    time.sleep(0.1)
                    continue

                if was_paused:
                    self.__listener.clear_queue()
                    self.__rec.Reset()
                    last_chunk_at = time.monotonic()
                    was_paused = False

                # Handle manual Start/Stop recording triggers from Home Orb / Space key
                # without ever disabling wake-word ("GENO") detection.
                if (
                    self.__manual_stop_event is not None
                    and self.__manual_stop_event.is_set()
                ):
                    self.__manual_stop_event.clear()
                    if self.__listener.is_recording:
                        if has_spoken:
                            log("\n[Manual Stop -> Processing recorded command]")
                            has_spoken, last_partial = self._finish_recording(
                                trim_trailing_seconds=0.0,
                                has_spoken=True,
                            )
                        else:
                            self.__listener.cancel_recording()
                            self.__rec.Reset()
                            self._emit_state("waiting")
                            self._play_sound_async(self.__stop_sound)
                            has_spoken = False
                            last_partial = ""
                    else:
                        self._emit_state("waiting")
                    continue

                if (
                    self.__manual_start_event is not None
                    and self.__manual_start_event.is_set()
                ):
                    self.__manual_start_event.clear()
                    if not self.__listener.is_recording and not self._is_busy():
                        log("\n======= MANUAL RECORDING STARTED (GUI/Space)")
                        (
                            has_spoken,
                            recording_started_at,
                            last_speech_time,
                            last_partial,
                        ) = self._begin_recording()
                    continue

                try:
                    audio_float = self.__listener.get_chunk(timeout=0.1)
                    last_chunk_at = time.monotonic()
                except queue.Empty:
                    now = time.monotonic()
                    if self.__listener.is_recording:
                        if has_spoken and (now - last_speech_time) >= self.__silence_timeout:
                            trim_sec = max(0.0, self.__silence_timeout - 0.5)
                            has_spoken, last_partial = self._finish_recording(
                                trim_trailing_seconds=trim_sec
                            )
                        elif not has_spoken and (now - recording_started_at) >= self.__initial_silence_timeout:
                            self.__listener.cancel_recording()
                            self.__rec.Reset()
                            self._emit_state("waiting")
                            last_partial = ""
                    elif (now - last_chunk_at) >= 12.0:
                        # PipeWire/ALSA stream stalled (e.g. boot GDM -> desktop audio handoff):
                        # exit stream cleanly so `_audio_listener_loop` re-initializes PortAudio.
                        raise RuntimeError("Audio input stream stalled for >12s — reinitializing microphone")
                    continue

                clean_bytes = self.__listener.reduce_noise(audio_float)
                raw_bytes = self.__listener.float_to_pcm16_bytes(audio_float)
                now = time.monotonic()

                if self.__listener.is_recording:
                    # Save raw PCM audio for Whisper to avoid chunk-boundary noisereduce distortion.
                    self.__listener.add_recorded_chunk(raw_bytes)
                else:
                    pre_roll.append(raw_bytes)

                if self.__rec.AcceptWaveform(clean_bytes):
                    result = json.loads(self.__rec.Result())
                    text = result.get("text", "").strip()

                    if self.__listener.is_recording:
                        if text:
                            has_spoken = True
                            last_speech_time = now
                            last_partial = ""
                    elif text:
                        lowered = text.lower()
                        if not self._wake_word_required():
                            log(f"\n======= DIRECT SPEECH DETECTED (wake-word off): {text}")
                            (
                                has_spoken,
                                recording_started_at,
                                last_speech_time,
                                last_partial,
                            ) = self._begin_recording(
                                initial_chunks=list(pre_roll),
                                already_spoken=True,
                            )
                            pre_roll.clear()
                            continue
                        if any(
                            re.search(rf"\b{re.escape(kw)}\b", lowered)
                            for kw in self.__keyword_variations
                        ):
                            log(f"\n======= YOU SAID GENO, Final Result: {text}")
                            pre_roll.clear()
                            (
                                has_spoken,
                                recording_started_at,
                                last_speech_time,
                                last_partial,
                            ) = self._begin_recording()
                            continue

                else:
                    partial = json.loads(self.__rec.PartialResult())
                    partial_text = partial.get("partial", "").strip()
                    if partial_text:
                        status_tag = "[REC]" if self.__listener.is_recording else "[IDLE]"
                        log(f"{status_tag} Listening: {partial_text}" + " " * 20, end="\r")
                        if not self.__listener.is_recording and not self._wake_word_required():
                            log(f"\n======= DIRECT SPEECH DETECTED (wake-word off): {partial_text}")
                            (
                                has_spoken,
                                recording_started_at,
                                last_speech_time,
                                last_partial,
                            ) = self._begin_recording(
                                initial_chunks=list(pre_roll),
                                already_spoken=True,
                            )
                            pre_roll.clear()
                            continue
                        if self.__listener.is_recording and partial_text != last_partial:
                            has_spoken = True
                            last_speech_time = now
                            last_partial = partial_text

                if self.__listener.is_recording:
                    # Hard 40s recording cap so ambient noise can never grow RAM infinitely
                    if (now - recording_started_at) >= 40.0:
                        has_spoken, last_partial = self._finish_recording(
                            trim_trailing_seconds=0.0,
                            has_spoken=True,
                        )
                    elif has_spoken and (now - last_speech_time) >= self.__silence_timeout:
                        # Trim excess trailing silence (leaving ~0.5s tail) so Whisper doesn't hallucinate.
                        trim_sec = max(0.0, self.__silence_timeout - 0.5)
                        has_spoken, last_partial = self._finish_recording(
                            trim_trailing_seconds=trim_sec
                        )
                    elif not has_spoken and (now - recording_started_at) >= self.__initial_silence_timeout:
                        self.__listener.cancel_recording()
                        self.__rec.Reset()
                        self._emit_state("waiting")
                        last_partial = ""
