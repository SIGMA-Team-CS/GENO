import sys
import threading
import wave
import queue
import numpy as np
from pathlib import Path
from utilities import log

_NR_MOD = None
_NR_LOADING = False


def _ensure_noisereduce_bg() -> None:
    """Import heavy `noisereduce` (scipy/matplotlib) in background so cold-boot mic starts in <1s."""
    global _NR_MOD, _NR_LOADING
    if _NR_MOD is not None or _NR_LOADING:
        return
    _NR_LOADING = True

    def _loader() -> None:
        global _NR_MOD
        try:
            import noisereduce as nr

            _NR_MOD = nr
        except Exception:
            _NR_MOD = None

    threading.Thread(target=_loader, name="geno-noisereduce-loader", daemon=True).start()

class Listener:
    def __init__(self, channels=1, rate=16000, block_size=8000):
        self.__channels = channels
        self.__rate = rate
        self.__block_size = block_size

        # Bounded queue prevents unbounded RAM/backlog growth when daemon is paused or busy
        self.__q = queue.Queue(maxsize=16)
        self.__recorded_frames = []
        self.__is_recording = False

        log("Capturing Noise... be quite for two seconds!")
        _ensure_noisereduce_bg()
        self.__noise_profile = self.listen(2)
        self.__noise_rms = float(np.sqrt(np.mean(np.square(self.__noise_profile.astype(np.float64))))) if len(self.__noise_profile) else 0.005

    def audio_callback(self, indata, frames, time, status):
        if status:
            log(status, file=sys.stderr)
        chunk = indata[:, 0].copy()
        try:
            self.__q.put_nowait(chunk)
        except queue.Full:
            try:
                self.__q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.__q.put_nowait(chunk)
            except queue.Full:
                pass

    def get_chunk(self, timeout=None):
        if timeout is None:
            return self.__q.get()
        return self.__q.get(timeout=timeout)

    def has_recorded_audio(self, min_seconds: float = 0.35) -> bool:
        if not self.__recorded_frames:
            return False
        total_bytes = sum(len(chunk) for chunk in self.__recorded_frames)
        # PCM-16 mono = 2 bytes per sample
        return (total_bytes / float(self.__rate * 2)) >= min_seconds

    def has_speech_energy(
        self,
        min_active_seconds: float = 0.2,
        rms_ratio: float = 2.0,
        min_rms: float = 0.010,
    ) -> bool:
        """Return True only if recorded PCM-16 frames contain real speech above ambient noise."""
        if not self.__recorded_frames:
            return False
        raw = b"".join(self.__recorded_frames)
        if len(raw) < int(self.__rate * 2 * min_active_seconds):
            return False
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return False
        # Measure RMS across 50ms windows so short clear commands pass while steady room noise fails
        win = max(1, int(self.__rate * 0.05))
        n_wins = samples.size // win
        if n_wins <= 0:
            return False
        framed = samples[: n_wins * win].reshape(n_wins, win)
        win_rms = np.sqrt(np.mean(np.square(framed), axis=1))
        noise_floor = max(getattr(self, "_Listener__noise_rms", 0.005), 0.004)
        threshold = max(min_rms, noise_floor * rms_ratio)
        active_windows = int(np.sum(win_rms >= threshold))
        min_windows = max(2, int(min_active_seconds / 0.05))
        return active_windows >= min_windows

    def listen(self, seconds=6):
        import sounddevice as sd
        audio = sd.rec(int(seconds * self.__rate), samplerate=self.__rate, channels=self.__channels, dtype="float32")
        sd.wait()
        return audio[:, 0]

    def float_to_pcm16_bytes(self, audio_chunk):
        """Convert raw float32 microphone audio directly to PCM-16 bytes without spectral distortion."""
        return np.clip(audio_chunk * 32767, -32768, 32767).astype(np.int16).tobytes()

    def reduce_noise(self, audio_chunk, prop_decrease=0.8):
        nr = _NR_MOD
        if nr is None:
            return self.float_to_pcm16_bytes(audio_chunk)
        reduced_float = nr.reduce_noise(
            y=audio_chunk, 
            sr=self.__rate, 
            y_noise=self.__noise_profile,
            stationary=True, 
            prop_decrease=prop_decrease
        )
        return self.float_to_pcm16_bytes(reduced_float)

    def stream(self, dtype='float32'):
        import sounddevice as sd
        return sd.InputStream(samplerate=self.__rate, channels=self.__channels, dtype=dtype, blocksize=self.__block_size, callback=self.audio_callback)

    def clear_queue(self):
        with self.__q.mutex:
            self.__q.queue.clear()

    def start_recording(self, initial_chunks=None):
        self.clear_queue()

        self.__recorded_frames = list(initial_chunks) if initial_chunks else []
        self.__is_recording = True
        log("\n[Recording Started... Speak your command]")

    def add_recorded_chunk(self, chunk):
        if self.__is_recording:
            self.__recorded_frames.append(chunk)

    def stop_recording(self, save_path="command.wav", trim_trailing_seconds: float = 0.0):
        self.__is_recording = False
        frames = list(self.__recorded_frames)
        self.__recorded_frames = []

        if trim_trailing_seconds > 0 and frames:
            chunk_seconds = self.__block_size / float(self.__rate)
            trim_chunks = int(trim_trailing_seconds / chunk_seconds)
            # Always keep at least 2 chunks (~1s) of audio so short utterances like "نعم" are preserved.
            if trim_chunks > 0 and len(frames) > trim_chunks + 2:
                frames = frames[:-trim_chunks]

        full_audio_bytes = b''.join(frames)

        if save_path and full_audio_bytes:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            with wave.open(save_path, 'wb') as wf:
                wf.setnchannels(self.__channels)
                wf.setsampwidth(2)
                wf.setframerate(self.__rate)
                wf.writeframes(full_audio_bytes)
            log(f"\n[Recording Saved to {save_path}]")

        audio_np = np.frombuffer(full_audio_bytes, dtype=np.int16)
        return full_audio_bytes, audio_np

    def cancel_recording(self):
        self.__is_recording = False
        self.__recorded_frames = []
        self.clear_queue()
        log("\n[Recording Cancelled - No speech detected]")

    @property
    def is_recording(self):
        return self.__is_recording

if __name__ == "__main__":
    listener = Listener()
    
    print("Capturing Noise...")
    noise_profile = listener.listen(2)