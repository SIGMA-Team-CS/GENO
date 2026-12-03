import threading
import time

import numpy as np
import soundfile as sf


class Player:
    def __init__(self, channels=1, rate=16000):
        self.__rate = rate
        self.__channels = channels
        self._stop_event = threading.Event()

    def play(self, audio_data, blocking=True):
        import sounddevice as sd

        if isinstance(audio_data, bytes):
            audio_data = np.frombuffer(audio_data, dtype=np.int16)

        sd.play(audio_data, samplerate=self.__rate, blocking=blocking)

    def play_file(self, file_path, volume=None, stop_event: threading.Event | None = None):
        import sounddevice as sd

        self._stop_event.clear()
        if stop_event is not None and stop_event.is_set():
            return False

        gain = 1.0
        if volume is not None:
            try:
                vol_pct = max(0.0, min(100.0, float(volume)))
            except (TypeError, ValueError):
                vol_pct = 100.0
            if vol_pct <= 0.0:
                return True
            gain = vol_pct / 100.0

        data, fs = sf.read(file_path, dtype="float32")
        if stop_event is not None and stop_event.is_set():
            return False
        if gain < 0.999:
            data = np.clip(data * gain, -1.0, 1.0)

        duration_s = float(len(data)) / float(fs) if fs else 0.0
        sd.play(data, fs)
        deadline = time.monotonic() + duration_s + 0.5
        while time.monotonic() < deadline:
            if self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()):
                sd.stop()
                return False
            try:
                stream = sd.get_stream()
                if stream is None or not stream.active:
                    break
            except Exception:
                break
            time.sleep(0.025)
        return not (self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()))

    def stop(self):
        import sounddevice as sd

        self._stop_event.set()
        try:
            sd.stop()
        except Exception:
            pass


if __name__ == "__main__":
    from paths import get_asset_path

    player = Player()
    player.play_file(str(get_asset_path("sounds/listening.mp3")))
