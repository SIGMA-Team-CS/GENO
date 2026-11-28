import numpy as np
import soundfile as sf


class Player:
    def __init__(self, channels=1, rate=16000):
        self.__rate = rate
        self.__channels = channels

    def play(self, audio_data, blocking=True):
        import sounddevice as sd

        if isinstance(audio_data, bytes):
            audio_data = np.frombuffer(audio_data, dtype=np.int16)

        sd.play(audio_data, samplerate=self.__rate, blocking=blocking)

    def play_file(self, file_path, volume=None):
        import sounddevice as sd

        gain = 1.0
        if volume is not None:
            try:
                vol_pct = max(0.0, min(100.0, float(volume)))
            except (TypeError, ValueError):
                vol_pct = 100.0
            if vol_pct <= 0.0:
                return
            gain = vol_pct / 100.0

        data, fs = sf.read(file_path, dtype="float32")
        if gain < 0.999:
            data = np.clip(data * gain, -1.0, 1.0)
        sd.play(data, fs)
        sd.wait()

    def stop(self):
        import sounddevice as sd

        sd.stop()


if __name__ == "__main__":
    from paths import get_asset_path

    player = Player()
    player.play_file(str(get_asset_path("sounds/listening.mp3")))
