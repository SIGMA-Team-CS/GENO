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

    def play_file(self, file_path):
        import sounddevice as sd

        data, fs = sf.read(file_path, dtype="float32")
        sd.play(data, fs)
        sd.wait()

    def stop(self):
        import sounddevice as sd

        sd.stop()


if __name__ == "__main__":
    from paths import get_asset_path

    player = Player()
    player.play_file(str(get_asset_path("sounds/listening.mp3")))
