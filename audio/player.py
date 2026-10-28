import sounddevice as sd
import soundfile as sf
import numpy as np

class Player:
    def __init__(self, channels=1, rate=16000):
        self.__rate = rate
        self.__channels = channels

    def play(self, audio_data, blocking=True):
        if isinstance(audio_data, bytes):
            audio_data = np.frombuffer(audio_data, dtype=np.int16)

        sd.play(audio_data, samplerate=self.__rate, blocking=blocking)

    def play_file(self, file_path):
        data, fs = sf.read(file_path, dtype='float32')
        sd.play(data, fs)
        sd.wait()

    def stop(self):
        sd.stop()


if __name__=="__main__":
    player = Player()

    player.play_file("public/geno_listening.mp3")