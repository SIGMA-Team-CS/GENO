import sys
import wave
import queue
import numpy as np
import noisereduce as nr
import sounddevice as sd
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utilities import log

class Listener:
    def __init__(self, channels=1, rate=16000, block_size=8000):
        self.__channels = channels
        self.__rate = rate
        self.__block_size = block_size

        self.__q = queue.Queue()
        self.__recorded_frames = []
        self.__is_recording = False

        log("Capturing Noise... be quite for two seconds!")
        self.__noise_profile = self.listen(2)

    def audio_callback(self, indata, frames, time, status):
        if status:
            log(status, file=sys.stderr)
        self.__q.put(indata[:, 0].copy())

    def get_chunk(self):
        return self.__q.get()

    def listen(self, seconds=6):
        audio = sd.rec(int(seconds * self.__rate), samplerate=self.__rate, channels=self.__channels, dtype="float32")
        sd.wait()
        return audio[:, 0]

    def float_to_pcm16_bytes(self, audio_chunk):
        """Convert raw float32 microphone audio directly to PCM-16 bytes without spectral distortion."""
        return np.clip(audio_chunk * 32767, -32768, 32767).astype(np.int16).tobytes()

    def reduce_noise(self, audio_chunk, prop_decrease=0.8):
        reduced_float = nr.reduce_noise(
            y=audio_chunk, 
            sr=self.__rate, 
            y_noise=self.__noise_profile,
            stationary=True, 
            prop_decrease=prop_decrease
        )
        return self.float_to_pcm16_bytes(reduced_float)

    def stream(self, dtype='float32'):
        return sd.InputStream(samplerate=self.__rate, channels=self.__channels, dtype=dtype, blocksize=self.__block_size, callback=self.audio_callback)

    def clear_queue(self):
        with self.__q.mutex:
            self.__q.queue.clear()

    def start_recording(self):
        self.clear_queue()

        self.__recorded_frames = []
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