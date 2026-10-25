import numpy as np
import noisereduce as nr
import sounddevice as sd
from faster_whisper import WhisperModel
from datetime import datetime as dt

rate = 16000
noise_profile = None

print("Loading model... (first time downloads ~150MB)")
model = WhisperModel("turbo", device="cpu", compute_type="int8")
print("Model ready")

def listen(seconds=6, sr=16000):
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]

def transcribe(audio) -> str:
    segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
    return " ".join(s.text for s in segments).strip()

def reduce_noise(audio):
    global noise_profile
    reduced_float = nr.reduce_noise(
        y=audio, 
        sr=rate, 
        y_noise=noise_profile,
        stationary=True, 
        prop_decrease=0.8 # Noise Crop percentage
    )
    return reduced_float

if __name__ == "__main__":
    print("Capturing Noise...")
    noise_profile = listen(2, rate)

    print("Speak...")
    audio = reduce_noise(listen())

    print("Transcribe...")
    before = dt.now()
    print(transcribe(audio))
    after = dt.now()
    print(after - before)
