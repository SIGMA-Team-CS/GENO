import sounddevice as sd
from faster_whisper import WhisperModel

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

if __name__ == "__main__":
    print("Speak...")
    print(transcribe(listen()))
