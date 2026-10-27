import sys
import json
import queue
import numpy as np
import noisereduce as nr
import sounddevice as sd
from vosk import Model, KaldiRecognizer

rate = 16000
block_size = 8000
q = queue.Queue()
noise_profile = None

def audio_callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    q.put(indata.copy())

def listen(seconds=6, sr=16000):
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]

def reduce_noise(audio_chunk):
    global noise_profile
    reduced_float = nr.reduce_noise(
        y=audio_chunk, 
        sr=rate, 
        y_noise=noise_profile,
        stationary=True, 
        prop_decrease=0.8
    )
    clean_int16 = np.clip(reduced_float * 32767, -32768, 32767).astype(np.int16)
    return clean_int16.tobytes()

def start_streaming():
    with sd.InputStream(samplerate=rate, channels=1, dtype='float32', blocksize=block_size, callback=audio_callback):
        while True:
            data_float = q.get()
            audio_float = data_float.flatten()
            
            clean_bytes = reduce_noise(audio_float)
            
            if rec.AcceptWaveform(clean_bytes):
                result = json.loads(rec.Result())
                text = result.get("text", "")
                if text:
                    print(f"\nFinal Result: {text}")
            else:
                partial = json.loads(rec.PartialResult())
                partial_text = partial.get("partial", "")
                if partial_text:
                    print(f"Listening: {partial_text}" + " " * 20, end='\r')

if __name__ == "__main__":
    print("Loading model...")
    model = Model("models/vosk-model-small-en-us-0.15") 
    rec = KaldiRecognizer(model, rate)
    
    print("Capturing Noise...")
    noise_profile = listen(2, rate)

    print("Speak...")
    try:
        start_streaming()
    except KeyboardInterrupt:
        print("\nprogram down.")
    except Exception as e:
        print(f"\nerror: {e}")