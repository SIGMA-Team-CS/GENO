import sounddevice as sd
import numpy as np
import noisereduce as nr
import json
import queue
import sys
from vosk import Model, KaldiRecognizer

RATE = 16000
BLOCKSIZE = 8000

q = queue.Queue()

def audio_callback(indata, frames, time, status):
    if status:
        print(status, file=sys.stderr)
    q.put(indata.copy())

# 1. مرحلة سحب بصمة الضوضاء (Noise Profiling)
print("🤫 يرجى الهدوء التام لمدة ثانيتين لسحب عينة من ضوضاء الغرفة...")
# نسجل ثانيتين كمرجع للضوضاء
noise_profile = sd.rec(int(2 * RATE), samplerate=RATE, channels=1, dtype='float32')
sd.wait() # ننتظر حتى ينتهي التسجيل
noise_profile = noise_profile.flatten()
print("✅ تم التقاط بصمة الضوضاء بنجاح!")

# 2. إعداد نموذج Vosk
print("⏳ جاري تحميل الموديل، يرجى الانتظار...")
model = Model("models/vosk-model-small-en-us-0.15") 
rec = KaldiRecognizer(model, RATE)

print("🎤 جاري الاستماع المباشر... تكلم الآن (اضغط Ctrl+C للإيقاف)")

try:
    with sd.InputStream(samplerate=RATE, channels=1, dtype='float32', blocksize=BLOCKSIZE, callback=audio_callback):
        while True:
            data_float = q.get()
            audio_float = data_float.flatten()
            
            # 3. تطبيق الفلتر باستخدام بصمة الضوضاء (y_noise)
            # وضعنا stationary=True لأننا سحبنا عينة ثابتة بالفعل للضوضاء
            reduced_float = nr.reduce_noise(
                y=audio_float, 
                sr=RATE, 
                y_noise=noise_profile,  # <-- السر كله هنا!
                stationary=True, 
                prop_decrease=0.8 # نسبة العزل (0.8 تعني إزالة 80% من الضوضاء للحفاظ على طبيعة الصوت)
            )
            
            clean_int16 = np.clip(reduced_float * 32767, -32768, 32767).astype(np.int16)
            clean_bytes = clean_int16.tobytes()
            
            if rec.AcceptWaveform(clean_bytes):
                result = json.loads(rec.Result())
                text = result.get("text", "")
                if text:
                    print(f"\n[النتيجة النهائية]: {text}")
            else:
                partial = json.loads(rec.PartialResult())
                partial_text = partial.get("partial", "")
                if partial_text:
                    print(f"جاري الاستماع: {partial_text}" + " " * 20, end='\r')

except KeyboardInterrupt:
    print("\nتم إيقاف البرنامج.")
except Exception as e:
    print(f"\nحدث خطأ: {e}")