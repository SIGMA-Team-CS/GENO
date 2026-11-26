from vosk import Model, KaldiRecognizer
from audio.listener import Listener as lsn
from audio.player import Player as ply
import json
import re
import sys
import time
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utilities import log

rate=16000
path="command.wav" #"/dev/shm/geno/audio/command.wav"

class Engine:
    def __init__(self, caller, model=None, silence_timeout: float = 3.0, initial_silence_timeout: float = 8.0):
        self.__model = Model("models/vosk-model-small-en-us-0.15") 
        self.__rec = KaldiRecognizer(self.__model, rate)

        self.__listener = lsn()
        self.__player = ply()
        self.caller = caller
        self.__silence_timeout = silence_timeout
        self.__initial_silence_timeout = initial_silence_timeout
        self.__keyword_variations = ["geno", "gino", "gena", "gina", "you know", "jeno", "jino", "jena", "jina", "genome", "jean"]

    def start_streaming(self):
        with self.__listener.stream():
            has_spoken = False
            recording_started_at = 0.0
            last_speech_time = 0.0
            last_partial = ""

            while True:
                audio_float = self.__listener.get_chunk()                
                clean_bytes = self.__listener.reduce_noise(audio_float)
                now = time.monotonic()
                
                if self.__listener.is_recording:
                    # Save raw PCM audio for Whisper to avoid chunk-boundary noisereduce distortion.
                    raw_bytes = self.__listener.float_to_pcm16_bytes(audio_float)
                    self.__listener.add_recorded_chunk(raw_bytes)

                if self.__rec.AcceptWaveform(clean_bytes):
                    result = json.loads(self.__rec.Result())
                    text = result.get("text", "").strip()

                    if self.__listener.is_recording:
                        if text:
                            has_spoken = True
                            last_speech_time = now
                            last_partial = ""
                    elif text:
                        lowered = text.lower()
                        if any(
                            re.search(rf"\b{re.escape(kw)}\b", lowered)
                            for kw in self.__keyword_variations
                        ):
                            log(f"\n======= YOU SAID GENO, Final Result: {text}")
                            self.__player.play_file("public/listening.mp3")
                            self.__listener.start_recording()
                            self.__rec.Reset()
                            has_spoken = False
                            recording_started_at = time.monotonic()
                            last_speech_time = recording_started_at
                            last_partial = ""
                            continue

                else:
                    partial = json.loads(self.__rec.PartialResult())
                    partial_text = partial.get("partial", "").strip()
                    if partial_text:
                        status_tag = "[REC]" if self.__listener.is_recording else "[IDLE]"
                        log(f"{status_tag} Listening: {partial_text}" + " " * 20, end='\r')
                        if self.__listener.is_recording and partial_text != last_partial:
                            has_spoken = True
                            last_speech_time = now
                            last_partial = partial_text

                if self.__listener.is_recording:
                    if has_spoken and (now - last_speech_time) >= self.__silence_timeout:
                        # Trim excess trailing silence (leaving ~0.5s tail) so Whisper doesn't hallucinate.
                        trim_sec = max(0.0, self.__silence_timeout - 0.5)
                        self.__listener.stop_recording(path, trim_trailing_seconds=trim_sec)
                        self.__player.play_file("public/stop_listening.mp3")
                        self.caller(path)
                        # Discard audio captured while processing/speaking TTS so
                        # Geno never re-triggers wake-word detection on its own echo.
                        self.__listener.clear_queue()
                        self.__rec.Reset()
                        has_spoken = False
                        last_partial = ""
                    elif not has_spoken and (now - recording_started_at) >= self.__initial_silence_timeout:
                        self.__listener.cancel_recording()
                        self.__rec.Reset()
                        last_partial = ""


if __name__=="__main__":
    engine = Engine()

    test = run_voice_mode()

    print("Speak...")
    try:
        engine.start_streaming()
    except KeyboardInterrupt:
        print("\nprogram down.")
    except Exception as e:
        print(f"\nerror: {e}")