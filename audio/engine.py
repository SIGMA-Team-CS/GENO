from vosk import Model, KaldiRecognizer
from audio.listener import Listener as lsn
from audio.player import Player as ply
import json
import re
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utilities import log

rate=16000
path="command.wav" #"/dev/shm/geno/audio/command.wav"

class Engine:
    def __init__(self, caller, model=None):
        self.__model = Model("models/vosk-model-small-en-us-0.15") 
        self.__rec = KaldiRecognizer(self.__model, rate)

        self.__listener = lsn()
        self.__player = ply()
        self.caller = caller
        self.__keyword_variations = ["geno", "gino", "gena", "gina", "you know", "jeno", "jino", "jena", "jina", "genome", "jean"]

    def start_streaming(self):
        with self.__listener.stream():

            while True:
                audio_float = self.__listener.get_chunk()                
                clean_bytes = self.__listener.reduce_noise(audio_float)
                
                if self.__listener.is_recording:
                    self.__listener.add_recorded_chunk(clean_bytes)

                if self.__rec.AcceptWaveform(clean_bytes):
                    result = json.loads(self.__rec.Result())
                    text = result.get("text", "")

                    if not text:
                        continue

                    if self.__listener.is_recording:
                        self.__listener.stop_recording(path)
                        self.__player.play_file("public/stop_listening.mp3")
                        self.caller(path)
                        # Discard audio captured while processing/speaking TTS so
                        # Geno never re-triggers wake-word detection on its own echo.
                        self.__listener.clear_queue()
                        self.__rec.Reset()
                        continue

                    lowered = text.lower()
                    if any(
                        re.search(rf"\b{re.escape(kw)}\b", lowered)
                        for kw in self.__keyword_variations
                    ):
                        log(f"\n======= YOU SAID GENO, Final Result: {text}")
                        self.__player.play_file("public/listening.mp3")
                        self.__listener.start_recording()
                        self.__rec.Reset()

                else:
                    partial = json.loads(self.__rec.PartialResult())
                    partial_text = partial.get("partial", "")
                    if partial_text:
                        status_tag = "[REC]" if self.__listener.is_recording else "[IDLE]"
                        log(f"{status_tag} Listening: {partial_text}" + " " * 20, end='\r')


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