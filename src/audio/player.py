import shutil
import subprocess
import threading
import time

import numpy as np
import soundfile as sf


class Player:
    def __init__(self, channels=1, rate=16000):
        self.__rate = rate
        self.__channels = channels
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen | None = None

    def play(self, audio_data, blocking=True):
        import sounddevice as sd

        if isinstance(audio_data, bytes):
            audio_data = np.frombuffer(audio_data, dtype=np.int16)

        sd.play(audio_data, samplerate=self.__rate, blocking=blocking)

    def _play_file_cli_fallback(self, file_path: str, volume: float | None, stop_event: threading.Event | None) -> bool:
        """Fallback to PipeWire/PulseAudio native CLI player if PortAudio output fails on GDM."""
        if self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()):
            return False
        cmd: list[str] | None = None
        if shutil.which("pw-play"):
            vol_f = 1.0 if volume is None else max(0.05, min(1.0, float(volume) / 100.0))
            cmd = ["pw-play", f"--volume={vol_f:.2f}", str(file_path)]
        elif shutil.which("paplay"):
            vol_pa = 65536 if volume is None else int(65536 * max(0.05, min(1.0, float(volume) / 100.0)))
            cmd = ["paplay", f"--volume={vol_pa}", str(file_path)]
        elif shutil.which("ffplay"):
            cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(file_path)]
        if not cmd:
            return False
        max_wait_s = 60.0
        try:
            info = sf.info(str(file_path))
            if getattr(info, "duration", 0.0) and info.duration > 0:
                max_wait_s = max(12.0, min(180.0, float(info.duration) + 10.0))
        except Exception:
            pass
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self._proc = proc
            deadline = time.monotonic() + max_wait_s
            while proc.poll() is None:
                if self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()):
                    try:
                        proc.terminate()
                        proc.wait(timeout=0.3)
                    except Exception:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    return False
                if time.monotonic() >= deadline:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                    return False
                time.sleep(0.03)
            return proc.returncode == 0
        except OSError:
            return False
        finally:
            self._proc = None

    def play_file(self, file_path, volume=None, stop_event: threading.Event | None = None):
        import sounddevice as sd

        self._stop_event.clear()
        if stop_event is not None and stop_event.is_set():
            return False

        gain = 1.0
        vol_pct = 100.0
        if volume is not None:
            try:
                vol_pct = max(0.0, min(100.0, float(volume)))
            except (TypeError, ValueError):
                vol_pct = 100.0
            if vol_pct <= 0.0:
                return True
            gain = vol_pct / 100.0

        try:
            data, fs = sf.read(file_path, dtype="float32")
            if self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()):
                return False
            if gain < 0.999:
                data = np.clip(data * gain, -1.0, 1.0)

            duration_s = float(len(data)) / float(fs) if fs else 0.0
            sd.play(data, fs)
            deadline = time.monotonic() + duration_s + 0.5
            while time.monotonic() < deadline:
                if self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()):
                    try:
                        sd.stop()
                    except Exception:
                        pass
                    return False
                try:
                    stream = sd.get_stream()
                    if stream is None or not stream.active:
                        break
                except Exception:
                    break
                time.sleep(0.025)
            return not (self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()))
        except Exception:
            if self._stop_event.is_set() or (stop_event is not None and stop_event.is_set()):
                return False
            return self._play_file_cli_fallback(str(file_path), vol_pct, stop_event)

    def stop(self):
        import sounddevice as sd

        self._stop_event.set()
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            sd.stop()
        except Exception:
            pass


if __name__ == "__main__":
    from paths import get_asset_path

    player = Player()
    player.play_file(str(get_asset_path("sounds/listening.mp3")))
