"""Phase 3 integration tests for GENO TTS interface, configuration, daemon, and fallback.

Run with:
    PYTHONPATH=src ./venv/bin/python -m unittest tests/test_tts_integration.py -v
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from audio.audio_convert import build_tts_params, sanitize_for_speech, say
from audio.tts.base import TTSProvider, TTSProviderError, TTSRequest, TTSResult
from audio.tts.manager import TTSManager, reset_tts_manager
from config import load_config
from database.db_manager import DatabaseManager
from database.user_preference import SYSTEM_PREFERENCE_SPECS, UserPreferenceManager


class _FakeProvider(TTSProvider):
    def __init__(self, name: str, *, fail: bool = False, ext: str = ".wav") -> None:
        self.name = name
        self.fail = fail
        self.ext = ext
        self.calls: list[TTSRequest] = []

    def is_available(self) -> bool:
        return True

    def synthesize(self, request: TTSRequest) -> TTSResult:
        self.calls.append(request)
        if self.fail:
            raise TTSProviderError(f"{self.name} synthetic failure")
        out = request.output_path or f"/tmp/fake_{self.name}{self.ext}"
        Path(out).write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        return TTSResult(
            audio_path=out,
            provider=self.name,
            sample_rate=24000,
            channels=1,
            duration_seconds=1.0,
            used_fallback=False,
        )


class TestTTSConfigAndPreferences(unittest.TestCase):
    def test_config_tts_defaults_and_env_overrides(self) -> None:
        cfg_default = load_config({})
        self.assertEqual(cfg_default.tts.provider, "tiny_voca")
        self.assertEqual(cfg_default.tts.voice, "arcs_male")
        self.assertTrue(cfg_default.tts.fallback_to_edge)
        self.assertEqual(cfg_default.tts.device, "cpu")
        self.assertFalse(cfg_default.tts.local_files_only)

        cfg_edge = load_config(
            {
                "GENO_TTS_PROVIDER": "edge-tts",
                "GENO_TTS_FALLBACK": "false",
                "GENO_TINY_VOCA_VOICE": "arcs_male",
                "GENO_TINY_VOCA_MODEL_DIR": "/tmp/custom_tv",
                "GENO_TINY_VOCA_DEVICE": "cuda",
                "GENO_TINY_VOCA_LOCAL_ONLY": "true",
            }
        )
        self.assertEqual(cfg_edge.tts.provider, "edge")
        self.assertFalse(cfg_edge.tts.fallback_to_edge)
        self.assertEqual(cfg_edge.tts.voice, "arcs_male")
        self.assertEqual(cfg_edge.tts.model_dir, "/tmp/custom_tv")
        self.assertEqual(cfg_edge.tts.device, "cuda")
        self.assertTrue(cfg_edge.tts.local_files_only)

    def test_sqlite_system_preferences_validation_for_tts(self) -> None:
        self.assertEqual(SYSTEM_PREFERENCE_SPECS["tts_provider"].default, "tiny_voca")
        self.assertEqual(SYSTEM_PREFERENCE_SPECS["tts_voice"].default, "arcs_male")
        self.assertTrue(SYSTEM_PREFERENCE_SPECS["tts_fallback_to_edge"].default)

        prev_db = DatabaseManager.get_db_path()
        was_conn = DatabaseManager.is_connected()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "tts_prefs.db"
            try:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(db_path)
                DatabaseManager.connect()

                settings = UserPreferenceManager.get_all_system_settings()
                self.assertEqual(settings["tts_provider"], "tiny_voca")
                self.assertEqual(settings["tts_voice"], "arcs_male")
                self.assertTrue(settings["tts_fallback_to_edge"])

                UserPreferenceManager.update_preference("tts_provider", "edge")
                UserPreferenceManager.update_preference("tts_voice", "arcs_female")
                UserPreferenceManager.update_preference("tts_fallback_to_edge", False)

                updated = UserPreferenceManager.get_all_system_settings()
                self.assertEqual(updated["tts_provider"], "edge")
                self.assertEqual(updated["tts_voice"], "arcs_female")
                self.assertFalse(updated["tts_fallback_to_edge"])

                with self.assertRaises(ValueError):
                    UserPreferenceManager.update_preference("tts_provider", "nonexistent_engine")
                with self.assertRaises(ValueError):
                    UserPreferenceManager.update_preference("tts_voice", "unknown_voice")
            finally:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(prev_db)
                if was_conn:
                    DatabaseManager.connect()


class TestTTSRoutingAndFallback(unittest.TestCase):
    def tearDown(self) -> None:
        reset_tts_manager()

    def test_manager_defaults_to_tiny_voca_and_switches_to_edge(self) -> None:
        fake_tv = _FakeProvider("tiny_voca", ext=".wav")
        fake_edge = _FakeProvider("edge", ext=".mp3")
        mgr = TTSManager(tiny_voca_provider=fake_tv, edge_provider=fake_edge)

        with tempfile.TemporaryDirectory() as tmp:
            out_wav = str(Path(tmp) / "out.wav")
            out_mp3 = str(Path(tmp) / "out.mp3")

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GENO_TTS_PROVIDER", None)
                res_tv = asyncio.run(
                    mgr.synthesize(TTSRequest(text="مرحبا على Zoom.", output_path=out_wav))
                )
            self.assertEqual(res_tv.provider, "tiny_voca")
            self.assertFalse(res_tv.used_fallback)
            self.assertEqual(len(fake_tv.calls), 1)
            self.assertEqual(len(fake_edge.calls), 0)

            res_edge = asyncio.run(
                mgr.synthesize(
                    TTSRequest(text="Hello from Edge.", language="en", output_path=out_mp3),
                    provider="edge",
                )
            )
            self.assertEqual(res_edge.provider, "edge")
            self.assertFalse(res_edge.used_fallback)
            self.assertEqual(len(fake_edge.calls), 1)

    def test_manager_falls_back_to_edge_when_tiny_voca_fails(self) -> None:
        fake_tv = _FakeProvider("tiny_voca", fail=True)
        fake_edge = _FakeProvider("edge", ext=".mp3")
        mgr = TTSManager(tiny_voca_provider=fake_tv, edge_provider=fake_edge)

        res = asyncio.run(
            mgr.synthesize(
                TTSRequest(text="اجتماع الـ team غدا."),
                provider="tiny_voca",
                allow_fallback=True,
            )
        )
        self.assertEqual(res.provider, "edge")
        self.assertTrue(res.used_fallback)
        self.assertEqual(len(fake_tv.calls), 1)
        self.assertEqual(len(fake_edge.calls), 1)
        if os.path.exists(res.audio_path):
            os.remove(res.audio_path)

    def test_manager_raises_when_fallback_disabled(self) -> None:
        fake_tv = _FakeProvider("tiny_voca", fail=True)
        fake_edge = _FakeProvider("edge", ext=".mp3")
        mgr = TTSManager(tiny_voca_provider=fake_tv, edge_provider=fake_edge)

        with self.assertRaises(TTSProviderError):
            asyncio.run(
                mgr.synthesize(
                    TTSRequest(text="اجتماع الـ team غدا."),
                    provider="tiny_voca",
                    allow_fallback=False,
                )
            )
        self.assertEqual(len(fake_tv.calls), 1)
        self.assertEqual(len(fake_edge.calls), 0)

    def test_audio_convert_say_and_legacy_helpers_preserve_contract(self) -> None:
        params_ar = build_tts_params("ar", voice_style="Calm", speaking_speed=45, text="مرحبا")
        self.assertIn("voice", params_ar)
        self.assertIn("rate", params_ar)
        self.assertIn("pitch", params_ar)
        self.assertTrue(params_ar["voice"].startswith("ar-"))

        params_en = build_tts_params("en", voice_style="Clear", speaking_speed=60, text="Hello")
        self.assertTrue(params_en["voice"].startswith("en-"))

        cleaned = sanitize_for_speech("افتح **Zoom** الآن، ثم أرسل الـ email!")
        self.assertIn("Zoom", cleaned)
        self.assertIn("الـ email!", cleaned)

        fake_tv = _FakeProvider("tiny_voca", ext=".wav")
        fake_mgr = TTSManager(tiny_voca_provider=fake_tv, edge_provider=_FakeProvider("edge"))
        with patch("audio.tts.manager.get_tts_manager", return_value=fake_mgr):
            path = asyncio.run(
                say(
                    "اجتماع الـ team على Zoom.",
                    "ar",
                    voice_style="Warm",
                    speaking_speed=50,
                    provider="tiny_voca",
                    voice="arcs_male",
                )
            )
        self.assertTrue(path.endswith(".wav"))
        self.assertEqual(fake_tv.calls[0].voice, "arcs_male")
        self.assertEqual(fake_tv.calls[0].voice_style, "Warm")
        if os.path.exists(path):
            os.remove(path)


class TestDaemonTTSIntegrationAndStartupSafety(unittest.TestCase):
    def test_daemon_startup_and_imports_do_not_load_torch_or_download_weights(self) -> None:
        code = (
            "import sys\n"
            "from config import load_config\n"
            "from daemon import GenoBackgroundService\n"
            "cfg = load_config({})\n"
            "svc = GenoBackgroundService(cfg, enable_voice=False, enable_tray=False)\n"
            "assert svc._tts_provider == 'tiny_voca'\n"
            "assert svc._tts_voice == 'arcs_male'\n"
            "assert 'torch' not in sys.modules, 'torch imported during daemon startup'\n"
            "assert 'onnxruntime' not in sys.modules, 'onnxruntime imported during daemon startup'\n"
            "assert 'edge_tts' not in sys.modules, 'edge_tts imported during daemon startup'\n"
            "assert 'catt_tashkeel' not in sys.modules, 'catt_tashkeel imported during daemon startup'\n"
            "print('STARTUP_OK')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = SRC_DIR
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}")
        self.assertIn("STARTUP_OK", proc.stdout)

    def test_daemon_speak_uses_existing_player_and_live_tts_preferences(self) -> None:
        from daemon import GenoBackgroundService

        prev_db = DatabaseManager.get_db_path()
        was_conn = DatabaseManager.is_connected()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "daemon_tts.db"
            fake_audio = Path(tmp) / "audio.wav"
            fake_audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
            try:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(db_path)
                DatabaseManager.connect()
                UserPreferenceManager.update_preference("tts_provider", "tiny_voca")
                UserPreferenceManager.update_preference("tts_voice", "arcs_male")
                UserPreferenceManager.update_preference("tts_fallback_to_edge", False)

                cfg = load_config({})
                svc = GenoBackgroundService(cfg, enable_voice=False, enable_tray=False)
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("GENO_TTS_PROVIDER", None)
                    os.environ.pop("GENO_TINY_VOCA_VOICE", None)
                    os.environ.pop("GENO_TTS_FALLBACK", None)
                    svc._load_preferences_from_db()

                self.assertEqual(svc._tts_provider, "tiny_voca")
                self.assertEqual(svc._tts_voice, "arcs_male")
                self.assertFalse(svc._tts_fallback_to_edge)

                captured_say_kwargs: dict = {}

                async def _fake_say(text, lang, **kwargs):
                    captured_say_kwargs["text"] = text
                    captured_say_kwargs["lang"] = lang
                    captured_say_kwargs.update(kwargs)
                    return str(fake_audio)

                played: list[tuple] = []

                class _SpyPlayer:
                    def play_file(self, path, volume=None, stop_event=None):
                        played.append((path, volume))
                        return True

                    def stop(self):
                        pass

                with patch("audio.audio_convert.say", side_effect=_fake_say), patch(
                    "audio.player.Player", _SpyPlayer
                ):
                    ok = svc._speak("اجتماع الـ team على Zoom.")

                self.assertTrue(ok)
                self.assertEqual(captured_say_kwargs["provider"], "tiny_voca")
                self.assertEqual(captured_say_kwargs["voice"], "arcs_male")
                self.assertFalse(captured_say_kwargs["allow_fallback"])
                self.assertEqual(len(played), 1)
                self.assertEqual(played[0][0], str(fake_audio))
            finally:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(prev_db)
                if was_conn:
                    DatabaseManager.connect()


if __name__ == "__main__":
    unittest.main()
