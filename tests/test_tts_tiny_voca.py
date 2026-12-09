"""Phase 2 tests for the standalone Tiny-Voca local TTS provider and audio normalization.

Run with:
    PYTHONPATH=src ./venv/bin/python -m unittest tests/test_tts_tiny_voca.py -v
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from audio.tts.base import (
    TTSModelNotFoundError,
    TTSProviderError,
    TTSRequest,
    normalize_audio_waveform,
    sanitize_speech_text,
    write_normalized_wav,
)
from audio.tts.tiny_voca import (
    TINY_VOCA_SAMPLE_RATE,
    TinyVocaProvider,
    is_tiny_voca_installed,
    map_geno_tts_params_to_tiny_voca,
)


class TestSpeechSanitizationAndNormalization(unittest.TestCase):
    def test_sanitize_preserves_code_switching_punctuation_tatweel_and_tashkeel(self) -> None:
        raw = (
            "اجتماع الـ team سيكون غداً على Zoom، فلا تنس مراجعة [الـ slides](https://example.com/slides) "
            "لـ GPT-4! راجع https://docs.example.com لمزيد من التفاصيل."
        )
        cleaned = sanitize_speech_text(raw)
        self.assertIn("الـ team", cleaned)
        self.assertIn("غداً", cleaned)
        self.assertIn("Zoom،", cleaned)
        self.assertIn("الـ slides", cleaned)
        self.assertIn("GPT-4!", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertNotIn("example.com", cleaned)

    def test_normalize_waveform_removes_dc_limits_peak_and_downmixes_stereo(self) -> None:
        # Stereo signal with DC offset + clipping amplitude > 1.0
        t = np.linspace(0.0, 0.25, 6000, endpoint=False, dtype=np.float32)
        wave = 1.6 * np.sin(2.0 * np.pi * 440.0 * t) + 0.25
        stereo = np.stack([wave, wave], axis=0)

        norm, sr = normalize_audio_waveform(stereo, 24000, peak_limit=0.95)
        self.assertEqual(sr, 24000)
        self.assertEqual(norm.ndim, 1)
        self.assertEqual(norm.dtype, np.float32)
        self.assertLess(abs(float(norm.mean())), 1e-2)
        self.assertLessEqual(float(np.max(np.abs(norm))), 0.9501)

    def test_normalize_waveform_boosts_quiet_tiny_voca_speech_without_clipping(self) -> None:
        # Simulate Tiny-Voca raw output (~-28 dBFS active RMS, peak ~0.14) with leading/trailing silence
        t = np.linspace(0.0, 0.4, 9600, endpoint=False, dtype=np.float32)
        quiet_speech = 0.055 * np.sin(2.0 * np.pi * 220.0 * t)
        padded = np.concatenate([np.zeros(2400, dtype=np.float32), quiet_speech, np.zeros(2400, dtype=np.float32)])

        norm, sr = normalize_audio_waveform(padded, 24000, peak_limit=0.95)
        self.assertEqual(sr, 24000)
        active = norm[np.abs(norm) >= 0.005]
        active_rms = float(np.sqrt(np.mean(active ** 2)))
        peak = float(np.max(np.abs(norm)))
        self.assertGreaterEqual(active_rms, 0.14)
        self.assertLessEqual(peak, 0.9501)

    def test_normalize_waveform_resamples_cleanly(self) -> None:
        t = np.linspace(0.0, 0.5, 12000, endpoint=False, dtype=np.float32)
        wave = 0.5 * np.sin(2.0 * np.pi * 300.0 * t)
        norm, sr = normalize_audio_waveform(wave, 24000, target_sample_rate=16000)
        self.assertEqual(sr, 16000)
        self.assertAlmostEqual(len(norm) / sr, 0.5, places=2)

    def test_normalize_waveform_rejects_empty_and_non_finite(self) -> None:
        with self.assertRaises(TTSProviderError):
            normalize_audio_waveform(np.array([], dtype=np.float32), 24000)
        with self.assertRaises(TTSProviderError):
            normalize_audio_waveform(np.array([0.1, np.nan, 0.2], dtype=np.float32), 24000)
        with self.assertRaises(TTSProviderError):
            normalize_audio_waveform(np.array([0.1, np.inf], dtype=np.float32), 24000)

    def test_write_normalized_wav_compatible_with_player_soundfile_read(self) -> None:
        t = np.linspace(0.0, 0.2, 4800, endpoint=False, dtype=np.float32)
        wave = 1.2 * np.sin(2.0 * np.pi * 440.0 * t)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "sample.wav"
            saved_path, duration, sr = write_normalized_wav(wave, 24000, out)
            self.assertEqual(saved_path, str(out))
            self.assertEqual(sr, 24000)
            self.assertAlmostEqual(duration, 0.2, places=2)

            info = sf.info(saved_path)
            self.assertEqual(info.format, "WAV")
            self.assertEqual(info.subtype, "PCM_16")
            self.assertEqual(info.channels, 1)
            self.assertEqual(info.samplerate, 24000)

            # Exact read call used by `src/audio/player.py:Player.play_file`
            data, read_sr = sf.read(saved_path, dtype="float32")
            self.assertEqual(read_sr, 24000)
            self.assertEqual(data.ndim, 1)
            self.assertTrue(np.isfinite(data).all())
            self.assertLessEqual(float(np.max(np.abs(data))), 0.96)


class TestTinyVocaStartupAndParams(unittest.TestCase):
    def test_import_and_init_never_load_torch_or_download_weights(self) -> None:
        code = (
            "import sys\n"
            "from audio.tts import TinyVocaProvider, TTSManager\n"
            "p = TinyVocaProvider(local_files_only=True)\n"
            "m = TTSManager(tiny_voca_provider=p)\n"
            "assert not p.is_loaded\n"
            "assert 'torch' not in sys.modules, 'torch must not be imported at startup'\n"
            "assert 'onnxruntime' not in sys.modules, 'onnxruntime must not be imported at startup'\n"
            "assert 'edge_tts' not in sys.modules, 'edge_tts must not be imported at startup'\n"
            "assert 'catt_tashkeel' not in sys.modules, 'catt_tashkeel must not be imported at startup'\n"
            "print('OK')\n"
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
        self.assertIn("OK", proc.stdout)

    def test_local_files_only_raises_clear_error_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            provider = TinyVocaProvider(model_dir=empty_dir, local_files_only=True)
            self.assertFalse(provider.is_available())
            with self.assertRaises(TTSModelNotFoundError):
                provider.synthesize(TTSRequest(text="مرحبا"))

    def test_param_mapping_styles_and_speed_bounds(self) -> None:
        calm = map_geno_tts_params_to_tiny_voca(voice="arcs_female", voice_style="Calm", speaking_speed=45)
        clear = map_geno_tts_params_to_tiny_voca(voice="arcs_male", voice_style="Clear", speaking_speed=80)
        slow = map_geno_tts_params_to_tiny_voca(voice="invalid_voice", voice_style="Warm", speaking_speed=0)
        fast = map_geno_tts_params_to_tiny_voca(voice="arcs_female", voice_style="Clear", speaking_speed=100)

        self.assertEqual(calm["voice"], "arcs_female")
        self.assertEqual(clear["voice"], "arcs_male")
        self.assertEqual(slow["voice"], "arcs_male")
        self.assertGreater(clear["speed"], calm["speed"])
        self.assertGreaterEqual(slow["speed"], 0.70)
        self.assertLessEqual(fast["speed"], 1.40)


class TestTinyVocaStandaloneInference(unittest.TestCase):
    @unittest.skipUnless(
        is_tiny_voca_installed(),
        "Tiny-Voca model assets not downloaded yet; run `python -m audio.tts.tiny_voca --download`",
    )
    def test_standalone_code_switching_inference_and_model_reuse(self) -> None:
        provider = TinyVocaProvider(local_files_only=True)
        self.assertFalse(provider.is_loaded)

        with tempfile.TemporaryDirectory() as tmp:
            out1 = Path(tmp) / "cs_1.wav"
            out2 = Path(tmp) / "cs_2.wav"

            res1 = provider.synthesize(
                TTSRequest(
                    text="اجتماع الـ team سيكون غدا على Zoom، فلا تنس مراجعة الـ slides.",
                    voice="arcs_female",
                    voice_style="Calm",
                    speaking_speed=45,
                    output_path=str(out1),
                )
            )
            self.assertTrue(provider.is_loaded)
            self.assertEqual(provider.load_count, 1)
            self.assertEqual(res1.provider, "tiny_voca")
            self.assertEqual(res1.sample_rate, TINY_VOCA_SAMPLE_RATE)
            self.assertGreater(res1.duration_seconds, 0.5)

            data1, sr1 = sf.read(res1.audio_path, dtype="float32")
            self.assertEqual(sr1, TINY_VOCA_SAMPLE_RATE)
            self.assertEqual(data1.ndim, 1)
            self.assertGreater(float(np.sqrt(np.mean(data1 ** 2))), 0.01)

            # Second synthesis MUST reuse the already-loaded model (load_count stays 1)
            res2 = provider.synthesize(
                TTSRequest(
                    text="أرسلت لك الـ link على الـ email.",
                    voice="arcs_male",
                    voice_style="Clear",
                    speaking_speed=55,
                    output_path=str(out2),
                )
            )
            self.assertEqual(provider.load_count, 1)
            self.assertGreater(res2.duration_seconds, 0.4)
            self.assertTrue(out2.is_file())


if __name__ == "__main__":
    unittest.main()
