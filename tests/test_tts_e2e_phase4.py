"""Phase 4 end-to-end tests: Arabic, English, code-switching, performance, playback, and fallback.

Run with:
    PYTHONPATH=src ./venv/bin/python -m unittest tests/test_tts_e2e_phase4.py -v
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from audio.audio_convert import delete_audio, say
from audio.player import Player
from audio.tts.base import TTSModelNotFoundError, TTSRequest, TTSResult
from audio.tts.edge import EdgeTTSProvider
from audio.tts.manager import TTSManager, get_tts_manager, reset_tts_manager
from audio.tts.tiny_voca import (
    TINY_VOCA_SAMPLE_RATE,
    TinyVocaProvider,
    is_tiny_voca_installed,
)


def _assert_valid_pcm16_wav(test_case: unittest.TestCase, path: str, *, min_duration: float = 0.25) -> tuple[float, float, float]:
    test_case.assertTrue(os.path.isfile(path), f"Expected audio file at {path}")
    info = sf.info(path)
    test_case.assertEqual(info.format, "WAV")
    test_case.assertEqual(info.subtype, "PCM_16")
    test_case.assertEqual(info.channels, 1)
    test_case.assertEqual(info.samplerate, TINY_VOCA_SAMPLE_RATE)

    data, sr = sf.read(path, dtype="float32")
    test_case.assertEqual(sr, TINY_VOCA_SAMPLE_RATE)
    test_case.assertEqual(data.ndim, 1)
    test_case.assertTrue(np.isfinite(data).all())

    duration = len(data) / float(sr)
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(data ** 2)))
    test_case.assertGreaterEqual(duration, min_duration)
    test_case.assertLessEqual(peak, 0.96)
    test_case.assertGreater(rms, 0.008, "Generated audio appears silent")
    return duration, rms, peak


class TestPhase4MultilingualPerformanceAndFallback(unittest.TestCase):
    def tearDown(self) -> None:
        reset_tts_manager()

    @unittest.skipUnless(
        is_tiny_voca_installed(),
        "Tiny-Voca model assets not downloaded; run `python -m audio.tts.tiny_voca --download`",
    )
    def test_arabic_english_code_switching_reuse_and_performance(self) -> None:
        reset_tts_manager()
        mgr = get_tts_manager()
        provider = mgr.get_provider("tiny_voca")
        assert isinstance(provider, TinyVocaProvider)
        self.assertFalse(provider.is_loaded)

        cases = [
            ("arabic_msa", "ar", "مرحبا، تم حفظ التذكير بنجاح وسأذكرك في الموعد المحدد.", "arcs_female"),
            ("english_only", "en", "Your meeting starts in ten minutes. Please check the calendar.", "arcs_female"),
            (
                "code_switching",
                "ar",
                "اجتماع الـ team سيكون غدا على Zoom، فلا تنس مراجعة الـ slides وإرسال الـ link بالـ email.",
                "arcs_male",
            ),
            (
                "code_switching_numbers",
                "ar",
                "تم تحديث تطبيق GPT-4 على iPhone 15 بنجاح، والملف جاهز الآن.",
                "arcs_female",
            ),
        ]

        timings: dict[str, tuple[float, float, float]] = {}
        with patch.dict(os.environ, {"GENO_TTS_PROVIDER": "tiny_voca", "GENO_TINY_VOCA_LOCAL_ONLY": "true"}):
            for label, lang, text, voice in cases:
                t0 = time.perf_counter()
                audio_path = asyncio.run(
                    say(
                        text,
                        lang,
                        voice_style="Calm",
                        speaking_speed=45,
                        provider="tiny_voca",
                        voice=voice,
                        allow_fallback=False,
                    )
                )
                elapsed = time.perf_counter() - t0
                try:
                    duration, _rms, _peak = _assert_valid_pcm16_wav(self, audio_path)
                    rtf = elapsed / duration if duration > 0 else 999.0
                    timings[label] = (elapsed, duration, rtf)
                finally:
                    delete_audio(audio_path)

        # Model MUST be loaded once and reused across all 4 calls!
        self.assertTrue(provider.is_loaded)
        self.assertEqual(provider.load_count, 1)

        # Warm inference on CPU should stay reasonably fast (RTF < 3.0 even on laptop CPU)
        for label in ("english_only", "code_switching", "code_switching_numbers"):
            elapsed, duration, rtf = timings[label]
            self.assertLess(rtf, 3.0, f"{label} warm RTF too slow: {rtf:.2f} ({elapsed:.2f}s / {duration:.2f}s)")

    @unittest.skipUnless(
        is_tiny_voca_installed(),
        "Tiny-Voca model assets not downloaded; run `python -m audio.tts.tiny_voca --download`",
    )
    def test_generated_wav_plays_through_existing_player_interface(self) -> None:
        audio_path = asyncio.run(
            say(
                "تم فتح الـ browser بنجاح.",
                "ar",
                provider="tiny_voca",
                voice="arcs_female",
                allow_fallback=False,
            )
        )
        played_calls: list[tuple[np.ndarray, int]] = []

        class _FakeStream:
            active = False

        try:
            with patch("sounddevice.play", side_effect=lambda data, fs: played_calls.append((data, fs))), patch(
                "sounddevice.get_stream", return_value=_FakeStream()
            ):
                ok = Player().play_file(audio_path, volume=80)

            self.assertTrue(ok)
            self.assertEqual(len(played_calls), 1)
            data, fs = played_calls[0]
            self.assertEqual(fs, TINY_VOCA_SAMPLE_RATE)
            self.assertEqual(data.dtype, np.float32)
            self.assertEqual(data.ndim, 1)
            self.assertLessEqual(float(np.max(np.abs(data))), 0.80 * 0.96 + 0.01)
        finally:
            delete_audio(audio_path)

    def test_missing_local_model_triggers_edge_fallback_and_respects_disable_flag(self) -> None:
        with tempfile.TemporaryDirectory() as empty_dir:
            broken_tv = TinyVocaProvider(model_dir=empty_dir, local_files_only=True)
            edge = EdgeTTSProvider()
            self.assertTrue(edge.is_available())

            out_mp3 = str(Path(empty_dir) / "fallback_edge.mp3")

            async def _fake_edge_synth(req: TTSRequest) -> TTSResult:
                Path(out_mp3).write_bytes(b"ID3-fake-mp3")
                return TTSResult(
                    audio_path=out_mp3,
                    provider="edge",
                    sample_rate=24000,
                    channels=1,
                    duration_seconds=0.8,
                    used_fallback=False,
                )

            mgr = TTSManager(tiny_voca_provider=broken_tv, edge_provider=edge)

            # Fallback enabled -> Edge TTS rescues missing Tiny-Voca assets
            with patch.object(edge, "synthesize_async", side_effect=_fake_edge_synth):
                res = asyncio.run(
                    mgr.synthesize(
                        TTSRequest(text="أرسلت لك الـ link على الـ email.", language="ar"),
                        provider="tiny_voca",
                        allow_fallback=True,
                    )
                )
            self.assertEqual(res.provider, "edge")
            self.assertTrue(res.used_fallback)
            self.assertEqual(res.audio_path, out_mp3)

            # Fallback disabled -> propagates TTSModelNotFoundError
            with self.assertRaises(TTSModelNotFoundError):
                asyncio.run(
                    mgr.synthesize(
                        TTSRequest(text="أرسلت لك الـ link على الـ email.", language="ar"),
                        provider="tiny_voca",
                        allow_fallback=False,
                    )
                )


if __name__ == "__main__":
    unittest.main()
