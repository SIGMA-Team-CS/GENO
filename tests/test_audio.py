"""Tests for the audio capture/transcriber layer (no microphone required)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from geno.audio_ai.capture import AudioCapture, float_to_int16_bytes
from geno.audio_ai.transcriber import VoskTranscriber
from geno.config import AudioConfig


class TestAudioUtils(unittest.TestCase):
    def test_float_to_int16_bytes_clips(self):
        import numpy as np

        data = np.array([2.0, -2.0, 0.5], dtype="float32")
        out = float_to_int16_bytes(data)
        self.assertEqual(len(out), 6)


class TestTranscriber(unittest.TestCase):
    @patch("geno.audio.transcriber.Model")
    @patch("geno.audio.transcriber.KaldiRecognizer")
    def test_process_returns_partial(self, rec_mock, model_mock):
        instance = rec_mock.return_value
        instance.AcceptWaveform.return_value = False
        instance.PartialResult.return_value = '{"partial": "he" }'
        t = VoskTranscriber("dummy", 16000)
        final, partial = t.process(b"\x00\x00")
        self.assertIsNone(final)
        self.assertEqual(partial, "he")

    @patch("geno.audio.transcriber.Model")
    @patch("geno.audio.transcriber.KaldiRecognizer")
    def test_process_returns_final(self, rec_mock, model_mock):
        instance = rec_mock.return_value
        instance.AcceptWaveform.return_value = True
        instance.Result.return_value = '{"text": "open firefox"}'
        t = VoskTranscriber("dummy", 16000)
        final, partial = t.process(b"\x00\x00")
        self.assertEqual(final, "open firefox")
        self.assertIsNone(partial)


class TestCaptureConfig(unittest.TestCase):
    def test_config_defaults(self):
        config = AudioConfig()
        self.assertEqual(config.rate, 16000)
        self.assertEqual(config.blocksize, 8000)


if __name__ == "__main__":
    unittest.main()
