"""Vosk speech recognizer wrapper."""

from __future__ import annotations

import json
import logging
from typing import Optional, Tuple

from vosk import KaldiRecognizer, Model

from geno.audio.capture import float_to_int16_bytes

log = logging.getLogger(__name__)


class VoskTranscriber:
    def __init__(self, model_path: str, rate: int = 16000):
        log.info("loading Vosk model from %s", model_path)
        self.model = Model(model_path)
        self.rec = KaldiRecognizer(self.model, rate)
        self.rate = rate

    def process(self, audio_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
        """Feed bytes; return (final_text, partial_text) - either may be None."""
        final: Optional[str] = None
        partial: Optional[str] = None
        try:
            if self.rec.AcceptWaveform(audio_bytes):
                result = json.loads(self.rec.Result())
                final = result.get("text") or None
            else:
                presult = json.loads(self.rec.PartialResult())
                partial = presult.get("partial") or None
        except Exception as exc:
            log.warning("Vosk process error: %s", exc)
        return final, partial

    def reset(self) -> None:
        try:
            self.rec.Reset()
        except Exception:
            pass
