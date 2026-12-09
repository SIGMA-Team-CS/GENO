"""Edge TTS cloud fallback provider (preserves GENO's existing Edge TTS behavior)."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
from typing import Any

from audio.tts.base import (
    TTSProvider,
    TTSProviderError,
    TTSRequest,
    TTSResult,
    sanitize_speech_text,
)
from paths import get_cache_dir

# edge-tts supports `rate` (+/-%) and `pitch` (+/-Hz) natively (SSML express-as
# emotional styles are not supported by Microsoft's free Edge TTS endpoint).
VOICE_STYLE_PRESETS = {
    "calm": {"pitch": -20, "rate_offset": -6},
    "clear": {"pitch": 6, "rate_offset": 0},
    "warm": {"pitch": -6, "rate_offset": 0},
}

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
ARABIC_VOICES = (
    "ar-EG-ShakirNeural",
    "ar-SA-HamedNeural",
    "ar-AE-HamdanNeural",
    "ar-EG-SalmaNeural",
)
ENGLISH_VOICES = (
    "en-US-AndrewMultilingualNeural",
    "en-US-GuyNeural",
    "en-US-AriaNeural",
)


def is_arabic_tts(text: str, language: str) -> bool:
    """Route to Arabic voices when text contains Arabic letters, English voices when text is Latin-only."""
    clean = str(text or "")
    if _ARABIC_LETTER_RE.search(clean):
        return True
    if _LATIN_LETTER_RE.search(clean):
        return False
    return not str(language or "").startswith(("e", "E"))


def build_edge_tts_params(
    language: str,
    *,
    voice_style: str = "Calm",
    speaking_speed: int = 45,
    text: str = "",
) -> dict[str, Any]:
    """Compute edge-tts `(voice, rate, pitch, fallback_voices)` from GENO system preferences."""
    is_ar = is_arabic_tts(text, language)
    voice = ARABIC_VOICES[0] if is_ar else ENGLISH_VOICES[0]

    preset = VOICE_STYLE_PRESETS.get(
        str(voice_style or "Calm").strip().lower(),
        VOICE_STYLE_PRESETS["calm"],
    )
    try:
        speed_clamped = max(0, min(100, int(round(float(speaking_speed)))))
    except (TypeError, ValueError):
        speed_clamped = 45

    # Map 0..100 -> -45%..+45%, then apply subtle style offset and clamp safely
    base_rate = int(round((speed_clamped - 50) * 0.9))
    total_rate = max(-50, min(60, base_rate + preset["rate_offset"]))
    pitch_hz = preset["pitch"]

    return {
        "voice": voice,
        "rate": f"{total_rate:+d}%",
        "pitch": f"{pitch_hz:+d}Hz",
        "fallback_voices": ARABIC_VOICES[1:] if is_ar else ENGLISH_VOICES[1:],
    }


class EdgeTTSProvider(TTSProvider):
    """Cloud TTS provider backed by `edge-tts` (optional fallback or explicitly selected)."""

    name = "edge"

    def is_available(self) -> bool:
        return importlib.util.find_spec("edge_tts") is not None

    async def synthesize_async(self, request: TTSRequest) -> TTSResult:
        """Asynchronously synthesize speech via `edge-tts` to an MP3 file."""
        clean_text = sanitize_speech_text(request.text) or str(request.text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")

        try:
            import edge_tts
        except ImportError as exc:
            raise TTSProviderError("edge-tts package is not installed.") from exc

        params = build_edge_tts_params(
            request.language,
            voice_style=request.voice_style,
            speaking_speed=request.speaking_speed,
            text=clean_text,
        )
        # Allow explicit Edge voice override (ignore Tiny-Voca voice identifiers like `arcs_female`).
        primary_voice = params["voice"]
        if request.voice and "Neural" in request.voice:
            primary_voice = request.voice

        output_file = request.output_path or str(get_cache_dir(create=True) / "audio.mp3")
        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
        tmp_file = f"{output_file}.tmp"

        extra_s = min(16.0, len(clean_text) / 110.0)
        primary_t = round(7.0 + extra_s, 1)
        fallback_t = round(8.0 + extra_s, 1)

        attempts = [
            {
                "voice": primary_voice,
                "rate": params["rate"],
                "pitch": params["pitch"],
                "timeout": primary_t,
            }
        ]
        for fb_voice in params["fallback_voices"]:
            attempts.append(
                {"voice": fb_voice, "rate": params["rate"], "pitch": "+0Hz", "timeout": fallback_t}
            )
        attempts.append(
            {
                "voice": params["fallback_voices"][0],
                "rate": "+0%",
                "pitch": "+0Hz",
                "timeout": fallback_t,
            }
        )

        last_exc: Exception | None = None
        for cfg in attempts:
            try:
                t_lim = float(cfg["timeout"])
                tts = edge_tts.Communicate(
                    clean_text,
                    cfg["voice"],
                    rate=cfg["rate"],
                    pitch=cfg["pitch"],
                    connect_timeout=5,
                    receive_timeout=int(t_lim),
                )
                await asyncio.wait_for(tts.save(tmp_file), timeout=t_lim + 1.0)
                if os.path.isfile(tmp_file) and os.path.getsize(tmp_file) > 0:
                    os.replace(tmp_file, output_file)
                    return TTSResult(
                        audio_path=output_file,
                        provider=self.name,
                        sample_rate=24000,
                        channels=1,
                        duration_seconds=0.0,
                        used_fallback=False,
                    )
            except Exception as exc:
                last_exc = exc
                try:
                    if os.path.exists(tmp_file):
                        os.remove(tmp_file)
                except OSError:
                    pass
                continue

        if last_exc is not None:
            raise TTSProviderError(f"Edge TTS synthesis failed: {last_exc}") from last_exc
        raise TTSProviderError("Edge TTS produced no audio output.")

    def synthesize(self, request: TTSRequest) -> TTSResult:
        """Synchronous wrapper around `synthesize_async`."""
        return asyncio.run(self.synthesize_async(request))
