"""GENO Text-to-Speech provider layer (lazy exports; zero startup model downloads)."""

from __future__ import annotations

__all__ = [
    "DEFAULT_TTS_PROVIDER",
    "EdgeTTSProvider",
    "TINY_VOCA_DEFAULT_VOICE",
    "TINY_VOCA_REPO_ID",
    "TINY_VOCA_VOICES",
    "TTSManager",
    "TTSModelNotFoundError",
    "TTSProvider",
    "TTSProviderError",
    "TTSRequest",
    "TTSResult",
    "TinyVocaProvider",
    "VALID_TTS_PROVIDERS",
    "download_tiny_voca_model",
    "get_tts_manager",
    "is_tiny_voca_installed",
    "normalize_audio_waveform",
    "reset_tts_manager",
    "resolve_tiny_voca_dir",
    "sanitize_speech_text",
    "write_normalized_wav",
]


def __getattr__(name: str):
    if name in (
        "TTSModelNotFoundError",
        "TTSProvider",
        "TTSProviderError",
        "TTSRequest",
        "TTSResult",
        "normalize_audio_waveform",
        "sanitize_speech_text",
        "write_normalized_wav",
    ):
        from audio.tts import base

        return getattr(base, name)

    if name in (
        "TINY_VOCA_DEFAULT_VOICE",
        "TINY_VOCA_REPO_ID",
        "TINY_VOCA_VOICES",
        "TinyVocaProvider",
        "download_tiny_voca_model",
        "is_tiny_voca_installed",
        "resolve_tiny_voca_dir",
    ):
        from audio.tts import tiny_voca

        return getattr(tiny_voca, name)

    if name == "EdgeTTSProvider":
        from audio.tts.edge import EdgeTTSProvider

        return EdgeTTSProvider

    if name in (
        "DEFAULT_TTS_PROVIDER",
        "TTSManager",
        "VALID_TTS_PROVIDERS",
        "get_tts_manager",
        "reset_tts_manager",
    ):
        from audio.tts import manager

        return getattr(manager, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
