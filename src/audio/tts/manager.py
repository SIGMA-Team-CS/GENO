"""Configurable TTS provider router with singleton model reuse and Edge TTS fallback."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from typing import Optional

from audio.tts.base import TTSProvider, TTSProviderError, TTSRequest, TTSResult
from audio.tts.edge import EdgeTTSProvider
from audio.tts.tiny_voca import (
    TINY_VOCA_DEFAULT_VOICE,
    TINY_VOCA_VOICES,
    TinyVocaProvider,
)

log = logging.getLogger(__name__)

VALID_TTS_PROVIDERS = ("tiny_voca", "edge")
DEFAULT_TTS_PROVIDER = "tiny_voca"

_PROVIDER_ALIASES = {
    "tiny_voca": "tiny_voca",
    "tiny-voca": "tiny_voca",
    "tinyvoca": "tiny_voca",
    "local": "tiny_voca",
    "edge": "edge",
    "edge_tts": "edge",
    "edge-tts": "edge",
    "edgetts": "edge",
    "cloud": "edge",
}


def normalize_tts_provider_name(name: Optional[str], *, default: str = DEFAULT_TTS_PROVIDER) -> str:
    raw = (name or "").strip().lower()
    if not raw:
        return default
    return _PROVIDER_ALIASES.get(raw, default)


def _env_bool(key: str, default: bool) -> bool:
    val = os.environ.get(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _read_db_pref(key: str) -> Optional[str]:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        return UserPreferenceManager.get_value(key, None)
    except Exception:
        return None


def resolve_tts_provider_name(explicit: Optional[str] = None) -> str:
    """Resolve active TTS provider: explicit -> env (`GENO_TTS_PROVIDER`) -> SQLite pref -> default."""
    if explicit and explicit.strip():
        return normalize_tts_provider_name(explicit)

    env_val = (os.environ.get("GENO_TTS_PROVIDER") or "").strip()
    if env_val:
        return normalize_tts_provider_name(env_val)

    db_val = _read_db_pref("tts_provider")
    if db_val:
        return normalize_tts_provider_name(db_val)

    return DEFAULT_TTS_PROVIDER


def resolve_tts_fallback_to_edge(explicit: Optional[bool] = None) -> bool:
    """Resolve whether Tiny-Voca failures should fall back to Edge TTS."""
    if explicit is not None:
        return bool(explicit)

    if "GENO_TTS_FALLBACK" in os.environ:
        return _env_bool("GENO_TTS_FALLBACK", True)

    db_val = _read_db_pref("tts_fallback_to_edge")
    if db_val is not None:
        return str(db_val).strip().lower() in ("1", "true", "yes", "on")

    return True


def resolve_tiny_voca_voice(explicit: Optional[str] = None) -> str:
    """Resolve Tiny-Voca voice (`arcs_male` | `arcs_female`)."""
    for candidate in (
        explicit,
        os.environ.get("GENO_TINY_VOCA_VOICE"),
        _read_db_pref("tts_voice"),
    ):
        clean = (candidate or "").strip()
        if clean in TINY_VOCA_VOICES:
            return clean
    return TINY_VOCA_DEFAULT_VOICE


class TTSManager:
    """Coordinates TTS providers with lazy initialization, model reuse, and fallback.

    Creating `TTSManager` NEVER loads models or downloads weights.
    """

    def __init__(
        self,
        *,
        tiny_voca_provider: Optional[TTSProvider] = None,
        edge_provider: Optional[TTSProvider] = None,
        default_provider: Optional[str] = None,
        fallback_to_edge: Optional[bool] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._tiny_voca: Optional[TTSProvider] = tiny_voca_provider
        self._edge: Optional[TTSProvider] = edge_provider
        self._default_provider = (
            normalize_tts_provider_name(default_provider) if default_provider else None
        )
        self._fallback_to_edge = fallback_to_edge

    def get_provider(self, name: str) -> TTSProvider:
        canonical = normalize_tts_provider_name(name)
        with self._lock:
            if canonical == "tiny_voca":
                if self._tiny_voca is None:
                    self._tiny_voca = TinyVocaProvider(
                        model_dir=(os.environ.get("GENO_TINY_VOCA_MODEL_DIR") or "").strip() or None,
                        device=(os.environ.get("GENO_TINY_VOCA_DEVICE") or "cpu").strip() or "cpu",
                        default_voice=resolve_tiny_voca_voice(),
                        local_files_only=_env_bool("GENO_TINY_VOCA_LOCAL_ONLY", False),
                    )
                return self._tiny_voca
            if canonical == "edge":
                if self._edge is None:
                    self._edge = EdgeTTSProvider()
                return self._edge
        raise TTSProviderError(f"Unsupported TTS provider: {name!r}")

    async def _run_provider(self, provider: TTSProvider, request: TTSRequest) -> TTSResult:
        if hasattr(provider, "synthesize_async"):
            return await provider.synthesize_async(request)  # type: ignore[attr-defined]
        return await asyncio.to_thread(provider.synthesize, request)

    async def synthesize(
        self,
        request: TTSRequest,
        *,
        provider: Optional[str] = None,
        allow_fallback: Optional[bool] = None,
    ) -> TTSResult:
        """Synthesize speech using the configured provider, falling back to Edge TTS on failure."""
        chosen_name = (
            normalize_tts_provider_name(provider)
            if provider
            else (self._default_provider or resolve_tts_provider_name())
        )
        fallback_enabled = (
            bool(allow_fallback)
            if allow_fallback is not None
            else (
                self._fallback_to_edge
                if self._fallback_to_edge is not None
                else resolve_tts_fallback_to_edge()
            )
        )

        # Populate Tiny-Voca voice preference when none was passed explicitly.
        eff_request = request
        if chosen_name == "tiny_voca" and not request.voice:
            eff_request = TTSRequest(
                text=request.text,
                language=request.language,
                voice_style=request.voice_style,
                speaking_speed=request.speaking_speed,
                voice=resolve_tiny_voca_voice(),
                output_path=request.output_path,
            )

        primary = self.get_provider(chosen_name)
        try:
            return await self._run_provider(primary, eff_request)
        except Exception as primary_exc:
            if chosen_name != "tiny_voca" or not fallback_enabled:
                raise

            log.warning(
                "Tiny-Voca TTS failed (%s: %s); falling back to Edge TTS.",
                type(primary_exc).__name__,
                primary_exc,
            )
            edge = self.get_provider("edge")
            fallback_request = TTSRequest(
                text=request.text,
                language=request.language,
                voice_style=request.voice_style,
                speaking_speed=request.speaking_speed,
                voice=None,
                output_path=None if (request.output_path and request.output_path.endswith(".wav")) else request.output_path,
            )
            res = await self._run_provider(edge, fallback_request)
            return TTSResult(
                audio_path=res.audio_path,
                provider=res.provider,
                sample_rate=res.sample_rate,
                channels=res.channels,
                duration_seconds=res.duration_seconds,
                used_fallback=True,
            )

    def unload_all(self) -> None:
        with self._lock:
            if self._tiny_voca is not None:
                self._tiny_voca.unload()
            if self._edge is not None:
                self._edge.unload()


_MANAGER_LOCK = threading.Lock()
_DEFAULT_MANAGER: Optional[TTSManager] = None


def get_tts_manager() -> TTSManager:
    """Return the process-wide `TTSManager` singleton so models load once and are reused."""
    global _DEFAULT_MANAGER
    if _DEFAULT_MANAGER is None:
        with _MANAGER_LOCK:
            if _DEFAULT_MANAGER is None:
                _DEFAULT_MANAGER = TTSManager()
    return _DEFAULT_MANAGER


def reset_tts_manager() -> None:
    """Unload and clear the process-wide `TTSManager` singleton (primarily for tests)."""
    global _DEFAULT_MANAGER
    with _MANAGER_LOCK:
        if _DEFAULT_MANAGER is not None:
            _DEFAULT_MANAGER.unload_all()
            _DEFAULT_MANAGER = None
