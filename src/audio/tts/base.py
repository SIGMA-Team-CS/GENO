"""Base interfaces, data models, text sanitization, and audio normalization for GENO TTS."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import gcd
import os
from pathlib import Path
import re
from typing import Any, Optional

import numpy as np


class TTSProviderError(RuntimeError):
    """Raised when a TTS provider fails to synthesize speech."""


class TTSModelNotFoundError(TTSProviderError):
    """Raised when local TTS model assets are not available on disk."""


@dataclass(frozen=True)
class TTSRequest:
    """Provider-agnostic text-to-speech synthesis request."""

    text: str
    language: str = "ar"
    voice_style: str = "Calm"
    speaking_speed: int = 45
    voice: Optional[str] = None
    output_path: Optional[str] = None


@dataclass(frozen=True)
class TTSResult:
    """Normalized synthesis result compatible with GENO's `Player.play_file`."""

    audio_path: str
    provider: str
    sample_rate: int
    channels: int = 1
    duration_seconds: float = 0.0
    used_fallback: bool = False


class TTSProvider(ABC):
    """Minimal contract implemented by every GENO TTS backend."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider's runtime dependencies are available."""

    @abstractmethod
    def synthesize(self, request: TTSRequest) -> TTSResult:
        """Synthesize `request.text` to an audio file readable by `Player.play_file`."""

    def unload(self) -> None:
        """Release any loaded in-memory model resources."""
        return None


# ---------------------------------------------------------------------------
# Speech text sanitization (preserves natural punctuation, Arabic tashkeel & tatweel)
# ---------------------------------------------------------------------------
_MD_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_MD_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)", re.IGNORECASE)
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_MD_MARKERS_RE = re.compile(r"[*_~#>|]+")
# Preserve letters/digits, whitespace, Arabic tashkeel (\u064B-\u065F\u0670), tatweel (\u0640),
# and natural speech/clause punctuation needed by Tiny-Voca & Edge TTS prosody.
_SPEECH_KEEP_RE = re.compile(
    r"[^\w\s\u0640\u064B-\u065F\u0670.,،!?؟:;؛…'\-]"
)
_REPEATED_PUNCT_RE = re.compile(r"([.,،!?؟:;؛…\-])\1+")


def sanitize_speech_text(text: str) -> str:
    """Clean markdown/URLs/symbols while preserving punctuation, tashkeel, and tatweel.

    Preserving sentence/clause punctuation and tatweel (`الـ team`) is required by
    Tiny-Voca's Arabic-English code-switching frontend for sentence splitting,
    pausal pronunciation rules, and article assimilation, and improves Edge TTS prosody.
    """
    cleaned = str(text or "")
    cleaned = _MD_CODE_BLOCK_RE.sub(" ", cleaned)
    cleaned = _MD_INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _MD_MARKERS_RE.sub(" ", cleaned)
    cleaned = cleaned.replace("_", " ")
    cleaned = _SPEECH_KEEP_RE.sub(" ", cleaned)
    cleaned = _REPEATED_PUNCT_RE.sub(r"\1", cleaned)
    # Remove isolated punctuation marks that are not attached to words/numbers
    cleaned = re.sub(r"(?:^|\s)[.,،!?؟:;؛…'\-]+(?=\s|$)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Audio normalization & atomic WAV output for `audio.player.Player`
# ---------------------------------------------------------------------------
def _to_mono_float32(samples: Any) -> np.ndarray:
    """Convert a PyTorch Tensor or array-like waveform into contiguous 1D float32 numpy array."""
    if hasattr(samples, "detach"):
        arr = samples.detach().cpu().numpy()
    else:
        arr = np.asarray(samples)

    if arr.size == 0:
        raise TTSProviderError("TTS provider produced an empty waveform.")

    if arr.ndim == 2:
        # Handle [channels, samples] or [samples, channels]
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)

    arr = np.asarray(arr, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise TTSProviderError("TTS provider produced non-finite (NaN/Inf) audio samples.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def normalize_audio_waveform(
    samples: Any,
    sample_rate: int,
    *,
    target_sample_rate: Optional[int] = None,
    peak_limit: float = 0.95,
    remove_dc: bool = True,
) -> tuple[np.ndarray, int]:
    """Normalize generated audio to mono float32 within `[-peak_limit, peak_limit]`.

    Optionally resamples cleanly via polyphase filtering when `target_sample_rate`
    differs from `sample_rate`.
    """
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample_rate: {sample_rate}")

    audio = _to_mono_float32(samples)
    out_sr = int(sample_rate)

    if remove_dc and audio.size > 0:
        mean_val = float(audio.mean())
        if abs(mean_val) > 1e-4:
            audio = audio - mean_val

    if target_sample_rate is not None and int(target_sample_rate) != out_sr:
        dst_sr = int(target_sample_rate)
        if dst_sr <= 0:
            raise ValueError(f"Invalid target_sample_rate: {target_sample_rate}")
        from scipy.signal import resample_poly

        divisor = gcd(out_sr, dst_sr)
        up = dst_sr // divisor
        down = out_sr // divisor
        audio = resample_poly(audio, up, down).astype(np.float32, copy=False)
        out_sr = dst_sr

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    limit = max(0.1, min(0.99, float(peak_limit)))
    if peak > limit:
        audio = audio * (limit / peak)
    audio = np.clip(audio, -1.0, 1.0)
    return np.ascontiguousarray(audio, dtype=np.float32), out_sr


def write_normalized_wav(
    samples: Any,
    sample_rate: int,
    output_path: str | Path,
    *,
    target_sample_rate: Optional[int] = None,
    peak_limit: float = 0.95,
) -> tuple[str, float, int]:
    """Normalize waveform and atomically write a mono 16-bit PCM WAV file.

    Returns `(resolved_output_path, duration_seconds, output_sample_rate)`.
    """
    import soundfile as sf

    audio, out_sr = normalize_audio_waveform(
        samples,
        sample_rate,
        target_sample_rate=target_sample_rate,
        peak_limit=peak_limit,
    )
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    try:
        sf.write(str(tmp_path), audio, out_sr, subtype="PCM_16", format="WAV")
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    duration_s = float(audio.shape[0]) / float(out_sr) if out_sr > 0 else 0.0
    return str(out_path), duration_s, out_sr
