"""Local ONNX TTS provider for `oddadmix/tiny-voca-arabic-code-switching`.

Design constraints:
- Zero PyTorch dependency: runs purely on ONNX Runtime (`onnxruntime`) + NumPy.
- Never downloads model weights or initializes ONNX sessions during module import or app startup.
- Loads the ONNX model and CATT Arabic diacritizer lazily on first synthesis and reuses them.
- Normalizes generated 24 kHz mono audio to 16-bit PCM WAV compatible with `Player.play_file`.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import re
import sys
import threading
import time
import types
from typing import Any, Optional

import numpy as np

from audio.tts.base import (
    TTSModelNotFoundError,
    TTSProvider,
    TTSProviderError,
    TTSRequest,
    TTSResult,
    sanitize_speech_text,
    write_normalized_wav,
)
from paths import PROJECT_ROOT, get_cache_dir, get_data_dir

log = logging.getLogger(__name__)

TINY_VOCA_REPO_ID = "oddadmix/tiny-voca-arabic-code-switching"
TINY_VOCA_ONNX_MODEL = "model.onnx"
TINY_VOCA_ONNX_META = "model.json"
TINY_VOCA_SAMPLE_RATE = 24000
TINY_VOCA_VOICES = ("arcs_male", "arcs_female")
TINY_VOCA_DEFAULT_VOICE = "arcs_male"
# Tiny-Voca raw waveforms are very quiet (~0.045 active RMS) and carry high-frequency
# source-filter hiss (>6.8 kHz); clean + compress + boost specifically for Tiny-Voca.
TINY_VOCA_TARGET_ACTIVE_RMS = 0.58
TINY_VOCA_MAX_GAIN = 6.0

TINY_VOCA_ALLOW_PATTERNS = [
    "onnx/model.onnx",
    "onnx/model.json",
    "code/tiny_voca/text.py",
    "code/tiny_voca/arabic_frontend.py",
    "code/tiny_voca/numbers.py",
    "code/tiny_voca/config.py",
    "code/dizione/**",
    "phonemizer/**",
]

# Map GENO voice style presets ("Calm", "Clear", "Warm") to Tiny-Voca prosody parameters.
# `pitch_shift` is added to log F0 (~0.058 ≈ 1 semitone).
_STYLE_PROSODY: dict[str, dict[str, float]] = {
    "calm": {"speed_offset": -0.04, "pitch_shift": -0.025, "pitch_range": 0.94},
    "clear": {"speed_offset": 0.03, "pitch_shift": 0.02, "pitch_range": 1.04},
    "warm": {"speed_offset": 0.0, "pitch_shift": -0.01, "pitch_range": 1.0},
}

# Pure-Python sentence chunking & peak limiting ported from upstream `tiny_voca.infer`
# so ONNX inference runs with identical prosody and zero PyTorch dependency.
_PEAK = 0.99
_EMPTY_SPEECH_MSG = "only symbols, emoji or characters this voice cannot read were found"
_SPACE_RE = re.compile(r"[\s\ufeff]+")
_SENTENCE_END_RE = re.compile(r"""(?:(?<=[.!?؟…])|(?<=[.!?؟…]["')\]»]))\s+(?=\S)""")
_NOT_AN_END_RE = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
    re.IGNORECASE | re.ASCII,
)
_NOT_AN_END_ARABIC_RE = re.compile(r"(?:^|[\s(])(?:[\u0621-\u064A]\.)+$")
_CLAUSE_END_RE = re.compile(r"(?<=[,;:—،؛])\s+")
_TEXT_END_RE = re.compile(r"[\s\ufeff]+$")
_CLOSING_CHARS = "\"'”’)]»"


def _split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    current = ""
    for piece in _SENTENCE_END_RE.split(_SPACE_RE.sub(" ", text).strip()):
        current = f"{current} {piece}" if current else piece
        if not _NOT_AN_END_RE.search(current) and not _NOT_AN_END_ARABIC_RE.search(current):
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return [part for part in parts if any(ch.isalnum() for ch in part)]


def _ensure_terminal_punctuation(text: str) -> str:
    body = _TEXT_END_RE.sub("", text)
    if not body:
        return text
    last = _SPACE_RE.split(body)[-1]
    if any(ch.isalnum() for ch in last):
        marked = last.rstrip(_CLOSING_CHARS)[-1:] in tuple(".!?؟…,;:،؛")
    else:
        marked = any(ch in ".!?؟…" for ch in last) or last in (",", ";", ":", "،", "؛")
    return text if marked else body + "."


def _split_shorter(text: str) -> list[str]:
    pieces = _CLAUSE_END_RE.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


def _limit_peak(wave: np.ndarray, peak: float = _PEAK) -> np.ndarray:
    if wave.size == 0:
        return wave
    loudest = float(np.max(np.abs(wave)))
    return (wave * np.float32(peak / loudest)) if loudest > peak else wave


def _rms_envelope(samples: np.ndarray, window_samples: int) -> np.ndarray:
    """Fast O(N) short-time RMS envelope using cumulative sums."""
    win = max(1, int(window_samples))
    left = win // 2
    right = win - 1 - left
    sq = np.pad(samples * samples, (left, right), mode="edge")
    cs = np.concatenate(([0.0], np.cumsum(sq, dtype=np.float64)))
    return np.sqrt(np.maximum(0.0, (cs[win:] - cs[:-win]) / float(win))).astype(np.float32)


def _biquad_peak(sample_rate: float, freq_hz: float, gain_db: float, q: float = 0.9) -> np.ndarray:
    """RBJ peaking EQ second-order section (`[b0, b1, b2, 1, a1, a2]`)."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sample_rate
    cos_w = np.cos(w0)
    alpha = np.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * amp
    b1 = -2.0 * cos_w
    b2 = 1.0 - alpha * amp
    a0 = 1.0 + alpha / amp
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha / amp
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_lowshelf(sample_rate: float, freq_hz: float, gain_db: float, slope: float = 0.8) -> np.ndarray:
    """RBJ low-shelf second-order section (`[b0, b1, b2, 1, a1, a2]`)."""
    amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * freq_hz / sample_rate
    cos_w = np.cos(w0)
    sin_w = np.sin(w0)
    alpha = (sin_w / 2.0) * np.sqrt((amp + 1.0 / amp) * (1.0 / slope - 1.0) + 2.0)
    two_sqrt_a_alpha = 2.0 * np.sqrt(amp) * alpha
    b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w + two_sqrt_a_alpha)
    b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w)
    b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w - two_sqrt_a_alpha)
    a0 = (amp + 1.0) + (amp - 1.0) * cos_w + two_sqrt_a_alpha
    a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w)
    a2 = (amp + 1.0) + (amp - 1.0) * cos_w - two_sqrt_a_alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _enhance_tiny_voca_waveform(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Balance vocal EQ, reduce vocoder hiss, and maximize perceived loudness for Tiny-Voca.

    Tiny-Voca's raw male voice concentrates ~77% of its energy in 100-300 Hz bass and only
    ~1% in the 1-4 kHz speech-clarity band (where human ears and laptop speakers are most
    sensitive), plus high-frequency vocoder hiss above 8 kHz.
    1. Broadcast vocal EQ: HPF 100 Hz, low-shelf -7 dB @ 280 Hz (removes boominess),
       presence boost +9 dB @ 2.5 kHz & +3.5 dB @ 4.2 kHz (open, crisp, much louder to ear),
       and smooth 3rd-order LPF @ 8.0 kHz (removes >8 kHz hiss without muffling consonants).
    2. Smooth short-time RMS noise gate attenuates quiet pauses between words by ~28 dB.
    3. Gentle vocal compression (4:1 above 0.25) raises average perceived loudness cleanly.
    """
    x = np.asarray(samples, dtype=np.float32)
    if x.size < 64 or sample_rate <= 0:
        return x

    x = x - np.float32(np.mean(x))

    # 1. Broadcast vocal EQ + high-frequency de-hiss
    try:
        from scipy.signal import butter, sosfilt

        nyq = 0.5 * float(sample_rate)
        if nyq > 8500.0 and x.size > 32:
            sos_chain = np.vstack(
                [
                    butter(2, 100.0 / nyq, btype="highpass", output="sos"),
                    _biquad_lowshelf(float(sample_rate), 280.0, -7.0, slope=0.8),
                    _biquad_peak(float(sample_rate), 2500.0, 9.0, q=0.75),
                    _biquad_peak(float(sample_rate), 4200.0, 3.5, q=1.1),
                    butter(3, 8000.0 / nyq, btype="lowpass", output="sos"),
                ]
            )
            x = sosfilt(sos_chain, x).astype(np.float32, copy=False)
    except Exception:
        pass

    # 2. Smooth pause noise gate
    env = _rms_envelope(x, int(0.025 * sample_rate))
    ref = float(np.percentile(env, 98)) if env.size else 0.0
    if ref > 1e-5:
        lo = 0.05 * ref
        hi = 0.14 * ref
        t = np.clip((env - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        gate = 0.04 + 0.96 * (t * t * (3.0 - 2.0 * t))
        x = (x * gate).astype(np.float32, copy=False)

    # 3. Pre-level + vocal dynamic range compression
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    active = x[np.abs(x) >= max(0.002, 0.05 * peak)]
    cur_rms = (
        float(np.sqrt(np.mean(active * active)))
        if active.size >= 64
        else float(np.sqrt(np.mean(x * x)))
    )
    if cur_rms > 1e-5:
        x = (x * np.float32(min(30.0, 0.46 / cur_rms))).astype(np.float32, copy=False)

    c_env = _rms_envelope(x, int(0.015 * sample_rate))
    thresh = 0.24
    ratio = 4.0
    over = c_env > thresh
    if np.any(over):
        comp_gain = np.ones_like(c_env)
        comp_gain[over] = (thresh + (c_env[over] - thresh) / ratio) / c_env[over]
        x = (x * comp_gain).astype(np.float32, copy=False)

    return np.ascontiguousarray(x, dtype=np.float32)


def get_default_tiny_voca_dir() -> Path:
    """Return the default persistent local directory for Tiny-Voca assets."""
    return get_data_dir() / "models" / "tiny-voca"


def _find_onnx_pair(path: Path) -> Optional[tuple[Path, Path]]:
    """Locate `(model.onnx, model.json)` either at `path/` or `path/onnx/`."""
    for subdir in (path, path / "onnx"):
        model_path = subdir / TINY_VOCA_ONNX_MODEL
        meta_path = subdir / TINY_VOCA_ONNX_META
        if model_path.is_file() and meta_path.is_file():
            return model_path, meta_path
    return None


def _is_valid_tiny_voca_dir(path: Path) -> bool:
    """Verify a directory contains the ONNX model, metadata, frontend code, and phonemizer data."""
    if not path.is_dir():
        return False
    if _find_onnx_pair(path) is None:
        return False
    required = (
        path / "code" / "tiny_voca" / "text.py",
        path / "code" / "dizione" / "engine.py",
        path / "phonemizer" / "lexicon.tsv",
    )
    return all(p.is_file() for p in required)


def resolve_tiny_voca_dir(
    model_dir: Optional[str | Path] = None,
    *,
    check_hf_cache: bool = True,
) -> Optional[Path]:
    """Locate an already-present Tiny-Voca ONNX directory without triggering downloads.

    When `model_dir` is explicitly provided, only that directory is checked so callers
    and tests get deterministic isolation. Otherwise, standard GENO/bundled/env/HF cache
    paths are searched in priority order.
    """
    if model_dir is not None and str(model_dir).strip():
        explicit = Path(model_dir).expanduser()
        return explicit.resolve() if _is_valid_tiny_voca_dir(explicit) else None

    candidates: list[Path] = []

    env_dir = (os.environ.get("GENO_TINY_VOCA_MODEL_DIR") or "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())

    env_models_dir = (os.environ.get("GENO_MODELS_DIR") or "").strip()
    if env_models_dir:
        base = Path(env_models_dir).expanduser()
        candidates.append(base / "tiny-voca")
        candidates.append(base / "tiny-voca-arabic-code-switching")

    candidates.extend(
        [
            PROJECT_ROOT / "models" / "tiny-voca",
            get_default_tiny_voca_dir(),
            get_data_dir() / "models" / "tiny-voca-arabic-code-switching",
            PROJECT_ROOT / "models" / "tiny-voca-arabic-code-switching",
            Path("/opt/geno/models/tiny-voca"),
            Path("/app/share/geno/models/tiny-voca"),
            Path("/app/share/geno/models/tiny-voca-arabic-code-switching"),
        ]
    )

    for candidate in candidates:
        if _is_valid_tiny_voca_dir(candidate):
            return candidate.resolve()

    if check_hf_cache:
        try:
            from huggingface_hub import snapshot_download

            cached = snapshot_download(
                TINY_VOCA_REPO_ID,
                allow_patterns=TINY_VOCA_ALLOW_PATTERNS,
                local_files_only=True,
            )
            cached_path = Path(cached)
            if _is_valid_tiny_voca_dir(cached_path):
                return cached_path.resolve()
        except Exception:
            pass

    return None


def is_tiny_voca_installed(model_dir: Optional[str | Path] = None) -> bool:
    """Return True iff Tiny-Voca ONNX model, metadata, code, and phonemizer data exist locally."""
    return resolve_tiny_voca_dir(model_dir=model_dir) is not None


def download_tiny_voca_model(
    model_dir: Optional[str | Path] = None,
    *,
    include_diacritizer: bool = False,
) -> Path:
    """Explicitly download Tiny-Voca ONNX assets from HuggingFace Hub to a local directory.

    Call this from CLI/setup or lazily on first synthesis — NEVER during app startup.
    """
    from huggingface_hub import snapshot_download

    target_dir = Path(model_dir).expanduser() if model_dir else get_default_tiny_voca_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        TINY_VOCA_REPO_ID,
        local_dir=str(target_dir),
        allow_patterns=TINY_VOCA_ALLOW_PATTERNS,
    )
    if not _is_valid_tiny_voca_dir(target_dir):
        raise TTSModelNotFoundError(
            f"Downloaded Tiny-Voca ONNX snapshot at '{target_dir}' is incomplete."
        )

    if include_diacritizer:
        from catt_tashkeel import CATTEncoderDecoder

        CATTEncoderDecoder()

    return target_dir.resolve()


def map_geno_tts_params_to_tiny_voca(
    *,
    voice: Optional[str] = None,
    voice_style: str = "Calm",
    speaking_speed: int = 45,
) -> dict[str, Any]:
    """Map GENO's `(voice, voice_style, speaking_speed)` preferences to Tiny-Voca arguments."""
    clean_voice = (voice or "").strip()
    if clean_voice not in TINY_VOCA_VOICES:
        env_voice = (os.environ.get("GENO_TINY_VOCA_VOICE") or "").strip()
        clean_voice = env_voice if env_voice in TINY_VOCA_VOICES else TINY_VOCA_DEFAULT_VOICE

    preset = _STYLE_PROSODY.get(
        str(voice_style or "Calm").strip().lower(),
        _STYLE_PROSODY["calm"],
    )

    try:
        speed_clamped = max(0, min(100, int(round(float(speaking_speed)))))
    except (TypeError, ValueError):
        speed_clamped = 45

    # GENO default speaking_speed=45 maps to ~1.0x natural Tiny-Voca speed;
    # 0 -> 0.75x, 50 -> 1.03x, 100 -> 1.35x (clamped safely to [0.70, 1.40]).
    base_speed = 0.75 + (speed_clamped / 100.0) * 0.60
    speed = max(0.70, min(1.40, round(base_speed + preset["speed_offset"], 3)))

    return {
        "voice": clean_voice,
        "speed": speed,
        "pitch_shift": float(preset["pitch_shift"]),
        "pitch_range": float(preset["pitch_range"]),
    }


def _check_runtime_deps() -> tuple[bool, str]:
    """Check whether required Python packages (`onnxruntime`, `catt_tashkeel`, `soundfile`, `numpy`) are importable."""
    missing: list[str] = []
    for mod in ("onnxruntime", "catt_tashkeel", "soundfile", "numpy"):
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    if missing:
        return False, f"Missing Python dependencies for Tiny-Voca: {', '.join(missing)}"
    return True, ""


def _import_tiny_voca_text(code_dir: Path) -> Any:
    """Import `tiny_voca.text` without executing an upstream `__init__.py` that might import PyTorch."""
    code_str = str(code_dir.resolve())
    if code_str not in sys.path:
        sys.path.insert(0, code_str)

    if "tiny_voca" not in sys.modules:
        pkg = types.ModuleType("tiny_voca")
        pkg.__path__ = [str((code_dir / "tiny_voca").resolve())]
        pkg.__package__ = "tiny_voca"
        sys.modules["tiny_voca"] = pkg

    return importlib.import_module("tiny_voca.text")


def _select_ort_providers(ort: Any, device: str) -> list[str]:
    available = list(ort.get_available_providers())
    want = (device or "cpu").strip().lower()
    if want.startswith("cuda") and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CPUExecutionProvider" in available:
        return ["CPUExecutionProvider"]
    return available


class TinyVocaProvider(TTSProvider):
    """Local ONNX TTS provider backed by `oddadmix/tiny-voca-arabic-code-switching`.

    Thread-safe lazy loader: instantiating `TinyVocaProvider` performs zero network
    access and zero model loading. The ONNX Runtime session is created once on first
    synthesis (or explicit `load()`) and reused across all subsequent calls.
    """

    name = "tiny_voca"

    def __init__(
        self,
        *,
        model_dir: Optional[str | Path] = None,
        device: str = "cpu",
        default_voice: str = TINY_VOCA_DEFAULT_VOICE,
        local_files_only: bool = False,
        target_sample_rate: Optional[int] = None,
        peak_limit: float = 0.95,
        target_rms: float = TINY_VOCA_TARGET_ACTIVE_RMS,
        max_gain: float = TINY_VOCA_MAX_GAIN,
    ) -> None:
        self._configured_model_dir = Path(model_dir).expanduser() if model_dir else None
        self._device = (device or "cpu").strip() or "cpu"
        self._default_voice = (
            default_voice if default_voice in TINY_VOCA_VOICES else TINY_VOCA_DEFAULT_VOICE
        )
        self._local_files_only = bool(local_files_only)
        self._target_sample_rate = target_sample_rate
        self._peak_limit = float(peak_limit)
        self._target_rms = float(target_rms)
        self._max_gain = float(max_gain)

        self._lock = threading.RLock()
        self._session: Any = None
        self._meta: dict[str, Any] = {}
        self._voices: list[str] = list(TINY_VOCA_VOICES)
        self._sample_rate: int = TINY_VOCA_SAMPLE_RATE
        self._max_tokens: int = 512
        self._text_module: Any = None
        self._resolved_dir: Optional[Path] = None
        self._load_count: int = 0
        self._last_load_seconds: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def last_load_seconds(self) -> float:
        return self._last_load_seconds

    @property
    def resolved_model_dir(self) -> Optional[Path]:
        return self._resolved_dir

    def is_available(self) -> bool:
        """Return True if runtime dependencies are installed (and weights exist if local-only)."""
        ok, _ = _check_runtime_deps()
        if not ok:
            return False
        if self._local_files_only:
            return is_tiny_voca_installed(self._configured_model_dir)
        return True

    def _ensure_model_dir(self) -> Path:
        found = resolve_tiny_voca_dir(self._configured_model_dir)
        if found is not None:
            return found

        if self._local_files_only:
            raise TTSModelNotFoundError(
                "Tiny-Voca ONNX model assets were not found locally and local_files_only=True. "
                "Run `python -m audio.tts.tiny_voca --download` or set GENO_TINY_VOCA_MODEL_DIR."
            )

        log.info(
            "Tiny-Voca local ONNX assets not found; downloading '%s' lazily on first synthesis...",
            TINY_VOCA_REPO_ID,
        )
        return download_tiny_voca_model(self._configured_model_dir, include_diacritizer=False)

    def load(self) -> None:
        """Load the Tiny-Voca ONNX Runtime session once (thread-safe, idempotent)."""
        if self._session is not None:
            return

        with self._lock:
            if self._session is not None:
                return

            deps_ok, deps_err = _check_runtime_deps()
            if not deps_ok:
                raise TTSProviderError(deps_err)

            t0 = time.perf_counter()
            model_dir = self._ensure_model_dir()
            pair = _find_onnx_pair(model_dir)
            if pair is None:
                raise TTSModelNotFoundError(
                    f"Tiny-Voca ONNX files (model.onnx / model.json) not found under '{model_dir}'."
                )
            onnx_path, meta_path = pair
            code_dir = (model_dir / "code").resolve()
            phonemizer_dir = str((model_dir / "phonemizer").resolve())

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            voices = list(meta.get("voices") or TINY_VOCA_VOICES)
            sample_rate = int(meta.get("sample_rate") or TINY_VOCA_SAMPLE_RATE)
            max_tokens = int(meta.get("max_tokens") or 512)

            # `dizione` reads DIZIONE_DATA when its Phonemizer is first initialized.
            os.environ["DIZIONE_DATA"] = phonemizer_dir
            text_mod = _import_tiny_voca_text(code_dir)

            expected_fp = str(meta.get("frontend_fingerprint") or "").strip()
            if expected_fp and hasattr(text_mod, "frontend_fingerprint"):
                try:
                    actual_fp = str(text_mod.frontend_fingerprint())
                    if actual_fp != expected_fp:
                        log.warning(
                            "Tiny-Voca frontend fingerprint mismatch (expected=%s, actual=%s)",
                            expected_fp[:12],
                            actual_fp[:12],
                        )
                except Exception:
                    pass

            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = _select_ort_providers(ort, self._device)
            session = ort.InferenceSession(
                str(onnx_path),
                sess_options=sess_opts,
                providers=providers,
            )

            self._resolved_dir = model_dir
            self._meta = meta
            self._voices = voices
            self._sample_rate = sample_rate
            self._max_tokens = max_tokens
            self._text_module = text_mod
            self._session = session
            self._load_count += 1
            self._last_load_seconds = time.perf_counter() - t0
            log.info(
                "Loaded Tiny-Voca ONNX model from '%s' (providers=%s) in %.2fs",
                onnx_path,
                session.get_providers(),
                self._last_load_seconds,
            )

    def unload(self) -> None:
        """Unload cached ONNX Runtime session from memory."""
        with self._lock:
            self._session = None

    def _run_onnx_utterance(
        self,
        phones: Any,
        voice_idx: int,
        *,
        speed: float,
        pitch_shift: float,
        pitch_range: float,
    ) -> np.ndarray:
        feeds = {
            "tokens": np.asarray([phones.ids], dtype=np.int64),
            "stress": np.asarray([phones.stress], dtype=np.int64),
            "voice": np.asarray([voice_idx], dtype=np.int64),
            "speed": np.asarray([float(speed)], dtype=np.float32),
            "pitch_shift": np.asarray([float(pitch_shift)], dtype=np.float32),
            "pitch_range": np.asarray([float(pitch_range)], dtype=np.float32),
        }
        outputs = self._session.run(None, feeds)
        audio = np.asarray(outputs[0], dtype=np.float32)
        if audio.ndim == 2:
            audio = audio[0]
        elif audio.ndim > 2:
            audio = audio.reshape(-1)
        if audio.size == 0 or not np.isfinite(audio).all():
            raise RuntimeError("ONNX model produced empty or non-finite audio")
        return np.ascontiguousarray(audio, dtype=np.float32)

    def synthesize_waveform(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        voice_style: str = "Calm",
        speaking_speed: int = 45,
        seed: int = 0,
    ) -> tuple[np.ndarray, int]:
        """Run local ONNX Runtime inference and return `(waveform_float32_array, sample_rate)`."""
        del seed  # ONNX graph handles internal noise deterministically/independently
        clean_text = sanitize_speech_text(text) or str(text or "").strip()
        if not clean_text:
            raise ValueError("Cannot synthesize empty text.")

        params = map_geno_tts_params_to_tiny_voca(
            voice=voice or self._default_voice,
            voice_style=voice_style,
            speaking_speed=speaking_speed,
        )

        with self._lock:
            self.load()

            text_mod = self._text_module
            nothing_cls = getattr(text_mod, "NothingToPronounce", ValueError)
            phonemize = text_mod.phonemize
            passage_addressee = getattr(text_mod, "passage_addressee", lambda _t: None)
            sentence_addressee = getattr(text_mod, "sentence_addressee", lambda _t: None)

            target_voice = params["voice"]
            try:
                voice_idx = self._voices.index(target_voice)
            except ValueError:
                voice_idx = 0

            limit = max(32, self._max_tokens - 12)
            waves: list[np.ndarray] = []

            try:
                addressee = passage_addressee(clean_text)

                def _read_piece(piece: str) -> None:
                    try:
                        phones = phonemize(
                            piece,
                            addressee=addressee if sentence_addressee(piece) is None else None,
                        )
                    except nothing_cls:
                        return

                    if len(phones) <= limit:
                        try:
                            chunk = self._run_onnx_utterance(
                                phones,
                                voice_idx,
                                speed=params["speed"],
                                pitch_shift=params["pitch_shift"],
                                pitch_range=params["pitch_range"],
                            )
                        except Exception:
                            pieces_retry = _split_shorter(piece)
                            if not pieces_retry:
                                raise
                            for sub in pieces_retry:
                                _read_piece(sub)
                            return
                        waves.append(chunk)
                        return

                    pieces = _split_shorter(piece)
                    if not pieces:
                        raise ValueError(f"one word is too long to speak: {piece[:40]!r}")
                    for part in pieces:
                        _read_piece(part)

                for sentence in _split_sentences(_ensure_terminal_punctuation(clean_text)):
                    _read_piece(sentence)

                if not waves:
                    raise nothing_cls(f"nothing in the text could be read: {_EMPTY_SPEECH_MSG}")

                wave = _limit_peak(np.concatenate(waves, axis=0), _PEAK)
            except nothing_cls as exc:
                raise TTSProviderError(f"Tiny-Voca could not pronounce input text: {exc}") from exc
            except TTSProviderError:
                raise
            except Exception as exc:
                raise TTSProviderError(f"Tiny-Voca ONNX inference failed: {exc}") from exc

            return wave, self._sample_rate

    def synthesize(self, request: TTSRequest) -> TTSResult:
        """Synthesize `request` into a normalized mono 16-bit PCM WAV file."""
        wave, native_sr = self.synthesize_waveform(
            request.text,
            voice=request.voice,
            voice_style=request.voice_style,
            speaking_speed=request.speaking_speed,
        )
        wave = _enhance_tiny_voca_waveform(wave, native_sr)

        out_path = request.output_path or str(get_cache_dir(create=True) / "audio.wav")
        saved_path, duration_s, out_sr = write_normalized_wav(
            wave,
            native_sr,
            out_path,
            target_sample_rate=self._target_sample_rate,
            peak_limit=self._peak_limit,
            target_rms=self._target_rms,
            max_gain=self._max_gain,
        )
        return TTSResult(
            audio_path=saved_path,
            provider=self.name,
            sample_rate=out_sr,
            channels=1,
            duration_seconds=duration_s,
            used_fallback=False,
        )


def _cli_main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="GENO Tiny-Voca local ONNX TTS helper")
    parser.add_argument("--download", action="store_true", help="Download Tiny-Voca ONNX assets locally")
    parser.add_argument(
        "--include-diacritizer",
        action="store_true",
        help="Also pre-download CATT Arabic diacritizer weights when using --download",
    )
    parser.add_argument("--model-dir", default=None, help="Optional custom local directory for Tiny-Voca assets")
    parser.add_argument("--text", default=None, help="Synthesize text to a WAV file")
    parser.add_argument("--voice", choices=TINY_VOCA_VOICES, default=TINY_VOCA_DEFAULT_VOICE)
    parser.add_argument("--style", default="Calm", choices=("Calm", "Clear", "Warm"))
    parser.add_argument("--speed", type=int, default=45, help="GENO speaking speed (0..100)")
    parser.add_argument("--device", default="cpu", help="ONNX Runtime execution device (default: cpu)")
    parser.add_argument("--output", default="tiny_voca_test.wav", help="Output WAV path")
    args = parser.parse_args(argv)

    if args.download:
        path = download_tiny_voca_model(
            args.model_dir,
            include_diacritizer=bool(args.include_diacritizer),
        )
        print(f"Tiny-Voca ONNX assets ready at: {path}")
        if not args.text:
            return 0

    if not args.text:
        parser.print_help()
        return 1

    provider = TinyVocaProvider(
        model_dir=args.model_dir,
        device=args.device,
        default_voice=args.voice,
    )
    t0 = time.perf_counter()
    res = provider.synthesize(
        TTSRequest(
            text=args.text,
            voice=args.voice,
            voice_style=args.style,
            speaking_speed=args.speed,
            output_path=args.output,
        )
    )
    elapsed = time.perf_counter() - t0
    print(
        f"Saved {res.audio_path} ({res.duration_seconds:.2f}s @ {res.sample_rate}Hz) "
        f"in {elapsed:.2f}s (model load: {provider.last_load_seconds:.2f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
