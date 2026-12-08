"""Local PyTorch TTS provider for `oddadmix/tiny-voca-arabic-code-switching`.

Design constraints:
- Never downloads model weights or imports PyTorch during module import or app startup.
- Loads the PyTorch model and CATT diacritizer lazily on first synthesis and reuses them.
- Normalizes generated 24 kHz mono audio to 16-bit PCM WAV compatible with `Player.play_file`.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Optional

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
TINY_VOCA_CHECKPOINT = "tiny-voca-arabic-code-switching.pt"
TINY_VOCA_SAMPLE_RATE = 24000
TINY_VOCA_VOICES = ("arcs_female", "arcs_male")
TINY_VOCA_DEFAULT_VOICE = "arcs_female"

TINY_VOCA_ALLOW_PATTERNS = [
    TINY_VOCA_CHECKPOINT,
    "config.json",
    "code/**",
    "phonemizer/**",
]

# Map GENO voice style presets ("Calm", "Clear", "Warm") to Tiny-Voca prosody parameters.
# `pitch_shift` is added to log F0 (~0.058 ≈ 1 semitone).
_STYLE_PROSODY: dict[str, dict[str, float]] = {
    "calm": {"speed_offset": -0.04, "pitch_shift": -0.025, "pitch_range": 0.94},
    "clear": {"speed_offset": 0.03, "pitch_shift": 0.02, "pitch_range": 1.04},
    "warm": {"speed_offset": 0.0, "pitch_shift": -0.01, "pitch_range": 1.0},
}


def get_default_tiny_voca_dir() -> Path:
    """Return the default persistent local directory for Tiny-Voca assets."""
    return get_data_dir() / "models" / "tiny-voca-arabic-code-switching"


def _is_valid_tiny_voca_dir(path: Path) -> bool:
    """Verify a directory contains the checkpoint, inference code, and dizione phonemizer data."""
    if not path.is_dir():
        return False
    required = (
        path / TINY_VOCA_CHECKPOINT,
        path / "code" / "tiny_voca" / "infer.py",
        path / "code" / "dizione" / "engine.py",
        path / "phonemizer" / "lexicon.tsv",
    )
    return all(p.is_file() for p in required)


def resolve_tiny_voca_dir(
    model_dir: Optional[str | Path] = None,
    *,
    check_hf_cache: bool = True,
) -> Optional[Path]:
    """Locate an already-downloaded Tiny-Voca snapshot on disk without triggering downloads.

    When `model_dir` is explicitly provided, only that directory is checked so callers
    and tests get deterministic isolation. Otherwise, standard GENO/env/HF cache paths
    are searched in priority order.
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
        candidates.append(Path(env_models_dir).expanduser() / "tiny-voca-arabic-code-switching")

    candidates.extend(
        [
            get_default_tiny_voca_dir(),
            PROJECT_ROOT / "models" / "tiny-voca-arabic-code-switching",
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
    """Return True iff Tiny-Voca checkpoint, code, and phonemizer data exist locally."""
    return resolve_tiny_voca_dir(model_dir=model_dir) is not None


def download_tiny_voca_model(
    model_dir: Optional[str | Path] = None,
    *,
    include_diacritizer: bool = False,
) -> Path:
    """Explicitly download Tiny-Voca assets from HuggingFace Hub to a local directory.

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
            f"Downloaded Tiny-Voca snapshot at '{target_dir}' is incomplete."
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
    """Check whether required Python packages (`torch`, `catt_tashkeel`, `soundfile`) are importable."""
    import importlib.util

    missing: list[str] = []
    for mod in ("torch", "catt_tashkeel", "soundfile"):
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    if missing:
        return False, f"Missing Python dependencies for Tiny-Voca: {', '.join(missing)}"
    return True, ""


class TinyVocaProvider(TTSProvider):
    """Local PyTorch TTS provider backed by `oddadmix/tiny-voca-arabic-code-switching`.

    Thread-safe lazy loader: instantiating `TinyVocaProvider` performs zero network
    access and zero model loading. The PyTorch model is loaded once on first synthesis
    (or explicit `load()`) and reused across all subsequent calls.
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
    ) -> None:
        self._configured_model_dir = Path(model_dir).expanduser() if model_dir else None
        self._device = (device or "cpu").strip() or "cpu"
        self._default_voice = (
            default_voice if default_voice in TINY_VOCA_VOICES else TINY_VOCA_DEFAULT_VOICE
        )
        self._local_files_only = bool(local_files_only)
        self._target_sample_rate = target_sample_rate
        self._peak_limit = float(peak_limit)

        self._lock = threading.RLock()
        self._model: Any = None
        self._infer_module: Any = None
        self._text_module: Any = None
        self._resolved_dir: Optional[Path] = None
        self._load_count: int = 0
        self._last_load_seconds: float = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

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
                "Tiny-Voca model assets were not found locally and local_files_only=True. "
                "Run `python -m audio.tts.tiny_voca --download` or set GENO_TINY_VOCA_MODEL_DIR."
            )

        log.info(
            "Tiny-Voca local assets not found; downloading '%s' lazily on first synthesis...",
            TINY_VOCA_REPO_ID,
        )
        return download_tiny_voca_model(self._configured_model_dir, include_diacritizer=False)

    def load(self) -> None:
        """Load the Tiny-Voca PyTorch model into memory once (thread-safe, idempotent)."""
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return

            deps_ok, deps_err = _check_runtime_deps()
            if not deps_ok:
                raise TTSProviderError(deps_err)

            t0 = time.perf_counter()
            model_dir = self._ensure_model_dir()
            code_dir = str((model_dir / "code").resolve())
            phonemizer_dir = str((model_dir / "phonemizer").resolve())
            checkpoint_path = model_dir / TINY_VOCA_CHECKPOINT

            # `dizione` reads DIZIONE_DATA when its Phonemizer is first initialized.
            os.environ["DIZIONE_DATA"] = phonemizer_dir
            if code_dir not in sys.path:
                sys.path.insert(0, code_dir)

            import importlib

            infer_mod = importlib.import_module("tiny_voca.infer")
            text_mod = importlib.import_module("tiny_voca.text")

            model = infer_mod.load_model(str(checkpoint_path), device=self._device)

            self._resolved_dir = model_dir
            self._infer_module = infer_mod
            self._text_module = text_mod
            self._model = model
            self._load_count += 1
            self._last_load_seconds = time.perf_counter() - t0
            log.info(
                "Loaded Tiny-Voca model from '%s' on device='%s' in %.2fs",
                model_dir,
                self._device,
                self._last_load_seconds,
            )

    def unload(self) -> None:
        """Unload cached PyTorch model from memory."""
        with self._lock:
            self._model = None

    def synthesize_waveform(
        self,
        text: str,
        *,
        voice: Optional[str] = None,
        voice_style: str = "Calm",
        speaking_speed: int = 45,
        seed: int = 0,
    ) -> tuple[Any, int]:
        """Run local PyTorch inference and return `(waveform_tensor, sample_rate)`."""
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
            import torch

            nothing_cls = getattr(self._text_module, "NothingToPronounce", ValueError)
            try:
                with torch.inference_mode():
                    wave, _spoken = self._infer_module.speak_text(
                        self._model,
                        clean_text,
                        params["voice"],
                        speed=params["speed"],
                        pitch_shift=params["pitch_shift"],
                        seed=seed,
                        pitch_range=params["pitch_range"],
                    )
            except nothing_cls as exc:
                raise TTSProviderError(f"Tiny-Voca could not pronounce input text: {exc}") from exc
            except Exception as exc:
                raise TTSProviderError(f"Tiny-Voca inference failed: {exc}") from exc

            sr = int(getattr(getattr(self._model, "config", None), "sample_rate", TINY_VOCA_SAMPLE_RATE))
            return wave, sr

    def synthesize(self, request: TTSRequest) -> TTSResult:
        """Synthesize `request` into a normalized mono 16-bit PCM WAV file."""
        wave, native_sr = self.synthesize_waveform(
            request.text,
            voice=request.voice,
            voice_style=request.voice_style,
            speaking_speed=request.speaking_speed,
        )

        out_path = request.output_path or str(get_cache_dir(create=True) / "audio.wav")
        saved_path, duration_s, out_sr = write_normalized_wav(
            wave,
            native_sr,
            out_path,
            target_sample_rate=self._target_sample_rate,
            peak_limit=self._peak_limit,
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

    parser = argparse.ArgumentParser(description="GENO Tiny-Voca local TTS helper")
    parser.add_argument("--download", action="store_true", help="Download Tiny-Voca model assets locally")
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
    parser.add_argument("--device", default="cpu", help="PyTorch device (default: cpu)")
    parser.add_argument("--output", default="tiny_voca_test.wav", help="Output WAV path")
    args = parser.parse_args(argv)

    if args.download:
        path = download_tiny_voca_model(
            args.model_dir,
            include_diacritizer=bool(args.include_diacritizer),
        )
        print(f"Tiny-Voca assets ready at: {path}")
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
