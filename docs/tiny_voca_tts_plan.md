# Tiny-Voca Local TTS Integration Plan

This document captures the **Phase 1 Audit** of GENO's existing Text-to-Speech (TTS) pipeline and the implementation plan for integrating [`oddadmix/tiny-voca-arabic-code-switching`](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching) as GENO's default local TTS provider, while keeping Microsoft Edge TTS available as a configurable fallback.

---

## 1. Phase 1 Audit Findings

### 1.1 Existing TTS Pipeline & Playback Interface

| Component | File | Current Behavior |
|---|---|---|
| TTS synthesis | `src/audio/audio_convert.py` (`say`, `build_tts_params`, `sanitize_for_speech`) | Hardcoded `edge_tts.Communicate(...)` writing `<XDG_CACHE_HOME>/geno/audio.mp3` atomically via `.tmp` + `os.replace`. Maps `voice_style` (`Calm`/`Clear`/`Warm`) and `speaking_speed` (`0..100`, default `45`) to Edge TTS `voice`, `rate`, and `pitch`. |
| Audio playback | `src/audio/player.py` (`Player.play_file`) | Reads any `soundfile`-supported file (`sf.read(file_path, dtype="float32")`), scales by `volume` (`0..100%`) clipped to `[-1.0, 1.0]`, and plays via `sounddevice.play(data, fs)` at the file's native sample rate `fs` while polling `stop_event` every 25 ms. |
| Daemon caller | `src/daemon.py` (`GenoBackgroundService._speak`) | Loads `voice_style`, `speaking_speed`, `volume`, `speak_responses` from SQLite preferences; runs `sanitize_for_speech(text)` before calling `asyncio.run(_say_cancellable(...))`; plays returned path via `Player().play_file(...)` and removes it with `delete_audio(...)`. |
| Text-mode caller | `src/app.py` (`_run_text_mode_standalone._speak_response`) | Reads preferences from `UserPreferenceManager.get_all_system_settings()`, runs `re.sub(r"[^\w\s]", "", response_text)`, calls `asyncio.run(say(...))`, plays via `Player().play_file(...)`, and deletes the file. |
| Preferences | `src/database/user_preference.py` (`SYSTEM_PREFERENCE_SPECS`) | Defines `voice_style`, `speaking_speed`, `volume`, and `speak_responses`. No `tts_provider`, `tts_voice`, or `tts_fallback_to_edge` keys exist yet. |
| Env config | `src/config.py`, `.env.example` | Only `GENO_TTS` (boolean enable/disable) exists in `AgentConfig`. |
| Settings GUI | `src/gui/settings_page.py` | Voice card exposes `Calm | Clear | Warm`, `Speaking speed`, and `Volume` sliders; Listening card exposes `Speak responses`. |

### 1.2 Target Model Audit (`oddadmix/tiny-voca-arabic-code-switching`)

- **License**: Apache-2.0.
- **Architecture**: `tiny-voca` v2 (4.54M parameters), feed-forward transformer with pitch-driven source-filter waveform head.
- **Voices**: `arcs_female` and `arcs_male`.
- **Native Output**: 1D PyTorch `float32` mono waveform at **24,000 Hz** (peak-limited to `0.99` by `speak_text`).
- **Repository Assets Required for PyTorch Inference**:
  - `tiny-voca-arabic-code-switching.pt` (~18.2 MB checkpoint with weights, config, duration calibration, and frontend fingerprint)
  - `config.json`
  - `code/tiny_voca/` (model + inference + MSA/code-switching frontend)
  - `code/dizione/` (English phonemizer package)
  - `phonemizer/` (~5.3 MB: `lexicon.tsv`, `g2p.npz`, `align.json`, `homographs.json`, etc., pointed to by `DIZIONE_DATA`)
- **Python Dependencies**:
  - `torch` (CPU wheel supported on Python 3.14; avoids ~2.5 GB CUDA packages on CPU-only Linux hosts)
  - `catt-tashkeel==1.0.2` (Arabic diacritizer via `CATTEncoderDecoder`; uses ONNX Runtime and downloads its ONNX diacritizer model on first instantiation)
  - `onnxruntime` (or `onnxruntime-gpu`, which `catt-tashkeel==1.0.2` declares in PyPI metadata)
  - `soundfile` (already installed in GENO)
  - `huggingface_hub` (for explicit / lazy model snapshot downloads)

### 1.3 Audio Format Compatibility

- `Player.play_file()` uses `soundfile.read(file_path, dtype="float32")` and plays at the file's native sample rate `fs` via `sounddevice.play(data, fs)`.
- Normalizing Tiny-Voca's 24 kHz mono `float32` tensor into a finite, DC-corrected, peak-limited (`<= 0.95`) **mono 16-bit PCM WAV (`PCM_16`, 24,000 Hz)** file ensures:
  - Direct playback through existing `Player.play_file()` without modifying or duplicating playback logic.
  - Zero lossy MP3 encoding overhead and lossless preservation of the 24 kHz waveform.
  - Consistent clipping protection before `Player` applies volume gain.

### 1.4 Architectural Issues Identified

1. **Destructive punctuation stripping before TTS (`src/audio/audio_convert.py`, `src/app.py`)**:
   - `sanitize_for_speech()` currently strips all punctuation (`[^\w\s\u064B-\u065F\u0670]|_`), and `src/app.py` strips both punctuation and Arabic tashkeel (`[^\w\s]`).
   - Tiny-Voca's frontend depends on sentence/clause punctuation (`.`, `,`, `،`, `!`, `?`, `؟`, `;`, `:`, `…`, `-`) for sentence segmentation, pausal Arabic phonology, and hyphenated English terms (`GPT-4`), as well as tatweel (`ـ`, e.g. `الـ team`).
   - **Resolution**: Update `sanitize_for_speech()` to strip URLs/markdown/non-speech symbols while preserving natural speech punctuation, Arabic tashkeel, and tatweel; reuse `sanitize_for_speech()` in `src/app.py`.
2. **Synchronous PyTorch inference inside `async def say()`**:
   - `src/daemon.py` runs `say()` in an `asyncio` task polled every 80 ms for turn cancellation (`_cancel_turn_event`).
   - Blocking the event loop with CPU PyTorch inference would stall cancellation polling.
   - **Resolution**: Execute Tiny-Voca synthesis via `asyncio.to_thread(...)` with a thread lock guarding model load/inference.
3. **Model & frontend code packaging (`code/` inside HF repo + CATT diacritizer weights)**:
   - `tiny_voca` and `dizione` are shipped inside the HuggingFace repository (`code/`) rather than as PyPI packages, and `dizione` requires `DIZIONE_DATA` pointing to `phonemizer/`.
   - Both Tiny-Voca weights and `catt-tashkeel`'s ONNX model must **never** be downloaded or loaded at import time or application startup.
   - **Resolution**: Resolve the local snapshot directory lazily on first synthesis (or via an explicit download CLI/helper), set `DIZIONE_DATA` and load `code/` dynamically from the resolved directory, and cache the PyTorch model instance once in memory for reuse.
4. **`catt-tashkeel==1.0.2` PyPI metadata declares `onnxruntime-gpu`**:
   - On CPU-only Linux machines (like this Intel i7-8550U host), installing `catt-tashkeel==1.0.2` directly pulls `onnxruntime-gpu`. Using CPU `torch` (`--index-url https://download.pytorch.org/whl/cpu`) and `onnxruntime` (CPU) with `catt-tashkeel==1.0.2 --no-deps` avoids heavyweight GPU wheels while running identically on CPU.
5. **Pre-existing unrelated repo issues (out of scope, untouched)**:
   - `src/agent/tools.py` and `src/agent/team_graph.py` currently contain unresolved merge conflict markers (`<<<<<<< HEAD`).
   - `tests/test_audio.py` references legacy `audio_ai.*` imports that no longer exist.
   - `./venv/bin/pip` has a stale shebang (`venv_new/bin/python3`), while `./venv/bin/python -m pip` works cleanly.

---

## 2. Phased Implementation Plan

### Phase 1 — Audit & Implementation Plan (This Document)
- Audit existing TTS pipeline, dependencies, audio formats, and integration points.
- Record architectural findings and phased design in `docs/tiny_voca_tts_plan.md` and `implementation_plan.md`.

### Phase 2 — Tiny-Voca Provider & Standalone Inference
- Create minimal, modular TTS provider package under `src/audio/tts/`:
  - `src/audio/tts/base.py`: `TTSRequest`, `TTSResult`, `TTSProvider` base class, and audio normalization + atomic PCM_16 WAV writer.
  - `src/audio/tts/tiny_voca.py`: `TinyVocaProvider` with lazy thread-safe singleton model loading, explicit `download_tiny_voca_model()` helper/CLI, voice/style/speed mapping (`arcs_female` / `arcs_male`), `torch.inference_mode()`, and audio normalization.
  - `src/audio/tts/edge.py`: `EdgeTTSProvider` encapsulating existing Edge TTS synthesis + voice fallback chain.
  - `src/audio/tts/manager.py`: `TTSManager` with cached provider reuse, configurable provider selection (`tiny_voca` default, `edge` optional), `asyncio.to_thread` execution for sync providers, and automatic fallback to Edge TTS on Tiny-Voca failure.
  - `src/audio/tts/__init__.py`: Lazy exports (zero startup imports of `torch` or `edge_tts`).
- Install Tiny-Voca runtime dependencies in `venv` and test real standalone PyTorch inference on Arabic, English, and code-switched text.
- Add standalone unit/integration tests in `tests/test_tts_tiny_voca.py`.

### Phase 3 — GENO Interface & Configuration Integration
- Update `src/audio/audio_convert.py`:
  - Preserve `say(...)`, `build_tts_params(...)`, `delete_audio(...)` signatures.
  - Update `sanitize_for_speech(...)` to retain natural punctuation, tashkeel, and tatweel.
  - Route `say(...)` through `TTSManager` (defaulting to `tiny_voca` with Edge TTS fallback).
- Update `src/config.py` and `.env.example` with `TTSConfig` (`GENO_TTS_PROVIDER`, `GENO_TTS_FALLBACK`, `GENO_TINY_VOCA_VOICE`, `GENO_TINY_VOCA_MODEL_DIR`, `GENO_TINY_VOCA_DEVICE`, `GENO_TINY_VOCA_LOCAL_ONLY`).
- Register `tts_provider`, `tts_voice`, and `tts_fallback_to_edge` in `src/database/user_preference.py`.
- Wire live preference hot-reload and provider settings in `src/daemon.py`, `src/app.py`, and `src/gui/settings_page.py` without modifying `src/audio/player.py`.
- Add integration tests in `tests/test_tts_integration.py`.

### Phase 4 — End-to-End Verification, Benchmarks & Documentation
- Verify Arabic, English, and Arabic-English code-switching synthesis end-to-end through `say()` and `Player.play_file` compatibility.
- Measure cold load latency, warm inference latency, real-time factor (RTF), and verify model-loaded-once reuse.
- Verify fallback behavior (Tiny-Voca failure -> Edge TTS; fallback disabled -> error propagation) and zero weight downloads at startup.
- Update `requirements.txt`, `pyproject.toml`, `README.md`, `ARCHITECTURE.md`, and `implementation_plan.md` with installation, model download, configuration, and usage instructions.
