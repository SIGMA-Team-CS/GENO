"""Unified manager for GENO Local Models:
1. Offline Voice Model: Faster-Whisper `turbo` (`device="cpu"`, `compute_type="int8"`).
2. Local AI LLM: Ollama + hardware-adaptive model selection (`Ollama_model_detection.py`).

Crash / Power-Loss / App-Close Resilience
-----------------------------------------
- Both Hugging Face Hub (`snapshot_download`) and Ollama (`/api/pull`) natively
  keep partial `.incomplete` / blob chunks on disk and resume from where they
  stopped without re-downloading completed layers.
- Download progress & active PID are written atomically to
  `<XDG_DATA_HOME>/geno/local_downloads.json`. On restart after a crash or PC
  shutdown, any stale `"downloading"` record whose PID is no longer alive is
  automatically marked `"interrupted"` so the UI/CLI offers one-click **Resume**.
- Completion is NEVER trusted from a stale flag alone: Whisper checks for real
  `model.bin` + `config.json` in the local snapshot, and Ollama checks real
  installed binary + downloaded models via `/api/tags` (or disk manifests).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import psutil

from paths import get_data_dir

log = logging.getLogger(__name__)

WHISPER_MODEL_ID = "turbo"
WHISPER_REPO_ID = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
WHISPER_ALLOW_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]

# Curated top bilingual (Arabic + English) NATIVE tool-calling local models for Ollama,
# spanning 24GB+ GPUs down to low-RAM CPU laptops (ordered by quality/reliability within each tier).
# Non-tool-calling models (e.g. `gemma3:*`) are intentionally excluded so GENO's tools always work;
# fast non-thinking models (`qwen2.5:*`, `llama3.1:*`, `llama3.2:*`, `mistral*`) stay ahead of
# thinking-only `qwen3:*` variants so CPU laptops get snappy 2-5s voice responses.
CURATED_LOCAL_LLMS: Tuple[str, ...] = (
    # Workstation GPU (24GB+ VRAM)
    "qwen2.5:32b",
    "mistral-small3.1:24b",
    # High-End GPU (10-16GB VRAM)
    "qwen2.5:14b",
    "mistral-nemo:12b",
    # Mid-Range GPU (6-8GB VRAM) or High-Core CPU (8+ physical cores)
    "qwen2.5:7b",
    "llama3.1:8b",
    "mistral:7b",
    # Standard CPU-Only / 4GB GPU (best speed + Arabic + tool calling)
    "qwen2.5:3b",
    "llama3.2:3b",
    # Low-RAM / Compact Devices
    "qwen2.5:1.5b",
    "llama3.2:1b",
    # Optional reasoning models (kept as secondary fallback behind fast instruct models)
    "qwen3:14b",
    "qwen3:8b",
    "qwen3:4b",
    "qwen3:1.7b",
    "qwen3:0.6b",
)

_STATE_LOCK = threading.Lock()


def _state_file_path() -> Path:
    return get_data_dir(create=True) / "local_downloads.json"


def format_bytes(num_bytes: int) -> str:
    val = float(max(0, int(num_bytes or 0)))
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            if unit in ("B", "KB"):
                return f"{val:.0f} {unit}"
            return f"{val:.2f} {unit}" if unit == "GB" else f"{val:.0f} {unit}"
        val /= 1024.0
    return f"{val:.2f} GB"


def format_eta(seconds: Optional[float]) -> str:
    if seconds is None or seconds <= 0 or seconds > 86400:
        return ""
    secs = int(round(seconds))
    if secs < 60:
        return f"~{secs}s left"
    mins, rem = divmod(secs, 60)
    if mins < 60:
        return f"~{mins}m {rem:02d}s left"
    hrs, mins = divmod(mins, 60)
    return f"~{hrs}h {mins:02d}m left"


def format_remaining_summary(
    percent: float,
    completed_bytes: int = 0,
    total_bytes: int = 0,
    started_at: Optional[float] = None,
    phase: str = "",
) -> str:
    pct = max(0.0, min(100.0, float(percent or 0.0)))
    parts: List[str] = [f"{pct:.0f}%"]
    if total_bytes > 0:
        rem_bytes = max(0, total_bytes - completed_bytes)
        parts.append(f"{format_bytes(completed_bytes)} / {format_bytes(total_bytes)}")
        if rem_bytes > 0:
            parts.append(f"{format_bytes(rem_bytes)} left")
        if started_at is not None and completed_bytes > 0 and rem_bytes > 0:
            elapsed = max(0.5, time.monotonic() - started_at)
            rate = completed_bytes / elapsed
            if rate > 1024:
                eta = format_eta(rem_bytes / rate)
                if eta:
                    parts.append(eta)
    elif phase:
        parts.append(phase)
    return " · ".join(parts)


# ==============================================================================
#  PERSISTENT DOWNLOAD STATE (SURVIVES CRASHES / APP CLOSE / REBOOT)
# ==============================================================================

def _read_download_state_raw() -> Dict[str, Any]:
    path = _state_file_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_download_state_raw(data: Dict[str, Any]) -> None:
    path = _state_file_path()
    tmp_path = path.with_suffix(".json.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception as exc:
        log.debug("Failed writing local download state: %s", exc)


def _update_download_entry(kind: str, patch: Dict[str, Any]) -> None:
    with _STATE_LOCK:
        state = _read_download_state_raw()
        entry = dict(state.get(kind) or {})
        entry.update(patch)
        entry["updated_at"] = time.time()
        state[kind] = entry
        _write_download_state_raw(state)


def get_download_entry(kind: str) -> Dict[str, Any]:
    """Return persisted download state, converting stale dead-PID downloads to `interrupted`."""
    with _STATE_LOCK:
        state = _read_download_state_raw()
        entry = dict(state.get(kind) or {})
        if entry.get("status") == "downloading":
            pid = entry.get("pid")
            alive = False
            if isinstance(pid, int) and pid > 0:
                if pid == os.getpid():
                    alive = True
                else:
                    try:
                        alive = psutil.pid_exists(pid)
                    except Exception:
                        alive = False
            if not alive:
                entry["status"] = "interrupted"
                entry["message"] = "Download interrupted — click Resume to continue."
                state[kind] = entry
                _write_download_state_raw(state)
        return entry


# ==============================================================================
#  1) OFFLINE VOICE MODEL (FASTER-WHISPER "turbo", cpu, int8)
# ==============================================================================

def get_whisper_local_snapshot_path() -> Optional[str]:
    """Return local cached directory for Faster-Whisper `turbo` iff genuinely complete."""
    try:
        from faster_whisper.utils import download_model

        snap_dir = download_model(WHISPER_MODEL_ID, local_files_only=True)
        if not snap_dir or not os.path.isdir(snap_dir):
            return None
        model_bin = os.path.join(snap_dir, "model.bin")
        cfg_json = os.path.join(snap_dir, "config.json")
        if (
            os.path.isfile(model_bin)
            and os.path.getsize(model_bin) > 10_000_000  # real turbo model.bin is ~800MB-1.6GB
            and os.path.isfile(cfg_json)
        ):
            return snap_dir
    except Exception:
        pass
    return None


def is_whisper_turbo_installed() -> bool:
    return get_whisper_local_snapshot_path() is not None


def _estimate_hf_repo_total_bytes(repo_id: str) -> int:
    """Query Hugging Face Hub for exact total bytes of files matching WHISPER_ALLOW_PATTERNS."""
    try:
        import fnmatch
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, files_metadata=True)
        total = 0
        for sibling in getattr(info, "siblings", []) or []:
            fname = getattr(sibling, "rfilename", "") or ""
            if any(fnmatch.fnmatch(fname, pat) for pat in WHISPER_ALLOW_PATTERNS):
                size = getattr(sibling, "size", None) or 0
                total += int(size)
        return total
    except Exception:
        # Approximate size of faster-whisper-large-v3-turbo (~1.6 GB)
        return 1_620_000_000


def download_whisper_turbo(
    progress_callback: Optional[Callable[[float, str, int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Download (or resume) Faster-Whisper `turbo` model with real byte progress & crash safety."""
    started_at = time.monotonic()

    def _emit(pct: float, msg: str, comp: int = 0, tot: int = 0) -> None:
        _update_download_entry(
            "whisper",
            {
                "status": "downloading",
                "pid": os.getpid(),
                "model": WHISPER_MODEL_ID,
                "percent": round(pct, 1),
                "completed_bytes": int(comp),
                "total_bytes": int(tot),
                "message": msg,
            },
        )
        if callable(progress_callback):
            try:
                progress_callback(float(pct), msg, int(comp), int(tot))
            except Exception:
                pass

    if is_whisper_turbo_installed():
        _sync_whisper_pref(True)
        _emit_system_log("OK", "Offline voice model (Whisper Turbo) verified and ready.")
        _update_download_entry(
            "whisper",
            {
                "status": "completed",
                "model": WHISPER_MODEL_ID,
                "percent": 100.0,
                "message": "Offline voice model is ready.",
            },
        )
        if callable(progress_callback):
            progress_callback(100.0, "Offline voice model is already installed.", 0, 0)
        return {"success": True, "already_installed": True, "model": WHISPER_MODEL_ID}

    _emit(1.0, "Checking Whisper Turbo model files...", 0, 0)

    try:
        import huggingface_hub
        from tqdm.auto import tqdm as base_tqdm

        total_repo_bytes = _estimate_hf_repo_total_bytes(WHISPER_REPO_ID)
        tracker_lock = threading.Lock()
        state_bytes = {"completed": 0, "total": max(total_repo_bytes, 1), "last_emit": 0.0}

        class _ProgressTqdm(base_tqdm):
            def __init__(self, *args, **kwargs):
                kwargs["disable"] = False
                super().__init__(*args, **kwargs)
                # Account for bytes already resumed on disk (`initial`)
                init_val = int(kwargs.get("initial") or 0)
                if init_val > 0:
                    with tracker_lock:
                        state_bytes["completed"] += init_val

            def update(self, n=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Download cancelled.")
                res = super().update(n)
                inc = int(n or 0)
                if inc > 0:
                    with tracker_lock:
                        state_bytes["completed"] += inc
                        comp = min(state_bytes["completed"], state_bytes["total"])
                        tot = state_bytes["total"]
                        now = time.monotonic()
                        if now - state_bytes["last_emit"] >= 0.25 or comp >= tot:
                            state_bytes["last_emit"] = now
                            pct = min(96.0, max(2.0, (comp / tot) * 96.0))
                            summary = format_remaining_summary(pct, comp, tot, started_at=started_at)
                            _emit(pct, f"Downloading Whisper Turbo · {summary}", comp, tot)
                return res

        _emit(2.0, "Downloading Whisper Turbo (resumable)...", 0, total_repo_bytes)
        huggingface_hub.snapshot_download(
            WHISPER_REPO_ID,
            allow_patterns=WHISPER_ALLOW_PATTERNS,
            tqdm_class=_ProgressTqdm,
        )

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Download cancelled.")

        _emit(97.0, "Verifying Whisper Turbo model (CPU int8)...", total_repo_bytes, total_repo_bytes)
        from faster_whisper import WhisperModel

        # Verify model loads cleanly with the exact requested configuration
        _model = WhisperModel(
            WHISPER_MODEL_ID,
            device="cpu",
            compute_type="int8",
            local_files_only=True,
        )
        del _model

        if not is_whisper_turbo_installed():
            raise RuntimeError("Whisper model files could not be verified after download.")

        _sync_whisper_pref(True)
        _emit_system_log("OK", "Offline voice model (Whisper Turbo) verified and ready.")
        _update_download_entry(
            "whisper",
            {
                "status": "completed",
                "model": WHISPER_MODEL_ID,
                "percent": 100.0,
                "completed_bytes": total_repo_bytes,
                "total_bytes": total_repo_bytes,
                "message": "Offline voice model installed and ready.",
            },
        )
        if callable(progress_callback):
            progress_callback(100.0, "Offline voice model ready (Whisper Turbo · CPU int8).", total_repo_bytes, total_repo_bytes)
        return {"success": True, "already_installed": False, "model": WHISPER_MODEL_ID}

    except InterruptedError:
        _update_download_entry(
            "whisper",
            {
                "status": "interrupted",
                "message": "Download paused — click Resume to continue.",
            },
        )
        return {"success": False, "cancelled": True, "error": "Download cancelled."}
    except Exception as exc:
        err = str(exc)
        _emit_system_log("ERR", f"Whisper Turbo download failed: {err}")
        _update_download_entry(
            "whisper",
            {
                "status": "interrupted",
                "error": err,
                "message": f"Download interrupted: {err[:90]}",
            },
        )
        return {"success": False, "cancelled": False, "error": err}


def _sync_whisper_pref(installed: bool) -> None:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("whisper_offline_installed", bool(installed))
        if not installed:
            UserPreferenceManager.update_preference("process_offline", False)
    except Exception:
        pass


# ==============================================================================
#  2) LOCAL AI MODEL (OLLAMA + HARDWARE-ADAPTIVE SELECTION)
# ==============================================================================

def _scan_disk_ollama_models() -> List[str]:
    """Fallback scan of Ollama's local `manifests/` directory when `ollama serve` isn't running."""
    models: List[str] = []
    try:
        from agent.Ollama_model_detection import get_ollama_models_path

        models_path, _, _ = get_ollama_models_path()
        manifests_root = Path(models_path) / "manifests"
        if not manifests_root.is_dir():
            return models
        for registry_dir in manifests_root.iterdir():
            if not registry_dir.is_dir():
                continue
            for ns_dir in registry_dir.iterdir():
                if not ns_dir.is_dir():
                    continue
                for model_dir in ns_dir.iterdir():
                    if not model_dir.is_dir():
                        continue
                    for tag_file in model_dir.iterdir():
                        if tag_file.is_file():
                            if ns_dir.name == "library":
                                name = f"{model_dir.name}:{tag_file.name}"
                            else:
                                name = f"{ns_dir.name}/{model_dir.name}:{tag_file.name}"
                            models.append(name)
    except Exception:
        pass
    return sorted(set(models))


def get_local_llm_status() -> Dict[str, Any]:
    """Inspect real Ollama installation + downloaded models + crash-recovered download state."""
    from agent.Ollama_model_detection import (
        ModelManager,
        OLLAMA_URL,
        OllamaManager,
    )

    mgr = OllamaManager()
    binary_path = mgr.detect_binary()
    ollama_installed = binary_path is not None
    api_running = mgr.is_api_responding(timeout_sec=1.5) if ollama_installed else False

    installed_models: List[str] = []
    if api_running:
        try:
            installed_models = sorted(ModelManager().get_local_models().keys())
        except Exception:
            installed_models = _scan_disk_ollama_models()
    elif ollama_installed:
        installed_models = _scan_disk_ollama_models()

    saved_model = ""
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        saved_model = (UserPreferenceManager.get_value("local_llm_model", "") or "").strip()
    except Exception:
        pass

    # Pick active local model: saved_model if installed, else first curated match, else first installed
    active_model = ""
    if saved_model and any(m == saved_model or m.split(":")[0] == saved_model for m in installed_models):
        active_model = saved_model
    elif installed_models:
        curated_match = next((m for m in CURATED_LOCAL_LLMS if m in installed_models), None)
        active_model = curated_match or installed_models[0]

    can_use_local = ollama_installed and len(installed_models) > 0
    dl_entry = get_download_entry("llm")

    # Reconcile stale download/DB flags whenever Ollama or its models were deleted externally
    if not ollama_installed:
        if dl_entry.get("status") in ("interrupted", "completed"):
            dl_entry = {"status": "idle", "percent": 0.0, "model": "", "message": ""}
            _update_download_entry("llm", dl_entry)
        _sync_local_llm_pref(False, "")
    elif not installed_models:
        # Check if ~/.ollama/models/blobs even has partial chunks before offering Resume
        try:
            from agent.Ollama_model_detection import get_ollama_models_path
            mpath, _, _ = get_ollama_models_path()
            blobs_dir = Path(mpath) / "blobs"
            has_partial = blobs_dir.is_dir() and any(blobs_dir.iterdir())
        except Exception:
            has_partial = False
        if dl_entry.get("status") == "completed" or (not has_partial and dl_entry.get("status") == "interrupted"):
            dl_entry = {"status": "idle", "percent": 0.0, "model": "", "message": ""}
            _update_download_entry("llm", dl_entry)
        _sync_local_llm_pref(False, "")
    else:
        if dl_entry.get("status") == "interrupted" and active_model == dl_entry.get("model"):
            dl_entry["status"] = "completed"
        if saved_model != active_model:
            _sync_local_llm_pref(True, active_model)

    return {
        "ollama_installed": ollama_installed,
        "binary_path": binary_path,
        "ollama_running": api_running,
        "ollama_url": OLLAMA_URL,
        "installed_models": installed_models,
        "active_model": active_model,
        "can_use_local": can_use_local,
        "download": dl_entry,
    }


def get_full_local_status() -> Dict[str, Any]:
    """Combined snapshot for Settings UI & Headless CLI."""
    whisper_ok = is_whisper_turbo_installed()
    whisper_dl = get_download_entry("whisper")
    if whisper_ok and whisper_dl.get("status") != "downloading":
        whisper_dl = {"status": "completed", "percent": 100.0, "model": WHISPER_MODEL_ID}
    elif not whisper_ok:
        if whisper_dl.get("status") == "completed":
            whisper_dl = {"status": "idle", "percent": 0.0, "model": "", "message": ""}
            _update_download_entry("whisper", whisper_dl)
        _sync_whisper_pref(False)

    llm_status = get_local_llm_status()
    return {
        "whisper_installed": whisper_ok,
        "whisper_model": WHISPER_MODEL_ID,
        "whisper_download": whisper_dl,
        **llm_status,
    }


def _pick_ordered_candidates(local_models_map: Dict[str, float]) -> List[str]:
    """Build candidate priority list:
    1. Curated best models (preferring any compatible model already present in Ollama / recommended).
    2. Any additional already-installed local Ollama models as fallback if none of the curated list fit.
    """
    ordered: List[str] = list(CURATED_LOCAL_LLMS)
    for local_name in local_models_map.keys():
        if local_name not in ordered:
            ordered.append(local_name)
    return ordered


def _emit_system_log(level: str, message: str) -> None:
    """Forward local model progress/errors to daemon logs & GUI Logs tab."""
    if level.upper() == "ERR":
        log.error("%s", message)
    else:
        log.info("%s", message)
    try:
        from ipc import GenoIPCClient
        GenoIPCClient().emit_log(level.upper(), message)
    except Exception:
        pass


def get_suggested_additional_models(exclude_models: Optional[List[str]] = None) -> List[str]:
    """Return hardware-compatible Ollama models from CURATED_LOCAL_LLMS not yet installed."""
    excluded = set(exclude_models or [])
    try:
        from agent.Ollama_model_detection import ModelManager, get_gpu_info, get_hardware_info

        hw = get_hardware_info()
        hw.update(get_gpu_info())
        cands = ModelManager().select_candidates(hw, models=list(CURATED_LOCAL_LLMS), local_models_map={})
        names = [c["model_name"] for c in cands if c["model_name"] not in excluded]
        if names:
            return names
    except Exception:
        pass
    return [m for m in CURATED_LOCAL_LLMS if m not in excluded]


def download_best_local_llm(
    progress_callback: Optional[Callable[[float, str, int, int], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    auto_install_ollama: bool = True,
    target_model: Optional[str] = None,
) -> Dict[str, Any]:
    """Select, pull (or resume), and validate a local Ollama LLM.

    - If `target_model` is provided, pulls and validates that exact model tag.
    - Otherwise, if a previous download was interrupted (and Ollama is still installed
      with partial blobs), prioritizes resuming that exact model; else picks the best
      hardware-compatible model from CURATED_LOCAL_LLMS.
    """
    from agent.Ollama_model_detection import (
        ModelManager,
        OllamaManager,
        prepare_model,
    )

    started_at = time.monotonic()
    # Read previous download state BEFORE emitting the new "downloading" status!
    prev_dl = get_download_entry("llm")
    prev_was_interrupted = prev_dl.get("status") == "interrupted"
    prev_model = str(prev_dl.get("model") or "").strip()

    current_model_ref = [(target_model or (prev_model if prev_was_interrupted else "")).strip()]

    def _emit(pct: float, msg: str, comp: int = 0, tot: int = 0, model_name: str = "") -> None:
        m_name = model_name or current_model_ref[0]
        if not m_name and "Downloading " in msg:
            try:
                m_name = msg.split("Downloading ", 1)[1].split(":", 1)[0].split("...", 1)[0].strip()
                if m_name:
                    current_model_ref[0] = m_name
            except Exception:
                pass
        summary = format_remaining_summary(pct, comp, tot, started_at=started_at, phase=msg)
        display_msg = f"{msg} · {summary}" if tot > 0 else f"{pct:.0f}% · {msg}"
        _update_download_entry(
            "llm",
            {
                "status": "downloading",
                "pid": os.getpid(),
                "model": m_name,
                "percent": round(pct, 1),
                "completed_bytes": int(comp),
                "total_bytes": int(tot),
                "message": display_msg,
            },
        )
        if callable(progress_callback):
            try:
                progress_callback(float(pct), display_msg, int(comp), int(tot))
            except Exception:
                pass

    _emit(1.0, "Checking Ollama & hardware specs...")

    try:
        # Query existing local models first so we can include them as fallback if needed
        local_map: Dict[str, float] = {}
        try:
            if OllamaManager().is_api_responding(timeout_sec=2):
                local_map = ModelManager().get_local_models()
        except Exception:
            pass

        clean_target = (target_model or "").strip()
        if clean_target:
            candidates = [clean_target]
        elif prev_was_interrupted and prev_model:
            # Resume the exact model that was interrupted instead of switching to a different one
            candidates = [prev_model]
        else:
            candidates = _pick_ordered_candidates(local_map)

        def _prep_cb(pct: float, status_txt: str, comp_b: int, tot_b: int) -> None:
            _emit(pct, status_txt, comp_b, tot_b)

        res = prepare_model(
            models=candidates,
            cleanup_policy="never",
            auto_install_ollama=auto_install_ollama,
            auto_start_ollama=True,
            interactive_confirm=False,
            cancel_event=cancel_event,
            progress_callback=_prep_cb,
            log_callback=_emit_system_log,
            stop_on_validation_fail=True,
        )

        if res.get("cancelled"):
            _update_download_entry(
                "llm",
                {
                    "status": "interrupted",
                    "message": "Download paused — click Resume to continue.",
                },
            )
            return res

        if res.get("success"):
            selected = str(res.get("selected_model") or "")
            _sync_local_llm_pref(True, selected)
            _update_download_entry(
                "llm",
                {
                    "status": "completed",
                    "model": selected,
                    "percent": 100.0,
                    "message": f"Ready: {selected} ({res.get('expected_execution_mode', 'Local')})",
                },
            )
            if callable(progress_callback):
                progress_callback(100.0, f"Ready: {selected}", 0, 0)
            return res

        # If model was downloaded on disk even though cold-start warmup timed out, keep it ready!
        dl_model = str(res.get("downloaded_model") or "")
        err = str(res.get("error") or "Failed to prepare local LLM.")
        if dl_model and "loading_or_inference_timeout" in err:
            _sync_local_llm_pref(True, dl_model)
            _emit_system_log(
                "OK",
                f"Local LLM {dl_model} downloaded and ready (first cold GPU warmup exceeded check timeout).",
            )
            _update_download_entry(
                "llm",
                {
                    "status": "completed",
                    "model": dl_model,
                    "percent": 100.0,
                    "message": f"Ready: {dl_model} (downloaded; first reply will warm up GPU)",
                },
            )
            if callable(progress_callback):
                progress_callback(100.0, f"Ready: {dl_model}", 0, 0)
            res["success"] = True
            res["selected_model"] = dl_model
            return res

        if dl_model:
            _sync_local_llm_pref(True, dl_model)
        _emit_system_log("ERR", f"Local LLM setup stopped: {err}")
        _update_download_entry(
            "llm",
            {
                "status": "interrupted",
                "model": dl_model,
                "error": err,
                "message": f"Stopped: {err[:120]}",
            },
        )
        return res
    except Exception as exc:
        err = str(exc)
        _emit_system_log("ERR", f"Local LLM setup error: {err}")
        _update_download_entry(
            "llm",
            {
                "status": "interrupted",
                "error": err,
                "message": f"Interrupted: {err[:120]}",
            },
        )
        return {"success": False, "cancelled": False, "error": err}


def _sync_local_llm_pref(installed: bool, model_name: Optional[str] = None) -> None:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("local_models_installed", bool(installed))
        if model_name is not None:
            UserPreferenceManager.update_preference("local_llm_model", str(model_name))
    except Exception:
        pass
