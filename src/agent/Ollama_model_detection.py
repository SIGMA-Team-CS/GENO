import contextlib
import fcntl
import glob
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import psutil
import requests

OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
DEFAULT_CONTEXT_LENGTH = 4096
DISK_SAFETY_BUFFER_GB = 2.5

KNOWN_OLLAMA_PATHS = [
    "/usr/local/bin/ollama",
    "/usr/bin/ollama",
    "/bin/ollama",
    os.path.expanduser("~/.local/bin/ollama"),
    os.path.expanduser("~/.ollama/bin/ollama"),
    "/opt/ollama/bin/ollama",
    "/snap/bin/ollama",
]

SYSTEMD_SERVICE_FILES = [
    "/etc/systemd/system/ollama.service",
    "/lib/systemd/system/ollama.service",
    "/usr/lib/systemd/system/ollama.service",
]


def _normalize_model_name(name):
    if not name:
        return ""
    return name if ":" in name else f"{name}:latest"


def _prepend_to_path(binary_path):
    """Ensure the directory containing the Ollama binary is present in PATH."""
    if not binary_path:
        return
    binary_dir = os.path.dirname(os.path.abspath(binary_path))
    if not binary_dir:
        return
    current_path = os.environ.get("PATH", "")
    path_parts = current_path.split(os.pathsep) if current_path else []
    if binary_dir not in path_parts:
        os.environ["PATH"] = f"{binary_dir}{os.pathsep}{current_path}" if current_path else binary_dir


def find_ollama_binary():
    """Locate Ollama executable via shutil.which first, then known Linux paths."""
    which_path = shutil.which("ollama")
    if which_path and os.path.isfile(which_path) and os.access(which_path, os.X_OK):
        resolved = os.path.abspath(which_path)
        _prepend_to_path(resolved)
        return resolved

    for candidate in KNOWN_OLLAMA_PATHS:
        expanded = os.path.abspath(os.path.expanduser(candidate))
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            _prepend_to_path(expanded)
            return expanded

    return None


def is_server_running(timeout_sec=3):
    """Check whether Ollama HTTP API is currently responding."""
    try:
        response = requests.get(f"{OLLAMA_URL}/api/tags", timeout=timeout_sec)
        return response.status_code == 200
    except requests.RequestException:
        return False


def _is_ollama_serve_cmdline(cmdline):
    """
    Strictly check whether a process command line represents `ollama serve`
    (not `ollama runner`, `ollama run`, `ollama pull`, etc.).
    """
    if not cmdline or not isinstance(cmdline, list):
        return False
    exe_base = os.path.basename(cmdline[0]).lower()
    if exe_base != "ollama":
        return False
    for arg in cmdline[1:]:
        if arg.startswith("-"):
            continue
        return arg.lower() == "serve"
    return False


def find_ollama_server_pids():
    """Return PIDs of genuine `ollama serve` processes."""
    pids = []
    try:
        for proc in psutil.process_iter(["pid", "cmdline"]):
            cmdline = proc.info.get("cmdline") or []
            if _is_ollama_serve_cmdline(cmdline):
                pids.append(proc.info["pid"])
    except (psutil.Error, OSError):
        pass
    return pids


def is_ollama_process_running():
    """Check if a real `ollama serve` process is running."""
    return len(find_ollama_server_pids()) > 0


def _read_models_dir_from_running_proc():
    """Check environment of running `ollama serve` processes for OLLAMA_MODELS."""
    for pid in find_ollama_server_pids():
        env_path = f"/proc/{pid}/environ"
        try:
            with open(env_path, "rb") as f:
                raw_env = f.read().split(b"\x00")
            for entry in raw_env:
                if entry.startswith(b"OLLAMA_MODELS="):
                    val = entry.split(b"=", 1)[1].decode("utf-8", errors="ignore").strip()
                    if val:
                        return os.path.abspath(os.path.expanduser(val)), "running_process_env"
        except (OSError, PermissionError):
            continue
    return None, None


def _read_models_dir_from_systemd():
    """Check systemd unit files for OLLAMA_MODELS if configured as a system service."""
    for svc_file in SYSTEMD_SERVICE_FILES:
        if not os.path.isfile(svc_file):
            continue
        try:
            with open(svc_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    match = re.search(r"OLLAMA_MODELS\s*=\s*['\"]?([^'\"\s]+)['\"]?", stripped)
                    if match:
                        val = match.group(1).strip()
                        if val:
                            return os.path.abspath(os.path.expanduser(val)), f"systemd:{svc_file}"
        except OSError:
            continue
    return None, None


def get_ollama_models_path():
    """
    Detect Ollama's actual models directory across running process env, systemd,
    current process env (OLLAMA_MODELS), and standard Linux directories.
    Returns (models_path, disk_check_target, detection_source).
    """
    proc_path, proc_src = _read_models_dir_from_running_proc()
    if proc_path:
        target = proc_path if os.path.exists(proc_path) else (os.path.dirname(proc_path) or "/")
        return proc_path, target, proc_src

    svc_path, svc_src = _read_models_dir_from_systemd()
    if svc_path:
        target = svc_path if os.path.exists(svc_path) else (os.path.dirname(svc_path) or "/")
        return svc_path, target, svc_src

    env_path = os.environ.get("OLLAMA_MODELS")
    if env_path:
        expanded = os.path.abspath(os.path.expanduser(env_path))
        target = expanded if os.path.exists(expanded) else (os.path.dirname(expanded) or "/")
        return expanded, target, "process_env:OLLAMA_MODELS"

    for candidate in [
        os.path.expanduser("~/.ollama/models"),
        "/usr/share/ollama/.ollama/models",
        "/var/lib/ollama/.ollama/models",
    ]:
        if os.path.exists(candidate):
            return candidate, candidate, "default_existing_dir"

    default_home = os.path.expanduser("~/.ollama/models")
    home_dir = os.path.expanduser("~")
    return default_home, (home_dir if os.path.exists(home_dir) else "/"), "default_fallback"


def wait_for_ollama(max_wait_sec=25, interval_sec=1.0):
    """Poll Ollama API until ready or timeout expires."""
    deadline = time.monotonic() + max_wait_sec
    while time.monotonic() < deadline:
        if is_server_running(timeout_sec=2):
            return True
        time.sleep(interval_sec)
    return False


class OllamaManager:
    """
    Dedicated manager for Ollama binary detection, automatic installation,
    duplicate-safe server startup via file lock, and API readiness states.
    """

    def __init__(self, base_url=OLLAMA_URL, lock_path="/tmp/geno_ollama_startup.lock"):
        self.base_url = base_url.rstrip("/")
        self.lock_path = lock_path

    def detect_binary(self):
        return find_ollama_binary()

    def is_api_responding(self, timeout_sec=3):
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=timeout_sec)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def is_process_running(self):
        return is_ollama_process_running()

    def get_status_snapshot(self):
        binary_path = self.detect_binary()
        api_responding = self.is_api_responding(timeout_sec=3)
        process_running = self.is_process_running()
        models_path, _, models_src = get_ollama_models_path()

        return {
            "binary_detected": binary_path is not None,
            "binary_path": binary_path,
            "server_process_running": process_running,
            "server_pids": find_ollama_server_pids(),
            "api_responding": api_responding,
            "models_path": models_path,
            "models_path_source": models_src,
            "ready": api_responding,
        }

    @contextlib.contextmanager
    def _startup_lock(self, timeout_sec=30):
        lock_dir = os.path.dirname(self.lock_path)
        if lock_dir:
            os.makedirs(lock_dir, exist_ok=True)
        lock_file = open(self.lock_path, "w", encoding="utf-8")
        deadline = time.monotonic() + timeout_sec
        try:
            while True:
                try:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for another GENO instance starting Ollama.")
                    time.sleep(0.25)
            yield
        finally:
            try:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            lock_file.close()

    def start_server(self, wait_sec=25):
        """Start `ollama serve` safely under a lock without spawning duplicate servers."""
        if self.is_api_responding(timeout_sec=2):
            return True, None

        binary_path = self.detect_binary()
        if not binary_path:
            return False, "Ollama executable not found locally."

        try:
            with self._startup_lock(timeout_sec=wait_sec + 5):
                if self.is_api_responding(timeout_sec=2):
                    return True, None

                if not self.is_process_running():
                    print(f"Starting Ollama server ({binary_path})...")
                    with open("/tmp/ollama_serve.log", "ab") as log_file:
                        subprocess.Popen(
                            [binary_path, "serve"],
                            stdout=log_file,
                            stderr=log_file,
                            stdin=subprocess.DEVNULL,
                            start_new_session=True,
                            close_fds=True,
                        )
                else:
                    print("Ollama server process detected; waiting for API...")

                if wait_for_ollama(max_wait_sec=wait_sec):
                    return True, None

                return False, "Ollama server process present, but API did not respond in time."
        except (TimeoutError, OSError) as exc:
            return False, f"Failed to start Ollama server: {exc}"

    def _request_install_confirmation(self, confirm_callback=None, interactive_confirm=False):
        needs_admin = (os.geteuid() != 0) and (shutil.which("sudo") is not None)
        prompt_msg = (
            "Ollama is not installed. Installing Ollama on Linux now"
            + (" (requires sudo/administrator privileges)..." if needs_admin else "...")
        )

        if callable(confirm_callback):
            return bool(confirm_callback(prompt_msg, needs_admin))

        if interactive_confirm:
            try:
                answer = input(f"{prompt_msg} [y/N]: ").strip().lower()
                return answer in ("y", "yes")
            except (EOFError, KeyboardInterrupt):
                return False

        return True

    def install_linux(self, confirm_callback=None, interactive_confirm=False, wait_sec=180):
        """Run official Linux installer directly (or via callback if provided) and verify binary/API."""
        if not shutil.which("curl"):
            return False, "'curl' is required to install Ollama on Linux."

        if os.geteuid() != 0 and not shutil.which("sudo"):
            return False, "Administrator privileges (root or sudo) are required to install Ollama."

        approved = self._request_install_confirmation(
            confirm_callback=confirm_callback,
            interactive_confirm=interactive_confirm
        )
        if not approved:
            return False, "Installation skipped: confirmation callback returned False."

        install_cmd = "curl -fsSL https://ollama.com/install.sh | sh"
        cmd = ["sh", "-c", install_cmd] if os.geteuid() == 0 else ["sudo", "sh", "-c", install_cmd]

        print("Installing Ollama on Linux...")
        try:
            subprocess.run(cmd, check=True, timeout=300)
        except subprocess.CalledProcessError as exc:
            return False, f"Installer failed with exit code {exc.returncode}."
        except subprocess.TimeoutExpired:
            return False, "Installer timed out."
        except OSError as exc:
            return False, f"Failed to execute installer: {exc}"

        verified_bin = self.detect_binary()
        if not verified_bin:
            return False, "Installer completed, but Ollama binary could not be verified."

        if self.is_api_responding(timeout_sec=5):
            return True, None

        started, start_err = self.start_server(wait_sec=min(wait_sec, 25))
        if not started:
            return False, f"Ollama installed at {verified_bin}, but server failed to start: {start_err}"

        return True, None

    def ensure_ready(
        self,
        auto_install=True,
        auto_start=True,
        confirm_install_callback=None,
        interactive_confirm=False
    ):
        """
        Evaluate binary_detected, server_process_running, and api_responding separately.
        Installs and starts Ollama automatically without prompting when auto_install=True.
        """
        binary_path = self.detect_binary()
        binary_detected = binary_path is not None
        api_responding = self.is_api_responding(timeout_sec=3)
        process_running = self.is_process_running()

        if api_responding:
            return {
                "binary_detected": binary_detected,
                "binary_path": binary_path,
                "server_process_running": process_running,
                "api_responding": True,
                "ready": True,
                "action_taken": "none",
                "message": "Ollama API is responding and ready."
            }

        if not binary_detected:
            if not auto_install:
                return {
                    "binary_detected": False,
                    "binary_path": None,
                    "server_process_running": process_running,
                    "api_responding": False,
                    "ready": False,
                    "action_taken": "none",
                    "message": "Ollama binary not detected and auto-install is disabled."
                }

            ok, err = self.install_linux(
                confirm_callback=confirm_install_callback,
                interactive_confirm=interactive_confirm
            )
            snap = self.get_status_snapshot()
            return {
                **snap,
                "ready": ok and snap["api_responding"],
                "action_taken": "installed_and_started" if (ok and snap["api_responding"]) else "install_not_completed",
                "message": "Ollama installed and verified." if (ok and snap["api_responding"]) else f"Install status: {err}",
                "error": err
            }

        if not auto_start:
            return {
                "binary_detected": True,
                "binary_path": binary_path,
                "server_process_running": process_running,
                "api_responding": False,
                "ready": False,
                "action_taken": "none",
                "message": "Ollama binary detected, but API is not responding."
            }

        started, start_err = self.start_server()
        snap = self.get_status_snapshot()
        return {
            **snap,
            "ready": started and snap["api_responding"],
            "action_taken": "started_server" if started else "start_failed",
            "message": "Ollama server started and API is responding." if started else f"Failed to start server: {start_err}",
            "error": start_err
        }


def check_ollama():
    """Backward-compatible status check without side effects."""
    mgr = OllamaManager()
    snap = mgr.get_status_snapshot()
    return {
        "installed": snap["binary_detected"],
        "binary_detected": snap["binary_detected"],
        "server_process_running": snap["server_process_running"],
        "api_responding": snap["api_responding"],
        "running": snap["api_responding"],
        "ready": snap["ready"],
        "message": (
            "Ollama API is ready" if snap["api_responding"] else (
                "Ollama binary detected but API not responding" if snap["binary_detected"] else
                "Ollama binary not detected; API not responding"
            )
        )
    }


def parse_model_scale(model_name):
    """
    Extract parameter count (B) from the model tag (e.g., 'model:7b', 'model:1.5b', 'model:32b-instruct')
    and estimate approximate file size (GB) based on standard 4-bit quantization (~0.65 GB per B).
    """
    match = re.search(r"(?:^|[:_\-\s])(\d+(?:\.\d+)?)\s*[bB](?:$|[:_\-\s])", model_name)
    if match:
        params_b = float(match.group(1))
        est_size_gb = round(max(0.4, params_b * 0.65 + 0.35), 2)
        return params_b, est_size_gb

    return 7.0, 5.0


def _get_linux_distro():
    try:
        with open("/etc/os-release", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return platform.platform()


def get_hardware_info():
    """Gather system RAM, CPU, and actual disk free space on Ollama's models partition."""
    memory = psutil.virtual_memory()
    models_path, disk_target, models_src = get_ollama_models_path()
    disk = shutil.disk_usage(disk_target)

    return {
        "os": platform.system(),
        "distro": _get_linux_distro(),
        "processor": platform.processor() or platform.machine(),
        "cpu_cores_physical": psutil.cpu_count(logical=False) or 1,
        "cpu_cores_logical": psutil.cpu_count(logical=True) or 1,
        "ram_total_gb": round(memory.total / 1024**3, 2),
        "ram_available_gb": round(memory.available / 1024**3, 2),
        "ollama_models_path": models_path,
        "ollama_models_path_source": models_src,
        "disk_mount_checked": disk_target,
        "disk_free_gb": round(disk.free / 1024**3, 2),
    }


def _get_nvidia_gpus():
    gpus = []
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.free",
                "--format=csv,noheader,nounits"
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5
        )
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 4:
                continue
            idx, name, total_mb, free_mb = parts[0], parts[1], int(parts[2]), int(parts[3])
            gpus.append({
                "id": f"nvidia:{idx}",
                "vendor": "NVIDIA",
                "name": name,
                "memory_type": "Dedicated VRAM",
                "vram_total_gb": round(total_mb / 1024, 2),
                "vram_free_gb": round(free_mb / 1024, 2),
                "vram_status": "Known",
                "dedicated": True,
                "ollama_supported": True
            })
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
        pass
    return gpus


def _detect_gpu_name_lspci(vendor_keyword, card_path):
    try:
        uevent_file = os.path.join(card_path, "device", "uevent")
        pci_slot = None
        if os.path.exists(uevent_file):
            with open(uevent_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("PCI_SLOT_NAME="):
                        pci_slot = line.split("=", 1)[1].strip()
                        break

        cmd = ["lspci", "-s", pci_slot] if pci_slot else ["lspci"]
        output = subprocess.check_output(cmd, text=True, timeout=3)
        for line in output.splitlines():
            if ("VGA" in line or "3D" in line or "Display" in line) and (
                pci_slot or vendor_keyword.lower() in line.lower()
            ):
                return line.split(":", 2)[-1].strip()
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        pass
    return f"{vendor_keyword} GPU"


def _get_amd_and_intel_gpus():
    gpus = []
    drm_cards = sorted(glob.glob("/sys/class/drm/card[0-9]*"))

    for card_path in drm_cards:
        if "-" in os.path.basename(card_path):
            continue

        device_path = os.path.join(card_path, "device")
        vendor_file = os.path.join(device_path, "vendor")
        if not os.path.exists(vendor_file):
            continue

        try:
            with open(vendor_file, "r", encoding="utf-8") as f:
                vendor_id = f.read().strip().lower()
        except OSError:
            continue

        card_name = os.path.basename(card_path)

        if vendor_id == "0x1002":
            vram_total_file = os.path.join(device_path, "mem_info_vram_total")
            vram_used_file = os.path.join(device_path, "mem_info_vram_used")
            vram_total_gb = None
            vram_free_gb = None
            status = "Unknown"

            if os.path.exists(vram_total_file):
                try:
                    with open(vram_total_file, "r", encoding="utf-8") as f:
                        total_bytes = int(f.read().strip())
                    vram_total_gb = round(total_bytes / 1024**3, 2)

                    if os.path.exists(vram_used_file):
                        with open(vram_used_file, "r", encoding="utf-8") as f:
                            used_bytes = int(f.read().strip())
                        vram_free_gb = round(max(0, total_bytes - used_bytes) / 1024**3, 2)
                        status = "Known"
                except (OSError, ValueError):
                    pass

            is_dedicated = (vram_total_gb is not None and vram_total_gb > 1.5)
            gpus.append({
                "id": f"amd:{card_name}",
                "vendor": "AMD",
                "name": _detect_gpu_name_lspci("AMD", card_path),
                "memory_type": "Dedicated VRAM" if is_dedicated else "Shared GPU Memory",
                "vram_total_gb": vram_total_gb,
                "vram_free_gb": vram_free_gb,
                "vram_status": status,
                "dedicated": is_dedicated,
                "ollama_supported": is_dedicated
            })

        elif vendor_id == "0x8086":
            lmem_total_file = os.path.join(device_path, "lmem_total_bytes")
            lmem_free_file = os.path.join(device_path, "lmem_free_bytes")

            vram_total_gb = None
            vram_free_gb = None
            dedicated = False
            status = "Unknown"
            mem_type = "Shared GPU Memory"

            if os.path.exists(lmem_total_file):
                try:
                    with open(lmem_total_file, "r", encoding="utf-8") as f:
                        total_bytes = int(f.read().strip())
                    if total_bytes > 0:
                        vram_total_gb = round(total_bytes / 1024**3, 2)
                        dedicated = True
                        mem_type = "Dedicated VRAM (Intel Arc)"
                        if os.path.exists(lmem_free_file):
                            with open(lmem_free_file, "r", encoding="utf-8") as f:
                                free_bytes = int(f.read().strip())
                            vram_free_gb = round(free_bytes / 1024**3, 2)
                            status = "Known"
                except (OSError, ValueError):
                    pass

            gpus.append({
                "id": f"intel:{card_name}",
                "vendor": "Intel",
                "name": _detect_gpu_name_lspci("Intel", card_path),
                "memory_type": mem_type,
                "vram_total_gb": vram_total_gb,
                "vram_free_gb": vram_free_gb,
                "vram_status": status,
                "dedicated": dedicated,
                "ollama_supported": False
            })

    return gpus


def get_gpu_info(combine_multi_gpu_vram=False):
    """
    Detect all GPUs. By default, does NOT combine VRAM across multiple GPUs
    unless explicitly enabled via combine_multi_gpu_vram=True.
    """
    all_gpus = _get_nvidia_gpus() + _get_amd_and_intel_gpus()

    nvidia_known = [g for g in all_gpus if g["vendor"] == "NVIDIA" and g["vram_status"] == "Known"]
    amd_known = [g for g in all_gpus if g["vendor"] == "AMD" and g["dedicated"] and g["vram_status"] == "Known"]
    usable_pool = nvidia_known if nvidia_known else amd_known

    if usable_pool:
        if combine_multi_gpu_vram and len(usable_pool) > 1:
            effective_vram_free = round(sum(g["vram_free_gb"] for g in usable_pool) * 0.85, 2)
            effective_vram_total = round(sum(g["vram_total_gb"] for g in usable_pool), 2)
            vram_aggregation = "combined_with_penalty"
        else:
            best_gpu = max(usable_pool, key=lambda g: g["vram_free_gb"])
            effective_vram_free = best_gpu["vram_free_gb"]
            effective_vram_total = best_gpu["vram_total_gb"]
            vram_aggregation = "single_best_gpu"
    else:
        effective_vram_free = 0.0
        effective_vram_total = 0.0
        vram_aggregation = "none"

    return {
        "available": len(all_gpus) > 0,
        "gpu_count": len(all_gpus),
        "gpus": all_gpus,
        "usable_gpu_backend": usable_pool[0]["vendor"] if usable_pool else "None",
        "usable_gpu_count": len(usable_pool),
        "vram_aggregation": vram_aggregation,
        "effective_vram_total_gb": effective_vram_total,
        "effective_vram_free_gb": effective_vram_free,
    }


class ModelManager:
    """
    Dedicated manager for model metadata inspection, approximate memory estimation,
    candidate selection, streaming pull with cancellation/cleanup policies, and runtime validation.
    """

    def __init__(self, base_url=OLLAMA_URL, context_length=DEFAULT_CONTEXT_LENGTH):
        self.base_url = base_url.rstrip("/")
        self.context_length = context_length

    def get_local_models(self):
        response = requests.get(f"{self.base_url}/api/tags", timeout=10)
        response.raise_for_status()
        local_map = {}
        for model in response.json().get("models", []):
            name = model.get("name")
            size_bytes = model.get("size", 0)
            if name:
                local_map[name] = round(size_bytes / 1024**3, 2)
        return local_map

    def inspect_model_metadata(self, model_name, local_models_map, fallback_size_gb):
        """
        Separate is_local, metadata_verified, and size_source.
        """
        is_local = model_name in local_models_map

        if is_local and local_models_map[model_name] > 0:
            quantization = None
            try:
                resp = requests.post(
                    f"{self.base_url}/api/show",
                    json={"model": model_name},
                    timeout=5
                )
                if resp.status_code == 200:
                    quantization = resp.json().get("details", {}).get("quantization_level")
            except requests.RequestException:
                pass

            return {
                "is_local": True,
                "metadata_verified": True,
                "size_source": "local_api",
                "size_gb": local_models_map[model_name],
                "quantization": quantization,
            }

        try:
            resp = requests.post(
                f"{self.base_url}/api/show",
                json={"model": model_name},
                timeout=8
            )
            if resp.status_code == 200:
                data = resp.json()
                details = data.get("details", {})
                return {
                    "is_local": is_local,
                    "metadata_verified": True,
                    "size_source": "ollama_show",
                    "size_gb": fallback_size_gb,
                    "quantization": details.get("quantization_level"),
                }
        except requests.RequestException:
            pass

        return {
            "is_local": False,
            "metadata_verified": False,
            "size_source": "parameter_estimate",
            "size_gb": fallback_size_gb,
            "quantization": None,
        }

    def estimate_model_memory_gb(self, model_size_gb, params_b, safety_margin_ratio=1.20):
        """
        Approximate runtime memory estimate (weights + KV cache + compute overhead + safety margin).
        """
        kv_cache_gb = (params_b * 0.045) * (self.context_length / 4096.0)
        runtime_overhead_gb = 0.70 + (params_b * 0.02)
        raw_total = model_size_gb + kv_cache_gb + runtime_overhead_gb
        return round(raw_total * safety_margin_ratio, 2)

    def select_candidates(self, hardware, models, local_models_map=None):
        """
        Accepts a required list of model names with parameter tags (e.g., ['llama3.2:3b', 'gemma3:4b'])
        or a dict mapping model names to optional known sizes in GB.
        """
        if not models:
            raise ValueError("'models' must be a non-empty list or dict of model names.")

        if local_models_map is None:
            local_models_map = {}

        if isinstance(models, dict):
            candidate_items = list(models.items())
        else:
            seen = set()
            candidate_items = []
            for name in models:
                if not name or not isinstance(name, str):
                    continue
                cleaned = name.strip()
                if not cleaned or cleaned in seen:
                    continue
                seen.add(cleaned)
                _, est_size = parse_model_scale(cleaned)
                candidate_items.append((cleaned, est_size))

        ram_free = hardware["ram_available_gb"]
        disk_free = hardware["disk_free_gb"]
        vram_free = hardware.get("effective_vram_free_gb", 0.0)
        usable_gpus = hardware.get("usable_gpu_count", 0)

        safe_ram_budget = max(0.0, (ram_free - 3.0) * 0.75)
        safe_vram_budget = max(0.0, vram_free * 0.85) if usable_gpus > 0 else 0.0

        enriched = []
        for model_name, provided_size_gb in candidate_items:
            params_b, parsed_est_gb = parse_model_scale(model_name)
            base_size = provided_size_gb if provided_size_gb is not None else parsed_est_gb
            enriched.append((params_b, model_name, base_size))

        # Sort from largest parameter count to smallest
        enriched.sort(key=lambda item: (item[0], item[2]), reverse=True)
        candidates = []

        for params_b, model_name, fallback_size_gb in enriched:
            meta = self.inspect_model_metadata(model_name, local_models_map, fallback_size_gb)
            size_gb = meta["size_gb"]
            is_local = meta["is_local"]

            required_disk_gb = 0.5 if is_local else (size_gb + DISK_SAFETY_BUFFER_GB)
            if disk_free < required_disk_gb:
                continue

            estimated_mem_gb = self.estimate_model_memory_gb(size_gb, params_b)

            expected_mode = None
            reason = None

            if safe_vram_budget > 0 and estimated_mem_gb <= safe_vram_budget:
                expected_mode = "Full GPU"
                reason = (
                    f"Estimated ~{estimated_mem_gb:.2f} GB fits within ~{safe_vram_budget:.2f} GB "
                    f"safe VRAM margin (approximate)."
                )
            elif safe_vram_budget >= 2.5 and safe_ram_budget >= 2.5:
                approx_hybrid_total = estimated_mem_gb * 1.20
                approx_gpu_part = min(safe_vram_budget, approx_hybrid_total * 0.65)
                approx_ram_part = approx_hybrid_total - approx_gpu_part
                if approx_ram_part <= safe_ram_budget:
                    expected_mode = "Hybrid (GPU + RAM) [Approximate]"
                    reason = (
                        f"Approximate hybrid split (~{approx_gpu_part:.2f} GB VRAM + "
                        f"~{approx_ram_part:.2f} GB RAM within ~{safe_ram_budget:.2f} GB safe RAM)."
                    )

            if expected_mode is None and estimated_mem_gb <= safe_ram_budget:
                expected_mode = "CPU Only"
                reason = (
                    f"Estimated ~{estimated_mem_gb:.2f} GB fits within ~{safe_ram_budget:.2f} GB "
                    f"safe System RAM margin (approximate)."
                )

            if expected_mode is not None:
                candidates.append({
                    "params_b": params_b,
                    "model_name": model_name,
                    "size_gb": size_gb,
                    "is_local": is_local,
                    "metadata_verified": meta["metadata_verified"],
                    "size_source": meta["size_source"],
                    "estimated_memory_gb": estimated_mem_gb,
                    "expected_execution_mode": expected_mode,
                    "selection_reason": reason
                })

        return candidates

    def pull_model(self, model_name, cancel_event=None):
        """Download model via streaming /api/pull with cancellation support."""
        print(f"Pulling {model_name} from Ollama...")
        try:
            with requests.post(
                f"{self.base_url}/api/pull",
                json={"model": model_name, "stream": True},
                stream=True,
                timeout=(10, 60)
            ) as response:
                response.raise_for_status()
                last_percent = -1

                for line in response.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        response.close()
                        return {"completed": False, "cancelled": True, "error": "Download cancelled by caller."}

                    if not line:
                        continue
                    data = json.loads(line.decode("utf-8"))
                    if "error" in data:
                        return {"completed": False, "cancelled": False, "error": f"Ollama pull error: {data['error']}"}

                    total = data.get("total")
                    completed = data.get("completed")
                    status = data.get("status", "")

                    if total and completed:
                        percent = int((completed / total) * 100)
                        if percent != last_percent and percent % 10 == 0:
                            print(
                                f"  [{percent:3d}%] {status} "
                                f"({completed / 1024**3:.2f} / {total / 1024**3:.2f} GB)"
                            )
                            last_percent = percent
                    elif status and "downloading" not in status:
                        print(f"  Status: {status}")

            return {"completed": True, "cancelled": False, "error": None}
        except requests.Timeout as exc:
            return {"completed": False, "cancelled": False, "error": f"Download stream timed out: {exc}"}
        except requests.RequestException as exc:
            return {"completed": False, "cancelled": False, "error": f"Network/HTTP download error: {exc}"}
        except (ValueError, RuntimeError) as exc:
            return {"completed": False, "cancelled": False, "error": f"Invalid response during download: {exc}"}

    def delete_local_model(self, model_name):
        """Delete a model from Ollama local storage only when explicitly permitted."""
        print(f"Deleting model {model_name} per cleanup policy...")
        try:
            resp = requests.delete(
                f"{self.base_url}/api/delete",
                json={"model": model_name},
                timeout=15
            )
            resp.raise_for_status()
            return True, None
        except requests.RequestException as exc:
            return False, str(exc)

    def _inspect_loaded_offload_indicator(self, model_name):
        """
        Query /api/ps while the model is still loaded (keep_alive active) to obtain
        an approximate GPU offload indicator from size_vram / size.
        """
        target_norm = _normalize_model_name(model_name)
        try:
            resp = requests.get(f"{self.base_url}/api/ps", timeout=5)
            resp.raise_for_status()
            for m in resp.json().get("models", []):
                m_name = m.get("name") or ""
                m_model = m.get("model") or ""
                if (
                    m_name == model_name
                    or m_model == model_name
                    or _normalize_model_name(m_name) == target_norm
                    or _normalize_model_name(m_model) == target_norm
                ):
                    total_size = m.get("size", 0)
                    vram_size = m.get("size_vram", 0)
                    if total_size <= 0:
                        return "Unknown (size not reported)"
                    ratio = round((vram_size / total_size) * 100, 1)
                    if ratio >= 98.0:
                        return f"Approx. Full GPU Offload (~{ratio}% model bytes in VRAM)"
                    elif ratio > 0.0:
                        return f"Approx. Hybrid Offload (~{ratio}% VRAM / ~{round(100 - ratio, 1)}% RAM)"
                    return "Approx. CPU Offload (~0% model bytes in VRAM)"
            return "Unknown (model not listed in /api/ps during check)"
        except requests.RequestException as exc:
            return f"Unknown (failed to query /api/ps: {exc})"

    def compute_validation_timeout(self, size_gb, params_b, base_timeout=90):
        """Scale validation timeout dynamically for larger models and cold starts."""
        dynamic_sec = int(base_timeout + (size_gb * 6.0) + (params_b * 3.0))
        return max(base_timeout, min(dynamic_sec, 600))

    def validate_runtime(self, model_name, size_gb=5.0, params_b=7.0, timeout_sec=None):
        """
        Run a real /api/chat test while keeping the model alive briefly so /api/ps can be inspected.
        """
        effective_timeout = timeout_sec or self.compute_validation_timeout(size_gb, params_b)
        print(f"Validating runtime for {model_name} (timeout={effective_timeout}s)...")

        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": model_name,
                    "messages": [{"role": "user", "content": "Reply with OK only."}],
                    "stream": False,
                    "keep_alive": "2m",
                    "options": {
                        "num_ctx": self.context_length,
                        "num_predict": 5
                    }
                },
                timeout=effective_timeout
            )

            if response.status_code != 200:
                detail = response.text
                try:
                    detail = response.json().get("error", detail)
                except ValueError:
                    pass
                return {
                    "passed": False,
                    "failure_category": "http_error",
                    "actual_execution_mode": "Unavailable",
                    "error": f"HTTP {response.status_code}: {detail}"
                }

            data = response.json()
            if "error" in data:
                return {
                    "passed": False,
                    "failure_category": "inference_error",
                    "actual_execution_mode": "Unavailable",
                    "error": data["error"]
                }

            content = data.get("message", {}).get("content", "").strip()
            if not content:
                return {
                    "passed": False,
                    "failure_category": "inference_error",
                    "actual_execution_mode": "Unknown",
                    "error": "Model responded with empty content."
                }

            offload_indicator = self._inspect_loaded_offload_indicator(model_name)
            return {
                "passed": True,
                "failure_category": None,
                "actual_execution_mode": offload_indicator,
                "sample_output": content,
                "error": None
            }

        except requests.Timeout:
            return {
                "passed": False,
                "failure_category": "loading_or_inference_timeout",
                "actual_execution_mode": "Timeout",
                "error": f"Timed out after {effective_timeout}s during model load or inference."
            }
        except requests.ConnectionError as exc:
            return {
                "passed": False,
                "failure_category": "connection_error",
                "actual_execution_mode": "Connection Error",
                "error": f"Connection error during runtime validation: {exc}"
            }
        except requests.RequestException as exc:
            return {
                "passed": False,
                "failure_category": "request_error",
                "actual_execution_mode": "Request Error",
                "error": str(exc)
            }


def _should_delete_on_validation_fail(cleanup_policy, download_status):
    if cleanup_policy == "on_validation_fail_all":
        return True
    if cleanup_policy == "on_validation_fail_downloaded":
        return download_status == "Downloaded"
    return False


def prepare_model(
    models,
    cleanup_policy="on_validation_fail_downloaded",
    auto_install_ollama=True,
    auto_start_ollama=True,
    confirm_install_callback=None,
    interactive_confirm=False,
    combine_multi_gpu_vram=False,
    cancel_event=None
):
    """
    Orchestrate Ollama Manager + Model Manager using ONLY the caller-provided `models` list:
    Ensure Ollama API readiness -> Inspect hardware -> Select candidates -> Pull & validate.
    """
    if not models:
        return {
            "success": False,
            "error": "No models provided. Pass a non-empty list of model names (e.g., ['model:7b', 'model:3b']).",
            "failed_attempts": [],
            "errors": ["No models provided."]
        }

    errors_log = []
    failed_attempts = []

    ollama_mgr = OllamaManager()
    ollama_status = ollama_mgr.ensure_ready(
        auto_install=auto_install_ollama,
        auto_start=auto_start_ollama,
        confirm_install_callback=confirm_install_callback,
        interactive_confirm=interactive_confirm
    )

    if not ollama_status["ready"]:
        msg = f"Ollama not ready: {ollama_status['message']}"
        errors_log.append(msg)
        return {
            "success": False,
            "error": msg,
            "ollama_status": ollama_status,
            "failed_attempts": failed_attempts,
            "errors": errors_log
        }

    hardware = get_hardware_info()
    gpu_info = get_gpu_info(combine_multi_gpu_vram=combine_multi_gpu_vram)
    hardware.update(gpu_info)

    model_mgr = ModelManager()
    try:
        local_models_map = model_mgr.get_local_models()
    except requests.RequestException as exc:
        msg = f"Failed to list local models from Ollama API: {exc}"
        errors_log.append(msg)
        return {
            "success": False,
            "error": msg,
            "ollama_status": ollama_status,
            "hardware_report": hardware,
            "failed_attempts": failed_attempts,
            "errors": errors_log
        }

    candidates = model_mgr.select_candidates(hardware, models=models, local_models_map=local_models_map)
    if not candidates:
        return {
            "success": False,
            "error": "No candidate model from the provided list matched safe memory/disk constraints.",
            "ollama_status": ollama_status,
            "hardware_report": hardware,
            "local_models": list(local_models_map.keys()),
            "failed_attempts": failed_attempts,
            "errors": errors_log
        }

    for candidate in candidates:
        if cancel_event is not None and cancel_event.is_set():
            return {
                "success": False,
                "cancelled": True,
                "error": "Model preparation cancelled by caller.",
                "ollama_status": ollama_status,
                "hardware_report": hardware,
                "local_models": list(local_models_map.keys()),
                "failed_attempts": failed_attempts,
                "errors": errors_log
            }

        model_name = candidate["model_name"]
        download_status = "Already Local"

        if not candidate["is_local"]:
            pull_res = model_mgr.pull_model(model_name, cancel_event=cancel_event)
            if pull_res["cancelled"]:
                failed_attempts.append({
                    "model": model_name,
                    "stage": "download_cancelled",
                    "reason": pull_res["error"],
                    "deleted": False,
                    "delete_error": None
                })
                return {
                    "success": False,
                    "cancelled": True,
                    "error": pull_res["error"],
                    "ollama_status": ollama_status,
                    "hardware_report": hardware,
                    "local_models": list(local_models_map.keys()),
                    "failed_attempts": failed_attempts,
                    "errors": errors_log
                }

            if not pull_res["completed"]:
                err_msg = f"Download failed for {model_name}: {pull_res['error']}"
                errors_log.append(err_msg)
                failed_attempts.append({
                    "model": model_name,
                    "stage": "download_failed",
                    "reason": pull_res["error"],
                    "deleted": False,
                    "delete_error": None
                })
                continue

            download_status = "Downloaded"
            try:
                local_models_map = model_mgr.get_local_models()
            except requests.RequestException:
                pass

        validation = model_mgr.validate_runtime(
            model_name,
            size_gb=candidate["size_gb"],
            params_b=candidate["params_b"]
        )

        if validation["passed"]:
            _, disk_target, _ = get_ollama_models_path()
            current_disk_free_gb = round(shutil.disk_usage(disk_target).free / 1024**3, 2)
            return {
                "success": True,
                "cancelled": False,
                "selected_model": model_name,
                "selected_params_b": candidate["params_b"],
                "metadata_verified": candidate["metadata_verified"],
                "size_source": candidate["size_source"],
                "selection_reason": candidate["selection_reason"],
                "expected_execution_mode": candidate["expected_execution_mode"],
                "actual_execution_mode": validation["actual_execution_mode"],
                "download_status": download_status,
                "runtime_validation": {
                    "passed": True,
                    "sample_output": validation["sample_output"]
                },
                "ollama_status": ollama_status,
                "hardware_report": {
                    "os": hardware["os"],
                    "distro": hardware["distro"],
                    "cpu_cores_physical": hardware["cpu_cores_physical"],
                    "cpu_cores_logical": hardware["cpu_cores_logical"],
                    "ram_total_gb": hardware["ram_total_gb"],
                    "ram_available_gb": hardware["ram_available_gb"],
                    "ollama_models_path": hardware["ollama_models_path"],
                    "ollama_models_path_source": hardware["ollama_models_path_source"],
                    "disk_free_gb": current_disk_free_gb,
                    "gpus": hardware["gpus"],
                    "vram_aggregation": hardware["vram_aggregation"],
                    "effective_vram_total_gb": hardware["effective_vram_total_gb"],
                    "effective_vram_free_gb": hardware["effective_vram_free_gb"],
                },
                "local_models": list(local_models_map.keys()),
                "failed_attempts": failed_attempts,
                "errors": errors_log
            }

        err_msg = (
            f"Download completed or model local, but runtime validation failed for {model_name} "
            f"[{validation['failure_category']}]: {validation['error']}"
        )
        print(f"  [!] {err_msg}")
        errors_log.append(err_msg)

        deleted = False
        delete_error = None
        if _should_delete_on_validation_fail(cleanup_policy, download_status):
            deleted, delete_error = model_mgr.delete_local_model(model_name)
            if deleted:
                local_models_map.pop(model_name, None)
            else:
                del_err = f"Cleanup failed for {model_name}: {delete_error}"
                errors_log.append(del_err)

        failed_attempts.append({
            "model": model_name,
            "stage": "download_completed_validation_failed",
            "failure_category": validation["failure_category"],
            "expected_mode": candidate["expected_execution_mode"],
            "reason": validation["error"],
            "deleted": deleted,
            "delete_error": delete_error
        })

    return {
        "success": False,
        "cancelled": False,
        "error": "All candidate models from the provided list failed download or runtime validation.",
        "ollama_status": ollama_status,
        "hardware_report": hardware,
        "local_models": list(local_models_map.keys()),
        "failed_attempts": failed_attempts,
        "errors": errors_log
    }


if __name__ == "__main__":
    stop_flag = threading.Event()
    # مرر أي لستة موديلات بالبراميتر الخاص بها هنا
    target_models = ["llama3.2:3b", "gemma3:4b", "mistral:7b"]
    result = prepare_model(
        models=target_models,
        cleanup_policy="on_validation_fail_downloaded",
        auto_install_ollama=True,
        auto_start_ollama=True,
        interactive_confirm=False,
        cancel_event=stop_flag
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))