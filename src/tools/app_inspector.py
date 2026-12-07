from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Tuple

import psutil

_SNAP_GTK_ENV_VARS = (
    "GSETTINGS_SCHEMA_DIR",
    "GTK_PATH",
    "GTK_EXE_PREFIX",
    "GTK_IM_MODULE_FILE",
    "GDK_PIXBUF_MODULEDIR",
    "GDK_PIXBUF_MODULE_FILE",
)


def _prepare_atspi_environment() -> None:
    """Ensure system PyGObject (`gi`) is discoverable and sanitize Snap GTK/GSettings variables."""
    for var in _SNAP_GTK_ENV_VARS:
        if "/snap/" in os.environ.get(var, ""):
            os.environ.pop(var, None)
    if "XDG_DATA_DIRS_VSCODE_SNAP_ORIG" in os.environ:
        os.environ["XDG_DATA_DIRS"] = os.environ["XDG_DATA_DIRS_VSCODE_SNAP_ORIG"]

    try:
        import gi  # noqa: F401
    except ImportError:
        if "/usr/lib/python3/dist-packages" not in sys.path:
            sys.path.append("/usr/lib/python3/dist-packages")


class _AtspiBridgeFallbackError(RuntimeError):
    """Raised when `dogtail` is installed (e.g. `.deb`/`AppImage`) but in-process `gi`/`pyatspi`
    cannot load in the bundled Python ABI — signals callers to use host `/usr/bin/python3` AT-SPI2 bridge.
    """


def _load_dogtail_root() -> Any:
    """Lazily load Dogtail's AT-SPI2 `root` object without auto-initializing `PonytailHelper` at import time."""
    _prepare_atspi_environment()
    try:
        import dogtail.ponytail_helper as _ph_mod  # type: ignore[import-untyped]
    except ImportError as exc:
        missing_mod = (getattr(exc, "name", None) or "").strip()
        if missing_mod == "dogtail" or missing_mod.startswith("dogtail.") or "No module named 'dogtail'" in str(exc):
            raise RuntimeError(
                "GUI automation requires optional dependency 'dogtail' (and system PyGObject / AT-SPI2). "
                "Install it with: pip install 'geno[gui]' (or pip install dogtail) and "
                "sudo apt install python3-pyatspi python3-gi"
            ) from exc
        raise _AtspiBridgeFallbackError(
            f"In-process PyGObject/AT-SPI2 unavailable ({exc}); use system Python AT-SPI2 bridge."
        ) from exc

    # Prevent Dogtail from eagerly instantiating PonytailHelper() (and sleeping/connecting to DBus)
    # when only `dogtail.tree.root` is imported.
    orig_init = _ph_mod.PonytailHelper.__init__
    if not getattr(_ph_mod.PonytailHelper, "_geno_lazy_patched", False):
        def _lazy_init(self: Any) -> None:
            return None

        _ph_mod.PonytailHelper.__init__ = _lazy_init
        _ph_mod.PonytailHelper._geno_orig_init = orig_init
        _ph_mod.PonytailHelper._geno_lazy_patched = True

    try:
        from dogtail.tree import root  # type: ignore[import-untyped]
    except Exception as exc:
        raise _AtspiBridgeFallbackError(
            f"AT-SPI2 accessibility tree is unavailable in-process ({exc}). "
            "Ensure an active desktop session and AT-SPI2 bus are running."
        ) from exc
    return root


def _load_dogtail_rawinput() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    """Lazily load Dogtail's `key_combo` and `type_text`, initializing `PonytailHelper` on Wayland when needed."""
    _load_dogtail_root()
    import dogtail.ponytail_helper as _ph_mod  # type: ignore[import-untyped]

    helper = getattr(_ph_mod, "ponytail_helper", None)
    orig_init = getattr(_ph_mod.PonytailHelper, "_geno_orig_init", None)
    if (
        helper is not None
        and orig_init is not None
        and not getattr(helper, "_already_initiated", False)
    ):
        orig_init(helper)

    from dogtail.rawinput import key_combo, type_text  # type: ignore[import-untyped]

    return key_combo, type_text


# Description: Detects dynamically if an application is built on Electron/Chromium
# Inputs: app_name (str)
# Outputs: boolean (True if it is an Electron app, False otherwise)
def _is_electron_app(app_name: str) -> bool:
    app_name_lower = app_name.lower()
    chromium_signatures = ["--type=renderer", "--type=zygote", "--enable-crashpad"]

    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = proc.info.get("cmdline") or []
            if app_name_lower in name or any(app_name_lower in cmd.lower() for cmd in cmdline):
                cmd_str = " ".join(cmdline).lower()
                if any(sig in cmd_str for sig in chromium_signatures):
                    return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    exec_path = shutil.which(app_name_lower)
    if exec_path:
        try:
            real_path = os.path.realpath(exec_path)
            base_dir = os.path.dirname(real_path)

            electron_footprints = ["v8_context_snapshot.bin", "icudtl.dat", "chrome-sandbox"]
            for file_name in electron_footprints:
                if os.path.exists(os.path.join(base_dir, file_name)):
                    return True

            if os.path.exists(os.path.join(base_dir, "resources", "app.asar")):
                return True

            with open(real_path, "r", errors="ignore") as f:
                content = f.read(4096).lower()
                if "electron" in content or "chromium" in content:
                    return True
        except Exception:
            pass

    return False


# Description: Relaunch an Electron app with remote-debugging-port if it's not enabled
# Inputs: app_name_lower (str), port (int)
# Outputs: String containing the status message
def _ensure_debugging_port(app_name_lower: str, port: int = 9222) -> str:
    if not _is_electron_app(app_name_lower):
        return f"Note: '{app_name_lower}' is not Electron. Skipping."

    processes_to_kill = []
    is_running = False
    has_port = False

    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline")
            name = (proc.info.get("name") or "").lower()
            if cmdline:
                cmd_str = " ".join(cmdline).lower()
                if app_name_lower in name or app_name_lower in cmd_str:
                    is_running = True
                    processes_to_kill.append(proc)

                    if "--remote-debugging-port" in cmd_str:
                        has_port = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if has_port:
        return "App is already running with port."

    if is_running and not has_port:
        for p in processes_to_kill:
            try:
                p.terminate()
            except Exception:
                pass
        psutil.wait_procs(processes_to_kill, timeout=3)

        subprocess.Popen(
            [app_name_lower, f"--remote-debugging-port={port}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(3)
        return "Restarted with port."

    elif not is_running:
        subprocess.Popen(
            [app_name_lower, f"--remote-debugging-port={port}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(3)
        return "Launched with port."

    return "App is ready."


# Description: This tool determines if an app supports AT-SPI2, Playwright, or both
# Inputs: app_name (str)
# Outputs: String containing message to AI Agent
def analyze_app_support(app_name: str) -> str:
    app_name_lower = app_name.lower()

    supports_atspi = False
    detected_atspi_name = ""
    supports_playwright = False
    is_running_in_os = False
    launched_native_process = None
    atspi_unavailable_reason = ""

    # 1. Check AT-SPI2 (lazily loads dogtail only when analyze_app_support is called;
    #    falls back to host `/usr/bin/python3` AT-SPI2 bridge inside `.deb`/`AppImage`!)
    root = None
    try:
        root = _load_dogtail_root()
        atspi_apps = [app.name.lower() for app in root.applications()]
        for atspi_name in atspi_apps:
            if app_name_lower in atspi_name or atspi_name in app_name_lower:
                supports_atspi = True
                detected_atspi_name = atspi_name
                break
    except _AtspiBridgeFallbackError as exc:
        try:
            try:
                from .atspi_bridge import call_system_atspi, _fuzzy_name_score
            except ImportError:
                from atspi_bridge import call_system_atspi, _fuzzy_name_score  # type: ignore[no-redef]
            br = call_system_atspi({"op": "list_apps"}, timeout=6.0)
            if br.get("ok"):
                for entry in br.get("apps") or []:
                    aname = str(entry.get("name") or "").strip()
                    if aname and _fuzzy_name_score(app_name_lower, aname) >= 0.72:
                        supports_atspi = True
                        detected_atspi_name = aname
                        break
            else:
                atspi_unavailable_reason = str(br.get("error") or exc)
        except Exception:
            atspi_unavailable_reason = str(exc)
    except RuntimeError as exc:
        atspi_unavailable_reason = str(exc)
    except Exception:
        pass

    # 2. Check Playwright AND OS Processes (Is it running at all?)
    try:
        for proc in psutil.process_iter(["name", "cmdline"]):
            cmdline = proc.info.get("cmdline")
            name = (proc.info.get("name") or "").lower()
            if cmdline:
                cmd_str = " ".join(cmdline).lower()
                if app_name_lower in name or app_name_lower in cmd_str:
                    is_running_in_os = True
                    if "--remote-debugging-port" in cmd_str:
                        supports_playwright = True
    except Exception:
        pass

    # 3. Auto-Launch Logic
    is_electron = _is_electron_app(app_name_lower)

    if is_electron and not supports_playwright:
        print(f"DEBUG - Auto-launching '{app_name}' (Electron) to enable Playwright port...")
        _ensure_debugging_port(app_name_lower)
        supports_playwright = True
        is_running_in_os = True

    elif not is_electron and not supports_atspi and not is_running_in_os and root is not None:
        exec_cmd = app_name_lower if shutil.which(app_name_lower) else f"gnome-{app_name_lower}"
        if shutil.which(exec_cmd):
            print(f"DEBUG - App '{app_name}' is closed. Launching for AT-SPI2 test...")
            try:
                launched_native_process = subprocess.Popen(
                    [exec_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
                time.sleep(3)
                is_running_in_os = True
            except Exception:
                pass

    # Re-check AT-SPI2 after auto-launching
    if not supports_atspi and is_running_in_os and root is not None:
        try:
            atspi_apps = [app.name.lower() for app in root.applications()]
            for atspi_name in atspi_apps:
                if app_name_lower in atspi_name or atspi_name in app_name_lower:
                    supports_atspi = True
                    detected_atspi_name = atspi_name
                    break
        except Exception:
            pass

    if launched_native_process and not supports_atspi:
        print(f"DEBUG - App '{app_name}' does not support AT-SPI2. Closing it to clean up...")
        try:
            launched_native_process.terminate()
            launched_native_process.wait(timeout=3)
        except Exception:
            pass
        is_running_in_os = False

    # 4. Final Response for the AI
    if supports_atspi and supports_playwright:
        return (
            f"Target '{app_name}' supports BOTH AT-SPI2 (detected as '{detected_atspi_name}') and Playwright.\n"
            f"-> Use 'web_app_controller' (Playwright) for precise control over internal web/DOM elements.\n"
            f"-> Use 'linux_app_controller' (AT-SPI2) for native OS window controls."
        )
    elif supports_atspi:
        return f"Target '{app_name}' (detected as '{detected_atspi_name}') supports AT-SPI2 ONLY. Use 'linux_app_controller'."
    elif supports_playwright:
        return f"Target '{app_name}' supports Playwright ONLY. Use 'web_app_controller'."
    else:
        if atspi_unavailable_reason:
            return f"Error: {atspi_unavailable_reason}"
        if not is_running_in_os:
            return f"Target '{app_name}' is not accessible. It either doesn't support AT-SPI2/Playwright, or it is not installed."
        else:
            return f"Target '{app_name}' is RUNNING, but it doesn't support Playwright and is not visible to AT-SPI2 (Accessibility might be disabled or unsupported)."


if __name__ == "__main__":
    print("Testing Calculator:")
    print(analyze_app_support("calculator"))
