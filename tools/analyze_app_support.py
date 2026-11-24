import os
import shutil
import psutil
import subprocess
import sys
import time

try:
    import gi  # noqa: F401
except ImportError:
    if "/usr/lib/python3/dist-packages" not in sys.path:
        sys.path.append("/usr/lib/python3/dist-packages")

from dogtail.tree import root

# Description: Detects dynamically if an application is built on Electron/Chromium
# Inputs: app_name (str)
# Outputs: boolean (True if it is an Electron app, False otherwise)
def _is_electron_app(app_name: str) -> bool:
    app_name_lower = app_name.lower()
    chromium_signatures = ['--type=renderer', '--type=zygote', '--enable-crashpad']
    
    for proc in psutil.process_iter(['name', 'cmdline']):
        try:
            name = proc.info.get('name', '').lower()
            cmdline = proc.info.get('cmdline') or []
            if app_name_lower in name or any(app_name_lower in cmd.lower() for cmd in cmdline):
                cmd_str = ' '.join(cmdline).lower()
                if any(sig in cmd_str for sig in chromium_signatures):
                    return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
            
    exec_path = shutil.which(app_name_lower)
    if exec_path:
        try:
            real_path = os.path.realpath(exec_path)
            base_dir = os.path.dirname(real_path)
            
            electron_footprints = ['v8_context_snapshot.bin', 'icudtl.dat', 'chrome-sandbox']
            for file_name in electron_footprints:
                if os.path.exists(os.path.join(base_dir, file_name)):
                    return True
                    
            if os.path.exists(os.path.join(base_dir, 'resources', 'app.asar')):
                return True

            with open(real_path, 'r', errors='ignore') as f:
                content = f.read(4096).lower()
                if 'electron' in content or 'chromium' in content:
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

    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmdline = proc.info.get('cmdline')
            name = proc.info.get('name', '').lower()
            if cmdline:
                cmd_str = ' '.join(cmdline).lower()
                if app_name_lower in name or app_name_lower in cmd_str:
                    is_running = True
                    processes_to_kill.append(proc)

                    if '--remote-debugging-port' in cmd_str:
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
        
        subprocess.Popen([app_name_lower, f'--remote-debugging-port={port}'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3)
        return "Restarted with port."
        
    elif not is_running:
        subprocess.Popen([app_name_lower, f'--remote-debugging-port={port}'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3)
        return "Launched with port."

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
    
    # 1. Check AT-SPI2
    try:
        atspi_apps = [app.name.lower() for app in root.applications()]
        for atspi_name in atspi_apps:
            if app_name_lower in atspi_name or atspi_name in app_name_lower:
                supports_atspi = True
                detected_atspi_name = atspi_name
                break 
    except Exception:
        pass

    # 2. Check Playwright AND OS Processes (Is it running at all?)
    try:
        for proc in psutil.process_iter(['name', 'cmdline']):
            cmdline = proc.info.get('cmdline')
            name = proc.info.get('name', '').lower()
            if cmdline:
                cmd_str = ' '.join(cmdline).lower()
                if app_name_lower in name or app_name_lower in cmd_str:
                    is_running_in_os = True 
                    if '--remote-debugging-port' in cmd_str:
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
        
    elif not is_electron and not supports_atspi and not is_running_in_os:
        exec_cmd = app_name_lower if shutil.which(app_name_lower) else f"gnome-{app_name_lower}"
        if shutil.which(exec_cmd):
            print(f"DEBUG - App '{app_name}' is closed. Launching for AT-SPI2 test...")
            try:
                launched_native_process = subprocess.Popen([exec_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(3)
                is_running_in_os = True
            except Exception:
                pass

    # Re-check AT-SPI2 after auto-launching
    if not supports_atspi and is_running_in_os:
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
        if not is_running_in_os:
            return f"Target '{app_name}' is not accessible. It either doesn't support AT-SPI2/Playwright, or it is not installed."
        else:
            return f"Target '{app_name}' is RUNNING, but it doesn't support Playwright and is not visible to AT-SPI2 (Accessibility might be disabled or unsupported)."

if __name__=="__main__":    
    print("Testing Calculator:")
    print(analyze_app_support("calculator"))