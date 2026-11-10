import os
import time
import shutil
import psutil
import subprocess
from dogtail.tree import root

class App_Control:

    # Description: Detects dynamically if an application is built on Electron/Chromium
    # Inputs: app_name (str)
    # Outputs: boolean (True if it is an Electron app, False otherwise)
    @staticmethod
    def _is_electron_app(app_name: str) -> bool:
        app_name_lower = app_name.lower()
        
        # 1. Dynamic process check (if the app is currently running)
        # Electron apps always use these specific Chromium flags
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
                
        # 2. Dynamic file check (if the app is closed)
        exec_path = shutil.which(app_name_lower)
        if exec_path:
            try:
                # Follow the real path (in case it is a symlink)
                real_path = os.path.realpath(exec_path)
                base_dir = os.path.dirname(real_path)
                
                # Search for Electron file footprints in the app directory
                electron_footprints = ['v8_context_snapshot.bin', 'icudtl.dat', 'chrome-sandbox']
                for file_name in electron_footprints:
                    if os.path.exists(os.path.join(base_dir, file_name)):
                        return True
                        
                # Check for the famous resources/app.asar folder in Electron apps
                if os.path.exists(os.path.join(base_dir, 'resources', 'app.asar')):
                    return True

                # Read the first part of the executable (if it's a script) to look for electron keywords
                with open(real_path, 'r', errors='ignore') as f:
                    content = f.read(4096).lower()
                    if 'electron' in content or 'chromium' in content:
                        return True
            except Exception:
                pass

        return False

    # Description: This tool determines if an app supports AT-SPI2, Playwright, or both
    # Inputs: app_name (str)
    # Outputs: String containing message to AI Agent
    @staticmethod
    def analyze_app_support(app_name: str) -> str:
        app_name_lower = app_name.lower()
        
        # Variables to store support status
        supports_atspi = False
        detected_atspi_name = ""
        supports_playwright = False
        
        # 1. Check if app supports AT-SPI2 initially
        try:
            atspi_apps = [app.name.lower() for app in root.applications()]
            for atspi_name in atspi_apps:
                if app_name_lower in atspi_name or atspi_name in app_name_lower:
                    supports_atspi = True
                    detected_atspi_name = atspi_name
                    break 
        except Exception as e:
            print(f"DEBUG - AT-SPI2 Error: {e}")

        # 2. Check if app supports Playwright initially
        try:
            for proc in psutil.process_iter(['name', 'cmdline']):
                cmdline = proc.info.get('cmdline')
                name = proc.info.get('name', '').lower()
                
                if cmdline:
                    cmd_str = ' '.join(cmdline).lower()
                    if app_name_lower in name or app_name_lower in cmd_str:
                        if '--remote-debugging-port' in cmd_str:
                            supports_playwright = True
                            break 
        except Exception:
            pass 

        # 3. Auto-Relaunch logic using dynamic detection
        if not supports_playwright and App_Control._is_electron_app(app_name_lower):
            print(f"DEBUG - Dynamically detected '{app_name}' as an Electron app. Auto-launching/relaunching...")
            App_Control.ensure_debugging_port(app_name_lower)
            supports_playwright = True # Now it supports playwright
            
            # Re-check AT-SPI2 quickly just in case the app was fully closed before the relaunch
            try:
                atspi_apps = [app.name.lower() for app in root.applications()]
                for atspi_name in atspi_apps:
                    if app_name_lower in atspi_name or atspi_name in app_name_lower:
                        supports_atspi = True
                        detected_atspi_name = atspi_name
                        break
            except Exception:
                pass

        # 4. Determine the final response for the AI Agent based on the flags
        if supports_atspi and supports_playwright:
            return (
                f"Target '{app_name}' supports BOTH AT-SPI2 (detected as '{detected_atspi_name}') and Playwright.\n"
                f"-> Use 'web_app_controller' (Playwright) for precise control over internal web/DOM elements.\n"
                f"-> Use 'linux_app_controller' (AT-SPI2) for native OS window controls (minimize, maximize, native menus)."
            )
            
        elif supports_atspi:
            return f"Target '{app_name}' (detected as '{detected_atspi_name}') supports AT-SPI2 ONLY. Use the 'linux_app_controller' tool."
            
        elif supports_playwright:
            return f"Target '{app_name}' supports Playwright ONLY. Use the 'web_app_controller' tool."
            
        else:
            return (
                f"Target '{app_name}' is not accessible. It either doesn't support AT-SPI2/Playwright, "
                f"or it's an Electron app that wasn't launched with '--remote-debugging-port=9222', "
                f"or the app is simply not running."
            )

    # Description: Relaunch an Electron app with remote-debugging-port if it's not enabled
    # Inputs: app_name_lower (str), port (int)
    # Outputs: String containing the status message
    @staticmethod
    def ensure_debugging_port(app_name_lower: str, port: int = 9222) -> str:
        # Check dynamically first
        if not App_Control._is_electron_app(app_name_lower):
            return f"Note: '{app_name_lower}' does not appear to be an Electron/Chromium app. Skipping auto-relaunch."

        process_to_kill = None
        needs_relaunch = False
        is_running = False

        # Find the app in running processes
        for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
            try:
                cmdline = proc.info.get('cmdline')
                name = proc.info.get('name', '').lower()
                
                if cmdline:
                    cmd_str = ' '.join(cmdline).lower()
                    if app_name_lower in name or app_name_lower in cmd_str:
                        is_running = True
                        if f'--remote-debugging-port' not in cmd_str:
                            process_to_kill = proc
                            needs_relaunch = True
                            break
                        else:
                            return f"App '{app_name_lower}' is already running with remote debugging enabled."
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        # If it's running but without the port, kill and relaunch
        if is_running and needs_relaunch and process_to_kill:
            process_to_kill.terminate()
            process_to_kill.wait(timeout=3) # Wait for it to close
            
            # Relaunch with the flag
            subprocess.Popen([app_name_lower, f'--remote-debugging-port={port}'])
            time.sleep(3) # Wait a bit longer for Electron apps to fully start
            return f"Successfully restarted '{app_name_lower}' with '--remote-debugging-port={port}'."
            
        # If the app was not running at all
        elif not is_running:
            # Just launch it
            subprocess.Popen([app_name_lower, f'--remote-debugging-port={port}'])
            time.sleep(3) # Wait for it to start
            return f"Launched '{app_name_lower}' from scratch with '--remote-debugging-port={port}'."

if __name__=="__main__":
    app_control = App_Control()
    
    # Test VS Code
    print("Testing VS Code:")
    print(app_control.analyze_app_support("code"))