"""XDG- and Flatpak-safe path helpers for GENO.

Inside Flatpak, `/app` is mounted read-only while `XDG_DATA_HOME`,
`XDG_CONFIG_HOME`, `XDG_CACHE_HOME`, and `XDG_RUNTIME_DIR` point to writable
per-app directories. Outside Flatpak, these fall back to standard Linux XDG
directories under `~/.local/share/geno`, `~/.config/geno`, `~/.cache/geno`,
and `/tmp/geno-<uid>`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

APP_ID: str = "io.github.sigma_team_cs.Geno"
APP_NAME: str = "geno"

SRC_ROOT: Path = Path(__file__).resolve().parent


def _detect_project_root() -> Path:
    candidate = SRC_ROOT.parent
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


PROJECT_ROOT: Path = _detect_project_root()


def get_data_dir(*, create: bool = False) -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    path = base / APP_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_config_dir(*, create: bool = False) -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    path = base / APP_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_cache_dir(*, create: bool = False) -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    path = base / APP_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_runtime_dir(*, create: bool = False) -> Path:
    """Writable runtime dir for the background daemon Unix socket & PID lockfile."""
    xdg_rt = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if xdg_rt:
        path = Path(xdg_rt) / APP_NAME
    else:
        uid = getattr(os, "getuid", lambda: 0)()
        path = Path("/tmp") / f"{APP_NAME}-{uid}"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def get_ipc_socket_path() -> Path:
    return get_runtime_dir(create=True) / "daemon.sock"


def get_daemon_pid_path() -> Path:
    return get_runtime_dir(create=True) / "daemon.pid"


def get_asset_path(relative: str) -> Path:
    """Resolve a read-only packaged asset (e.g. ``'sounds/listening.mp3'``)."""
    rel = relative.lstrip("/")
    pkg_candidate = SRC_ROOT / "assets" / rel
    if pkg_candidate.exists():
        return pkg_candidate

    legacy_public = PROJECT_ROOT / "public" / Path(rel).name
    if legacy_public.exists():
        return legacy_public

    return pkg_candidate


def get_app_icon_path() -> Path:
    """Resolve the GENO application icon PNG across dev, installed, and Flatpak layouts."""
    candidates = [
        PROJECT_ROOT / "data" / "icons" / "hicolor" / "256x256" / "apps" / f"{APP_ID}.png",
        SRC_ROOT / "assets" / "icons" / "logo.png",
        Path("/app/share/icons/hicolor/256x256/apps") / f"{APP_ID}.png",
        Path("/usr/share/icons/hicolor/256x256/apps") / f"{APP_ID}.png",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return SRC_ROOT / "assets" / "icons" / "logo.png"


def _install_resized_icon(src_icon: Path, dest_icon: Path, size: int = 256) -> bool:
    """Copy `src_icon` to `dest_icon` resized to exact `size x size` RGBA PNG for GNOME hicolor."""
    if not src_icon.is_file():
        return False
    try:
        dest_icon.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        with Image.open(src_icon) as img:
            rgba = img.convert("RGBA")
            if rgba.size != (size, size):
                rgba = rgba.resize((size, size), getattr(Image, "Resampling", Image).LANCZOS)
            rgba.save(dest_icon, format="PNG")
        return True
    except Exception:
        try:
            shutil.copy2(src_icon, dest_icon)
            return True
        except OSError:
            return False


def ensure_desktop_entry(app_python: Optional[str] = None) -> Optional[Path]:
    """Install/update user `.desktop` entry & hicolor icon so Ubuntu/GNOME Dock shows GENO's logo.

    On GNOME Shell Wayland, the Dock matches running XWayland windows by
    `StartupWMClass` against `~/.local/share/applications/*.desktop` (which
    overrides `/usr/share/applications/*.desktop`!).
    """
    if sys.platform != "linux" or Path("/.flatpak-info").exists():
        return None

    xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
    apps_dir = xdg_data / "applications"
    user_desktop = apps_dir / f"{APP_ID}.desktop"
    sys_desktop = Path(f"/usr/share/applications/{APP_ID}.desktop")

    # If installed system-wide via .deb, remove any stale shadowing user .desktop file
    # (e.g. from an earlier dev/AppImage run on an unmounted external drive) so GNOME
    # ALWAYS uses the valid system desktop entry & hicolor icon after reboot!
    if sys_desktop.is_file() and str(PROJECT_ROOT).startswith("/opt/"):
        if user_desktop.is_file():
            try:
                user_desktop.unlink()
                subprocess.Popen(
                    ["update-desktop-database", str(apps_dir)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
            except OSError:
                pass
        return sys_desktop

    try:
        icons_root = xdg_data / "icons" / "hicolor"
        icons_dir = icons_root / "256x256" / "apps"
        apps_dir.mkdir(parents=True, exist_ok=True)
        icons_dir.mkdir(parents=True, exist_ok=True)

        src_icon = get_app_icon_path()
        installed_icon = icons_dir / f"{APP_ID}.png"
        icon_value = APP_ID
        icon_updated = False
        if src_icon.is_file():
            if not installed_icon.is_file():
                icon_updated = _install_resized_icon(src_icon, installed_icon, 256)
            else:
                # Re-export if a legacy 500x500 PNG was placed inside 256x256/apps
                try:
                    from PIL import Image
                    with Image.open(installed_icon) as existing:
                        if existing.size != (256, 256):
                            icon_updated = _install_resized_icon(src_icon, installed_icon, 256)
                except Exception:
                    pass
            if installed_icon.is_file():
                icon_value = str(installed_icon)

        appimage_path = (os.environ.get("APPIMAGE") or "").strip()
        if appimage_path and Path(appimage_path).is_file():
            exec_cmd = f'"{appimage_path}"'
        else:
            py_exec = app_python or sys.executable
            main_script = PROJECT_ROOT / "main.py"
            if main_script.is_file():
                exec_cmd = f'"{py_exec}" "{main_script}"'
            else:
                exec_cmd = "geno"

        desktop_content = (
            "[Desktop Entry]\n"
            "Type=Application\n"
            "Name=GENO\n"
            "GenericName=AI Desktop Voice Assistant\n"
            "Comment=Bilingual (Arabic & English) AI desktop voice assistant for Linux\n"
            f"Exec={exec_cmd}\n"
            f"Icon={icon_value}\n"
            "Terminal=false\n"
            "Categories=Utility;Accessibility;AudioVideo;\n"
            "Keywords=AI;Voice;Assistant;Automation;Geno;\n"
            "StartupWMClass=Geno\n"
            "StartupNotify=true\n"
        )

        changed = True
        if user_desktop.is_file():
            try:
                if user_desktop.read_text(encoding="utf-8") == desktop_content:
                    changed = False
            except OSError:
                pass

        if changed:
            user_desktop.write_text(desktop_content, encoding="utf-8")
            try:
                subprocess.Popen(
                    ["update-desktop-database", str(apps_dir)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
            except OSError:
                pass
        if icon_updated:
            try:
                subprocess.Popen(
                    ["gtk-update-icon-cache", "-q", "-t", "-f", str(icons_root)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
            except OSError:
                pass

        return user_desktop
    except OSError:
        return None


def _is_user_linger_enabled(user_name: str) -> bool:
    if not user_name:
        return False
    try:
        proc = subprocess.run(
            ["loginctl", "show-user", user_name, "-p", "Linger", "--value"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return proc.returncode == 0 and proc.stdout.strip().lower() == "yes"
    except (OSError, subprocess.SubprocessError):
        return False


def is_launch_at_startup_enabled() -> bool:
    """Return True if GENO background service is enabled in systemd --user or XDG autostart."""
    if sys.platform != "linux":
        return False
    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    wants_link = xdg_cfg / "systemd" / "user" / "default.target.wants" / "geno-daemon.service"
    autostart_path = xdg_cfg / "autostart" / f"{APP_ID}.desktop"
    return wants_link.is_symlink() or wants_link.exists() or autostart_path.is_file()


def apply_launch_at_startup(enabled: bool, app_python: Optional[str] = None) -> dict[str, object]:
    """Enable or disable automatic startup of GENO Background Service + Tray ONLY at device boot.

    Never opens the full GUI window automatically on startup!
    Configures:
      1. XDG Autostart (`~/.config/autostart/io.github.sigma_team_cs.Geno.desktop`)
         executing ONLY `geno-daemon` / `--daemon` (starts daemon + tray on desktop login,
         or hands off live desktop env to an already-booted daemon).
      2. `systemd --user` service (`~/.config/systemd/user/geno-daemon.service`) +
         `loginctl enable-linger` so the daemon boots automatically with the PC
         BEFORE graphical sign-in and listens on GDM / Lock Screen.
    """
    result: dict[str, object] = {
        "enabled": bool(enabled),
        "autostart_ok": False,
        "systemd_ok": False,
        "linger_ok": False,
    }
    if sys.platform != "linux" or Path("/.flatpak-info").exists():
        return result

    appimage_path = (os.environ.get("APPIMAGE") or "").strip()
    is_deb_install = Path("/usr/bin/geno").is_file() and (
        str(PROJECT_ROOT).startswith("/opt/") or Path("/opt/geno/main.py").is_file()
    )
    if appimage_path and Path(appimage_path).is_file():
        gui_exec_cmd = f'"{appimage_path}"'
        daemon_exec_cmd = f'"{appimage_path}" --daemon'
    elif is_deb_install:
        gui_exec_cmd = "/usr/bin/geno"
        daemon_exec_cmd = "/usr/bin/geno-daemon"
    else:
        py_exec = app_python or sys.executable
        main_script = PROJECT_ROOT / "main.py"
        if main_script.is_file():
            gui_exec_cmd = f'"{py_exec}" "{main_script}"'
            daemon_exec_cmd = f'"{py_exec}" "{main_script}" --daemon'
        else:
            gui_exec_cmd = "geno"
            daemon_exec_cmd = "geno-daemon"

    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    autostart_dir = xdg_cfg / "autostart"
    autostart_path = autostart_dir / f"{APP_ID}.desktop"
    systemd_dir = xdg_cfg / "systemd" / "user"
    service_path = systemd_dir / "geno-daemon.service"

    # 1. XDG Autostart entry: starts ONLY the background daemon + top-bar tray icon on desktop login
    #    (NEVER auto-opens the GUI window!). If the daemon already booted pre-login via systemd --user,
    #    running `geno-daemon` forwards DISPLAY/WAYLAND_DISPLAY over IPC so the tray icon appears instantly.
    try:
        if enabled:
            autostart_dir.mkdir(parents=True, exist_ok=True)
            autostart_content = (
                "[Desktop Entry]\n"
                "Type=Application\n"
                "Name=GENO Background Service\n"
                "GenericName=AI Desktop Voice Assistant\n"
                "Comment=Start GENO background voice service and system tray icon at startup\n"
                f"Exec={daemon_exec_cmd}\n"
                f"Icon={APP_ID}\n"
                "Terminal=false\n"
                "Hidden=false\n"
                "StartupNotify=false\n"
                "X-GNOME-Autostart-enabled=true\n"
                "X-GNOME-Autostart-Delay=2\n"
            )
            autostart_path.write_text(autostart_content, encoding="utf-8")
            try:
                os.chmod(autostart_path, 0o644)
            except OSError:
                pass
        else:
            if autostart_path.exists():
                autostart_path.unlink()
        result["autostart_ok"] = True
    except OSError:
        pass

    # 2. systemd --user boot service (+ linger so background voice & reminders boot with the device)
    try:
        if enabled:
            systemd_dir.mkdir(parents=True, exist_ok=True)
            work_dir = "/opt/geno" if is_deb_install else str(PROJECT_ROOT)
            service_content = (
                "[Unit]\n"
                "Description=GENO Background Voice & AI Agent Service\n"
                "After=pipewire.service wireplumber.service pipewire-pulse.service pulseaudio.service\n"
                "Wants=pipewire.service wireplumber.service pipewire-pulse.service\n"
                "StartLimitIntervalSec=0\n\n"
                "[Service]\n"
                "Type=simple\n"
                f"WorkingDirectory={work_dir}\n"
                "Nice=10\n"
                "Environment=PYTHONUNBUFFERED=1\n"
                f"ExecStart={daemon_exec_cmd}\n"
                "Restart=on-failure\n"
                "RestartSec=4\n\n"
                "[Install]\n"
                "WantedBy=default.target\n"
            )
            service_path.write_text(service_content, encoding="utf-8")
            subprocess.run(
                ["systemctl", "--user", "daemon-reload"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
            r = subprocess.run(
                ["systemctl", "--user", "enable", "geno-daemon.service"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
            wants_dir = systemd_dir / "default.target.wants"
            wants_link = wants_dir / "geno-daemon.service"
            if not wants_link.exists():
                try:
                    wants_dir.mkdir(parents=True, exist_ok=True)
                    wants_link.symlink_to(service_path)
                except OSError:
                    pass
            result["systemd_ok"] = (r.returncode == 0) or wants_link.exists()
            # Enable user linger so `systemd --user` starts at device boot before desktop sign-in
            user_name = os.environ.get("USER") or ""
            if user_name:
                if _is_user_linger_enabled(user_name):
                    result["linger_ok"] = True
                else:
                    rl = subprocess.run(
                        ["loginctl", "enable-linger", user_name],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=4,
                        check=False,
                    )
                    result["linger_ok"] = (rl.returncode == 0) or _is_user_linger_enabled(user_name)
        else:
            # IMPORTANT: Never pass `--now` here! Disabling "Launch at startup" must only prevent
            # future boot auto-start and must NEVER kill the currently running daemon or close the GUI.
            subprocess.run(
                ["systemctl", "--user", "disable", "geno-daemon.service"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=4,
                check=False,
            )
            wants_link = systemd_dir / "default.target.wants" / "geno-daemon.service"
            if wants_link.is_symlink() or wants_link.exists():
                try:
                    wants_link.unlink()
                except OSError:
                    pass
            if service_path.exists():
                service_path.unlink()
            subprocess.run(
                ["systemctl", "--user", "daemon-reload"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
            result["systemd_ok"] = True
    except (OSError, subprocess.SubprocessError):
        pass

    return result


def resolve_model_path(model_ref: str | Path) -> Path:
    """Resolve a local Vosk/ONNX model path across dev, XDG, and Flatpak locations."""
    raw = Path(model_ref)
    if raw.exists():
        return raw

    parts = raw.parts
    rel = Path(*parts[1:]) if len(parts) > 1 and parts[0] == "models" else raw

    candidates: list[Path] = []
    env_dir = os.environ.get("GENO_MODELS_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser() / rel)

    candidates.extend(
        [
            get_data_dir() / "models" / rel,
            Path("/app/share/geno/models") / rel,
            PROJECT_ROOT / "models" / rel,
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return PROJECT_ROOT / "models" / rel
