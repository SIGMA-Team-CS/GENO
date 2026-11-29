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
        SRC_ROOT / "gui" / "icons" / "logo.png",
        Path("/app/share/icons/hicolor/256x256/apps") / f"{APP_ID}.png",
        Path("/usr/share/icons/hicolor/256x256/apps") / f"{APP_ID}.png",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return SRC_ROOT / "gui" / "icons" / "logo.png"


def ensure_desktop_entry(app_python: Optional[str] = None) -> Optional[Path]:
    """Install/update user `.desktop` entry & hicolor icon so Ubuntu/GNOME Dock shows GENO's logo.

    On GNOME Shell Wayland, the Dock matches running XWayland windows by
    `StartupWMClass` against `~/.local/share/applications/*.desktop`; without a
    matching `.desktop` file, GNOME displays a generic gear icon instead of the
    app logo. Inside Flatpak, the host already installs the packaged desktop file.
    """
    if sys.platform != "linux" or Path("/.flatpak-info").exists():
        return None
    # If installed system-wide via .deb, the system .desktop entry & hicolor icon already exist.
    if Path(f"/usr/share/applications/{APP_ID}.desktop").is_file() and str(PROJECT_ROOT).startswith("/opt/"):
        return Path(f"/usr/share/applications/{APP_ID}.desktop")

    try:
        xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))
        apps_dir = xdg_data / "applications"
        icons_dir = xdg_data / "icons" / "hicolor" / "256x256" / "apps"
        apps_dir.mkdir(parents=True, exist_ok=True)
        icons_dir.mkdir(parents=True, exist_ok=True)

        src_icon = get_app_icon_path()
        installed_icon = icons_dir / f"{APP_ID}.png"
        icon_value = str(src_icon)
        if src_icon.is_file():
            if not installed_icon.is_file() or installed_icon.stat().st_size != src_icon.stat().st_size:
                shutil.copy2(src_icon, installed_icon)
            icon_value = str(installed_icon)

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
        )

        desktop_path = apps_dir / f"{APP_ID}.desktop"
        changed = True
        if desktop_path.is_file():
            try:
                if desktop_path.read_text(encoding="utf-8") == desktop_content:
                    changed = False
            except OSError:
                pass

        if changed:
            desktop_path.write_text(desktop_content, encoding="utf-8")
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

        return desktop_path
    except OSError:
        return None


def apply_launch_at_startup(enabled: bool, app_python: Optional[str] = None) -> dict[str, object]:
    """Enable or disable automatic startup of GENO Background Service on Linux boot/login.

    Configures both:
      1. XDG Autostart (`~/.config/autostart/io.github.sigma_team_cs.Geno.desktop`)
      2. systemd user service (`~/.config/systemd/user/geno-daemon.service`) + optional linger
         so the daemon can start automatically on boot even before desktop login.
    """
    result: dict[str, object] = {
        "enabled": bool(enabled),
        "autostart_ok": False,
        "systemd_ok": False,
        "linger_ok": False,
    }
    if sys.platform != "linux" or Path("/.flatpak-info").exists():
        return result

    py_exec = app_python or sys.executable
    main_script = PROJECT_ROOT / "main.py"
    if main_script.is_file():
        exec_cmd = f'"{py_exec}" "{main_script}" --daemon'
    else:
        exec_cmd = "geno-daemon"

    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    autostart_dir = xdg_cfg / "autostart"
    autostart_path = autostart_dir / f"{APP_ID}.desktop"
    systemd_dir = xdg_cfg / "systemd" / "user"
    service_path = systemd_dir / "geno-daemon.service"

    # 1. XDG Autostart entry
    try:
        if enabled:
            autostart_dir.mkdir(parents=True, exist_ok=True)
            icon_val = str(get_app_icon_path())
            autostart_content = (
                "[Desktop Entry]\n"
                "Type=Application\n"
                "Name=GENO Background Service\n"
                "Comment=Start GENO voice & AI background daemon automatically\n"
                f"Exec={exec_cmd}\n"
                f"Icon={icon_val}\n"
                "Terminal=false\n"
                "X-GNOME-Autostart-enabled=true\n"
                "NoDisplay=true\n"
            )
            autostart_path.write_text(autostart_content, encoding="utf-8")
        else:
            if autostart_path.exists():
                autostart_path.unlink()
        result["autostart_ok"] = True
    except OSError:
        pass

    # 2. systemd --user service (+ linger so it boots with the device)
    try:
        if enabled:
            systemd_dir.mkdir(parents=True, exist_ok=True)
            service_content = (
                "[Unit]\n"
                "Description=GENO Background Voice & AI Agent Service\n"
                "After=network-online.target sound.target\n\n"
                "[Service]\n"
                "Type=simple\n"
                f"WorkingDirectory={PROJECT_ROOT}\n"
                f"ExecStart={exec_cmd}\n"
                "Restart=on-failure\n"
                "RestartSec=3\n\n"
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
            result["systemd_ok"] = r.returncode == 0
            # Enable user linger so systemd --user starts at boot before login
            user_name = os.environ.get("USER") or ""
            if user_name:
                rl = subprocess.run(
                    ["loginctl", "enable-linger", user_name],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                    check=False,
                )
                result["linger_ok"] = rl.returncode == 0
        else:
            subprocess.run(
                ["systemctl", "--user", "disable", "geno-daemon.service"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
                check=False,
            )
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
