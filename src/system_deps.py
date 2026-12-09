"""Cross-distro Linux system dependency checker & 1-click `pkexec` installer for GENO.

Works seamlessly across `.deb`, `AppImage`, and source installs on:
- Debian / Ubuntu / Linux Mint (`apt-get`)
- Fedora / RHEL (`dnf`)
- Arch / Manjaro (`pacman`)
- openSUSE (`zypper`)
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple


def has_internet_connection(timeout: float = 2.5) -> bool:
    """Fast stdlib TCP reachability probe (no HTTP overhead, never blocks >timeout)."""
    for host, port in (("1.1.1.1", 443), ("archive.ubuntu.com", 80), ("8.8.8.8", 53)):
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def is_bg_tools_install_running() -> bool:
    """Return True if `.deb` postinst background `geno-postinst-tools.service` is actively installing."""
    if not shutil.which("systemctl"):
        return False
    try:
        proc = subprocess.run(
            ["systemctl", "is-active", "--quiet", "geno-postinst-tools.service"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


@dataclass(frozen=True)
class SystemDepSpec:
    binary: str
    label: str
    feature: str
    apt_pkgs: Tuple[str, ...]
    dnf_pkgs: Tuple[str, ...]
    pacman_pkgs: Tuple[str, ...]
    zypper_pkgs: Tuple[str, ...]
    session_filter: str = ""  # "", "wayland", or "x11"
    check_kind: str = "binary"  # "binary" | "lib" | "tray"


_SPECS: Tuple[SystemDepSpec, ...] = (
    SystemDepSpec(
        binary="libportaudio.so.2",
        label="PortAudio",
        feature="Microphone & voice recording",
        apt_pkgs=("libportaudio2",),
        dnf_pkgs=("portaudio",),
        pacman_pkgs=("portaudio",),
        zypper_pkgs=("libportaudio2",),
        check_kind="lib",
    ),
    SystemDepSpec(
        binary="tray-indicator",
        label="System Tray",
        feature="Top-bar tray icon & quick menu",
        apt_pkgs=("python3-gi", "gir1.2-gtk-3.0", "gir1.2-ayatanaappindicator3-0.1"),
        dnf_pkgs=("python3-gobject", "gtk3", "libayatana-appindicator-gtk3"),
        pacman_pkgs=("python-gobject", "gtk3", "libayatana-appindicator"),
        zypper_pkgs=("python3-gobject", "typelib-1_0-Gtk-3_0", "typelib-1_0-AyatanaAppIndicator3-0_1"),
        check_kind="tray",
    ),
    SystemDepSpec(
        binary="atspi-gui",
        label="Desktop Automation (AT-SPI2)",
        feature="Control native Linux app UI elements & menus",
        apt_pkgs=("python3-pyatspi", "python3-gi"),
        dnf_pkgs=("python3-pyatspi", "python3-gobject"),
        pacman_pkgs=("python-atspi", "python-gobject"),
        zypper_pkgs=("python3-atspi", "python3-gobject"),
        check_kind="atspi",
    ),
    SystemDepSpec(
        binary="tesseract",
        label="Tesseract OCR",
        feature="Visual screen reading (AR/EN)",
        apt_pkgs=("tesseract-ocr", "tesseract-ocr-ara"),
        dnf_pkgs=("tesseract", "tesseract-langpack-ara"),
        pacman_pkgs=("tesseract", "tesseract-data-ara", "tesseract-data-eng"),
        zypper_pkgs=("tesseract-ocr", "tesseract-ocr-traineddata-arabic"),
    ),
    SystemDepSpec(
        binary="wl-copy",
        label="wl-clipboard",
        feature="Arabic/Unicode typing on Wayland",
        apt_pkgs=("wl-clipboard",),
        dnf_pkgs=("wl-clipboard",),
        pacman_pkgs=("wl-clipboard",),
        zypper_pkgs=("wl-clipboard",),
        session_filter="wayland",
    ),
    SystemDepSpec(
        binary="gst-launch-1.0",
        label="PipeWire ScreenCast (GStreamer)",
        feature="Silent Wayland screenshots via one-time portal permission",
        apt_pkgs=("gstreamer1.0-tools", "gstreamer1.0-pipewire", "gstreamer1.0-plugins-good"),
        dnf_pkgs=("gstreamer1", "pipewire-gstreamer", "gstreamer1-plugins-good"),
        pacman_pkgs=("gstreamer", "gst-plugin-pipewire", "gst-plugins-good"),
        zypper_pkgs=("gstreamer-utils", "pipewire-gstreamer", "gstreamer-plugins-good"),
        session_filter="wayland",
    ),
    SystemDepSpec(
        binary="xclip",
        label="xclip",
        feature="Arabic/Unicode typing on X11",
        apt_pkgs=("xclip",),
        dnf_pkgs=("xclip",),
        pacman_pkgs=("xclip",),
        zypper_pkgs=("xclip",),
        session_filter="x11",
    ),
    SystemDepSpec(
        binary="playerctl",
        label="playerctl",
        feature="Media playback control",
        apt_pkgs=("playerctl",),
        dnf_pkgs=("playerctl",),
        pacman_pkgs=("playerctl",),
        zypper_pkgs=("playerctl",),
    ),
    SystemDepSpec(
        binary="brightnessctl",
        label="brightnessctl",
        feature="Screen brightness control",
        apt_pkgs=("brightnessctl",),
        dnf_pkgs=("brightnessctl",),
        pacman_pkgs=("brightnessctl",),
        zypper_pkgs=("brightnessctl",),
    ),
    SystemDepSpec(
        binary="notify-send",
        label="libnotify",
        feature="Desktop reminder notifications",
        apt_pkgs=("libnotify-bin",),
        dnf_pkgs=("libnotify",),
        pacman_pkgs=("libnotify",),
        zypper_pkgs=("libnotify-tools",),
    ),
    SystemDepSpec(
        binary="gnome-screenshot",
        label="gnome-screenshot",
        feature="Screenshot fallback",
        apt_pkgs=("gnome-screenshot",),
        dnf_pkgs=("gnome-screenshot",),
        pacman_pkgs=("gnome-screenshot",),
        zypper_pkgs=("gnome-screenshot",),
    ),
    SystemDepSpec(
        binary="ydotool",
        label="Voice Lock Login",
        feature="Lock-screen voice password login service",
        apt_pkgs=("ydotool",),
        dnf_pkgs=("ydotool",),
        pacman_pkgs=("ydotool",),
        zypper_pkgs=("ydotool",),
        check_kind="login_helper",
    ),
)


def _session_type() -> str:
    st = (os.environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    if st in ("wayland", "x11"):
        return st
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return ""


def detect_package_manager() -> str:
    if shutil.which("apt-get"):
        return "apt"
    if shutil.which("dnf"):
        return "dnf"
    if shutil.which("pacman"):
        return "pacman"
    if shutil.which("zypper"):
        return "zypper"
    return ""


def _pkgs_for_pm(spec: SystemDepSpec, pm: str) -> Tuple[str, ...]:
    if pm == "apt":
        return spec.apt_pkgs
    if pm == "dnf":
        return spec.dnf_pkgs
    if pm == "pacman":
        return spec.pacman_pkgs
    if pm == "zypper":
        return spec.zypper_pkgs
    return spec.apt_pkgs


def _has_host_shared_lib(soname: str) -> bool:
    """Check whether a shared library (e.g. `libportaudio.so.2`) is installed on the host."""
    search_dirs = (
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
        "/lib/x86_64-linux-gnu",
        "/usr/local/lib",
    )
    for d in search_dirs:
        if os.path.isfile(os.path.join(d, soname)):
            return True
    try:
        out = subprocess.run(
            ["/sbin/ldconfig", "-p"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if out.returncode == 0 and soname in (out.stdout or ""):
            return True
    except Exception:
        pass
    return False


def _has_tray_bindings() -> bool:
    """Check whether system Python has PyGObject Gtk 3.0 + (Ayatana)AppIndicator3."""
    # Fast zero-subprocess filesystem check (prevents false negatives from slow startup timeouts)
    gi_present = any(
        os.path.isdir(p)
        for p in (
            "/usr/lib/python3/dist-packages/gi",
            "/usr/lib/python3/site-packages/gi",
        )
    )
    if gi_present:
        typelib_dirs = (
            "/usr/lib/x86_64-linux-gnu/girepository-1.0",
            "/usr/lib/aarch64-linux-gnu/girepository-1.0",
            "/usr/lib64/girepository-1.0",
            "/usr/lib/girepository-1.0",
        )
        has_gtk = any(os.path.isfile(os.path.join(d, "Gtk-3.0.typelib")) for d in typelib_dirs)
        has_ind = any(
            os.path.isfile(os.path.join(d, tl))
            for d in typelib_dirs
            for tl in ("AyatanaAppIndicator3-0.1.typelib", "AppIndicator3-0.1.typelib")
        )
        if has_gtk and has_ind:
            return True

    py_bin = "/usr/bin/python3" if os.path.isfile("/usr/bin/python3") else sys.executable
    env = os.environ.copy()
    if py_bin == "/usr/bin/python3":
        for k in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "TCL_LIBRARY", "TK_LIBRARY", "VIRTUAL_ENV"):
            env.pop(k, None)
    probe = (
        "import gi; gi.require_version('Gtk','3.0'); "
        "from gi.repository import Gtk; "
        "\ntry:\n"
        " gi.require_version('AyatanaAppIndicator3','0.1'); "
        " from gi.repository import AyatanaAppIndicator3\n"
        "except ValueError:\n"
        " gi.require_version('AppIndicator3','0.1'); "
        " from gi.repository import AppIndicator3\n"
    )
    try:
        proc = subprocess.run(
            [py_bin, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            timeout=6.0,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _has_atspi_bindings() -> bool:
    """Check whether host system Python has `pyatspi` + `gi` for AT-SPI2 desktop automation."""
    has_pyatspi_dir = any(
        os.path.isdir(p)
        for p in (
            "/usr/lib/python3/dist-packages/pyatspi",
            "/usr/lib/python3/site-packages/pyatspi",
        )
    )
    has_gi_dir = any(
        os.path.isdir(p)
        for p in (
            "/usr/lib/python3/dist-packages/gi",
            "/usr/lib/python3/site-packages/gi",
        )
    )
    if has_pyatspi_dir and has_gi_dir:
        return True
    py_bin = "/usr/bin/python3" if os.path.isfile("/usr/bin/python3") else sys.executable
    env = os.environ.copy()
    if py_bin == "/usr/bin/python3":
        for k in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "TCL_LIBRARY", "TK_LIBRARY", "VIRTUAL_ENV"):
            env.pop(k, None)
    try:
        proc = subprocess.run(
            [py_bin, "-c", "import gi, pyatspi"],
            env=env,
            capture_output=True,
            text=True,
            timeout=5.0,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _has_login_helper_ready() -> bool:
    """Check whether `geno-login-helper.service` (uinput/ydotool), its live socket, and linger are configured."""
    sock_ok = os.path.exists("/run/geno-login-helper.sock")
    unit_ok = (
        os.path.isfile("/etc/systemd/system/geno-login-helper.service")
        or os.path.isfile("/usr/lib/systemd/system/geno-login-helper.service")
    )
    has_backend = os.path.exists("/dev/uinput") or bool(shutil.which("ydotool"))
    if not (has_backend and (sock_ok or unit_ok)):
        return False
    try:
        import pwd

        uid = getattr(os, "getuid", lambda: 1000)()
        if uid > 0 and os.path.isdir("/var/lib/systemd/linger"):
            user = pwd.getpwuid(uid).pw_name
            if not os.path.exists(f"/var/lib/systemd/linger/{user}"):
                return False
    except Exception:
        pass
    return True


def _build_login_helper_setup_shell_cmd() -> str:
    """Build a root shell snippet that enables pre-login boot + `geno-login-helper.service`."""
    import pwd

    try:
        from paths import SRC_ROOT

        script_path = str((SRC_ROOT / "tools" / "voice_login.py").resolve())
    except Exception:
        script_path = "/opt/geno/src/tools/voice_login.py"

    # Prefer installed `/opt/geno` script if present so AppImage/dev doesn't break after unmount
    if os.path.isfile("/opt/geno/src/tools/voice_login.py"):
        script_path = "/opt/geno/src/tools/voice_login.py"
    elif not os.path.isfile(script_path):
        return ""

    uid = getattr(os, "getuid", lambda: 1000)()
    if uid == 0:
        sudo_uid = os.environ.get("SUDO_UID", "").strip()
        uid = int(sudo_uid) if sudo_uid.isdigit() else 1000

    username = ""
    user_home = ""
    user_gid = uid
    try:
        pw = pwd.getpwuid(uid)
        username = pw.pw_name
        user_home = pw.pw_dir
        user_gid = pw.pw_gid
    except KeyError:
        pass

    py_bin = "/usr/bin/python3" if os.path.isfile("/usr/bin/python3") else sys.executable
    protect_home = "ProtectHome=true\n" if script_path.startswith("/opt/") else ""
    unit_content = (
        "[Unit]\n"
        "Description=GENO Secure Voice Login Keyboard Helper (uinput/ydotool)\n"
        "After=display-manager.service\n\n"
        "[Service]\n"
        "Type=simple\n"
        "ExecStartPre=-/sbin/modprobe uinput\n"
        f"ExecStart={py_bin} {script_path} --serve --allowed-uid {uid} --socket /run/geno-login-helper.sock\n"
        "Restart=on-failure\n"
        "RestartSec=3\n"
        f"{protect_home}"
        "NoNewPrivileges=true\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
    parts = [
        (
            "cat > /etc/systemd/system/geno-login-helper.service <<'GENO_UNIT_EOF'\n"
            f"{unit_content}"
            "GENO_UNIT_EOF\n"
            "chmod 0644 /etc/systemd/system/geno-login-helper.service && "
            "systemctl daemon-reload && "
            "systemctl enable geno-login-helper.service && "
            "systemctl restart geno-login-helper.service"
        )
    ]
    if username and username != "root":
        # Enable boot-before-login user systemd manager + audio group access to /dev/snd/* on GDM!
        parts.append(
            f"(loginctl enable-linger {username} || (mkdir -p /var/lib/systemd/linger && touch /var/lib/systemd/linger/{username} && chmod 0644 /var/lib/systemd/linger/{username}) || true)"
        )
        parts.append(f"(usermod -aG audio {username} || true)")
        if user_home and os.path.isfile("/usr/lib/systemd/user/geno-daemon.service"):
            wants_dir = f"{user_home}/.config/systemd/user/default.target.wants"
            parts.append(
                f"mkdir -p '{wants_dir}' && "
                f"ln -sf /usr/lib/systemd/user/geno-daemon.service '{wants_dir}/geno-daemon.service' && "
                f"chown {uid}:{user_gid} '{user_home}/.config' && "
                f"chown -R {uid}:{user_gid} '{user_home}/.config/systemd'"
            )
    return " && ".join(parts)


def _is_spec_installed(spec: SystemDepSpec) -> bool:
    if spec.check_kind == "lib":
        return _has_host_shared_lib(spec.binary)
    if spec.check_kind == "tray":
        return _has_tray_bindings()
    if spec.check_kind == "atspi":
        return _has_atspi_bindings()
    if spec.check_kind == "login_helper":
        return _has_login_helper_ready()
    return bool(shutil.which(spec.binary))


def get_system_deps_status() -> Dict[str, object]:
    """Return `{installed, missing, pkg_manager, packages, install_shell_cmd}` on Linux."""
    if sys.platform != "linux":
        return {
            "installed": [],
            "missing": [],
            "pkg_manager": "",
            "packages": [],
            "install_shell_cmd": "",
        }

    stype = _session_type()
    pm = detect_package_manager()
    installed: List[Dict[str, str]] = []
    missing: List[Dict[str, str]] = []
    packages: List[str] = []

    has_any_clipboard = bool(shutil.which("wl-copy") or shutil.which("xclip"))
    for spec in _SPECS:
        if spec.session_filter:
            if stype and spec.session_filter != stype:
                continue
            if not stype and spec.binary in ("wl-copy", "xclip") and has_any_clipboard:
                if not shutil.which(spec.binary):
                    continue
        if _is_spec_installed(spec):
            installed.append({"binary": spec.binary, "label": spec.label, "feature": spec.feature})
        else:
            pkgs = _pkgs_for_pm(spec, pm)
            # If ydotool is already installed and only the systemd login helper service needs enabling,
            # don't force an apt download just for ydotool.
            need_pkgs = () if (spec.check_kind == "login_helper" and shutil.which("ydotool")) else pkgs
            missing.append(
                {
                    "binary": spec.binary,
                    "label": spec.label,
                    "feature": spec.feature,
                    "packages": ", ".join(need_pkgs) if need_pkgs else "geno-login-helper.service",
                }
            )
            for p in need_pkgs:
                if p not in packages:
                    packages.append(p)

    install_shell_cmd = ""
    cmds: List[str] = []
    if packages:
        pkg_str = " ".join(packages)
        if pm == "apt":
            cmds.append(
                "if command -v add-apt-repository >/dev/null 2>&1; then "
                "add-apt-repository -y universe >/dev/null 2>&1 || true; fi; "
                f"apt-get update && apt-get install -y {pkg_str}"
            )
        elif pm == "dnf":
            cmds.append(f"dnf install -y {pkg_str}")
        elif pm == "pacman":
            cmds.append(f"pacman -Sy --noconfirm {pkg_str}")
        elif pm == "zypper":
            cmds.append(f"zypper --non-interactive install {pkg_str}")

    if any(m.get("binary") == "ydotool" for m in missing) and shutil.which("systemctl"):
        helper_cmd = _build_login_helper_setup_shell_cmd()
        if helper_cmd:
            cmds.append(helper_cmd)

    if cmds:
        install_shell_cmd = " && ".join(cmds)

    return {
        "installed": installed,
        "missing": missing,
        "pkg_manager": pm,
        "packages": packages,
        "install_shell_cmd": install_shell_cmd,
    }


def install_missing_system_deps(*, use_pkexec: bool = True, timeout: float = 300.0) -> Tuple[bool, str]:
    """Install missing Linux helper tools using `pkexec` (GUI prompt) or `sudo` (CLI)."""
    status = get_system_deps_status()
    missing = status["missing"]
    if not missing:
        return True, "All optional Linux system tools are already installed."

    shell_cmd = str(status.get("install_shell_cmd") or "").strip()
    if not shell_cmd:
        return False, "Unsupported Linux package manager. Please install missing tools manually."

    if os.geteuid() == 0:
        cmd = ["sh", "-c", shell_cmd]
    elif use_pkexec and shutil.which("pkexec"):
        cmd = ["pkexec", "sh", "-c", shell_cmd]
    elif shutil.which("sudo"):
        cmd = ["sudo", "sh", "-c", shell_cmd]
    else:
        return False, f"No pkexec/sudo available. Run manually as root: {shell_cmd}"

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, "Installation timed out. Please check your internet connection."
    except Exception as exc:
        return False, str(exc)

    if proc.returncode == 126 or proc.returncode == 127:
        return False, "Authentication was cancelled."
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        if "temporary failure resolving" in err.lower() or "could not resolve" in err.lower():
            return False, "No internet connection — connect to the internet and try again."
        return False, (err[-220:] if err else f"Installer exited with code {proc.returncode}.")

    after = get_system_deps_status()
    rem = len(after["missing"])
    if rem == 0:
        return True, "All missing Linux system tools installed successfully!"
    return True, f"Installed tools ({rem} optional item(s) still unavailable in repo)."
