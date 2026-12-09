#!/usr/bin/env bash
# Build a Universal, self-contained Debian/Ubuntu `.deb` package for GENO.
#
# Bundles:
# - Portable Python 3.14 (`python-build-standalone`, includes Tkinter/Tcl/Tk/OpenSSL/SQLite)
# - `libportaudio.so.2` (for microphone recording out-of-the-box)
# - GENO source, wake-word models, desktop entry, hicolor icon, and relocated `/opt/geno/venv`
#
# Result: Installs and runs cleanly across Ubuntu 22.04, 24.04, 26.04, Debian, and Linux Mint
# without requiring system Python 3.14 or internet access during installation.
#
# Usage:
#   ./packaging/deb/build_deb.sh [version]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CACHE_DIR="${PROJECT_ROOT}/packaging/cache"

PKG_NAME="geno"
VERSION="${1:-0.1.0}"
ARCH="$(dpkg --print-architecture 2>/dev/null || echo amd64)"
APP_ID="io.github.sigma_team_cs.Geno"

VENV_SRC="${PROJECT_ROOT}/venv"
PY_TARBALL="${CACHE_DIR}/cpython-3.14-x86_64-linux.tar.gz"
TK_XFT_TARBALL="${CACHE_DIR}/tk86-xft-x86_64-linux.tar.gz"

if [[ ! -d "${VENV_SRC}" ]]; then
    echo "Error: Virtual environment not found at ${VENV_SRC}" >&2
    exit 1
fi
if [[ ! -f "${PY_TARBALL}" ]] || [[ ! -f "${TK_XFT_TARBALL}" ]]; then
    echo "Error: Standalone Python or Xft Tk archive not found in ${CACHE_DIR}." >&2
    echo "Run: ./venv/bin/python packaging/fetch_runtime_assets.py" >&2
    exit 1
fi

PY_VER="$("${VENV_SRC}/bin/python3" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
TKINTER_SO="$("${VENV_SRC}/bin/python3" -c 'import _tkinter; print(_tkinter.__file__)')"

DIST_DIR="${PROJECT_ROOT}/dist"
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/geno-deb-stage.XXXXXX")"
trap 'rm -rf "${STAGE_ROOT}"' EXIT

PKG_DIR="${STAGE_ROOT}/${PKG_NAME}_${VERSION}_${ARCH}"
OPT_DIR="${PKG_DIR}/opt/geno"

echo "==> Building Universal ${PKG_NAME} ${VERSION} (${ARCH})..."
mkdir -p \
    "${PKG_DIR}/DEBIAN" \
    "${OPT_DIR}/lib" \
    "${PKG_DIR}/usr/bin" \
    "${PKG_DIR}/usr/share/applications" \
    "${PKG_DIR}/usr/share/metainfo" \
    "${PKG_DIR}/usr/share/icons/hicolor/256x256/apps" \
    "${DIST_DIR}"

echo "==> Extracting portable Python ${PY_VER} runtime into /opt/geno/python..."
tar -xzf "${PY_TARBALL}" -C "${OPT_DIR}"
# Replace python-build-standalone's non-Xft Tk 9.0 with Xft/Fontconfig-enabled Tcl/Tk 8.6.13
# (GLIBC 2.15) so CustomTkinter anti-aliased fonts, Arabic glyphs, and rounded shapes render cleanly!
rm -rf "${OPT_DIR}/python/lib/tcl9"* "${OPT_DIR}/python/lib/tk9"* "${OPT_DIR}/python/lib/libtcl9"* \
       "${OPT_DIR}/python/lib/itcl4"* "${OPT_DIR}/python/lib/thread3"*
tar -xzf "${TK_XFT_TARBALL}" -C "${OPT_DIR}/python"
cp -L "${TKINTER_SO}" "${OPT_DIR}/python/lib/python${PY_VER}/lib-dynload/$(basename "${TKINTER_SO}")"
# Archive extracts into ${OPT_DIR}/python
PY_FULL="$("${OPT_DIR}/python/bin/python3" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"

# Bundle libportaudio.so.2 (+ its non-default deps) as a fallback when host lacks libportaudio2
for soname in libportaudio.so.2 libjack.so.0 libdb-5.3.so; do
    for dir in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
        if [[ -f "${dir}/${soname}" ]]; then
            cp -L "${dir}/${soname}" "${OPT_DIR}/lib/${soname}"
            break
        fi
    done
done

echo "==> Staging application files (excluding .env, .git, tests, caches)..."
cp "${PROJECT_ROOT}/main.py" "${OPT_DIR}/"
cp "${PROJECT_ROOT}/pyproject.toml" "${OPT_DIR}/"
cp "${PROJECT_ROOT}/requirements.txt" "${OPT_DIR}/"
[[ -f "${PROJECT_ROOT}/LICENSE" ]] && cp "${PROJECT_ROOT}/LICENSE" "${OPT_DIR}/"
[[ -f "${PROJECT_ROOT}/README.md" ]] && cp "${PROJECT_ROOT}/README.md" "${OPT_DIR}/"

rsync -a \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    "${PROJECT_ROOT}/src" "${OPT_DIR}/"

if [[ -d "${PROJECT_ROOT}/models" ]]; then
    rsync -a --exclude='__pycache__' "${PROJECT_ROOT}/models" "${OPT_DIR}/"
fi
if [[ -d "${PROJECT_ROOT}/data" ]]; then
    rsync -a "${PROJECT_ROOT}/data" "${OPT_DIR}/"
fi

echo "==> Staging and relocating bundled virtualenv (/opt/geno/venv)..."
rsync -a \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='lib/python*/site-packages/__editable__.geno*' \
    --exclude='lib/python*/site-packages/__editable___geno*' \
    --exclude='lib/python*/site-packages/geno-*.dist-info' \
    --exclude='lib/python*/site-packages/pytest*' \
    --exclude='lib/python*/site-packages/_pytest*' \
    --exclude='lib/python*/site-packages/pluggy*' \
    --exclude='lib/python*/site-packages/iniconfig*' \
    --exclude='bin/pytest' \
    --exclude='bin/py.test' \
    --exclude='bin/geno' \
    --exclude='bin/geno-daemon' \
    "${VENV_SRC}/" "${OPT_DIR}/venv/"

# Point venv interpreters to our bundled portable Python (NOT host /usr/bin/python3.14!)
ln -sf "/opt/geno/python/bin/python${PY_VER}" "${OPT_DIR}/venv/bin/python"
ln -sf "/opt/geno/python/bin/python${PY_VER}" "${OPT_DIR}/venv/bin/python3"
ln -sf "/opt/geno/python/bin/python${PY_VER}" "${OPT_DIR}/venv/bin/python${PY_VER}"

cat > "${OPT_DIR}/venv/pyvenv.cfg" <<EOF
home = /opt/geno/python/bin
include-system-site-packages = false
version = ${PY_FULL}
executable = /opt/geno/python/bin/python${PY_VER}
EOF

SITE_PKGS="${OPT_DIR}/venv/lib/python${PY_VER}/site-packages"
printf '/opt/geno/src\n' > "${SITE_PKGS}/geno_opt.pth"

python3 - "${OPT_DIR}/venv/bin" "${PROJECT_ROOT}" <<'PY'
import sys
from pathlib import Path

bin_dir = Path(sys.argv[1])
old_root = sys.argv[2].encode("utf-8")
new_shebang = b"#!/opt/geno/venv/bin/python3\n"

for entry in bin_dir.iterdir():
    if entry.is_symlink() or not entry.is_file():
        continue
    try:
        data = entry.read_bytes()
    except OSError:
        continue
    if not data.startswith(b"#!"):
        continue
    first_nl = data.find(b"\n")
    if first_nl == -1:
        continue
    first_line = data[:first_nl]
    if b"python" in first_line and (old_root in first_line or b"/venv/bin/" in first_line):
        entry.write_bytes(new_shebang + data[first_nl + 1:])
PY

rm -f "${OPT_DIR}/venv/bin/activate" \
      "${OPT_DIR}/venv/bin/activate.csh" \
      "${OPT_DIR}/venv/bin/activate.fish" \
      "${OPT_DIR}/venv/bin/activate.nu" \
      "${OPT_DIR}/venv/bin/activate.ps1" \
      "${OPT_DIR}/venv/bin/Activate.ps1"

echo "==> Creating /usr/bin wrappers, desktop entry, and icon..."
cat > "${PKG_DIR}/usr/bin/geno" <<'EOF'
#!/bin/sh
_geno_ld="/opt/geno/python/lib"
if ! ldconfig -p 2>/dev/null | grep -q 'libportaudio\.so\.2'; then
    _geno_ld="/opt/geno/lib:${_geno_ld}"
fi
export LD_LIBRARY_PATH="${_geno_ld}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for _d in /opt/geno/python/lib/tcl[0-9]*.[0-9]*; do
    [ -d "$_d" ] && export TCL_LIBRARY="$_d" && break
done
for _d in /opt/geno/python/lib/tk[0-9]*.[0-9]*; do
    [ -d "$_d" ] && export TK_LIBRARY="$_d" && break
done
exec /opt/geno/venv/bin/python3 /opt/geno/main.py "$@"
EOF
chmod 0755 "${PKG_DIR}/usr/bin/geno"

cat > "${PKG_DIR}/usr/bin/geno-daemon" <<'EOF'
#!/bin/sh
_geno_ld="/opt/geno/python/lib"
if ! ldconfig -p 2>/dev/null | grep -q 'libportaudio\.so\.2'; then
    _geno_ld="/opt/geno/lib:${_geno_ld}"
fi
export LD_LIBRARY_PATH="${_geno_ld}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for _d in /opt/geno/python/lib/tcl[0-9]*.[0-9]*; do
    [ -d "$_d" ] && export TCL_LIBRARY="$_d" && break
done
for _d in /opt/geno/python/lib/tk[0-9]*.[0-9]*; do
    [ -d "$_d" ] && export TK_LIBRARY="$_d" && break
done
exec /opt/geno/venv/bin/python3 /opt/geno/main.py --daemon "$@"
EOF
chmod 0755 "${PKG_DIR}/usr/bin/geno-daemon"

# Detached background helper invoked by `postinst` via `systemd-run`:
# If internet is reachable after dpkg releases its lock, silently installs all optional Linux
# helper tools (including python3-pyatspi, tesseract, tray, wl-clipboard, playerctl, brightnessctl)
# as root with ZERO extra user clicks or password prompts. If offline, exits 0 cleanly in ~3s!
mkdir -p "${OPT_DIR}/bin"
cat > "${OPT_DIR}/bin/install-tools-bg.sh" <<'EOF'
#!/bin/sh
TARGET_USER="${1:-}"
TARGET_UID="${2:-1000}"

# Wait briefly for parent apt/dpkg transaction to release its lock
sleep 2

# Quick 3-second internet reachability check; exit cleanly if offline
if ! /opt/geno/venv/bin/python3 -c "import socket, sys
for h, p in (('archive.ubuntu.com', 80), ('1.1.1.1', 443)):
    try:
        with socket.create_connection((h, p), timeout=3):
            sys.exit(0)
    except OSError:
        pass
sys.exit(1)" 2>/dev/null; then
    exit 0
fi

export DEBIAN_FRONTEND=noninteractive
if command -v add-apt-repository >/dev/null 2>&1; then
    add-apt-repository -y universe >/dev/null 2>&1 || true
fi

apt-get -o DPkg::Lock::Timeout=180 update -qq >/dev/null 2>&1 || true
apt-get -o DPkg::Lock::Timeout=180 install -y -qq \
    libportaudio2 \
    python3-gi \
    python3-pyatspi \
    gir1.2-gtk-3.0 \
    gir1.2-ayatanaappindicator3-0.1 \
    tesseract-ocr \
    tesseract-ocr-ara \
    wl-clipboard \
    gstreamer1.0-tools \
    gstreamer1.0-pipewire \
    gstreamer1.0-plugins-good \
    xclip \
    playerctl \
    brightnessctl \
    libnotify-bin \
    gnome-screenshot \
    ydotool >/dev/null 2>&1 || true

# Wake running user daemon so tray icon & audio pick up newly installed tools immediately
if [ -n "${TARGET_USER}" ] && [ -S "/run/user/${TARGET_UID}/geno/daemon.sock" ]; then
    su -s /bin/sh "${TARGET_USER}" -c \
        "XDG_RUNTIME_DIR=/run/user/${TARGET_UID} /opt/geno/venv/bin/python3 -c 'import sys; sys.path.insert(0, \"/opt/geno/src\"); from ipc import GenoIPCClient; GenoIPCClient().revive_services()'" \
        >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "${OPT_DIR}/bin/install-tools-bg.sh"

cat > "${PKG_DIR}/usr/share/applications/${APP_ID}.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=GENO
GenericName=AI Desktop Voice Assistant
Comment=Bilingual (Arabic & English) AI desktop voice assistant for Linux
TryExec=/usr/bin/geno
Exec=/usr/bin/geno
Icon=${APP_ID}
Terminal=false
Categories=Utility;Accessibility;AudioVideo;
Keywords=AI;Voice;Assistant;Automation;Geno;
StartupWMClass=Geno
StartupNotify=true
EOF
chmod 0644 "${PKG_DIR}/usr/share/applications/${APP_ID}.desktop"

# Install AppStream metainfo so Software Center / App Center / GNOME Software show SIGMA Team CS & GitHub links
if [[ -f "${PROJECT_ROOT}/data/${APP_ID}.metainfo.xml" ]]; then
    cp "${PROJECT_ROOT}/data/${APP_ID}.metainfo.xml" "${PKG_DIR}/usr/share/metainfo/${APP_ID}.metainfo.xml"
    chmod 0644 "${PKG_DIR}/usr/share/metainfo/${APP_ID}.metainfo.xml"
fi

# Install system-level systemd user service template for device-boot startup (daemon + tray ONLY, never GUI)
mkdir -p "${PKG_DIR}/usr/lib/systemd/user"
cat > "${PKG_DIR}/usr/lib/systemd/user/geno-daemon.service" <<'EOF'
[Unit]
Description=GENO Background Voice & AI Agent Service
After=pipewire.service wireplumber.service pipewire-pulse.service pulseaudio.service
Wants=pipewire.service wireplumber.service pipewire-pulse.service
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory=/opt/geno
Nice=10
Environment=PYTHONUNBUFFERED=1
ExecStart=/usr/bin/geno-daemon
Restart=on-failure
RestartSec=4

[Install]
WantedBy=default.target
EOF
chmod 0644 "${PKG_DIR}/usr/lib/systemd/user/geno-daemon.service"

# Install system-level secure voice login keyboard helper template
mkdir -p "${PKG_DIR}/usr/lib/systemd/system"
if [[ -f "${PROJECT_ROOT}/packaging/systemd/geno-login-helper.service" ]]; then
    cp "${PROJECT_ROOT}/packaging/systemd/geno-login-helper.service" "${PKG_DIR}/usr/lib/systemd/system/geno-login-helper.service"
    chmod 0644 "${PKG_DIR}/usr/lib/systemd/system/geno-login-helper.service"
fi

# Export properly sized hicolor PNG icons (48, 64, 128, 256, 512) + /usr/share/pixmaps fallback
ICON_SRC="${PROJECT_ROOT}/src/assets/icons/logo.png"
if [[ -f "${ICON_SRC}" ]]; then
    mkdir -p "${PKG_DIR}/usr/share/pixmaps"
    "${VENV_SRC}/bin/python3" - "${ICON_SRC}" "${PKG_DIR}" "${APP_ID}" <<'PY'
import sys
from pathlib import Path
from PIL import Image

src = Path(sys.argv[1])
pkg = Path(sys.argv[2])
app_id = sys.argv[3]
resample = getattr(Image, "Resampling", Image).LANCZOS
with Image.open(src) as im:
    rgba = im.convert("RGBA")
    for sz in (48, 64, 128, 256, 512):
        out_dir = pkg / "usr" / "share" / "icons" / "hicolor" / f"{sz}x{sz}" / "apps"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{app_id}.png"
        rgba.resize((sz, sz), resample).save(out_path, format="PNG")
    rgba.resize((256, 256), resample).save(pkg / "usr" / "share" / "pixmaps" / f"{app_id}.png", format="PNG")
PY
    find "${PKG_DIR}/usr/share/icons/hicolor" -type f -name '*.png' -exec chmod 0644 {} +
    chmod 0644 "${PKG_DIR}/usr/share/pixmaps/${APP_ID}.png"
fi

INSTALLED_KB="$(du -sk "${PKG_DIR}" | awk '{print $1}')"

# Notice: ONLY `libc6` is a hard Depends, and optional Linux helpers go in `Suggests:` (NOT `Recommends:`)
# so offline `apt install ./geno.deb` / Software Center installs complete in ~3 seconds with ZERO network
# stalls! Optional utilities remain 1-click installable inside GENO Settings when the user is online.
cat > "${PKG_DIR}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: SIGMA Team CS <sigma-team-cs@users.noreply.github.com>
Homepage: https://github.com/SIGMA-Team-CS/GENO
Depends: libc6
Suggests: libxft2, libportaudio2, python3-gi, python3-pyatspi, gir1.2-gtk-3.0, gir1.2-ayatanaappindicator3-0.1 | gir1.2-appindicator3-0.1, gstreamer1.0-tools, gstreamer1.0-pipewire, gstreamer1.0-plugins-good, playerctl, brightnessctl, wl-clipboard, xclip, tesseract-ocr, tesseract-ocr-ara, gnome-screenshot, libnotify-bin, xdg-desktop-portal, xdg-utils, ydotool
Description: GENO - Hands-Free Bilingual AI Voice Assistant for Linux
 GENO is a smart voice assistant for Linux that understands both Arabic and
 English and lets you control your computer completely hands-free. Simply say
 the wake word and ask GENO to open apps, browse the web, manage files, adjust
 system settings, set reminders, or answer questions naturally.
 .
 Built for everyday ease of use and accessibility, GENO works smoothly in the
 background with your choice of local on-device AI, cloud models, or GENO
 Membership - ready to use right after installation.
EOF

cat > "${PKG_DIR}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
APP_ID="io.github.sigma_team_cs.Geno"
if [ "$1" = "configure" ]; then
    /opt/geno/venv/bin/python3 -m compileall -q /opt/geno/src >/dev/null 2>&1 || true

    # Remove stale shadowing user .desktop files (e.g. from earlier dev/AppImage runs on external drives)
    # so GNOME Show Apps & Dock always resolve /usr/share/applications/${APP_ID}.desktop after reboot!
    for home_dir in /home/*; do
        [ -d "$home_dir" ] || continue
        shadow="$home_dir/.local/share/applications/${APP_ID}.desktop"
        if [ -f "$shadow" ]; then
            rm -f "$shadow" >/dev/null 2>&1 || true
            if command -v update-desktop-database >/dev/null 2>&1; then
                update-desktop-database -q "$home_dir/.local/share/applications" >/dev/null 2>&1 || true
            fi
        fi
    done

    # Resolve desktop user (works for both `sudo apt` AND GUI Ubuntu App Center where SUDO_USER is empty!)
    TARGET_USER="${SUDO_USER:-}"
    if [ -z "${TARGET_USER}" ] || [ "${TARGET_USER}" = "root" ]; then
        TARGET_USER="$(awk -F: '$3 >= 1000 && $3 < 60000 && $6 ~ /^\/home\// { print $1; exit }' /etc/passwd 2>/dev/null || true)"
    fi
    TARGET_UID="1000"
    TARGET_GID="1000"
    TARGET_HOME=""
    if [ -n "${TARGET_USER}" ]; then
        TARGET_UID="$(id -u "${TARGET_USER}" 2>/dev/null || echo 1000)"
        TARGET_GID="$(id -g "${TARGET_USER}" 2>/dev/null || echo 1000)"
        TARGET_HOME="$(getent passwd "${TARGET_USER}" 2>/dev/null | cut -d: -f6 || true)"

        # Enable systemd user linger + audio group + default.target boot service so GENO daemon boots BEFORE GDM sign-in!
        if command -v loginctl >/dev/null 2>&1; then
            loginctl enable-linger "${TARGET_USER}" >/dev/null 2>&1 || true
        fi
        # Direct linger fallback in case logind DBus wasn't reachable during package install
        if [ ! -f "/var/lib/systemd/linger/${TARGET_USER}" ]; then
            mkdir -p /var/lib/systemd/linger >/dev/null 2>&1 || true
            touch "/var/lib/systemd/linger/${TARGET_USER}" >/dev/null 2>&1 || true
            chmod 0644 "/var/lib/systemd/linger/${TARGET_USER}" >/dev/null 2>&1 || true
        fi
        if command -v usermod >/dev/null 2>&1; then
            usermod -aG audio "${TARGET_USER}" >/dev/null 2>&1 || true
        fi
        if [ -n "${TARGET_HOME}" ] && [ -d "${TARGET_HOME}" ]; then
            if [ ! -d "${TARGET_HOME}/.config" ]; then
                mkdir -p "${TARGET_HOME}/.config" >/dev/null 2>&1 || true
                chown "${TARGET_UID}:${TARGET_GID}" "${TARGET_HOME}/.config" >/dev/null 2>&1 || true
            fi
            WANTS_DIR="${TARGET_HOME}/.config/systemd/user/default.target.wants"
            mkdir -p "${WANTS_DIR}" >/dev/null 2>&1 || true
            # Remove any stale per-user unit copy so /usr/lib/systemd/user/geno-daemon.service is always authoritative
            rm -f "${TARGET_HOME}/.config/systemd/user/geno-daemon.service" >/dev/null 2>&1 || true
            ln -sf /usr/lib/systemd/user/geno-daemon.service "${WANTS_DIR}/geno-daemon.service" >/dev/null 2>&1 || true
            chown -R "${TARGET_UID}:${TARGET_GID}" "${TARGET_HOME}/.config/systemd" >/dev/null 2>&1 || true

            # Write daemon-only XDG autostart (starts daemon + tray ONLY on login, NEVER opens GUI window!)
            # Also upgrades any older autostart entry that pointed to /usr/bin/geno.
            AUTOSTART_DIR="${TARGET_HOME}/.config/autostart"
            mkdir -p "${AUTOSTART_DIR}" >/dev/null 2>&1 || true
            cat > "${AUTOSTART_DIR}/${APP_ID}.desktop" <<AUTOEOF
[Desktop Entry]
Type=Application
Name=GENO Background Service
GenericName=AI Desktop Voice Assistant
Comment=Start GENO background voice service and system tray icon at startup
Exec=/usr/bin/geno-daemon
Icon=${APP_ID}
Terminal=false
Hidden=false
StartupNotify=false
X-GNOME-Autostart-enabled=true
X-GNOME-Autostart-Delay=2
AUTOEOF
            chmod 0644 "${AUTOSTART_DIR}/${APP_ID}.desktop" >/dev/null 2>&1 || true
            chown -R "${TARGET_UID}:${TARGET_GID}" "${AUTOSTART_DIR}" >/dev/null 2>&1 || true
        fi

        # Reload & activate user systemd manager immediately so geno-daemon.service is live right away
        if command -v systemctl >/dev/null 2>&1; then
            systemctl start "user@${TARGET_UID}.service" >/dev/null 2>&1 || true
            if [ -S "/run/user/${TARGET_UID}/bus" ]; then
                su -s /bin/sh "${TARGET_USER}" -c \
                    "XDG_RUNTIME_DIR=/run/user/${TARGET_UID} DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/${TARGET_UID}/bus systemctl --user daemon-reload && XDG_RUNTIME_DIR=/run/user/${TARGET_UID} DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/${TARGET_UID}/bus systemctl --user enable geno-daemon.service && XDG_RUNTIME_DIR=/run/user/${TARGET_UID} DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/${TARGET_UID}/bus systemctl --user restart geno-daemon.service" \
                    >/dev/null 2>&1 || true
            fi
        fi
    fi

    # Configure & start geno-login-helper.service for the desktop user's UID
    if [ -f /usr/lib/systemd/system/geno-login-helper.service ] && command -v systemctl >/dev/null 2>&1; then
        mkdir -p /etc/systemd/system/geno-login-helper.service.d
        cat > /etc/systemd/system/geno-login-helper.service.d/uid.conf <<UIDEOF
[Service]
ExecStartPre=-/sbin/modprobe uinput
ExecStart=
ExecStart=/usr/bin/python3 /opt/geno/src/tools/voice_login.py --serve --allowed-uid ${TARGET_UID} --socket /run/geno-login-helper.sock
UIDEOF
        chmod 0644 /etc/systemd/system/geno-login-helper.service.d/uid.conf
        systemctl daemon-reload >/dev/null 2>&1 || true
        systemctl enable geno-login-helper.service >/dev/null 2>&1 || true
        systemctl restart geno-login-helper.service >/dev/null 2>&1 || true
    fi

    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
    fi

    # Silently auto-install optional Linux helper tools in the background as root ONLY if internet
    # is available (non-blocking via systemd-run so offline .deb installs still finish in ~3s!).
    if [ -x /opt/geno/bin/install-tools-bg.sh ] && command -v systemd-run >/dev/null 2>&1; then
        systemd-run --no-block --collect --unit=geno-postinst-tools \
            /opt/geno/bin/install-tools-bg.sh "${TARGET_USER}" "${TARGET_UID}" >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF
chmod 0755 "${PKG_DIR}/DEBIAN/postinst"

cat > "${PKG_DIR}/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e
APP_ID="io.github.sigma_team_cs.Geno"
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    # 1. Stop any running GENO daemon, GUI, tray, and login helper processes so no "ghost" process survives uninstall
    if command -v systemctl >/dev/null 2>&1; then
        systemctl disable --now geno-login-helper.service >/dev/null 2>&1 || true
        rm -rf /etc/systemd/system/geno-login-helper.service.d /etc/systemd/system/geno-login-helper.service >/dev/null 2>&1 || true
        systemctl daemon-reload >/dev/null 2>&1 || true
        # Stop active user systemd geno-daemon.service instances so systemd doesn't loop 203/EXEC after removal
        for rt_dir in /run/user/*; do
            [ -S "$rt_dir/bus" ] || continue
            u_id="$(basename "$rt_dir")"
            u_name="$(id -nu "$u_id" 2>/dev/null || true)"
            [ -n "$u_name" ] || continue
            su -s /bin/sh "$u_name" -c \
                "XDG_RUNTIME_DIR=$rt_dir DBUS_SESSION_BUS_ADDRESS=unix:path=$rt_dir/bus systemctl --user disable --now geno-daemon.service" \
                >/dev/null 2>&1 || true
        done
    fi
    rm -f /run/geno-login-helper.sock /run/geno-ydotool.sock >/dev/null 2>&1 || true
    if [ -x /usr/bin/geno ]; then
        /usr/bin/geno --stop >/dev/null 2>&1 || true
    fi
    pkill -TERM -f '/opt/geno/' >/dev/null 2>&1 || true
    sleep 0.5
    pkill -KILL -f '/opt/geno/' >/dev/null 2>&1 || true

    # 2. Clean per-user autostart, systemd user unit, and shadowing desktop launchers pointing to /opt/geno or /usr/bin/geno
    for home_dir in /home/* /root; do
        [ -d "$home_dir" ] || continue
        rm -f "$home_dir/.config/autostart/${APP_ID}.desktop" >/dev/null 2>&1 || true
        rm -f "$home_dir/.config/systemd/user/geno-daemon.service" >/dev/null 2>&1 || true
        rm -f "$home_dir/.config/systemd/user/default.target.wants/geno-daemon.service" >/dev/null 2>&1 || true
        user_desk="$home_dir/.local/share/applications/${APP_ID}.desktop"
        if [ -f "$user_desk" ] && grep -qE '/opt/geno|/usr/bin/geno' "$user_desk" 2>/dev/null; then
            rm -f "$user_desk" >/dev/null 2>&1 || true
        fi
    done

    find /opt/geno/src -type d -name '__pycache__' -exec rm -rf {} + >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "${PKG_DIR}/DEBIAN/prerm"

cat > "${PKG_DIR}/DEBIAN/postrm" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    # Clean any stale runtime sockets/PIDs and leftover /opt/geno directory
    rm -rf /run/user/*/geno /tmp/geno-* >/dev/null 2>&1 || true
    rm -rf /opt/geno >/dev/null 2>&1 || true
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
    fi

    # Silently auto-install optional Linux helper tools in the background as root ONLY if internet
    # is available (non-blocking via systemd-run so offline .deb installs still finish in ~3s!).
    if [ -x /opt/geno/bin/install-tools-bg.sh ] && command -v systemd-run >/dev/null 2>&1; then
        systemd-run --no-block --collect --unit=geno-postinst-tools \
            /opt/geno/bin/install-tools-bg.sh "${TARGET_USER}" "${TARGET_UID}" >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF
chmod 0755 "${PKG_DIR}/DEBIAN/postrm"

chmod 0755 "${PKG_DIR}" "${PKG_DIR}/DEBIAN" "${PKG_DIR}/opt" "${OPT_DIR}" "${OPT_DIR}/lib" \
    "${PKG_DIR}/usr" "${PKG_DIR}/usr/bin" "${PKG_DIR}/usr/lib" "${PKG_DIR}/usr/lib/systemd" \
    "${PKG_DIR}/usr/lib/systemd/user" "${PKG_DIR}/usr/lib/systemd/system" "${PKG_DIR}/usr/share" \
    "${PKG_DIR}/usr/share/applications" "${PKG_DIR}/usr/share/metainfo" "${PKG_DIR}/usr/share/icons" \
    "${PKG_DIR}/usr/share/icons/hicolor" "${PKG_DIR}/usr/share/pixmaps"
find "${PKG_DIR}/usr/share/icons/hicolor" -type d -exec chmod 0755 {} +
chmod 0644 "${PKG_DIR}/DEBIAN/control"

OUT_DEB="${DIST_DIR}/${PKG_NAME}_${VERSION}_${ARCH}.deb"
echo "==> Packing ${OUT_DEB} (zstd compression)..."
dpkg-deb --root-owner-group -Z zstd -z 9 --build "${PKG_DIR}" "${OUT_DEB}"

echo "==> Done!"
ls -lh "${OUT_DEB}"
