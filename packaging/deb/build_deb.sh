#!/usr/bin/env bash
# Build a self-contained (Option B) Debian/Ubuntu `.deb` package for GENO.
# Bundles GENO source, wake-word models, desktop entry, hicolor icon, and a
# cleanly relocated `/opt/geno/venv` (zero hardcoded dev paths, zero `.env` secrets).
#
# Usage:
#   ./packaging/deb/build_deb.sh [version]
# Example:
#   ./packaging/deb/build_deb.sh 0.1.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

PKG_NAME="geno"
VERSION="${1:-0.1.0}"
ARCH="$(dpkg --print-architecture 2>/dev/null || echo amd64)"
APP_ID="io.github.sigma_team_cs.Geno"

VENV_SRC="${PROJECT_ROOT}/venv"
if [[ ! -d "${VENV_SRC}" ]]; then
    echo "Error: Virtual environment not found at ${VENV_SRC}" >&2
    exit 1
fi

PY_VER="$("${VENV_SRC}/bin/python3" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
PY_FULL="$("${VENV_SRC}/bin/python3" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
PY_NEXT="$("${VENV_SRC}/bin/python3" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor + 1}")')"

DIST_DIR="${PROJECT_ROOT}/dist"
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/geno-deb-stage.XXXXXX")"
trap 'rm -rf "${STAGE_ROOT}"' EXIT

PKG_DIR="${STAGE_ROOT}/${PKG_NAME}_${VERSION}_${ARCH}"
OPT_DIR="${PKG_DIR}/opt/geno"

echo "==> Building ${PKG_NAME} ${VERSION} (${ARCH}) for Python ${PY_VER}..."
mkdir -p \
    "${PKG_DIR}/DEBIAN" \
    "${OPT_DIR}" \
    "${PKG_DIR}/usr/bin" \
    "${PKG_DIR}/usr/share/applications" \
    "${PKG_DIR}/usr/share/icons/hicolor/256x256/apps" \
    "${DIST_DIR}"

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

echo "==> Staging and relocating bundled Python virtualenv (/opt/geno/venv)..."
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

# Ensure python symlinks point cleanly to system python3.X
ln -sf "/usr/bin/python${PY_VER}" "${OPT_DIR}/venv/bin/python"
ln -sf "/usr/bin/python${PY_VER}" "${OPT_DIR}/venv/bin/python3"
ln -sf "/usr/bin/python${PY_VER}" "${OPT_DIR}/venv/bin/python${PY_VER}"

# Clean pyvenv.cfg with system-site-packages enabled (required for python3-gi & python3-pyatspi)
cat > "${OPT_DIR}/venv/pyvenv.cfg" <<EOF
home = /usr/bin
include-system-site-packages = true
version = ${PY_FULL}
executable = /usr/bin/python${PY_VER}
EOF

# Register /opt/geno/src cleanly via .pth file (zero hardcoded dev workspace paths)
SITE_PKGS="${OPT_DIR}/venv/lib/python${PY_VER}/site-packages"
printf '/opt/geno/src\n' > "${SITE_PKGS}/geno_opt.pth"

# Rewrite any hardcoded developer workspace shebangs inside /opt/geno/venv/bin/*
python3 - "${OPT_DIR}/venv/bin" "${PROJECT_ROOT}" <<'PY'
import os, sys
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

# Remove activate scripts containing hardcoded dev paths
rm -f "${OPT_DIR}/venv/bin/activate" \
      "${OPT_DIR}/venv/bin/activate.csh" \
      "${OPT_DIR}/venv/bin/activate.fish" \
      "${OPT_DIR}/venv/bin/activate.nu" \
      "${OPT_DIR}/venv/bin/activate.ps1" \
      "${OPT_DIR}/venv/bin/Activate.ps1"

echo "==> Creating /usr/bin wrappers, desktop entry, and icon..."
cat > "${PKG_DIR}/usr/bin/geno" <<'EOF'
#!/bin/sh
exec /opt/geno/venv/bin/python3 /opt/geno/main.py "$@"
EOF
chmod 0755 "${PKG_DIR}/usr/bin/geno"

cat > "${PKG_DIR}/usr/bin/geno-daemon" <<'EOF'
#!/bin/sh
exec /opt/geno/venv/bin/python3 /opt/geno/main.py --daemon "$@"
EOF
chmod 0755 "${PKG_DIR}/usr/bin/geno-daemon"

cat > "${PKG_DIR}/usr/share/applications/${APP_ID}.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=GENO
GenericName=AI Desktop Voice Assistant
Comment=Bilingual (Arabic & English) AI desktop voice assistant for Linux
Exec=/usr/bin/geno
Icon=${APP_ID}
Terminal=false
Categories=Utility;Accessibility;AudioVideo;
Keywords=AI;Voice;Assistant;Automation;Geno;
StartupWMClass=Geno
EOF
chmod 0644 "${PKG_DIR}/usr/share/applications/${APP_ID}.desktop"

ICON_SRC="${PROJECT_ROOT}/src/gui/icons/logo.png"
if [[ -f "${ICON_SRC}" ]]; then
    cp "${ICON_SRC}" "${PKG_DIR}/usr/share/icons/hicolor/256x256/apps/${APP_ID}.png"
    chmod 0644 "${PKG_DIR}/usr/share/icons/hicolor/256x256/apps/${APP_ID}.png"
fi

INSTALLED_KB="$(du -sk "${PKG_DIR}" | awk '{print $1}')"

cat > "${PKG_DIR}/DEBIAN/control" <<EOF
Package: ${PKG_NAME}
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: Sigma Team CS <team@geno.local>
Depends: python3 (>= ${PY_VER}), python3 (<< ${PY_NEXT}), python3-tk, python3-gi, python3-pyatspi, gir1.2-gtk-3.0, gir1.2-ayatanaappindicator3-0.1 | gir1.2-appindicator3-0.1, libportaudio2, playerctl, brightnessctl, wl-clipboard, tesseract-ocr, tesseract-ocr-ara, gnome-screenshot, libnotify-bin, libglib2.0-bin, xdg-desktop-portal, xdg-utils
Recommends: ydotool, gnome-ponytail-daemon, firefox | chromium-browser | google-chrome-stable
Description: GENO — Bilingual Linux Desktop Voice Assistant
 GENO is an AI-powered bilingual (Arabic & English) desktop voice assistant
 for Ubuntu/Linux featuring wake-word activation, LangChain tool automation
 (AT-SPI2, Playwright, Wayland OCR + RemoteDesktop control), and local or
 cloud AI providers.
 .
 This self-contained package bundles GENO's Python runtime under /opt/geno/venv
 for Python ${PY_VER}.
EOF

cat > "${PKG_DIR}/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "configure" ]; then
    # Pre-compile GENO source bytecode for instant startup
    /opt/geno/venv/bin/python3 -m compileall -q /opt/geno/src >/dev/null 2>&1 || true
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications >/dev/null 2>&1 || true
    fi
    if command -v gtk-update-icon-cache >/dev/null 2>&1; then
        gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor >/dev/null 2>&1 || true
    fi
fi
exit 0
EOF
chmod 0755 "${PKG_DIR}/DEBIAN/postinst"

cat > "${PKG_DIR}/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
    find /opt/geno/src -type d -name '__pycache__' -exec rm -rf {} + >/dev/null 2>&1 || true
fi
exit 0
EOF
chmod 0755 "${PKG_DIR}/DEBIAN/prerm"

chmod 0755 "${PKG_DIR}" "${PKG_DIR}/DEBIAN" "${PKG_DIR}/opt" "${OPT_DIR}" "${PKG_DIR}/usr" "${PKG_DIR}/usr/bin" \
    "${PKG_DIR}/usr/share" "${PKG_DIR}/usr/share/applications" \
    "${PKG_DIR}/usr/share/icons" "${PKG_DIR}/usr/share/icons/hicolor" \
    "${PKG_DIR}/usr/share/icons/hicolor/256x256" "${PKG_DIR}/usr/share/icons/hicolor/256x256/apps"
chmod 0644 "${PKG_DIR}/DEBIAN/control"

OUT_DEB="${DIST_DIR}/${PKG_NAME}_${VERSION}_${ARCH}.deb"
echo "==> Packing ${OUT_DEB} (zstd compression)..."
dpkg-deb --root-owner-group -Z zstd -z 9 --build "${PKG_DIR}" "${OUT_DEB}"

echo "==> Done!"
ls -lh "${OUT_DEB}"
