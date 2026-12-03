#!/usr/bin/env bash
# Build a portable Type-2 Linux AppImage for GENO (works on Ubuntu, Fedora, Arch, Mint, Debian).
#
# Bundles:
# - Portable Python 3.14 (`python-build-standalone`, includes Tkinter/Tcl/Tk/OpenSSL/SQLite)
# - `libportaudio.so.2` (for microphone recording out-of-the-box)
# - GENO source, wake-word models, relocated Python site-packages, desktop file, icon, and AppRun
#
# Usage:
#   ./packaging/appimage/build_appimage.sh [version]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CACHE_DIR="${PROJECT_ROOT}/packaging/cache"

VERSION="${1:-0.1.0}"
ARCH="x86_64"
APP_ID="io.github.sigma_team_cs.Geno"

VENV_SRC="${PROJECT_ROOT}/venv"
PY_TARBALL="${CACHE_DIR}/cpython-3.14-x86_64-linux.tar.gz"
TK_XFT_TARBALL="${CACHE_DIR}/tk86-xft-x86_64-linux.tar.gz"
RUNTIME_BIN="${CACHE_DIR}/runtime-x86_64"

if [[ ! -d "${VENV_SRC}" ]]; then
    echo "Error: Virtual environment not found at ${VENV_SRC}" >&2
    exit 1
fi
if [[ ! -f "${PY_TARBALL}" ]] || [[ ! -f "${TK_XFT_TARBALL}" ]] || [[ ! -f "${RUNTIME_BIN}" ]]; then
    echo "Error: Cached runtime assets missing in ${CACHE_DIR}." >&2
    echo "Run: ./venv/bin/python packaging/fetch_runtime_assets.py" >&2
    exit 1
fi
if ! command -v mksquashfs >/dev/null 2>&1; then
    echo "Error: mksquashfs is required (sudo apt install squashfs-tools)." >&2
    exit 1
fi

PY_VER="$("${VENV_SRC}/bin/python3" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
TKINTER_SO="$("${VENV_SRC}/bin/python3" -c 'import _tkinter; print(_tkinter.__file__)')"

DIST_DIR="${PROJECT_ROOT}/dist"
STAGE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/geno-appimage-stage.XXXXXX")"
trap 'rm -rf "${STAGE_ROOT}"' EXIT

APPDIR="${STAGE_ROOT}/GENO.AppDir"
OPT_DIR="${APPDIR}/usr/geno"

echo "==> Building GENO-${VERSION}-${ARCH}.AppImage..."
mkdir -p \
    "${OPT_DIR}/lib" \
    "${APPDIR}/usr/bin" \
    "${APPDIR}/usr/share/applications" \
    "${APPDIR}/usr/share/metainfo" \
    "${APPDIR}/usr/share/icons/hicolor/256x256/apps" \
    "${DIST_DIR}"

echo "==> Extracting portable Python ${PY_VER} runtime (with Xft Tcl/Tk 8.6)..."
tar -xzf "${PY_TARBALL}" -C "${OPT_DIR}"
# Replace python-build-standalone's non-Xft Tk 9.0 with Xft/Fontconfig-enabled Tcl/Tk 8.6.13
rm -rf "${OPT_DIR}/python/lib/tcl9"* "${OPT_DIR}/python/lib/tk9"* "${OPT_DIR}/python/lib/libtcl9"* \
       "${OPT_DIR}/python/lib/itcl4"* "${OPT_DIR}/python/lib/thread3"*
tar -xzf "${TK_XFT_TARBALL}" -C "${OPT_DIR}/python"
cp -L "${TKINTER_SO}" "${OPT_DIR}/python/lib/python${PY_VER}/lib-dynload/$(basename "${TKINTER_SO}")"

# Bundle libportaudio.so.2 (+ its non-default deps) as a fallback when host lacks libportaudio2
for soname in libportaudio.so.2 libjack.so.0 libdb-5.3.so; do
    for dir in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
        if [[ -f "${dir}/${soname}" ]]; then
            cp -L "${dir}/${soname}" "${OPT_DIR}/lib/${soname}"
            break
        fi
    done
done

echo "==> Staging GENO application files..."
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

echo "==> Staging Python site-packages into portable runtime..."
# Copy venv site-packages directly into bundled Python's site-packages (100% relocatable, no absolute venv path!)
TARGET_SP="${OPT_DIR}/python/lib/python${PY_VER}/site-packages"
rsync -a \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.pyo' \
    --exclude='__editable__.geno*' \
    --exclude='__editable___geno*' \
    --exclude='geno-*.dist-info' \
    --exclude='pytest*' \
    --exclude='_pytest*' \
    --exclude='pluggy*' \
    --exclude='iniconfig*' \
    "${VENV_SRC}/lib/python${PY_VER}/site-packages/" "${TARGET_SP}/"

# Pre-compile GENO bytecode for fast launch from read-only SquashFS
"${OPT_DIR}/python/bin/python3" -m compileall -q "${OPT_DIR}/src" >/dev/null 2>&1 || true

# Desktop entry & icon at AppDir root (AppImage spec) + usr/share
cat > "${APPDIR}/${APP_ID}.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=GENO
GenericName=AI Desktop Voice Assistant
Comment=Bilingual (Arabic & English) AI desktop voice assistant for Linux
Exec=AppRun
Icon=${APP_ID}
Terminal=false
Categories=Utility;Accessibility;AudioVideo;
Keywords=AI;Voice;Assistant;Automation;Geno;
StartupWMClass=Geno
StartupNotify=true
EOF
cp "${APPDIR}/${APP_ID}.desktop" "${APPDIR}/usr/share/applications/${APP_ID}.desktop"

if [[ -f "${PROJECT_ROOT}/data/${APP_ID}.metainfo.xml" ]]; then
    cp "${PROJECT_ROOT}/data/${APP_ID}.metainfo.xml" "${APPDIR}/usr/share/metainfo/${APP_ID}.metainfo.xml"
fi

ICON_SRC="${PROJECT_ROOT}/src/assets/icons/logo.png"
if [[ -f "${ICON_SRC}" ]]; then
    "${VENV_SRC}/bin/python3" - "${ICON_SRC}" "${APPDIR}" "${APP_ID}" <<'PY'
import sys
from pathlib import Path
from PIL import Image

src = Path(sys.argv[1])
appdir = Path(sys.argv[2])
app_id = sys.argv[3]
resample = getattr(Image, "Resampling", Image).LANCZOS
with Image.open(src) as im:
    rgba = im.convert("RGBA")
    icon256 = rgba.resize((256, 256), resample)
    icon256.save(appdir / f"{app_id}.png", format="PNG")
    icon256.save(appdir / ".DirIcon", format="PNG")
    icon256.save(appdir / "usr" / "share" / "icons" / "hicolor" / "256x256" / "apps" / f"{app_id}.png", format="PNG")
PY
fi

# AppRun entrypoint: sets relative paths from APPDIR so the AppImage works from any directory
cat > "${APPDIR}/AppRun" <<'EOF'
#!/bin/sh
HERE="$(dirname "$(readlink -f "$0")")"
export APPDIR="${HERE}"
export PYTHONHOME="${HERE}/usr/geno/python"
export PYTHONPATH="${HERE}/usr/geno/src${PYTHONPATH:+:$PYTHONPATH}"
_geno_ld="${HERE}/usr/geno/python/lib"
if ! ldconfig -p 2>/dev/null | grep -q 'libportaudio\.so\.2'; then
    _geno_ld="${HERE}/usr/geno/lib:${_geno_ld}"
fi
export LD_LIBRARY_PATH="${_geno_ld}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for _d in "${HERE}"/usr/geno/python/lib/tcl[0-9]*.[0-9]*; do
    [ -d "$_d" ] && export TCL_LIBRARY="$_d" && break
done
for _d in "${HERE}"/usr/geno/python/lib/tk[0-9]*.[0-9]*; do
    [ -d "$_d" ] && export TK_LIBRARY="$_d" && break
done
export PATH="${HERE}/usr/geno/python/bin:${PATH}"
exec "${HERE}/usr/geno/python/bin/python3" "${HERE}/usr/geno/main.py" "$@"
EOF
chmod 0755 "${APPDIR}/AppRun"

SQUASH_IMG="${STAGE_ROOT}/geno.squashfs"
OUT_APPIMAGE="${DIST_DIR}/GENO-${VERSION}-${ARCH}.AppImage"

echo "==> Creating SquashFS filesystem (zstd compression)..."
mksquashfs "${APPDIR}" "${SQUASH_IMG}" -root-owned -noappend -comp zstd -Xcompression-level 15 -no-xattrs -quiet

echo "==> Assembling Type-2 AppImage ${OUT_APPIMAGE}..."
cat "${RUNTIME_BIN}" "${SQUASH_IMG}" > "${OUT_APPIMAGE}"
chmod 0755 "${OUT_APPIMAGE}"

echo "==> Done!"
ls -lh "${OUT_APPIMAGE}"
