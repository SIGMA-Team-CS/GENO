#!/usr/bin/env python3
"""Download & cache portable Python 3.14 (`python-build-standalone`) and AppImage type2 runtime.

Files are saved under `packaging/cache/` so subsequent `.deb` and `AppImage` builds
run completely offline without re-downloading.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RUNTIME_PATH = CACHE_DIR / "runtime-x86_64"
PY_TARBALL_PATH = CACHE_DIR / "cpython-3.14-x86_64-linux.tar.gz"
TK_XFT_TARBALL_PATH = CACHE_DIR / "tk86-xft-x86_64-linux.tar.gz"


def _curl_download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest.name} ...", flush=True)
    subprocess.run(
        [
            "curl",
            "-fL",
            "--retry", "4",
            "--retry-delay", "2",
            "-C", "-",
            "-A", "geno-packager/0.1.0",
            "-o", str(tmp),
            url,
        ],
        check=True,
    )
    os.replace(tmp, dest)
    print(f"  Saved {dest.stat().st_size / (1024 * 1024):.1f} MB", flush=True)


def ensure_appimage_runtime() -> Path:
    if RUNTIME_PATH.is_file() and RUNTIME_PATH.stat().st_size > 100_000:
        print(f"Using cached AppImage runtime: {RUNTIME_PATH}")
        RUNTIME_PATH.chmod(0o755)
        return RUNTIME_PATH
    url = "https://github.com/AppImage/type2-runtime/releases/download/continuous/runtime-x86_64"
    _curl_download(url, RUNTIME_PATH)
    RUNTIME_PATH.chmod(0o755)
    return RUNTIME_PATH


def ensure_standalone_python(minor: str = "3.14") -> Path:
    if PY_TARBALL_PATH.is_file() and PY_TARBALL_PATH.stat().st_size > 10_000_000:
        print(f"Using cached standalone Python: {PY_TARBALL_PATH}")
        return PY_TARBALL_PATH

    api_url = "https://api.github.com/repos/astral-sh/python-build-standalone/releases/latest"
    print("Querying latest astral-sh/python-build-standalone release...", flush=True)
    cmd = ["curl", "-fsSL", "--retry", "4", "-A", "geno-packager/0.1.0"]
    gh_token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if gh_token:
        cmd.extend(["-H", f"Authorization: Bearer {gh_token}"])
    cmd.append(api_url)
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
    )
    rel = json.loads(proc.stdout)

    target_url = ""
    for asset in rel.get("assets", []):
        name = str(asset.get("name") or "")
        if (
            name.startswith(f"cpython-{minor}.")
            and "x86_64-unknown-linux-gnu-install_only_stripped.tar.gz" in name
        ):
            target_url = str(asset.get("browser_download_url") or "")
            break

    if not target_url:
        raise RuntimeError(f"Could not find cpython-{minor} install_only_stripped asset in latest release.")

    _curl_download(target_url, PY_TARBALL_PATH)
    return PY_TARBALL_PATH


def ensure_xft_tk86() -> Path:
    """Download Xft/Fontconfig-enabled Tcl/Tk 8.6 (conda-forge linux-64, low GLIBC).

    `python-build-standalone` compiles Tk WITHOUT Xft/FreeType on Linux, which breaks
    CustomTkinter anti-aliased fonts, Arabic glyphs, and rounded shape fonts.
    Swapping in Xft-enabled libtcl8.6/libtk8.6 + `_tkinter` fixes GUI rendering across distros.
    """
    if TK_XFT_TARBALL_PATH.is_file() and TK_XFT_TARBALL_PATH.stat().st_size > 1_000_000:
        print(f"Using cached Xft Tcl/Tk 8.6: {TK_XFT_TARBALL_PATH}")
        return TK_XFT_TARBALL_PATH

    import shutil
    import tempfile
    import zipfile

    api_url = "https://api.anaconda.org/package/conda-forge/tk/files"
    print("Querying conda-forge Xft-enabled tk 8.6 package...", flush=True)
    proc = subprocess.run(
        ["curl", "-fsSL", "--retry", "4", "-A", "geno-packager/0.1.0", api_url],
        capture_output=True,
        text=True,
        check=True,
    )
    files = json.loads(proc.stdout)

    # Select newest Xft-enabled linux-64 tk 8.6 package (explicitly exclude `noxft`!)
    candidates = []
    for item in files:
        bn = str(item.get("basename") or "")
        ver = str(item.get("version") or "")
        bn_low = bn.lower()
        if not bn_low.startswith("linux-64/tk-8.6."):
            continue
        if not (bn_low.endswith(".conda") or bn_low.endswith(".tar.bz2")):
            continue
        if "noxft" in bn_low:
            continue
        attrs = item.get("attrs") or {}
        depends = " ".join(str(d) for d in (attrs.get("depends") or [])).lower()
        has_xft = ("_xft" in bn_low) or ("-xft" in bn_low) or ("xft" in depends) or ("fontconfig" in depends)
        ver_tuple = tuple(int(p) for p in ver.split(".") if p.isdigit())
        build_num = int(attrs.get("build_number") or 0)
        dl = str(item.get("download_url") or "")
        if dl.startswith("//"):
            dl = "https:" + dl
        elif dl.startswith("/"):
            dl = "https://anaconda.org" + dl
        if dl and has_xft:
            candidates.append((ver_tuple, build_num, bn, dl))

    if not candidates:
        raise RuntimeError("Could not find an Xft-enabled linux-64 tk 8.6 package on conda-forge.")

    candidates.sort(reverse=True)
    ver_tuple, build_num, bn, dl_url = candidates[0]
    print(f"Selected conda-forge Xft tk: {bn}", flush=True)

    with tempfile.TemporaryDirectory(prefix="geno-tk-fetch.") as tmpdir:
        tmp_path = Path(tmpdir)
        raw_pkg = tmp_path / Path(bn).name
        _curl_download(dl_url, raw_pkg)

        extract_dir = tmp_path / "extracted"
        extract_dir.mkdir()
        if raw_pkg.name.endswith(".conda"):
            with zipfile.ZipFile(raw_pkg, "r") as zf:
                pkg_members = [m for m in zf.namelist() if m.startswith("pkg-") and ".tar." in m]
                if not pkg_members:
                    raise RuntimeError(f"Unexpected .conda archive layout in {raw_pkg.name}")
                inner = zf.extract(pkg_members[0], path=tmp_path)
            subprocess.run(["tar", "-xf", str(inner), "-C", str(extract_dir)], check=True)
        else:
            subprocess.run(["tar", "-xjf", str(raw_pkg), "-C", str(extract_dir)], check=True)

        # Keep only lib/libtcl8.6*, lib/libtk8.6*, lib/tcl8.6, lib/tk8.6
        out_stage = tmp_path / "stage"
        (out_stage / "lib").mkdir(parents=True)
        src_lib = extract_dir / "lib"
        for pattern in ("libtcl8.6*", "libtk8.6*"):
            for p in src_lib.glob(pattern):
                if p.is_symlink() or p.is_file():
                    shutil.copy2(p, out_stage / "lib" / p.name, follow_symlinks=True)
        for sub in ("tcl8.6", "tk8.6"):
            if (src_lib / sub).is_dir():
                shutil.copytree(src_lib / sub, out_stage / "lib" / sub)

        # Hard verification: confirm libtk8.6.so actually links against libXft & libfontconfig!
        libtk = out_stage / "lib" / "libtk8.6.so"
        ldd_out = subprocess.run(["ldd", str(libtk)], capture_output=True, text=True, check=True).stdout
        if "libXft" not in ldd_out or "libfontconfig" not in ldd_out:
            raise RuntimeError(f"Downloaded libtk8.6.so is missing Xft/Fontconfig!\n{ldd_out}")

        tmp_tar = TK_XFT_TARBALL_PATH.with_suffix(".tar.gz.part")
        subprocess.run(
            ["tar", "-czf", str(tmp_tar), "-C", str(out_stage), "lib"],
            check=True,
        )
        os.replace(tmp_tar, TK_XFT_TARBALL_PATH)
        print(f"  Cached Xft Tcl/Tk 8.6 -> {TK_XFT_TARBALL_PATH.name} ({TK_XFT_TARBALL_PATH.stat().st_size / (1024*1024):.1f} MB)", flush=True)

    return TK_XFT_TARBALL_PATH


if __name__ == "__main__":
    ensure_appimage_runtime()
    ensure_standalone_python("3.14")
    ensure_xft_tk86()
    print("All runtime packaging assets cached in:", CACHE_DIR)
