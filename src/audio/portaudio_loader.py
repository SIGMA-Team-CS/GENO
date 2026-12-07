"""Ensure `sounddevice` always discovers PortAudio on Linux (bundled or host).

Why this exists:
`sounddevice` calls `ctypes.util.find_library('portaudio')`, which on Linux only
searches `/sbin/ldconfig -p` (system cache) and `gcc`/`ld` (unversioned `.so`).
When GENO runs from a `.deb` (`/opt/geno`) or `AppImage` (`$APPDIR/usr/geno`) on
a fresh machine without host `libportaudio2` installed, `find_library('portaudio')`
returns `None` even when `LD_LIBRARY_PATH` contains our bundled `libportaudio.so.2`!

Calling `ensure_portaudio_findable()` before importing `sounddevice` wraps
`ctypes.util.find_library` so it falls back cleanly to:
  1. `LD_LIBRARY_PATH` directories
  2. Bundled GENO lib dirs (`/opt/geno/lib`, `$APPDIR/usr/geno/lib`, `<PROJECT_ROOT>/lib`)
  3. Standard Linux multiarch library paths (`/usr/lib/x86_64-linux-gnu`, etc.)
and pre-loads bundled transitive deps (`libdb-5.3.so`, `libjack.so.0`) with
`RTLD_GLOBAL` when using a bundled `libportaudio.so.2`.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from pathlib import Path
from typing import Optional

_PATCHED = False
_ORIG_FIND_LIBRARY = ctypes.util.find_library


def _candidate_portaudio_paths() -> list[Path]:
    dirs: list[Path] = []

    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    for entry in ld_path.split(os.pathsep):
        entry = entry.strip()
        if entry:
            dirs.append(Path(entry))

    appdir = os.environ.get("APPDIR", "").strip()
    if appdir:
        dirs.append(Path(appdir) / "usr" / "geno" / "lib")

    # Relative to src/audio/portaudio_loader.py -> <root>/lib
    try:
        project_root = Path(__file__).resolve().parents[2]
        dirs.append(project_root / "lib")
    except Exception:
        pass

    dirs.extend(
        [
            Path("/opt/geno/lib"),
            Path("/usr/lib/x86_64-linux-gnu"),
            Path("/usr/lib/aarch64-linux-gnu"),
            Path("/usr/lib64"),
            Path("/usr/lib"),
            Path("/usr/local/lib"),
        ]
    )

    seen: set[str] = set()
    candidates: list[Path] = []
    for directory in dirs:
        for filename in ("libportaudio.so.2", "libportaudio.so"):
            cand = directory / filename
            key = str(cand)
            if key not in seen:
                seen.add(key)
                candidates.append(cand)
    return candidates


def _preload_bundled_deps(lib_dir: Path) -> None:
    """Pre-load bundled transitive deps (libdb-5.3.so, libjack.so.0) when needed."""
    mode = getattr(ctypes, "RTLD_GLOBAL", 0)
    for dep_name in ("libdb-5.3.so", "libjack.so.0"):
        dep_path = lib_dir / dep_name
        if dep_path.is_file():
            try:
                ctypes.CDLL(str(dep_path), mode=mode)
            except OSError:
                pass


def find_portaudio_library() -> Optional[str]:
    """Return a loadable path/soname for PortAudio on Linux, or `None`."""
    found = _ORIG_FIND_LIBRARY("portaudio")
    if found:
        return found

    if not sys.platform.startswith("linux"):
        return None

    for cand in _candidate_portaudio_paths():
        if not cand.is_file():
            continue
        _preload_bundled_deps(cand.parent)
        try:
            ctypes.CDLL(str(cand))
            return str(cand)
        except OSError:
            continue
    return None


def ensure_portaudio_findable() -> None:
    """Idempotently patch `ctypes.util.find_library` for bundled Linux PortAudio."""
    global _PATCHED
    if _PATCHED or not sys.platform.startswith("linux"):
        return

    def _patched_find_library(name: str) -> Optional[str]:
        result = _ORIG_FIND_LIBRARY(name)
        if result is not None:
            return result
        if name == "portaudio":
            return find_portaudio_library()
        return None

    ctypes.util.find_library = _patched_find_library
    _PATCHED = True
