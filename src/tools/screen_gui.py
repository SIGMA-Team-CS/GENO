"""TOOL: screen_controller

Modern Linux visual screen automation tool (Wayland + X11) for GENO.

Acts as the visual fallback layer whenever AT-SPI2 (`linux_app_controller`) or
Playwright (`web_app_controller` / `firefox_controller`) cannot inspect or
interact with an on-screen UI (e.g., YouTube video thumbnails/controls, custom
settings dialogs, canvas/Qt/Electron widgets without accessibility labels).

Architecture (clean-room GENO design):
- Screenshot capture: auto-selects Wayland (`gnome-screenshot`, `grim`,
  `spectacle`, GNOME Shell D-Bus) or X11 (`mss`, `scrot`, `gnome-screenshot`,
  ImageMagick `import`, `PIL.ImageGrab`).
- Text grounding (OCR): parses bounding boxes via `tesseract` CLI (with
  automatic `ara+eng` detection when Arabic tessdata is installed), or optional
  `rapidocr_onnxruntime` / `easyocr`, grouping words into clean lines with
  exact center `(x, y)` coordinates and Arabic/English-aware fuzzy matching.
- Mouse & keyboard input: auto-selects kernel-level `ydotool` (Wayland + X11),
  GNOME Wayland `dogtail.rawinput` (`PonytailHelper`), `wtype` (wlroots), or
  `xdotool` / `pyautogui` (X11).
- Unicode / Arabic typing: automatically copies non-ASCII text via `wl-copy`
  (Wayland) or `xclip`/`xsel` (X11) and pastes with `Ctrl+V` so Arabic and
  special characters never break.
"""

from __future__ import annotations

import ast
import difflib
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Linux evdev keycodes (for `ydotool key <code>:1 <code>:0`)
# Reference: linux/input-event-codes.h
# ---------------------------------------------------------------------------
_EVDEV_KEYCODES: Dict[str, int] = {
    "esc": 1,
    "escape": 1,
    "1": 2, "2": 3, "3": 4, "4": 5, "5": 6, "6": 7, "7": 8, "8": 9, "9": 10, "0": 11,
    "minus": 12, "-": 12,
    "equal": 13, "=": 13,
    "backspace": 14,
    "tab": 15,
    "q": 16, "w": 17, "e": 18, "r": 19, "t": 20, "y": 21, "u": 22, "i": 23, "o": 24, "p": 25,
    "enter": 28, "return": 28,
    "ctrl": 29, "control": 29, "lctrl": 29, "control_l": 29,
    "a": 30, "s": 31, "d": 32, "f": 33, "g": 34, "h": 35, "j": 36, "k": 37, "l": 38,
    "shift": 42, "lshift": 42, "shift_l": 42,
    "z": 44, "x": 45, "c": 46, "v": 47, "b": 48, "n": 49, "m": 50,
    "comma": 51, ",": 51,
    "dot": 52, "period": 52, ".": 52,
    "slash": 53, "/": 53,
    "alt": 56, "lalt": 56, "alt_l": 56,
    "space": 57,
    "f1": 59, "f2": 60, "f3": 61, "f4": 62, "f5": 63, "f6": 64,
    "f7": 65, "f8": 66, "f9": 67, "f10": 68, "f11": 87, "f12": 88,
    "home": 102, "up": 103, "pageup": 104, "page_up": 104,
    "left": 105, "right": 106, "end": 107, "down": 108,
    "pagedown": 109, "page_down": 109, "insert": 110, "delete": 111, "del": 111,
    "super": 125, "win": 125, "meta": 125, "super_l": 125,
}

_XDOTOOL_KEY_MAP: Dict[str, str] = {
    "ctrl": "ctrl", "control": "ctrl",
    "alt": "alt", "shift": "shift",
    "super": "Super_L", "win": "Super_L", "meta": "Super_L",
    "enter": "Return", "return": "Return",
    "esc": "Escape", "escape": "Escape",
    "tab": "Tab", "backspace": "BackSpace",
    "space": "space", "delete": "Delete", "del": "Delete",
    "up": "Up", "down": "Down", "left": "Left", "right": "Right",
    "home": "Home", "end": "End",
    "pageup": "Prior", "page_up": "Prior",
    "pagedown": "Next", "page_down": "Next",
}

_DOGTAIL_MOD_MAP: Dict[str, str] = {
    "ctrl": "<Control>", "control": "<Control>",
    "alt": "<Alt>",
    "shift": "<Shift>",
    "super": "<Super>", "win": "<Super>", "meta": "<Super>",
}

_DOGTAIL_KEY_MAP: Dict[str, str] = {
    "enter": "Return", "return": "Return",
    "esc": "Escape", "escape": "Escape",
    "tab": "Tab", "backspace": "BackSpace",
    "space": "space", "delete": "Delete", "del": "Delete",
    "up": "Up", "down": "Down", "left": "Left", "right": "Right",
    "home": "Home", "end": "End",
    "pageup": "Page_Up", "page_up": "Page_Up",
    "pagedown": "Page_Down", "page_down": "Page_Down",
}

_ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def _normalize_search_text(text: str) -> str:
    """Normalize English/Arabic text for resilient OCR fuzzy matching."""
    cleaned = _ARABIC_DIACRITICS_RE.sub("", (text or "").strip().lower())
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )
    return " ".join(cleaned.split())


@dataclass
class OCRBox:
    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float = 100.0
    role: str = "TEXT"

    @property
    def cx(self) -> int:
        return self.left + self.width // 2

    @property
    def cy(self) -> int:
        return self.top + self.height // 2

    @property
    def center(self) -> Tuple[int, int]:
        return (self.cx, self.cy)

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


# ---------------------------------------------------------------------------
# Environment & Backend Capability Detection
# ---------------------------------------------------------------------------

_SNAP_GTK_ENV_VARS = (
    "GSETTINGS_SCHEMA_DIR",
    "GTK_PATH",
    "GTK_EXE_PREFIX",
    "GTK_IM_MODULE_FILE",
    "GDK_PIXBUF_MODULEDIR",
    "GDK_PIXBUF_MODULE_FILE",
)


def _clean_desktop_env() -> Dict[str, str]:
    """Return a clean Linux desktop environment (strips Snap GTK leaks & fills runtime D-Bus vars)."""
    env = os.environ.copy()
    for var in _SNAP_GTK_ENV_VARS:
        if "/snap/" in env.get(var, ""):
            env.pop(var, None)
    if "XDG_DATA_DIRS_VSCODE_SNAP_ORIG" in env:
        env["XDG_DATA_DIRS"] = env["XDG_DATA_DIRS_VSCODE_SNAP_ORIG"]

    uid = os.getuid() if hasattr(os, "getuid") else 1000
    runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
    if os.path.isdir(runtime_dir):
        env.setdefault("XDG_RUNTIME_DIR", runtime_dir)
        bus_sock = os.path.join(runtime_dir, "bus")
        if not env.get("DBUS_SESSION_BUS_ADDRESS") and os.path.exists(bus_sock):
            env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus_sock}"
        if not env.get("WAYLAND_DISPLAY"):
            for cand in ("wayland-0", "wayland-1"):
                if os.path.exists(os.path.join(runtime_dir, cand)):
                    env["WAYLAND_DISPLAY"] = cand
                    break
    return env


def _session_type() -> str:
    stype = (os.environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    if stype in ("wayland", "x11"):
        return stype
    if os.environ.get("WAYLAND_DISPLAY"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "unknown"


def _ydotool_env() -> Dict[str, str]:
    env = os.environ.copy()
    if not env.get("YDOTOOL_SOCKET"):
        uid = os.getuid() if hasattr(os, "getuid") else 1000
        for candidate in (
            f"/run/user/{uid}/.ydotool_socket",
            "/tmp/.ydotool_socket",
            "/run/ydotoold/socket",
        ):
            if os.path.exists(candidate):
                env["YDOTOOL_SOCKET"] = candidate
                break
    return env


def _ydotool_ready() -> bool:
    if not shutil.which("ydotool"):
        return False
    env = _ydotool_env()
    sock = env.get("YDOTOOL_SOCKET", "")
    if sock and os.path.exists(sock):
        return True
    # Older ydotool 0.1.x accesses /dev/uinput directly without a socket
    return os.access("/dev/uinput", os.W_OK)


def _has_python_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _dogtail_rawinput_module():
    """Return `dogtail.rawinput` with PonytailHelper initialized if usable, else None."""
    try:
        try:
            from .app_inspector import _load_dogtail_rawinput
        except ImportError:
            from app_inspector import _load_dogtail_rawinput  # type: ignore[no-redef]

        _load_dogtail_rawinput()
        import dogtail.rawinput as ri  # type: ignore[import-untyped]
        return ri
    except Exception:
        return None


def detect_display_capabilities() -> Dict[str, Any]:
    """Detect available Linux screenshot, OCR, mouse/keyboard, and clipboard backends."""
    stype = _session_type()

    screenshot_backends: List[str] = []
    if stype == "wayland":
        screenshot_backends.append("xdg_desktop_portal")
        for tool in ("gnome-screenshot", "grim", "spectacle", "gdbus"):
            if shutil.which(tool):
                screenshot_backends.append(tool)
    else:
        if _has_python_module("mss"):
            screenshot_backends.append("mss")
        for tool in ("scrot", "gnome-screenshot", "import"):
            if shutil.which(tool):
                screenshot_backends.append(tool)
        if _has_python_module("PIL.ImageGrab"):
            screenshot_backends.append("pil_imagegrab")

    ocr_backends: List[str] = []
    if shutil.which("tesseract"):
        ocr_backends.append("tesseract")
    if _has_python_module("rapidocr_onnxruntime"):
        ocr_backends.append("rapidocr_onnxruntime")
    if _has_python_module("easyocr"):
        ocr_backends.append("easyocr")

    input_backends: List[str] = []
    if stype == "wayland":
        input_backends.append("xdg_remote_desktop")
    if _ydotool_ready():
        input_backends.append("ydotool")
    if stype == "x11" and shutil.which("xdotool"):
        input_backends.append("xdotool")
    if shutil.which("wtype") and stype == "wayland":
        input_backends.append("wtype")
    if _has_python_module("pyautogui") and stype == "x11":
        input_backends.append("pyautogui")
    # Dogtail rawinput can drive GNOME Wayland (via ponytail) or X11 (via AT-SPI)
    if _has_python_module("dogtail"):
        input_backends.append("dogtail_rawinput")

    clipboard_backends: List[str] = []
    if stype == "wayland" and shutil.which("wl-copy"):
        clipboard_backends.append("wl-clipboard")
    for tool in ("xclip", "xsel"):
        if shutil.which(tool):
            clipboard_backends.append(tool)

    return {
        "session_type": stype,
        "screenshot": screenshot_backends,
        "ocr": ocr_backends,
        "input": input_backends,
        "clipboard": clipboard_backends,
    }


# ---------------------------------------------------------------------------
# Screenshot Capture (Wayland XDG Desktop Portal + GNOME/wlroots + X11)
# ---------------------------------------------------------------------------

def _capture_via_xdg_portal(dest: Path, *, timeout_sec: float = 12.0) -> Tuple[bool, str]:
    """Capture a Wayland screenshot via official `org.freedesktop.portal.Screenshot` D-Bus API.

    Works on modern GNOME 45-50+ (Ubuntu 24.04 / 26.04) where `org.gnome.Shell.Screenshot`
    is restricted and legacy `gnome-screenshot` hangs.
    """
    if "/usr/lib/python3/dist-packages" not in sys.path:
        sys.path.append("/usr/lib/python3/dist-packages")
    try:
        import gi  # type: ignore[import-untyped]

        gi.require_version("Gio", "2.0")
        gi.require_version("GLib", "2.0")
        from gi.repository import Gio, GLib  # type: ignore[import-untyped]
    except Exception as exc:
        return False, f"PyGObject Gio/GLib unavailable ({exc})"

    # Ensure D-Bus env vars are present in process env for Gio.bus_get_sync
    clean_env = _clean_desktop_env()
    for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "WAYLAND_DISPLAY"):
        if k in clean_env and not os.environ.get(k):
            os.environ[k] = clean_env[k]

    ctx = GLib.MainContext.new()
    ctx.push_thread_default()
    sub_id = 0
    bus = None
    try:
        bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        unique_name = (bus.get_unique_name() or "").lstrip(":").replace(".", "_")
        token = f"geno_shot_{secrets.token_hex(6)}"
        expected_path = f"/org/freedesktop/portal/desktop/request/{unique_name}/{token}"
        actual_path: Dict[str, str] = {"path": expected_path}
        outcome: Dict[str, Any] = {"done": False, "code": -1, "uri": "", "err": ""}

        loop = GLib.MainLoop(ctx)

        def _on_response(_conn, _sender, obj_path, _iface, _signal, params):
            if obj_path not in (expected_path, actual_path["path"]):
                return
            try:
                code, results = params.unpack()
                outcome["done"] = True
                outcome["code"] = int(code)
                if isinstance(results, dict) and results.get("uri"):
                    outcome["uri"] = str(results["uri"])
            except Exception as exc:
                outcome["err"] = str(exc)
            finally:
                loop.quit()

        sub_id = bus.signal_subscribe(
            "org.freedesktop.portal.Desktop",
            "org.freedesktop.portal.Request",
            "Response",
            None,
            None,
            Gio.DBusSignalFlags.NONE,
            _on_response,
        )

        options = {
            "handle_token": GLib.Variant("s", token),
            "interactive": GLib.Variant("b", False),
        }
        ret = bus.call_sync(
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.Screenshot",
            "Screenshot",
            GLib.Variant("(sa{sv})", ("", options)),
            GLib.VariantType("(o)"),
            Gio.DBusCallFlags.NONE,
            5000,
            None,
        )
        req_obj_path = ret.unpack()[0]
        if req_obj_path:
            actual_path["path"] = str(req_obj_path)

        timeout_src = GLib.timeout_source_new(int(max(2.0, timeout_sec) * 1000))

        def _on_timeout(_data=None):
            outcome["err"] = "timed out waiting for portal screenshot response"
            loop.quit()
            return False

        timeout_src.set_callback(_on_timeout)
        timeout_src.attach(ctx)
        try:
            loop.run()
        finally:
            timeout_src.destroy()

        if not outcome["done"]:
            return False, outcome["err"] or "portal screenshot did not complete"
        if outcome["code"] != 0 or not outcome["uri"]:
            return False, f"portal screenshot denied/cancelled (code={outcome['code']})"

        parsed = urllib.parse.urlparse(outcome["uri"])
        src_path = Path(urllib.parse.unquote(parsed.path))
        if not src_path.is_file() or src_path.stat().st_size <= 100:
            return False, f"portal returned missing/empty file: {src_path}"

        shutil.copyfile(src_path, dest)
        # Remove the temporary auto-created Screenshot file from ~/Pictures so we don't spam it
        try:
            if src_path.resolve() != dest.resolve():
                src_path.unlink()
        except OSError:
            pass
        return True, ""
    except Exception as exc:
        return False, str(exc)
    finally:
        if bus is not None and sub_id:
            try:
                bus.signal_unsubscribe(sub_id)
            except Exception:
                pass
        ctx.pop_thread_default()


def _atspi_desktop_summary(max_items: int = 45) -> str:
    """Fallback desktop summary via AT-SPI2 when visual screenshot capture is blocked."""
    try:
        try:
            from .app_inspector import _load_dogtail_root
        except ImportError:
            from app_inspector import _load_dogtail_root  # type: ignore[no-redef]

        root = _load_dogtail_root()
        lines: List[str] = []
        for app in root.applications():
            aname = str(getattr(app, "name", "") or "").strip()
            if not aname or aname.lower() in ("gnome-shell", "mutter-x11-frames"):
                continue
            win_titles: List[str] = []
            for child in (getattr(app, "children", None) or [])[:6]:
                cname = str(getattr(child, "name", "") or "").strip()
                crole = str(getattr(child, "roleName", "") or "").strip().lower()
                if cname and crole in ("frame", "window", "dialog", "application"):
                    win_titles.append(cname)
            if win_titles:
                lines.append(f"- {aname}: {' | '.join(dict.fromkeys(win_titles))}")
            else:
                lines.append(f"- {aname}")
            if len(lines) >= max_items:
                break
        return "\n".join(lines)
    except Exception:
        # Portable `.deb`/`AppImage` fallback: query AT-SPI2 via host `/usr/bin/python3` bridge
        try:
            try:
                from .atspi_bridge import call_system_atspi
            except ImportError:
                from atspi_bridge import call_system_atspi  # type: ignore[no-redef]

            res = call_system_atspi({"action": "list_apps"})
            if res.get("ok"):
                lines = []
                for item in (res.get("apps") or [])[:max_items]:
                    aname = str(item.get("name") or "").strip()
                    if not aname or aname.lower() in ("gnome-shell", "mutter-x11-frames"):
                        continue
                    wins = [str(w).strip() for w in (item.get("windows") or []) if str(w).strip()]
                    lines.append(f"- {aname}: {' | '.join(dict.fromkeys(wins))}" if wins else f"- {aname}")
                return "\n".join(lines)
        except Exception:
            pass
        return ""


def capture_screenshot(output_path: Optional[str] = None) -> Tuple[Path, Tuple[int, int]]:
    """Capture the full Linux desktop screen and return `(path, (width, height))`."""
    from PIL import Image

    if output_path:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        fd, tmp_name = tempfile.mkstemp(prefix="geno_screen_", suffix=".png")
        os.close(fd)
        dest = Path(tmp_name)

    stype = _session_type()
    clean_env = _clean_desktop_env()
    errors: List[str] = []

    def _verify_file() -> Optional[Tuple[int, int]]:
        if dest.is_file() and dest.stat().st_size > 100:
            with Image.open(dest) as img:
                return img.size
        return None

    # Build ordered capture attempts appropriate for the active display server
    attempts: List[Tuple[str, Any]] = []

    if stype == "wayland":
        if shutil.which("gst-launch-1.0"):
            def _cap_pipewire():
                ok, err = _WAYLAND_RD.capture_frame(dest, timeout_sec=5.0)
                if not ok:
                    raise RuntimeError(err)
            attempts.append(("pipewire_screencast", _cap_pipewire))
        def _cap_portal():
            ok, err = _capture_via_xdg_portal(dest, timeout_sec=12.0)
            if not ok:
                raise RuntimeError(err)
        attempts.append(("xdg_desktop_portal", _cap_portal))
        if shutil.which("grim"):
            attempts.append(
                ("grim", lambda: subprocess.run(["grim", str(dest)], env=clean_env, capture_output=True, text=True, timeout=6))
            )
        if shutil.which("spectacle"):
            attempts.append(
                ("spectacle", lambda: subprocess.run(["spectacle", "-b", "-n", "-o", str(dest)], env=clean_env, capture_output=True, text=True, timeout=8))
            )
        if shutil.which("gnome-screenshot"):
            attempts.append(
                ("gnome-screenshot", lambda: subprocess.run(["gnome-screenshot", "-f", str(dest)], env=clean_env, capture_output=True, text=True, timeout=6))
            )
        if shutil.which("gdbus"):
            attempts.append(
                (
                    "gdbus_gnome_shell",
                    lambda: subprocess.run(
                        [
                            "gdbus", "call", "--session",
                            "--dest", "org.gnome.Shell.Screenshot",
                            "--object-path", "/org/gnome/Shell/Screenshot",
                            "--method", "org.gnome.Shell.Screenshot.Screenshot",
                            "false", "false", str(dest),
                        ],
                        env=clean_env,
                        capture_output=True,
                        text=True,
                        timeout=5,
                    ),
                )
            )
    else:
        if _has_python_module("mss"):
            def _cap_mss():
                import mss  # type: ignore[import-untyped]
                with mss.mss() as sct:
                    sct.shot(mon=1, output=str(dest))
            attempts.append(("mss", _cap_mss))
        if shutil.which("scrot"):
            attempts.append(
                ("scrot", lambda: subprocess.run(["scrot", "-o", str(dest)], env=clean_env, capture_output=True, text=True, timeout=6))
            )
        if shutil.which("gnome-screenshot"):
            attempts.append(
                ("gnome-screenshot", lambda: subprocess.run(["gnome-screenshot", "-f", str(dest)], env=clean_env, capture_output=True, text=True, timeout=6))
            )
        if shutil.which("import"):
            attempts.append(
                ("import", lambda: subprocess.run(["import", "-window", "root", str(dest)], env=clean_env, capture_output=True, text=True, timeout=6))
            )
        if _has_python_module("PIL.ImageGrab"):
            def _cap_pil():
                from PIL import ImageGrab
                img = ImageGrab.grab()
                img.save(dest, format="PNG")
            attempts.append(("PIL.ImageGrab", _cap_pil))

    for name, fn in attempts:
        try:
            res = fn()
            if isinstance(res, subprocess.CompletedProcess) and res.returncode != 0:
                errors.append(f"{name}: {(res.stderr or res.stdout or '').strip()[:120]}")
                continue
            dims = _verify_file()
            if dims:
                return dest, dims
            errors.append(f"{name}: produced empty image")
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    try:
        if not output_path and dest.exists():
            dest.unlink()
    except OSError:
        pass

    raise RuntimeError(
        f"Failed to capture screenshot on {stype}. Tried: {'; '.join(errors) or 'no backend installed'}."
    )


# ---------------------------------------------------------------------------
# OCR Text Grounding (Tesseract CLI / RapidOCR / EasyOCR)
# ---------------------------------------------------------------------------

def _pick_tesseract_lang() -> str:
    """Use `ara+eng` when Arabic tessdata is available, otherwise `eng`."""
    try:
        proc = subprocess.run(
            ["tesseract", "--list-langs"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        langs = {ln.strip().lower() for ln in (proc.stdout or "").splitlines() if ln.strip()}
        if "ara" in langs and "eng" in langs:
            return "ara+eng"
        if "ara" in langs:
            return "ara"
    except Exception:
        pass
    return "eng"


def _parse_tesseract_tsv(tsv_text: str, min_conf: float = 25.0) -> Tuple[List[OCRBox], List[OCRBox]]:
    """Parse Tesseract TSV into `(line_boxes, word_boxes)`."""
    word_boxes: List[OCRBox] = []
    line_groups: Dict[Tuple[int, int, int, int], List[OCRBox]] = {}

    lines = tsv_text.splitlines()
    if not lines:
        return [], []

    header = lines[0].split("\t")
    col_idx = {name: i for i, name in enumerate(header)}
    required = ("page_num", "block_num", "par_num", "line_num", "left", "top", "width", "height", "conf", "text")
    if any(k not in col_idx for k in required):
        return [], []

    for raw_line in lines[1:]:
        parts = raw_line.split("\t")
        if len(parts) <= col_idx["text"]:
            continue
        txt = parts[col_idx["text"]].strip()
        if not txt:
            continue
        try:
            conf = float(parts[col_idx["conf"]])
            if conf < min_conf:
                continue
            left = int(parts[col_idx["left"]])
            top = int(parts[col_idx["top"]])
            width = int(parts[col_idx["width"]])
            height = int(parts[col_idx["height"]])
            if width <= 0 or height <= 0:
                continue
            key = (
                int(parts[col_idx["page_num"]]),
                int(parts[col_idx["block_num"]]),
                int(parts[col_idx["par_num"]]),
                int(parts[col_idx["line_num"]]),
            )
        except ValueError:
            continue

        wb = OCRBox(text=txt, left=left, top=top, width=width, height=height, conf=conf)
        word_boxes.append(wb)
        line_groups.setdefault(key, []).append(wb)

    line_boxes: List[OCRBox] = []
    for _key, group in line_groups.items():
        group.sort(key=lambda b: b.left)
        min_l = min(b.left for b in group)
        min_t = min(b.top for b in group)
        max_r = max(b.right for b in group)
        max_b = max(b.bottom for b in group)
        avg_conf = sum(b.conf for b in group) / len(group)
        joined = " ".join(b.text for b in group)
        line_boxes.append(
            OCRBox(
                text=joined,
                left=min_l,
                top=min_t,
                width=max(1, max_r - min_l),
                height=max(1, max_b - min_t),
                conf=avg_conf,
            )
        )

    line_boxes.sort(key=lambda b: (b.top // 16, b.left))
    word_boxes.sort(key=lambda b: (b.top // 16, b.left))
    return line_boxes, word_boxes


def _get_logical_screen_size() -> Optional[Tuple[int, int]]:
    """Return logical desktop `(width, height)` on GNOME Wayland/X11 for HiDPI coordinate mapping."""
    if _WAYLAND_RD.stream_size:
        return _WAYLAND_RD.stream_size
    try:
        if "/usr/lib/python3/dist-packages" not in sys.path:
            sys.path.append("/usr/lib/python3/dist-packages")
        import gi  # type: ignore[import-untyped]

        gi.require_version("Gdk", "3.0")
        from gi.repository import Gdk  # type: ignore[import-untyped]

        disp = Gdk.Display.get_default()
        if disp is not None:
            mon = disp.get_primary_monitor() or (disp.get_monitor(0) if disp.get_n_monitors() > 0 else None)
            if mon is not None:
                geo = mon.get_geometry()
                if geo.width > 0 and geo.height > 0:
                    return int(geo.width), int(geo.height)
    except Exception:
        pass
    return None


def _scale_boxes_to_logical(
    boxes: List[OCRBox],
    shot_dims: Tuple[int, int],
    logical_dims: Optional[Tuple[int, int]],
) -> List[OCRBox]:
    """Map physical screenshot pixel boxes to logical pointer coordinates when HiDPI scaling is active."""
    if not logical_dims:
        return boxes
    sw, sh = shot_dims
    lw, lh = logical_dims
    if sw <= 0 or sh <= 0 or (sw == lw and sh == lh):
        return boxes
    sx = lw / float(sw)
    sy = lh / float(sh)
    return [
        OCRBox(
            text=b.text,
            left=int(round(b.left * sx)),
            top=int(round(b.top * sy)),
            width=max(1, int(round(b.width * sx))),
            height=max(1, int(round(b.height * sy))),
            conf=b.conf,
            role=b.role,
        )
        for b in boxes
    ]


def _preprocess_with_opencv(image_path: Path) -> Optional[Tuple[Path, float, bool]]:
    """Fast CPU-only OpenCV preprocessing for mixed Dark+Light Linux UIs.

    Pipeline (~20-45 ms on 1080p CPU, no GPU required):
    1. Estimate per-region background luminance via downsampled median blur
       (ignores thin text strokes and finds each panel/button's true background).
    2. Invert ONLY dark regions (`bg < 128`) so both dark sidebars/bars and
       light web pages become dark-text-on-light-background simultaneously.
    3. Apply CLAHE local contrast enhancement so faint gray/colored labels pop.
    4. Upscale 2x (`INTER_CUBIC`) + light unsharp mask for crisp Arabic & English glyphs.
    """
    try:
        import cv2  # type: ignore[import-not-found]
        import numpy as np
    except ImportError:
        return None

    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return None

    h, w = gray.shape[:2]

    # 1. Per-region background estimation (fast on 1/4th scale so even 28px-tall dark buttons
    #    on light pages are detected accurately while 2-4px text strokes are ignored)
    ds_w = max(32, w // 4)
    ds_h = max(32, h // 4)
    small = cv2.resize(gray, (ds_w, ds_h), interpolation=cv2.INTER_AREA)
    bg_small = cv2.medianBlur(small, 5)
    bg_map = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 2. Invert dark UI regions selectively so mixed dark+light screens both read cleanly
    dark_mask = bg_map < 128
    if np.any(dark_mask):
        normalized = gray.copy()
        normalized[dark_mask] = 255 - normalized[dark_mask]
    else:
        normalized = gray

    # 3. Local contrast normalization (helps muted labels & colored buttons)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    enhanced = clahe.apply(normalized)

    # 4. Upscale 2x for small UI fonts + subtle unsharp mask
    scale = 2.0 if w <= 2560 else 1.0
    if scale > 1.0:
        out_img = cv2.resize(
            enhanced,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        out_img = enhanced

    blurred = cv2.GaussianBlur(out_img, (0, 0), 1.0)
    sharp = cv2.addWeighted(out_img, 1.35, blurred, -0.35, 0)

    fd, tmp_name = tempfile.mkstemp(prefix="geno_ocr_", suffix=".pgm")
    os.close(fd)
    proc_path = Path(tmp_name)
    # Raw grayscale PGM skips PNG compression CPU cost (~5x faster write, native to Tesseract)
    if not cv2.imwrite(str(proc_path), sharp):
        try:
            proc_path.unlink()
        except OSError:
            pass
        return None
    return proc_path, scale, True


def _preprocess_for_tesseract(image_path: Path) -> Tuple[Path, float, bool, str]:
    """Improve Tesseract OCR accuracy on Dark, Light, and Mixed Linux UIs.

    Uses OpenCV (`cv2`) when installed (per-region dark/light normalization + CLAHE +
    2x cubic upscale + unsharp mask), falling back to Pillow if OpenCV is unavailable.
    Returns `(processed_path, scale_factor, should_unlink, prep_tag)`.
    """
    try:
        cv_res = _preprocess_with_opencv(image_path)
        if cv_res is not None:
            proc_path, scale, should_unlink = cv_res
            return proc_path, scale, should_unlink, "cv2"
    except Exception:
        pass

    try:
        from PIL import Image, ImageFilter, ImageOps
        import numpy as np
        from scipy.ndimage import median_filter

        with Image.open(image_path) as raw_img:
            gray_img = raw_img.convert("L")
            arr = np.asarray(gray_img, dtype=np.uint8)
            h, w = arr.shape[:2]

            # Per-region local background estimation (same mixed Dark+Light fix as OpenCV path)
            small = arr[::8, ::8]
            k = max(5, min(15, (min(small.shape) // 16) | 1))
            bg_small = median_filter(small, size=k)
            bg_map = np.asarray(
                Image.fromarray(bg_small).resize((w, h), getattr(Image, "Resampling", Image).BILINEAR),
                dtype=np.uint8,
            )
            dark_mask = bg_map < 128
            if np.any(dark_mask):
                norm = np.where(dark_mask, 255 - arr, arr).astype(np.uint8)
            else:
                norm = arr

            gray = ImageOps.autocontrast(Image.fromarray(norm, mode="L"), cutoff=1)

            scale = 2.0 if gray.width <= 2560 else 1.0
            if scale > 1.0:
                resampling = getattr(Image, "Resampling", Image).BICUBIC
                gray = gray.resize(
                    (int(round(gray.width * scale)), int(round(gray.height * scale))),
                    resampling,
                )
            gray = gray.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))

            fd, tmp_name = tempfile.mkstemp(prefix="geno_ocr_", suffix=".png")
            os.close(fd)
            proc_path = Path(tmp_name)
            gray.save(proc_path, format="PNG", compress_level=1)
            return proc_path, scale, True, "scipy"
    except Exception:
        return image_path, 1.0, False, "raw"


_INPUT_TEXT_HINTS = (
    "search", "find", "type", "enter", "filter", "email", "e-mail",
    "password", "username", "url", "address", "message", "ask",
    "بحث", "ابحث", "اكتب", "أكتب", "أدخل", "كلمة المرور", "البريد",
)


def _looks_like_input_hint(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return False
    return any(tok in low for tok in _INPUT_TEXT_HINTS)


def _annotate_ui_roles_with_opencv(image_path: Path, boxes: List[OCRBox]) -> None:
    """Classify OCR line boxes as interactive controls vs read-only text/labels.

    Mutates ``box.role`` in-place to one of:
    - ``BUTTON``: tight bordered or solid-fill button/pill/dropdown control
    - ``INPUT``: text entry / search field
    - ``ROW``: clickable settings / list / sidebar row container
    - ``LABEL``: static heading or field label adjacent to an interactive control
    - ``TEXT``: plain static text (default)

    Runs in ~10-20 ms on CPU and gracefully no-ops if OpenCV is unavailable.
    """
    if not boxes:
        return
    try:
        import cv2  # type: ignore[import-untyped]
        import numpy as np  # type: ignore[import-untyped]
    except Exception:
        return

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return
    img_h, img_w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Detect rectangular widget containers (buttons, inputs, clickable rows)
    # Low threshold (12, 36) catches subtle GNOME/Libadwaita dark-mode cards (e.g. #3d3d3d on #2c2c2c, Δ=17)
    # as well as crisp 1px row dividers inside grouped AdwPreferencesGroup cards.
    edges = cv2.Canny(gray, 12, 36)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # Deduplicate near-identical bounding rects (e.g. inner + outer 1px border)
    widget_rects: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 22 or h < 18:
            continue
        if h > 110 or w > int(img_w * 0.90):
            continue
        area = w * h
        if area < 480:
            continue
        # Ensure contour outlines a box/rounded-row (cap epsilon at 10px so wide 576x54 rows
        # never collapse their short vertical edges into 2-3 vertices!)
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, min(10.0, 0.03 * peri), True)
        if len(approx) < 4 or len(approx) > 16:
            continue
        widget_rects.append((x, y, w, h))

    # Sort smallest area first so we always find the tightest enclosing container
    widget_rects.sort(key=lambda r: r[2] * r[3])

    # Track which wide container (if any) enclosed each box for Pass 3
    box_container: List[Optional[Tuple[int, int, int, int]]] = [None] * len(boxes)

    def _median_border_bgr(l: int, t: int, r: int, b: int, pad_in: int, pad_out: int) -> Optional[Tuple["np.ndarray", float]]:
        """Sample BGR pixels in a rectangular ring `[pad_in .. pad_out]` around `(l, t, r, b)`."""
        x0 = max(0, l - pad_out)
        y0 = max(0, t - pad_out)
        x1 = min(img_w, r + pad_out)
        y1 = min(img_h, b + pad_out)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        ix0 = max(x0, l - pad_in)
        iy0 = max(y0, t - pad_in)
        ix1 = min(x1, r + pad_in)
        iy1 = min(y1, b + pad_in)
        strips = []
        if iy0 > y0:
            strips.append(img[y0:iy0, x0:x1].reshape(-1, 3))
        if y1 > iy1:
            strips.append(img[iy1:y1, x0:x1].reshape(-1, 3))
        if ix0 > x0 and iy1 > iy0:
            strips.append(img[iy0:iy1, x0:ix0].reshape(-1, 3))
        if x1 > ix1 and iy1 > iy0:
            strips.append(img[iy0:iy1, ix1:x1].reshape(-1, 3))
        if not strips:
            return None
        pts = np.concatenate(strips, axis=0)
        if pts.shape[0] < 12:
            return None
        return np.median(pts, axis=0).astype(np.float32), float(np.std(pts))

    # Pass 1 & 2: Contour-enclosed widgets + borderless solid-fill pills
    for idx, box in enumerate(boxes):
        cx, cy = box.cx, box.cy
        bx0, by0 = box.left, box.top
        bx1, by1 = box.left + box.width, box.top + box.height

        best_rect: Optional[Tuple[int, int, int, int]] = None
        for rx, ry, rw, rh in widget_rects:
            # Must enclose the box center and be visibly larger than the text itself
            if not (rx <= cx <= rx + rw and ry <= cy <= ry + rh):
                continue
            if rw < box.width + 6 or rh < box.height + 4:
                continue
            # Allow slight 2px OCR box overhang at edges
            if rx > bx0 + 4 or ry > by0 + 4 or (rx + rw) < bx1 - 4 or (ry + rh) < by1 - 4:
                continue
            best_rect = (rx, ry, rw, rh)
            break

        if best_rect is not None:
            rx, ry, rw, rh = best_rect
            box_container[idx] = best_rect
            is_hint = _looks_like_input_hint(box.text)

            if rw <= 340 and rh <= 68 and rw <= max(int(box.width * 3.8), box.width + 120):
                # Tight button/dropdown/input box
                if is_hint and rw >= 140:
                    box.role = "INPUT"
                else:
                    box.role = "BUTTON"
            elif rw >= 160 and 22 <= rh <= 96:
                # Wide input box or clickable settings/list row
                if is_hint:
                    box.role = "INPUT"
                elif rh <= 44 and box.width < rw * 0.45 and (bx0 - rx) <= 64:
                    # Slim left-aligned text field (typical 32-44px entry box) alone in container
                    others_in_rect = sum(
                        1
                        for j, ob in enumerate(boxes)
                        if j != idx and rx <= ob.cx <= rx + rw and ry <= ob.cy <= ry + rh
                    )
                    box.role = "INPUT" if others_in_rect == 0 else "ROW"
                else:
                    box.role = "ROW"
            continue

        # Pass 2: Borderless solid-fill button/pill (e.g. GTK4/Material accent buttons)
        if box.width <= 320 and box.height <= 44:
            inner_res = _median_border_bgr(bx0, by0, bx1, by1, pad_in=1, pad_out=5)
            outer_res = _median_border_bgr(bx0, by0, bx1, by1, pad_in=16, pad_out=26)
            if inner_res is not None and outer_res is not None:
                in_col, in_std = inner_res
                out_col, _ = outer_res
                diff = float(np.linalg.norm(in_col - out_col))
                if diff >= 24.0 and in_std <= 32.0:
                    box.role = "INPUT" if _looks_like_input_hint(box.text) else "BUTTON"

    # Pass 3: Adjacency / Label classification
    # Plain text sitting beside or directly above an interactive control is a read-only LABEL.
    # Also if a ROW box shares the same row with a tighter BUTTON/INPUT inside the same row,
    # demote the label-side text to LABEL so the agent clicks the actual button/input.
    interactive_indices = [
        i for i, b in enumerate(boxes) if b.role in ("BUTTON", "INPUT")
    ]
    all_clickable_indices = [
        i for i, b in enumerate(boxes) if b.role in ("BUTTON", "INPUT", "ROW")
    ]

    for idx, box in enumerate(boxes):
        if box.role == "TEXT":
            # Same-row neighbor to a BUTTON or INPUT (typical "Label   [Control]" layout)
            same_row_ctrl = False
            for j in interactive_indices:
                other = boxes[j]
                if abs(box.cy - other.cy) <= max(box.height, other.height, 26):
                    # Horizontal gap between them should be reasonable (same form row)
                    gap = max(other.left - (box.left + box.width), box.left - (other.left + other.width))
                    if -4 <= gap <= int(img_w * 0.55):
                        same_row_ctrl = True
                        break
            if same_row_ctrl:
                box.role = "LABEL"
                continue

            # Section/field heading directly above a clickable control (within 52px vertically)
            for j in all_clickable_indices:
                other = boxes[j]
                dy = other.top - (box.top + box.height)
                if 2 <= dy <= 52:
                    # Overlapping or left-aligned X coordinates
                    x_overlap = min(box.left + box.width, other.left + other.width) - max(box.left, other.left)
                    if x_overlap >= -24 or abs(box.left - other.left) <= 32:
                        box.role = "LABEL"
                        break

        elif box.role == "ROW":
            # If another element on this exact same row is a tighter BUTTON/INPUT,
            # this side of the row is the static label ("Language" next to "[English v]")
            for j in interactive_indices:
                other = boxes[j]
                if abs(box.cy - other.cy) <= max(box.height, other.height, 26):
                    c_self = box_container[idx]
                    if c_self is not None:
                        rx, ry, rw, rh = c_self
                        if rx <= other.cx <= rx + rw and ry <= other.cy <= ry + rh:
                            box.role = "LABEL"
                            break


def run_ocr(image_path: Path) -> Tuple[List[OCRBox], List[OCRBox], str]:
    """Run local OCR on `image_path`; returns `(line_boxes, word_boxes, backend_name)`."""
    if shutil.which("tesseract"):
        lang = _pick_tesseract_lang()
        ocr_img_path, scale, cleanup_tmp, prep_tag = _preprocess_for_tesseract(image_path)
        try:
            proc = subprocess.run(
                ["tesseract", str(ocr_img_path), "stdout", "--psm", "11", "-l", lang, "tsv"],
                capture_output=True,
                text=True,
                timeout=25,
            )
            if proc.returncode == 0 and proc.stdout:
                lines, words = _parse_tesseract_tsv(proc.stdout)
                if scale != 1.0:
                    inv = 1.0 / scale
                    lines = [
                        OCRBox(
                            text=b.text,
                            left=int(round(b.left * inv)),
                            top=int(round(b.top * inv)),
                            width=max(1, int(round(b.width * inv))),
                            height=max(1, int(round(b.height * inv))),
                            conf=b.conf,
                            role=b.role,
                        )
                        for b in lines
                    ]
                    words = [
                        OCRBox(
                            text=b.text,
                            left=int(round(b.left * inv)),
                            top=int(round(b.top * inv)),
                            width=max(1, int(round(b.width * inv))),
                            height=max(1, int(round(b.height * inv))),
                            conf=b.conf,
                            role=b.role,
                        )
                        for b in words
                    ]
                _annotate_ui_roles_with_opencv(image_path, lines)
                for wb in words:
                    wcx, wcy = wb.cx, wb.cy
                    for lb in lines:
                        if lb.left - 4 <= wcx <= lb.right + 4 and lb.top - 4 <= wcy <= lb.bottom + 4:
                            wb.role = lb.role
                            break
                backend_label = f"tesseract+{prep_tag} ({lang})" if prep_tag == "cv2" else f"tesseract ({lang})"
                return lines, words, backend_label
            raise RuntimeError(f"tesseract failed: {(proc.stderr or '').strip()[:200]}")
        finally:
            if cleanup_tmp:
                try:
                    ocr_img_path.unlink()
                except OSError:
                    pass

    if _has_python_module("rapidocr_onnxruntime"):
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

        engine = RapidOCR()
        result, _ = engine(str(image_path))
        boxes: List[OCRBox] = []
        for item in (result or []):
            poly, txt, score = item[0], str(item[1]).strip(), float(item[2])
            if not txt or score < 0.35:
                continue
            xs = [int(pt[0]) for pt in poly]
            ys = [int(pt[1]) for pt in poly]
            l, t, r, b = min(xs), min(ys), max(xs), max(ys)
            boxes.append(OCRBox(text=txt, left=l, top=t, width=max(1, r - l), height=max(1, b - t), conf=score * 100.0))
        boxes.sort(key=lambda b: (b.top // 16, b.left))
        _annotate_ui_roles_with_opencv(image_path, boxes)
        return boxes, boxes, "rapidocr_onnxruntime"

    if _has_python_module("easyocr"):
        import easyocr  # type: ignore[import-untyped]

        reader = easyocr.Reader(["en", "ar"], gpu=False, verbose=False)
        boxes = []
        for poly, txt, score in reader.readtext(str(image_path)):
            clean = str(txt).strip()
            if not clean or float(score) < 0.3:
                continue
            xs = [int(pt[0]) for pt in poly]
            ys = [int(pt[1]) for pt in poly]
            l, t, r, b = min(xs), min(ys), max(xs), max(ys)
            boxes.append(OCRBox(text=clean, left=l, top=t, width=max(1, r - l), height=max(1, b - t), conf=float(score) * 100.0))
        boxes.sort(key=lambda b: (b.top // 16, b.left))
        return boxes, boxes, "easyocr"

    raise RuntimeError(
        "No OCR engine is installed. Install Tesseract on Ubuntu with: "
        "`sudo apt install tesseract-ocr tesseract-ocr-ara` "
        "(or `pip install rapidocr-onnxruntime`)."
    )


def find_ocr_matches(
    query: str,
    line_boxes: Sequence[OCRBox],
    word_boxes: Sequence[OCRBox],
) -> List[OCRBox]:
    """Find OCR boxes matching `query` (exact -> word-boundary -> safe substring -> strict fuzzy).

    Avoids false positives like matching short query `'OS'` inside `'POST'` or fuzzy-matching
    `'Delete'` onto `'elemen'`.
    """
    norm_q = _normalize_search_text(query)
    if not norm_q:
        return list(line_boxes)

    short_query = len(norm_q) <= 3 and " " not in norm_q
    wb_re = re.compile(rf"(?<!\w){re.escape(norm_q)}(?!\w)", re.UNICODE)

    exact_word: List[OCRBox] = []
    exact_line: List[OCRBox] = []
    boundary_line: List[OCRBox] = []
    substr_word: List[OCRBox] = []
    substr_line: List[OCRBox] = []
    fuzzy: List[Tuple[float, OCRBox]] = []

    for wb in word_boxes:
        nw = _normalize_search_text(wb.text)
        if not nw:
            continue
        if nw == norm_q:
            exact_word.append(wb)
        elif not short_query and len(norm_q) >= 4 and norm_q in nw:
            substr_word.append(wb)

    for lb in line_boxes:
        nl = _normalize_search_text(lb.text)
        if not nl:
            continue
        if nl == norm_q:
            exact_line.append(lb)
        elif wb_re.search(nl):
            boundary_line.append(lb)
        elif not short_query and norm_q in nl and len(nl) <= max(len(norm_q) * 3, 28):
            substr_line.append(lb)
        elif not short_query and len(nl) >= 3:
            max_len = max(len(norm_q), len(nl))
            if abs(len(norm_q) - len(nl)) <= max(2, int(max_len * 0.35)):
                ratio = difflib.SequenceMatcher(None, norm_q, nl).ratio()
                if ratio >= 0.82:
                    fuzzy.append((ratio, lb))

    _ROLE_CLICK_PRIORITY = {"BUTTON": 0, "INPUT": 1, "ROW": 2, "TEXT": 3, "LABEL": 4}

    def _prioritize_clickable(boxes: List[OCRBox]) -> List[OCRBox]:
        if len(boxes) <= 1:
            return boxes
        # Prefer interactive controls over read-only labels/titles, and page content (cy >= 72)
        # over window titlebars/top panels (cy < 72) so clicking 'Region & Language' hits the row, not the headerbar.
        return sorted(
            boxes,
            key=lambda b: (
                _ROLE_CLICK_PRIORITY.get(getattr(b, "role", "TEXT") or "TEXT", 3),
                1 if b.cy < 72 else 0,
                b.top,
                b.left,
            ),
        )

    if exact_word:
        return _prioritize_clickable(exact_word)
    if exact_line:
        return _prioritize_clickable(exact_line)
    if boundary_line:
        return _prioritize_clickable(boundary_line)
    if substr_word and " " not in norm_q:
        return _prioritize_clickable(substr_word)
    if substr_line:
        return _prioritize_clickable(substr_line)
    if substr_word:
        return _prioritize_clickable(substr_word)
    if fuzzy:
        fuzzy.sort(
            key=lambda item: (
                _ROLE_CLICK_PRIORITY.get(getattr(item[1], "role", "TEXT") or "TEXT", 3),
                1 if item[1].cy < 72 else 0,
                -item[0],
            )
        )
        return [box for _, box in fuzzy]
    return []


# ---------------------------------------------------------------------------
# Clipboard Helpers (Wayland `wl-copy`/`wl-paste` + X11 `xclip`/`xsel`)
# ---------------------------------------------------------------------------

def _read_clipboard() -> Optional[str]:
    stype = _session_type()
    clean_env = _clean_desktop_env()
    cmds: List[List[str]] = []
    if stype == "wayland" and shutil.which("wl-paste"):
        cmds.append(["wl-paste", "--no-newline"])
    if shutil.which("xclip"):
        cmds.append(["xclip", "-o", "-selection", "clipboard"])
    if shutil.which("xsel"):
        cmds.append(["xsel", "--clipboard", "--output"])

    for cmd in cmds:
        try:
            proc = subprocess.run(cmd, env=clean_env, capture_output=True, text=True, timeout=2)
            if proc.returncode == 0:
                return proc.stdout
        except Exception:
            continue
    return None


def _write_clipboard(text: str) -> bool:
    stype = _session_type()
    clean_env = _clean_desktop_env()
    cmds: List[List[str]] = []
    if stype == "wayland" and shutil.which("wl-copy"):
        cmds.append(["wl-copy"])
    if shutil.which("xclip"):
        cmds.append(["xclip", "-selection", "clipboard"])
    if shutil.which("xsel"):
        cmds.append(["xsel", "--clipboard", "--input"])

    for cmd in cmds:
        try:
            # IMPORTANT: `wl-copy` and `xclip` fork a background selection server that inherits
            # stdout/stderr pipes. Using `DEVNULL` avoids hanging until timeout waiting for pipe EOF!
            proc = subprocess.run(
                cmd,
                input=text,
                text=True,
                env=clean_env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            if proc.returncode == 0:
                return True
        except Exception:
            continue
    return False


# ---------------------------------------------------------------------------
# Native Wayland Input via XDG Desktop Portal (`org.freedesktop.portal.RemoteDesktop`)
# ---------------------------------------------------------------------------

def _load_rd_restore_token() -> str:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        return (UserPreferenceManager.get_value("wayland_rd_restore_token", "") or "").strip()
    except Exception:
        return ""


def _save_rd_restore_token(token: str) -> None:
    try:
        from database.db_manager import DatabaseManager
        from database.user_preference import UserPreferenceManager

        if not DatabaseManager.is_connected():
            DatabaseManager.connect()
        UserPreferenceManager.update_preference("wayland_rd_restore_token", (token or "").strip())
    except Exception:
        pass


class _WaylandRemoteDesktopSession:
    """Persistent native GNOME/Wayland RemoteDesktop portal session for pixel-exact mouse & keys.

    Uses `org.freedesktop.portal.RemoteDesktop` + `org.freedesktop.portal.ScreenCast`
    (with `persist_mode=2` and saved `restore_token`) so after one-time user approval on
    Ubuntu 24.04/26.04 GNOME Wayland, clicks (left/right/middle), drags, wheel scrolling,
    and keyboard shortcuts execute natively without root or `ydotoold`.
    """

    _BTN_MAP = {"left": 272, "right": 273, "middle": 274}  # BTN_LEFT / BTN_RIGHT / BTN_MIDDLE

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._bus: Any = None
        self._session_handle: str = ""
        self._stream_id: Optional[int] = None
        self._stream_size: Optional[Tuple[int, int]] = None
        self._active: bool = False

    def _portal_call(
        self,
        bus: Any,
        ctx: Any,
        GLib: Any,
        Gio: Any,
        iface: str,
        method: str,
        variant_sig: str,
        args_tuple: Tuple[Any, ...],
        handle_token: str,
        timeout_sec: float = 15.0,
    ) -> Tuple[int, Dict[str, Any]]:
        unique = (bus.get_unique_name() or "").lstrip(":").replace(".", "_")
        expected_path = f"/org/freedesktop/portal/desktop/request/{unique}/{handle_token}"
        actual_path = {"path": expected_path}
        outcome: Dict[str, Any] = {"done": False, "code": -1, "results": {}, "err": ""}
        loop = GLib.MainLoop(ctx)

        def _on_resp(_conn, _sender, obj_path, _if, _sig, params):
            if obj_path not in (expected_path, actual_path["path"]):
                return
            try:
                code, results = params.unpack()
                outcome["done"] = True
                outcome["code"] = int(code)
                outcome["results"] = results if isinstance(results, dict) else {}
            except Exception as exc:
                outcome["err"] = str(exc)
            finally:
                loop.quit()

        sub_id = bus.signal_subscribe(
            "org.freedesktop.portal.Desktop",
            "org.freedesktop.portal.Request",
            "Response",
            None,
            None,
            Gio.DBusSignalFlags.NONE,
            _on_resp,
        )
        try:
            ret = bus.call_sync(
                "org.freedesktop.portal.Desktop",
                "/org/freedesktop/portal/desktop",
                iface,
                method,
                GLib.Variant(variant_sig, args_tuple),
                GLib.VariantType("(o)"),
                Gio.DBusCallFlags.NONE,
                5000,
                None,
            )
            req_path = ret.unpack()[0]
            if req_path:
                actual_path["path"] = str(req_path)

            t_src = GLib.timeout_source_new(int(max(2.0, timeout_sec) * 1000))

            def _on_timeout(_data=None):
                outcome["err"] = f"timed out waiting for {iface}.{method}"
                loop.quit()
                return False

            t_src.set_callback(_on_timeout)
            t_src.attach(ctx)
            try:
                loop.run()
            finally:
                t_src.destroy()
        finally:
            try:
                bus.signal_unsubscribe(sub_id)
            except Exception:
                pass

        if not outcome["done"]:
            raise RuntimeError(outcome["err"] or f"{iface}.{method} did not complete")
        return outcome["code"], outcome["results"]

    def _invalidate(self) -> None:
        self._active = False
        self._session_handle = ""
        self._stream_id = None

    def ensure_started(self) -> bool:
        with self._lock:
            if self._active and self._bus is not None and self._session_handle:
                return True

            if "/usr/lib/python3/dist-packages" not in sys.path:
                sys.path.append("/usr/lib/python3/dist-packages")
            try:
                import gi  # type: ignore[import-untyped]

                gi.require_version("Gio", "2.0")
                gi.require_version("GLib", "2.0")
                from gi.repository import Gio, GLib  # type: ignore[import-untyped]
            except Exception:
                return False

            clean_env = _clean_desktop_env()
            for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS", "WAYLAND_DISPLAY"):
                if k in clean_env and not os.environ.get(k):
                    os.environ[k] = clean_env[k]

            saved_token = _load_rd_restore_token()
            for attempt in range(2):
                ctx = GLib.MainContext.new()
                ctx.push_thread_default()
                try:
                    bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)

                    # 1. CreateSession
                    t1 = f"geno_rd_cs_{secrets.token_hex(5)}"
                    s_tok = f"geno_sess_{secrets.token_hex(5)}"
                    code, res = self._portal_call(
                        bus, ctx, GLib, Gio,
                        "org.freedesktop.portal.RemoteDesktop",
                        "CreateSession",
                        "(a{sv})",
                        ({"handle_token": GLib.Variant("s", t1), "session_handle_token": GLib.Variant("s", s_tok)},),
                        t1,
                        timeout_sec=8.0,
                    )
                    if code != 0 or not res.get("session_handle"):
                        return False
                    sess_handle = str(res["session_handle"])

                    # 2. SelectDevices (KEYBOARD=1 | POINTER=2 -> 3)
                    t2 = f"geno_rd_sd_{secrets.token_hex(5)}"
                    dev_opts: Dict[str, Any] = {
                        "handle_token": GLib.Variant("s", t2),
                        "types": GLib.Variant("u", 3),
                        "persist_mode": GLib.Variant("u", 2),
                    }
                    if saved_token:
                        dev_opts["restore_token"] = GLib.Variant("s", saved_token)
                    code, _ = self._portal_call(
                        bus, ctx, GLib, Gio,
                        "org.freedesktop.portal.RemoteDesktop",
                        "SelectDevices",
                        "(oa{sv})",
                        (sess_handle, dev_opts),
                        t2,
                        timeout_sec=8.0,
                    )
                    if code != 0:
                        return False

                    # 3. SelectSources on ScreenCast (MONITOR=1) so Start returns a stream_id
                    #    required for pixel-exact NotifyPointerMotionAbsolute!
                    #    IMPORTANT: On a combined RemoteDesktop session, xdg-desktop-portal
                    #    rejects `persist_mode` and `restore_token` on SelectSources (they
                    #    belong ONLY on RemoteDesktop.SelectDevices above!).
                    t3 = f"geno_rd_sc_{secrets.token_hex(5)}"
                    sc_opts: Dict[str, Any] = {
                        "handle_token": GLib.Variant("s", t3),
                        "types": GLib.Variant("u", 1),
                        "multiple": GLib.Variant("b", False),
                    }
                    try:
                        sc_code, _ = self._portal_call(
                            bus, ctx, GLib, Gio,
                            "org.freedesktop.portal.ScreenCast",
                            "SelectSources",
                            "(oa{sv})",
                            (sess_handle, sc_opts),
                            t3,
                            timeout_sec=8.0,
                        )
                        if sc_code != 0:
                            log.warning("ScreenCast.SelectSources returned code=%s", sc_code)
                    except Exception as exc:
                        log.warning("ScreenCast.SelectSources failed: %s", exc)

                    # 4. Start (may prompt once on first run; give user 45s to click Share)
                    t4 = f"geno_rd_st_{secrets.token_hex(5)}"
                    code, start_res = self._portal_call(
                        bus, ctx, GLib, Gio,
                        "org.freedesktop.portal.RemoteDesktop",
                        "Start",
                        "(osa{sv})",
                        (sess_handle, "", {"handle_token": GLib.Variant("s", t4)}),
                        t4,
                        timeout_sec=12.0 if saved_token else 45.0,
                    )
                    if code != 0:
                        if saved_token and attempt == 0:
                            # Stale restore token — clear and retry fresh prompt once
                            saved_token = ""
                            _save_rd_restore_token("")
                            continue
                        return False

                    stream_id = None
                    stream_size = None
                    streams = start_res.get("streams") or []
                    if streams and isinstance(streams, (list, tuple)):
                        first = streams[0]
                        if isinstance(first, (list, tuple)) and len(first) >= 1:
                            stream_id = int(first[0])
                            props = first[1] if len(first) >= 2 and isinstance(first[1], dict) else {}
                            sz = props.get("size")
                            if isinstance(sz, (list, tuple)) and len(sz) == 2:
                                stream_size = (int(sz[0]), int(sz[1]))

                    # If a previously saved restore_token was created without ScreenCast stream,
                    # clear it and re-run once so we obtain a full stream-enabled token!
                    if stream_id is None and saved_token and attempt == 0:
                        log.info("Old RemoteDesktop restore_token had no ScreenCast stream; refreshing once...")
                        saved_token = ""
                        _save_rd_restore_token("")
                        continue

                    new_token = str(start_res.get("restore_token") or "").strip()
                    if new_token:
                        _save_rd_restore_token(new_token)

                    self._bus = bus
                    self._session_handle = sess_handle
                    self._stream_id = stream_id
                    self._stream_size = stream_size
                    self._active = True
                    log.info(
                        "Wayland RemoteDesktop portal session ready (stream_id=%s, size=%s).",
                        stream_id,
                        stream_size,
                    )
                    return True
                except Exception as exc:
                    log.debug("Wayland RemoteDesktop session start failed: %s", exc)
                    if saved_token and attempt == 0:
                        saved_token = ""
                        _save_rd_restore_token("")
                        continue
                    return False
                finally:
                    ctx.pop_thread_default()
            return False

    def _call_notify(self, method: str, sig: str, args_tuple: Tuple[Any, ...]) -> None:
        from gi.repository import Gio, GLib  # type: ignore[import-untyped]

        try:
            self._bus.call_sync(
                "org.freedesktop.portal.Desktop",
                "/org/freedesktop/portal/desktop",
                "org.freedesktop.portal.RemoteDesktop",
                method,
                GLib.Variant(sig, args_tuple),
                None,
                Gio.DBusCallFlags.NONE,
                3000,
                None,
            )
        except Exception:
            self._invalidate()
            raise

    @property
    def stream_size(self) -> Optional[Tuple[int, int]]:
        return self._stream_size

    def capture_frame(self, dest: Path, *, timeout_sec: float = 5.0) -> Tuple[bool, str]:
        """Silently capture a single PNG frame from the active PipeWire ScreenCast stream.

        Zero GNOME white camera flash, zero shutter sound, zero ~/Pictures clutter.
        """
        with self._lock:
            if not self.ensure_started():
                return False, "Wayland RemoteDesktop/ScreenCast session unavailable"
            if self._stream_id is None:
                return False, "RemoteDesktop session has no ScreenCast stream_id"
            if not shutil.which("gst-launch-1.0"):
                return False, "gst-launch-1.0 not installed"

            pw_fd: Optional[int] = None
            try:
                from gi.repository import Gio, GLib  # type: ignore[import-untyped]

                ret, fd_list = self._bus.call_with_unix_fd_list_sync(
                    "org.freedesktop.portal.Desktop",
                    "/org/freedesktop/portal/desktop",
                    "org.freedesktop.portal.ScreenCast",
                    "OpenPipeWireRemote",
                    GLib.Variant("(oa{sv})", (self._session_handle, {})),
                    GLib.VariantType("(h)"),
                    Gio.DBusCallFlags.NONE,
                    4000,
                    None,
                    None,
                )
                if fd_list is None:
                    return False, "OpenPipeWireRemote returned no FD list"
                fd_idx = int(ret.unpack()[0])
                pw_fd = int(fd_list.get(fd_idx))
                os.set_inheritable(pw_fd, True)

                cmd = [
                    "gst-launch-1.0",
                    "-q",
                    "pipewiresrc",
                    f"fd={pw_fd}",
                    f"path={int(self._stream_id)}",
                    "do-timestamp=true",
                    "!",
                    "videoconvert",
                    "!",
                    "video/x-raw,format=RGB",
                    "!",
                    "pngenc",
                    "snapshot=true",
                    "compression-level=1",
                    "!",
                    "filesink",
                    f"location={dest}",
                ]
                proc = subprocess.run(
                    cmd,
                    env=_clean_desktop_env(),
                    pass_fds=(pw_fd,),
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                )
                if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 100:
                    return True, ""
                err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:160]
                return False, f"gst pipewiresrc failed: {err}"
            except subprocess.TimeoutExpired as exc:
                self._invalidate()
                return False, f"gst pipewiresrc timed out ({timeout_sec}s): {exc}"
            except Exception as exc:
                return False, str(exc)
            finally:
                if pw_fd is not None:
                    try:
                        os.close(pw_fd)
                    except OSError:
                        pass

    def move_absolute(self, x: int, y: int) -> None:
        with self._lock:
            if not self.ensure_started():
                raise RuntimeError("Wayland RemoteDesktop portal session is not active.")
            if self._stream_id is not None:
                self._call_notify(
                    "NotifyPointerMotionAbsolute",
                    "(oa{sv}udd)",
                    (self._session_handle, {}, int(self._stream_id), float(x), float(y)),
                )
                return
            # Relative fallback if compositor granted pointer without a ScreenCast monitor stream:
            # slam pointer to top-left (0, 0) then move by (x, y).
            for _ in range(4):
                self._call_notify("NotifyPointerMotion", "(oa{sv}dd)", (self._session_handle, {}, -2500.0, -2500.0))
                time.sleep(0.01)
            self._call_notify("NotifyPointerMotion", "(oa{sv}dd)", (self._session_handle, {}, float(x), float(y)))

    def click(self, x: int, y: int, *, button: str = "left", clicks: int = 1) -> None:
        with self._lock:
            self.move_absolute(x, y)
            time.sleep(0.03)
            self.move_absolute(x, y)
            time.sleep(0.05)
            btn_code = self._BTN_MAP.get((button or "left").strip().lower(), 272)
            for _ in range(max(1, min(int(clicks), 3))):
                self._call_notify("NotifyPointerButton", "(oa{sv}iu)", (self._session_handle, {}, btn_code, 1))
                time.sleep(0.05)
                self._call_notify("NotifyPointerButton", "(oa{sv}iu)", (self._session_handle, {}, btn_code, 0))
                if clicks > 1:
                    time.sleep(0.06)

    def drag(self, x1: int, y1: int, x2: int, y2: int) -> None:
        with self._lock:
            self.move_absolute(x1, y1)
            time.sleep(0.05)
            self._call_notify("NotifyPointerButton", "(oa{sv}iu)", (self._session_handle, {}, 272, 1))
            steps = 8
            for i in range(1, steps + 1):
                ix = int(round(x1 + (x2 - x1) * (i / steps)))
                iy = int(round(y1 + (y2 - y1) * (i / steps)))
                self.move_absolute(ix, iy)
                time.sleep(0.025)
            self._call_notify("NotifyPointerButton", "(oa{sv}iu)", (self._session_handle, {}, 272, 0))

    def scroll(self, x: Optional[int], y: Optional[int], amount: int, *, horizontal: bool = False) -> None:
        with self._lock:
            if not self.ensure_started():
                raise RuntimeError("Wayland RemoteDesktop portal session is not active.")
            if x is not None and y is not None and self._stream_id is not None:
                self.move_absolute(x, y)
                time.sleep(0.04)
            axis = 1 if horizontal else 0
            # Wayland vertical discrete axis: negative = up, positive = down
            steps = int(amount) if horizontal else int(-amount)
            self._call_notify("NotifyPointerAxisDiscrete", "(oa{sv}ui)", (self._session_handle, {}, axis, steps))

    def hotkey(self, tokens: Sequence[str]) -> None:
        with self._lock:
            if not self.ensure_started():
                raise RuntimeError("Wayland RemoteDesktop portal session is not active.")
            codes: List[int] = []
            for tok in tokens:
                code = _EVDEV_KEYCODES.get(tok)
                if code is None:
                    raise ValueError(f"Unsupported key '{tok}' for Wayland RemoteDesktop.")
                codes.append(code)
            for c in codes:
                self._call_notify("NotifyKeyboardKeycode", "(oa{sv}iu)", (self._session_handle, {}, int(c), 1))
                time.sleep(0.02)
            for c in reversed(codes):
                self._call_notify("NotifyKeyboardKeycode", "(oa{sv}iu)", (self._session_handle, {}, int(c), 0))
                time.sleep(0.02)

    def type_ascii(self, text: str) -> None:
        with self._lock:
            if not self.ensure_started():
                raise RuntimeError("Wayland RemoteDesktop portal session is not active.")
            for ch in text:
                if ch == "\n":
                    ks = 0xFF0D
                elif ch == "\t":
                    ks = 0xFF09
                else:
                    ks = ord(ch)
                self._call_notify("NotifyKeyboardKeysym", "(oa{sv}iu)", (self._session_handle, {}, int(ks), 1))
                time.sleep(0.015)
                self._call_notify("NotifyKeyboardKeysym", "(oa{sv}iu)", (self._session_handle, {}, int(ks), 0))
                time.sleep(0.015)


_WAYLAND_RD = _WaylandRemoteDesktopSession()


# ---------------------------------------------------------------------------
# Mouse & Keyboard Input Backends (Wayland + X11)
# ---------------------------------------------------------------------------

def _parse_hotkey_tokens(keys: str | Sequence[str]) -> List[str]:
    if isinstance(keys, str):
        raw = [p.strip().lower() for p in re.split(r"[+\s,]+", keys.strip()) if p.strip()]
    else:
        raw = [str(k).strip().lower() for k in keys if str(k).strip()]
    return raw


def _input_move(x: int, y: int) -> str:
    """Move the mouse cursor to absolute logical coordinates `(x, y)` without clicking."""
    if _session_type() == "wayland":
        try:
            _WAYLAND_RD.move_absolute(int(x), int(y))
            return "xdg_remote_desktop"
        except Exception as exc:
            log.debug("xdg_remote_desktop move failed, falling back: %s", exc)

        ri = _dogtail_rawinput_module()
        if ri is not None and hasattr(ri, "absolute_motion"):
            try:
                ri.absolute_motion(int(x), int(y))
                return "dogtail_rawinput"
            except Exception as exc:
                log.debug("dogtail_rawinput move failed on Wayland, falling back: %s", exc)

    if _ydotool_ready():
        subprocess.run(
            ["ydotool", "mousemove", "--absolute", "-x", str(int(x)), "-y", str(int(y))],
            env=_ydotool_env(),
            check=True,
            capture_output=True,
            timeout=5,
        )
        return "ydotool"

    if _session_type() == "x11" and shutil.which("xdotool"):
        subprocess.run(
            ["xdotool", "mousemove", "--sync", str(int(x)), str(int(y))],
            check=True,
            capture_output=True,
            timeout=5,
        )
        return "xdotool"

    if _session_type() == "x11":
        ri = _dogtail_rawinput_module()
        if ri is not None and hasattr(ri, "absolute_motion"):
            ri.absolute_motion(int(x), int(y))
            return "dogtail_rawinput"

    if _session_type() == "x11" and _has_python_module("pyautogui"):
        import pyautogui  # type: ignore[import-untyped]

        pyautogui.moveTo(int(x), int(y))
        return "pyautogui"

    raise RuntimeError(
        "No Linux mouse movement backend is available for this session. "
        "On Ubuntu Wayland approve the RemoteDesktop portal prompt (or run `ydotoold`); "
        "on X11 install `xdotool`."
    )


def _input_click(x: int, y: int, *, button: str = "left", clicks: int = 1) -> str:
    btn_low = (button or "left").strip().lower()
    btn_num = {"left": 1, "middle": 2, "right": 3}.get(btn_low, 1)
    # ydotool click codes: 0xC0=left, 0xC1=right, 0xC2=middle
    ydo_code = {"left": "0xC0", "right": "0xC1", "middle": "0xC2"}.get(btn_low, "0xC0")
    clicks = max(1, min(int(clicks), 3))

    # 1. On GNOME/Wayland, prefer native XDG RemoteDesktop Portal (pixel-exact, zero root,
    #    supports left/right/middle click, double click, drag, scroll, and keyboard).
    if _session_type() == "wayland":
        try:
            _WAYLAND_RD.click(int(x), int(y), button=btn_low, clicks=clicks)
            return "xdg_remote_desktop"
        except Exception as exc:
            log.debug("xdg_remote_desktop click failed, falling back: %s", exc)

        ri = _dogtail_rawinput_module()
        if ri is not None:
            try:
                if clicks == 2 and btn_num == 1 and hasattr(ri, "double_click"):
                    ri.double_click(int(x), int(y))
                else:
                    for _ in range(clicks):
                        ri.click(int(x), int(y), button=btn_num)
                        if clicks > 1:
                            time.sleep(0.06)
                return "dogtail_rawinput"
            except Exception as exc:
                log.debug("dogtail_rawinput click failed on Wayland, falling back: %s", exc)

    # 2. ydotool (Wayland + X11)
    if _ydotool_ready():
        env = _ydotool_env()
        subprocess.run(
            ["ydotool", "mousemove", "--absolute", "-x", str(int(x)), "-y", str(int(y))],
            env=env,
            check=True,
            capture_output=True,
            timeout=5,
        )
        time.sleep(0.05)
        for _ in range(clicks):
            subprocess.run(["ydotool", "click", ydo_code], env=env, check=True, capture_output=True, timeout=5)
            if clicks > 1:
                time.sleep(0.06)
        return "ydotool"

    # 3. xdotool (X11)
    if _session_type() == "x11" and shutil.which("xdotool"):
        subprocess.run(
            ["xdotool", "mousemove", "--sync", str(int(x)), str(int(y))],
            check=True,
            capture_output=True,
            timeout=5,
        )
        subprocess.run(
            ["xdotool", "click", "--repeat", str(clicks), "--delay", "60", str(btn_num)],
            check=True,
            capture_output=True,
            timeout=5,
        )
        return "xdotool"

    # 4. Dogtail rawinput fallback on X11
    if _session_type() == "x11":
        ri = _dogtail_rawinput_module()
        if ri is not None:
            if clicks == 2 and btn_num == 1 and hasattr(ri, "double_click"):
                ri.double_click(int(x), int(y))
            else:
                for _ in range(clicks):
                    ri.click(int(x), int(y), button=btn_num)
                    if clicks > 1:
                        time.sleep(0.06)
            return "dogtail_rawinput"

    # 5. pyautogui (X11)
    if _session_type() == "x11" and _has_python_module("pyautogui"):
        import pyautogui  # type: ignore[import-untyped]

        pyautogui.click(int(x), int(y), clicks=clicks, button=btn_low)
        return "pyautogui"

    raise RuntimeError(
        "No Linux mouse input backend is available for this session. "
        "On Ubuntu Wayland ensure `gnome-ponytail-daemon` or `ydotoold` is running; "
        "on X11 install `xdotool`."
    )


def _input_hotkey(keys: str | Sequence[str]) -> str:
    tokens = _parse_hotkey_tokens(keys)
    if not tokens:
        raise ValueError("No keys specified for hotkey.")

    # 0. Native Wayland XDG RemoteDesktop portal
    if _session_type() == "wayland":
        try:
            _WAYLAND_RD.hotkey(tokens)
            return "xdg_remote_desktop"
        except Exception as exc:
            log.debug("xdg_remote_desktop hotkey failed, falling back: %s", exc)

    # 1. ydotool (fall back cleanly if socket permissions fail)
    if _ydotool_ready():
        try:
            codes: List[int] = []
            for tok in tokens:
                code = _EVDEV_KEYCODES.get(tok)
                if code is None:
                    raise ValueError(f"Unsupported key '{tok}' for ydotool.")
                codes.append(code)
            args = ["ydotool", "key"] + [f"{c}:1" for c in codes] + [f"{c}:0" for c in reversed(codes)]
            subprocess.run(args, env=_ydotool_env(), check=True, capture_output=True, timeout=5)
            return "ydotool"
        except Exception as exc:
            log.debug("ydotool hotkey failed, falling back: %s", exc)

    # 2. xdotool (X11)
    if _session_type() == "x11" and shutil.which("xdotool"):
        mapped = [_XDOTOOL_KEY_MAP.get(t, t) for t in tokens]
        subprocess.run(
            ["xdotool", "key", "--clearmodifiers", "+".join(mapped)],
            check=True,
            capture_output=True,
            timeout=5,
        )
        return "xdotool"

    # 3. wtype (wlroots Wayland)
    if _session_type() == "wayland" and shutil.which("wtype"):
        mods = [t for t in tokens[:-1] if t in ("ctrl", "alt", "shift", "super", "win", "meta")]
        main_key = tokens[-1]
        cmd = ["wtype"]
        for m in mods:
            cmd += ["-M", "logo" if m in ("super", "win", "meta") else m]
        cmd += ["-k", _XDOTOOL_KEY_MAP.get(main_key, main_key)]
        for m in reversed(mods):
            cmd += ["-m", "logo" if m in ("super", "win", "meta") else m]
        subprocess.run(cmd, check=True, capture_output=True, timeout=5)
        return "wtype"

    # 4. Dogtail rawinput
    ri = _dogtail_rawinput_module()
    if ri is not None:
        combo = ""
        for tok in tokens[:-1]:
            combo += _DOGTAIL_MOD_MAP.get(tok, tok)
        last = tokens[-1]
        combo += _DOGTAIL_KEY_MAP.get(last, last)
        ri.key_combo(combo)
        return "dogtail_rawinput"

    # 5. pyautogui (X11)
    if _session_type() == "x11" and _has_python_module("pyautogui"):
        import pyautogui  # type: ignore[import-untyped]

        pyautogui.hotkey(*tokens)
        return "pyautogui"

    raise RuntimeError(
        "No Linux keyboard input backend is available. "
        "Install `ydotool` (Wayland + X11), `wtype` (wlroots Wayland), or `xdotool` (X11)."
    )


def _input_type_text(text: str) -> str:
    """Type ASCII directly or paste Unicode/Arabic via clipboard + Ctrl+V."""
    has_unicode = any(ord(ch) > 127 for ch in text)
    if has_unicode:
        prev = _read_clipboard()
        if _write_clipboard(text):
            time.sleep(0.06)
            backend = _input_hotkey(["ctrl", "v"])
            time.sleep(0.12)
            if prev is not None:
                try:
                    _write_clipboard(prev)
                except Exception:
                    pass
            return f"clipboard+{backend}"

    # ASCII direct typing
    if _session_type() == "wayland":
        try:
            _WAYLAND_RD.type_ascii(text)
            return "xdg_remote_desktop"
        except Exception as exc:
            log.debug("xdg_remote_desktop type_ascii failed, falling back: %s", exc)

    # ydotool 1.0.x uses `-d` / `--key-delay`, NOT `--delay`
    if _ydotool_ready():
        try:
            subprocess.run(
                ["ydotool", "type", "-d", "20", "--", text],
                env=_ydotool_env(),
                check=True,
                capture_output=True,
                timeout=15,
            )
            return "ydotool"
        except Exception as exc:
            log.debug("ydotool type failed, falling back: %s", exc)

    if _session_type() == "x11" and shutil.which("xdotool"):
        subprocess.run(
            ["xdotool", "type", "--clearmodifiers", "--delay", "20", "--", text],
            check=True,
            capture_output=True,
            timeout=15,
        )
        return "xdotool"

    if _session_type() == "wayland" and shutil.which("wtype"):
        subprocess.run(["wtype", "--", text], check=True, capture_output=True, timeout=15)
        return "wtype"

    ri = _dogtail_rawinput_module()
    if ri is not None:
        ri.type_text(text)
        return "dogtail_rawinput"

    if _session_type() == "x11" and _has_python_module("pyautogui"):
        import pyautogui  # type: ignore[import-untyped]

        pyautogui.write(text, interval=0.02)
        return "pyautogui"

    raise RuntimeError(
        "No Linux keyboard typing backend is available. "
        "Install `ydotool` (Wayland + X11), `wtype` (Wayland), or `xdotool` (X11)."
    )


def _input_scroll(x: Optional[int], y: Optional[int], amount: int, *, horizontal: bool = False) -> str:
    steps = int(amount)
    if steps == 0:
        return "noop"

    if _session_type() == "wayland":
        try:
            _WAYLAND_RD.scroll(x, y, amount=steps, horizontal=horizontal)
            return "xdg_remote_desktop"
        except Exception as exc:
            log.debug("xdg_remote_desktop scroll failed, falling back: %s", exc)

    if _ydotool_ready():
        env = _ydotool_env()
        if x is not None and y is not None:
            subprocess.run(
                ["ydotool", "mousemove", "--absolute", "-x", str(int(x)), "-y", str(int(y))],
                env=env,
                check=True,
                capture_output=True,
                timeout=5,
            )
            time.sleep(0.04)
        dx, dy = (steps, 0) if horizontal else (0, steps)
        subprocess.run(
            ["ydotool", "mousemove", "-w", "--", str(dx), str(dy)],
            env=env,
            check=True,
            capture_output=True,
            timeout=5,
        )
        return "ydotool"

    if _session_type() == "x11" and shutil.which("xdotool"):
        if x is not None and y is not None:
            subprocess.run(["xdotool", "mousemove", "--sync", str(int(x)), str(int(y))], check=True, capture_output=True, timeout=5)
        if horizontal:
            btn = "6" if steps > 0 else "7"
        else:
            btn = "4" if steps > 0 else "5"
        subprocess.run(
            ["xdotool", "click", "--repeat", str(abs(steps)), "--delay", "40", btn],
            check=True,
            capture_output=True,
            timeout=5,
        )
        return "xdotool"

    if _session_type() == "x11" and _has_python_module("pyautogui"):
        import pyautogui  # type: ignore[import-untyped]

        if x is not None and y is not None:
            pyautogui.moveTo(int(x), int(y))
        if horizontal:
            pyautogui.hscroll(steps)
        else:
            pyautogui.scroll(steps)
        return "pyautogui"

    # Graceful fallback via Page_Up / Page_Down keys (works on Wayland even without wheel support)
    key = "pageup" if steps > 0 else "pagedown"
    repeats = max(1, min(abs(steps) // 3 or 1, 5))
    if x is not None and y is not None:
        try:
            _input_click(x, y, button="left", clicks=1)
        except Exception:
            pass
    backend = ""
    for _ in range(repeats):
        backend = _input_hotkey([key])
        time.sleep(0.08)
    return f"keys+{backend}"


def _input_drag(x1: int, y1: int, x2: int, y2: int) -> str:
    if _session_type() == "wayland":
        try:
            _WAYLAND_RD.drag(int(x1), int(y1), int(x2), int(y2))
            return "xdg_remote_desktop"
        except Exception as exc:
            log.debug("xdg_remote_desktop drag failed, falling back: %s", exc)

        ri = _dogtail_rawinput_module()
        if ri is not None and hasattr(ri, "drag"):
            try:
                ri.drag((int(x1), int(y1)), (int(x2), int(y2)))
                return "dogtail_rawinput"
            except Exception as exc:
                log.debug("dogtail_rawinput drag failed on Wayland, falling back: %s", exc)

    if _ydotool_ready():
        env = _ydotool_env()
        subprocess.run(["ydotool", "mousemove", "--absolute", "-x", str(x1), "-y", str(y1)], env=env, check=True, capture_output=True, timeout=5)
        subprocess.run(["ydotool", "click", "0x40"], env=env, check=True, capture_output=True, timeout=5)  # left down
        time.sleep(0.08)
        subprocess.run(["ydotool", "mousemove", "--absolute", "-x", str(x2), "-y", str(y2)], env=env, check=True, capture_output=True, timeout=5)
        time.sleep(0.08)
        subprocess.run(["ydotool", "click", "0x80"], env=env, check=True, capture_output=True, timeout=5)  # left up
        return "ydotool"

    if _session_type() == "x11" and shutil.which("xdotool"):
        subprocess.run(
            ["xdotool", "mousemove", "--sync", str(x1), str(y1), "mousedown", "1", "mousemove", "--sync", str(x2), str(y2), "mouseup", "1"],
            check=True,
            capture_output=True,
            timeout=8,
        )
        return "xdotool"

    if _session_type() == "x11":
        ri = _dogtail_rawinput_module()
        if ri is not None and hasattr(ri, "drag"):
            ri.drag((int(x1), int(y1)), (int(x2), int(y2)))
            return "dogtail_rawinput"

    if _session_type() == "x11" and _has_python_module("pyautogui"):
        import pyautogui  # type: ignore[import-untyped]

        pyautogui.moveTo(int(x1), int(y1))
        pyautogui.dragTo(int(x2), int(y2), duration=0.4, button="left")
        return "pyautogui"

    raise RuntimeError("No mouse drag backend is available for this Linux session.")


def _switch_window(target: str) -> str:
    clean = (target or "").strip()
    if not clean:
        return "Error: 'target_text' (window/app title) is required for 'switch_window'."

    # X11: wmctrl
    if _session_type() == "x11" and shutil.which("wmctrl"):
        proc = subprocess.run(["wmctrl", "-lx"], capture_output=True, text=True, timeout=5)
        if proc.returncode == 0 and proc.stdout:
            rows = [ln for ln in proc.stdout.splitlines() if ln.strip()]
            low_target = clean.lower()
            for row in rows:
                if low_target in row.lower():
                    wid = row.split()[0]
                    subprocess.run(["wmctrl", "-ia", wid], check=False, timeout=5)
                    return f"Focused window matching '{clean}' via wmctrl."

    # X11: xdotool
    if _session_type() == "x11" and shutil.which("xdotool"):
        proc = subprocess.run(["xdotool", "search", "--name", clean], capture_output=True, text=True, timeout=5)
        wids = [w.strip() for w in (proc.stdout or "").splitlines() if w.strip()]
        if wids:
            subprocess.run(["xdotool", "windowactivate", "--sync", wids[0]], check=False, timeout=5)
            return f"Focused window matching '{clean}' via xdotool."

    # Wayland / Universal fallback: AT-SPI2 focus
    try:
        try:
            from .app_inspector import _load_dogtail_root
        except ImportError:
            from app_inspector import _load_dogtail_root  # type: ignore[no-redef]

        root = _load_dogtail_root()
        low_target = clean.lower()
        for app in root.applications():
            aname = str(getattr(app, "name", "") or "")
            if low_target in aname.lower():
                for child in getattr(app, "children", []) or []:
                    if hasattr(child, "grab_focus"):
                        try:
                            child.grab_focus()
                            return f"Focused application '{aname}' via AT-SPI2."
                        except Exception:
                            pass
    except Exception:
        pass

    return f"Could not find an open window matching '{clean}'."


# ---------------------------------------------------------------------------
# Public Tool Entrypoint
# ---------------------------------------------------------------------------

def _capture_and_ocr(query: str = "") -> Tuple[Tuple[int, int], List[OCRBox], List[OCRBox], str]:
    shot_path, dims = capture_screenshot()
    try:
        line_boxes, word_boxes, backend = run_ocr(shot_path)
    finally:
        try:
            shot_path.unlink()
        except OSError:
            pass
    logical_dims = _get_logical_screen_size()
    if logical_dims and logical_dims != dims:
        line_boxes = _scale_boxes_to_logical(line_boxes, dims, logical_dims)
        word_boxes = _scale_boxes_to_logical(word_boxes, dims, logical_dims)
        dims = logical_dims
    return dims, line_boxes, word_boxes, backend


def _resolve_target_coords(
    *,
    target_text: str = "",
    x: Optional[int] = None,
    y: Optional[int] = None,
    occurrence: int = 1,
    offset_x: int = 0,
    offset_y: int = 0,
) -> Tuple[int, int, str]:
    if x is not None and y is not None:
        return int(x) + int(offset_x), int(y) + int(offset_y), f"({int(x)}, {int(y)})"

    if not target_text.strip():
        raise ValueError("Provide either 'target_text' or both 'x' and 'y' coordinates.")

    _dims, line_boxes, word_boxes, _backend = _capture_and_ocr(target_text)
    matches = find_ocr_matches(target_text, line_boxes, word_boxes)
    if not matches:
        sample = ", ".join(b.text for b in line_boxes[:15])
        raise LookupError(
            f"Text '{target_text}' was not found on screen via OCR. "
            f"Visible sample: [{sample}]"
        )

    idx = max(0, min(int(occurrence) - 1, len(matches) - 1))
    chosen = matches[idx]
    cx, cy = chosen.center
    role_tag = getattr(chosen, "role", "TEXT") or "TEXT"
    return cx + int(offset_x), cy + int(offset_y), f"[{role_tag}] '{chosen.text}' at ({cx}, {cy})"


def _is_meaningful_ocr_text(text: str) -> bool:
    """Filter out single-symbol/icon OCR noise so returned slots hold real readable UI labels."""
    clean = (text or "").strip()
    if len(clean) < 2:
        return False
    alnum_count = sum(1 for ch in clean if ch.isalnum())
    return alnum_count >= 2


_LAST_CLICK_POS: Dict[str, Any] = {"x": None, "y": None, "ts": 0.0}


def _run_single_screen_action(
    *,
    action: str,
    target_text: str = "",
    text_data: str = "",
    x: Optional[int] = None,
    y: Optional[int] = None,
    end_x: Optional[int] = None,
    end_y: Optional[int] = None,
    end_text: str = "",
    button: str = "left",
    clicks: int = 1,
    occurrence: int = 1,
    offset_x: int = 0,
    offset_y: int = 0,
    clear: bool = False,
    press_enter: bool = False,
    amount: int = -5,
    horizontal: bool = False,
    max_elements: int = 60,
) -> Tuple[bool, str]:
    act = (action or "inspect").strip().lower()

    if act in ("capabilities", "check_capabilities", "status"):
        caps = detect_display_capabilities()
        return True, "Screen Controller Capabilities:\n" + json.dumps(caps, indent=2)

    if act in ("inspect", "ocr_screen", "screenshot", "read_screen"):
        try:
            dims, line_boxes, word_boxes, backend = _capture_and_ocr(target_text)
        except RuntimeError as exc:
            # Graceful desktop fallback via AT-SPI2 so GENO can still report visible windows
            fallback = _atspi_desktop_summary()
            if fallback:
                return (
                    True,
                    f"Visual screenshot was unavailable ({exc}).\n"
                    f"Open desktop windows detected via AT-SPI2:\n{fallback}",
                )
            raise
        unfiltered_fallback_note = ""
        if target_text.strip():
            items = find_ocr_matches(target_text, line_boxes, word_boxes)
            if not items:
                items = [b for b in line_boxes if _is_meaningful_ocr_text(b.text)]
                unfiltered_fallback_note = (
                    f" [No exact OCR match for '{target_text.strip()}' — showing all visible screen items "
                    "instead so you can pick the real Arabic/English label]"
                )
        else:
            items = [b for b in line_boxes if _is_meaningful_ocr_text(b.text)]
        # Detect video thumbnails on YouTube / video pages via duration badges (`12:34`, `1:05:20`)
        # sitting in the bottom-right corner of 16:9 thumbnails inside the browser content area.
        video_entries: list[str] = []
        if not target_text.strip():
            dur_re = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
            seen_vids: list[tuple[int, int]] = []
            for cand_box in list(word_boxes) + list(line_boxes):
                txt_c = (cand_box.text or "").strip()
                if not dur_re.match(txt_c):
                    continue
                bx, by = cand_box.center
                # Exclude OS top clock bar (`by < 140`) and narrow left sidebar (`bx < 240`)
                if by < 140 or bx < 240:
                    continue
                # Shift from bottom-right duration badge into the center of the video thumbnail
                vx = max(260, bx - 120)
                vy = max(180, by - 55)
                if any(abs(vx - sx) < 90 and abs(vy - sy) < 90 for sx, sy in seen_vids):
                    continue
                seen_vids.append((vx, vy))
                video_entries.append(
                    f"[VIDEO] ({vx}, {vy}) Video thumbnail #{len(seen_vids)} (duration {txt_c} — single left-click to open)"
                )
                if len(video_entries) >= 8:
                    break

        # Never let a small model blind itself with tiny max_elements (e.g. 10) that only show the top OS bar / sidebar
        effective_max = max(65, min(int(max_elements or 80), 95)) if (not target_text.strip() or unfiltered_fallback_note) else max(1, int(max_elements or 60))
        shown = items[:effective_max]
        header = (
            f"Screen {dims[0]}x{dims[1]} via {backend} ({len(items)} matches, showing {len(shown)}){unfiltered_fallback_note} "
            "[Tags: VIDEO=video thumbnail (single left-click!), BUTTON/INPUT/ROW=UI control, TEXT/LABEL=text or web link/title (single left-click in browsers; avoid left sidebar x<230)]:"
        )
        if not shown and not video_entries:
            return True, header + "\n(No readable text detected on screen.)"
        lines_out = [header]
        idx_num = 1
        for ve in video_entries:
            lines_out.append(f"{idx_num}. {ve}")
            idx_num += 1
        for box in shown:
            cx, cy = box.center
            role_tag = getattr(box, "role", "TEXT") or "TEXT"
            lines_out.append(f"{idx_num}. [{role_tag}] ({cx}, {cy}) {box.text}")
            idx_num += 1
        return True, "\n".join(lines_out)

    if act in ("move", "move_to"):
        tx, ty, label = _resolve_target_coords(
            target_text=target_text,
            x=x,
            y=y,
            occurrence=occurrence,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        backend = _input_move(tx, ty)
        return True, f"Moved mouse to {label} via {backend}."

    if act in ("click", "click_text"):
        eff_target_text = target_text.strip() or (text_data.strip() if act == "click_text" else "")
        tx, ty, label = _resolve_target_coords(
            target_text=eff_target_text,
            x=x,
            y=y,
            occurrence=occurrence,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        now_ts = time.monotonic()
        prev_x, prev_y, prev_ts = _LAST_CLICK_POS.get("x"), _LAST_CLICK_POS.get("y"), float(_LAST_CLICK_POS.get("ts") or 0.0)
        is_repeat_same_spot = (
            clicks == 1
            and prev_x is not None
            and prev_y is not None
            and (now_ts - prev_ts) <= 15.0
            and abs(tx - int(prev_x)) <= 16
            and abs(ty - int(prev_y)) <= 16
        )
        _LAST_CLICK_POS["x"], _LAST_CLICK_POS["y"], _LAST_CLICK_POS["ts"] = tx, ty, now_ts
        backend = _input_click(tx, ty, button=button, clicks=clicks)
        warn = (
            " WARNING: You already clicked this exact spot moments ago! "
            "If nothing changed, it is likely a non-clickable [LABEL]/[TEXT] heading — "
            "do NOT click it again; click an adjacent [BUTTON]/[INPUT]/[ROW] control or scroll instead."
            if is_repeat_same_spot
            else (
                " Note: matched a read-only [LABEL]/[TEXT] element (or top headerbar) — "
                "if the screen did not change, run inspect and click a [BUTTON]/[INPUT]/[ROW] control instead."
                if (label.startswith(("[LABEL]", "[TEXT]")) and (ty < 72 or target_text.strip()))
                else ""
            )
        )
        return True, f"Clicked {label} (button={button}, clicks={clicks}) via {backend}.{warn}"

    if act == "double_click":
        tx, ty, label = _resolve_target_coords(
            target_text=target_text, x=x, y=y, occurrence=occurrence, offset_x=offset_x, offset_y=offset_y
        )
        backend = _input_click(tx, ty, button="left", clicks=2)
        return True, f"Double-clicked {label} via {backend}."

    if act == "right_click":
        tx, ty, label = _resolve_target_coords(
            target_text=target_text, x=x, y=y, occurrence=occurrence, offset_x=offset_x, offset_y=offset_y
        )
        backend = _input_click(tx, ty, button="right", clicks=1)
        return True, f"Right-clicked {label} via {backend}."

    if act in ("type", "type_text"):
        if not text_data:
            return False, "Error: 'text_data' is required for 'type_text'."
        clicked_info = ""
        if target_text.strip() or (x is not None and y is not None):
            tx, ty, label = _resolve_target_coords(
                target_text=target_text, x=x, y=y, occurrence=occurrence, offset_x=offset_x, offset_y=offset_y
            )
            _input_click(tx, ty, button="left", clicks=1)
            time.sleep(0.15)
            clicked_info = f" into {label}"
        if clear:
            _input_hotkey(["ctrl", "a"])
            time.sleep(0.06)
            _input_hotkey(["backspace"])
            time.sleep(0.06)
        backend = _input_type_text(text_data)
        if press_enter:
            time.sleep(0.08)
            _input_hotkey(["enter"])
        return True, f"Typed text{clicked_info} via {backend}" + (" and pressed Enter." if press_enter else ".")

    if act in ("hotkey", "press_key"):
        combo = text_data or target_text
        if not combo:
            return False, "Error: 'text_data' (e.g. 'ctrl+l', 'enter', 'alt+tab') is required for 'hotkey'."
        backend = _input_hotkey(combo)
        return True, f"Pressed hotkey '{combo}' via {backend}."

    if act == "scroll":
        sx, sy = x, y
        if sx is None and sy is None and target_text.strip():
            sx, sy, _ = _resolve_target_coords(target_text=target_text, occurrence=occurrence)
        backend = _input_scroll(sx, sy, amount=amount, horizontal=horizontal)
        direction = ("right" if amount > 0 else "left") if horizontal else ("up" if amount > 0 else "down")
        return True, f"Scrolled {direction} ({abs(int(amount))}) via {backend}."

    if act == "drag":
        sx, sy, start_lbl = _resolve_target_coords(target_text=target_text, x=x, y=y, occurrence=occurrence)
        ex, ey, end_lbl = _resolve_target_coords(target_text=end_text, x=end_x, y=end_y, occurrence=1)
        backend = _input_drag(sx, sy, ex, ey)
        return True, f"Dragged from {start_lbl} to {end_lbl} via {backend}."

    if act == "switch_window":
        msg = _switch_window(target_text or text_data)
        return (not msg.startswith("Error:") and not msg.startswith("Could not")), msg

    if act == "wait":
        secs = max(0.0, min(float(amount if amount and amount > 0 else 1.0), 15.0))
        time.sleep(secs)
        return True, f"Waited {secs}s."

    return False, f"Error: Unknown screen_controller action '{action}'."


def screen_controller(
    action: str = "inspect",
    target_text: str = "",
    text_data: str = "",
    x: Optional[int] = None,
    y: Optional[int] = None,
    end_x: Optional[int] = None,
    end_y: Optional[int] = None,
    end_text: str = "",
    button: str = "left",
    clicks: int = 1,
    occurrence: int = 1,
    offset_x: int = 0,
    offset_y: int = 0,
    clear: bool = False,
    press_enter: bool = False,
    amount: int = -5,
    horizontal: bool = False,
    steps: Optional[List[Dict[str, Any]] | str] = None,
    delay: float = 0.35,
    stop_on_error: bool = True,
    max_elements: int = 60,
) -> str:
    """Visual OCR + mouse/keyboard desktop controller (Wayland & X11 fallback)."""
    act = (action or "inspect").strip().lower()
    try:
        if act == "sequence":
            if isinstance(steps, str):
                try:
                    steps = json.loads(steps)
                except json.JSONDecodeError:
                    try:
                        steps = ast.literal_eval(steps)
                    except Exception as exc:
                        return f"Error: Invalid JSON for 'steps': {exc}"
            if not isinstance(steps, list) or not steps:
                return "Error: 'steps' must be a non-empty list of step dicts for 'sequence'."

            results: List[str] = []
            total = len(steps)
            for idx, step in enumerate(steps, start=1):
                if not isinstance(step, dict) or not step.get("action"):
                    results.append(f"Step {idx}/{total} failed: missing 'action'.")
                    if stop_on_error:
                        break
                    continue
                s_act = str(step["action"]).strip().lower()
                if s_act == "wait":
                    secs = max(0.0, min(float(step.get("seconds", 0.5)), 15.0))
                    time.sleep(secs)
                    results.append(f"Step {idx}/{total}: Waited {secs}s.")
                    continue
                ok, msg = _run_single_screen_action(
                    action=s_act,
                    target_text=str(step.get("target_text") or step.get("text") or step.get("query") or ""),
                    text_data=str(step.get("text_data") or step.get("keys") or step.get("key") or step.get("value") or ""),
                    x=step.get("x"),
                    y=step.get("y"),
                    end_x=step.get("end_x"),
                    end_y=step.get("end_y"),
                    end_text=str(step.get("end_text") or ""),
                    button=str(step.get("button") or "left"),
                    clicks=int(step.get("clicks") or 1),
                    occurrence=int(step.get("occurrence") or 1),
                    offset_x=int(step.get("offset_x") or 0),
                    offset_y=int(step.get("offset_y") or 0),
                    clear=bool(step.get("clear", False)),
                    press_enter=bool(step.get("press_enter", False)),
                    amount=int(step.get("amount") if step.get("amount") is not None else -5),
                    horizontal=bool(step.get("horizontal", False)),
                    max_elements=int(step.get("max_elements") or max_elements),
                )
                results.append(f"Step {idx}/{total}: {msg}")
                if not ok and stop_on_error:
                    break
                if idx < total and delay > 0:
                    time.sleep(delay)
            return "\n".join(results)

        _ok, msg = _run_single_screen_action(
            action=act,
            target_text=target_text,
            text_data=text_data,
            x=x,
            y=y,
            end_x=end_x,
            end_y=end_y,
            end_text=end_text,
            button=button,
            clicks=clicks,
            occurrence=occurrence,
            offset_x=offset_x,
            offset_y=offset_y,
            clear=clear,
            press_enter=press_enter,
            amount=amount,
            horizontal=horizontal,
            max_elements=max_elements,
        )
        return msg
    except (RuntimeError, LookupError, ValueError) as exc:
        return f"Error: {exc}"
    except Exception as exc:
        log.warning("screen_controller error: %s", exc, exc_info=True)
        return f"Failed to execute screen_controller('{act}'): {exc}"


if __name__ == "__main__":
    # Live diagnostic test for Screenshot+OCR, Mouse movement, Right-click, and Keyboard typing!
    # Run from project root:
    #   ./venv/bin/python src/tools/screen_controller.py
    #   ./venv/bin/python src/tools/screen_controller.py --type   (also types English+Arabic after 3s)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s")

    # Ensure `src/` is on sys.path so SQLite `wayland_rd_restore_token` persistence works directly
    _src_dir = str(Path(__file__).resolve().parent.parent)
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)

    print("=== 1) Capabilities ===")
    print(screen_controller("capabilities"))

    print("\n=== 2) Screenshot + OCR Inspect (first 15 items) ===")
    print(screen_controller("inspect", max_elements=15))

    print("\n=== 3) Mouse Move Test (Watch your cursor move in a square!) ===")
    print("(If this is your first run on GNOME Wayland, click 'Share' on the Ubuntu Remote Desktop popup.)")
    waypoints = [(500, 350), (900, 350), (900, 600), (500, 600), (700, 475)]
    for wx, wy in waypoints:
        res = screen_controller("move", x=wx, y=wy)
        print(" ", res)
        if res.startswith("Error:"):
            break
        time.sleep(0.35)

    print("\n=== 4) Right-Click + Escape Test ===")
    rc_res = screen_controller("right_click", x=700, y=475)
    print(" ", rc_res)
    if not rc_res.startswith("Error:"):
        time.sleep(0.7)
        print(" ", screen_controller("hotkey", text_data="escape"))

    print("\n=== 5) Keyboard Typing Test (English + Arabic) ===")
    if "--type" in sys.argv:
        print("Click inside any text box/editor within 3 seconds...")
        time.sleep(3.0)
        print(" ", screen_controller("type_text", text_data="GENO mouse & keyboard OK - "))
        time.sleep(0.3)
        print(" ", screen_controller("type_text", text_data="أهلاً يا أسامة الزيرو", press_enter=True))
    else:
        print("Skipped typing into active window. Re-run with `--type` to test live English + Arabic typing:")
        print("  ./venv/bin/python src/tools/screen_controller.py --type")

