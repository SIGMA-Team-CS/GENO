"""GENO Ubuntu Top Bar system tray indicator (AppIndicator3 / AyatanaAppIndicator3).

Designed to run alongside the Background Services Process (`geno-daemon`) using
only Python's standard library + system PyGObject (`gi`, `Gtk 3.0`,
`AppIndicator3` / `AyatanaAppIndicator3`), so it works even when GENO itself
runs inside a virtualenv without system site-packages.

Menu actions:
    - Live status indicator (`GENO · Listening / Waiting / Reasoning / Speaking`)
    - Open GENO (launches the GUI Process)
    - Pause / Resume Listening (toggles microphone over Unix socket IPC)
    - Quit Background Service (stops `geno-daemon` cleanly over IPC)
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import gi

    gi.require_version("Gtk", "3.0")
    try:
        gi.require_version("AyatanaAppIndicator3", "0.1")
        from gi.repository import AyatanaAppIndicator3 as AppIndicator  # type: ignore
    except ValueError:
        gi.require_version("AppIndicator3", "0.1")
        from gi.repository import AppIndicator3 as AppIndicator  # type: ignore
    from gi.repository import GLib, Gtk  # type: ignore

    TRAY_AVAILABLE = True
except Exception:
    TRAY_AVAILABLE = False
    AppIndicator = None  # type: ignore
    GLib = None  # type: ignore
    Gtk = None  # type: ignore


STATUS_LABELS = {
    "paused": "GENO · Listening Paused",
    "waiting": "GENO · Waiting",
    "listening": "GENO · Listening",
    "reasoning": "GENO · Thinking...",
    "generating_voice": "GENO · Generating voice...",
    "speaking": "GENO · Speaking",
}


class _TrayIPC:
    """Minimal stdlib-only Unix socket IPC client for the system tray process."""

    def __init__(self, socket_path: Path) -> None:
        self.socket_path = socket_path

    def request(self, payload: Dict[str, Any], timeout: float = 1.5) -> Optional[Dict[str, Any]]:
        if not self.socket_path.exists():
            return None
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(str(self.socket_path))
            sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            data = b""
            while b"\n" not in data and len(data) < 65536:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
            if not data:
                return None
            return json.loads(data.decode("utf-8", errors="replace").strip())
        except (OSError, json.JSONDecodeError):
            return None
        finally:
            try:
                sock.close()
            except OSError:
                pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class GenoTrayApp:
    def __init__(
        self,
        *,
        socket_path: Path,
        icon_path: Path,
        app_python: str,
        main_script: Optional[Path],
        src_root: Optional[Path],
        daemon_pid: int = 0,
    ) -> None:
        self.ipc = _TrayIPC(socket_path)
        self.icon_path = icon_path
        self.app_python = app_python
        self.main_script = main_script
        self.src_root = src_root
        self.daemon_pid = daemon_pid

        self._stop_event = threading.Event()
        self._listening_enabled = True
        self._status = "waiting"
        self._stage = ""
        self._gui_open = False

        icon_name = "audio-input-microphone"
        icon_dir: Optional[str] = None
        if icon_path.is_file():
            icon_dir = str(icon_path.parent)
            icon_name = icon_path.stem

        if icon_dir and hasattr(AppIndicator.Indicator, "new_with_path"):
            self.indicator = AppIndicator.Indicator.new_with_path(
                "geno-background-service",
                icon_name,
                AppIndicator.IndicatorCategory.APPLICATION_STATUS,
                icon_dir,
            )
        else:
            self.indicator = AppIndicator.Indicator.new(
                "geno-background-service",
                icon_name,
                AppIndicator.IndicatorCategory.APPLICATION_STATUS,
            )
            if icon_dir and hasattr(self.indicator, "set_icon_theme_path"):
                self.indicator.set_icon_theme_path(icon_dir)
        if hasattr(self.indicator, "set_icon_full"):
            self.indicator.set_icon_full(icon_name, "GENO Voice Assistant")
        self.indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)

        self.menu = Gtk.Menu()

        self.status_item = Gtk.MenuItem(label="GENO · Starting...")
        self.status_item.set_sensitive(False)
        self.menu.append(self.status_item)

        self.menu.append(Gtk.SeparatorMenuItem())

        self.open_item = Gtk.MenuItem(label="Open GENO")
        self.open_item.connect("activate", self._on_toggle_gui)
        self.menu.append(self.open_item)

        self.toggle_item = Gtk.MenuItem(label="Pause Listening")
        self.toggle_item.connect("activate", self._on_toggle_listening)
        self.menu.append(self.toggle_item)

        self.menu.append(Gtk.SeparatorMenuItem())

        self.quit_item = Gtk.MenuItem(label="Quit")
        self.quit_item.connect("activate", self._on_quit_all)
        self.menu.append(self.quit_item)

        self.menu.show_all()
        self.indicator.set_menu(self.menu)

    def _update_ui(
        self,
        status: Optional[str] = None,
        listening: Optional[bool] = None,
        stage: Optional[str] = None,
        gui_open: Optional[bool] = None,
    ) -> bool:
        if status is not None:
            self._status = status
        if stage is not None:
            self._stage = stage
        if listening is not None:
            self._listening_enabled = listening
        if gui_open is not None:
            self._gui_open = gui_open

        if not self._listening_enabled and self._status == "waiting" and self._stage not in ("generating_voice", "speaking"):
            display_key = "paused"
        else:
            display_key = self._stage if self._stage in STATUS_LABELS else self._status

        label = STATUS_LABELS.get(display_key, f"GENO · {display_key}")
        self.status_item.set_label(label)
        self.open_item.set_label("Close GENO" if self._gui_open else "Open GENO")
        self.toggle_item.set_label(
            "Pause Listening" if self._listening_enabled else "Resume Listening"
        )
        return False

    def _on_toggle_gui(self, _widget) -> None:
        if self._gui_open:
            def _close_worker() -> None:
                self.ipc.request({"cmd": "close_gui"}, timeout=1.5)

            threading.Thread(target=_close_worker, daemon=True).start()
            return

        env = os.environ.copy()
        appimage = env.get("APPIMAGE", "").strip()
        is_deb_install = (
            os.path.isfile("/usr/bin/geno")
            and (
                (self.main_script is not None and str(self.main_script).startswith("/opt/geno/"))
                or str(self.app_python).startswith("/opt/geno/")
            )
        )
        if appimage and os.path.isfile(appimage):
            cmd = [appimage, "--no-daemon"]
        elif is_deb_install:
            # Always go through /usr/bin/geno wrapper so LD_LIBRARY_PATH / TCL_LIBRARY / TK_LIBRARY are set.
            cmd = ["/usr/bin/geno", "--no-daemon"]
        elif self.main_script and self.main_script.is_file():
            if self.src_root is not None:
                src_str = str(self.src_root)
                existing = env.get("PYTHONPATH", "")
                if src_str not in existing.split(os.pathsep):
                    env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str
            cmd = [self.app_python, str(self.main_script), "--no-daemon"]
        elif self.src_root and (self.src_root / "app.py").is_file():
            src_str = str(self.src_root)
            existing = env.get("PYTHONPATH", "")
            if src_str not in existing.split(os.pathsep):
                env["PYTHONPATH"] = f"{src_str}{os.pathsep}{existing}" if existing else src_str
            cmd = [self.app_python, str(self.src_root / "app.py"), "--no-daemon"]
        else:
            cmd = ["geno", "--no-daemon"]

        try:
            subprocess.Popen(
                cmd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
        except OSError:
            pass

    def _on_toggle_listening(self, _widget) -> None:
        target = not self._listening_enabled

        def _worker() -> None:
            reply = self.ipc.request({"cmd": "set_listening", "enabled": target}, timeout=1.5)
            if reply and reply.get("ok"):
                enabled = bool(reply.get("listening_enabled", target))
                GLib.idle_add(self._update_ui, "waiting", enabled, "" if enabled else "paused", None)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_quit_all(self, _widget) -> None:
        """Quit BOTH the GUI Process (if open) and the Background Services Process together."""
        self._stop_event.set()

        def _worker() -> None:
            self.ipc.request({"cmd": "shutdown"}, timeout=1.5)
            pid = self.daemon_pid
            if pid > 1 and _pid_alive(pid):
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and _pid_alive(pid):
                    time.sleep(0.1)
                if _pid_alive(pid):
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
                    term_deadline = time.monotonic() + 1.2
                    while time.monotonic() < term_deadline and _pid_alive(pid):
                        time.sleep(0.1)
                if _pid_alive(pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except OSError:
                        pass
            GLib.idle_add(Gtk.main_quit)

        threading.Thread(target=_worker, daemon=True).start()

    def _ipc_watch_loop(self) -> None:
        missed = 0
        while not self._stop_event.is_set():
            if not _pid_alive(self.daemon_pid):
                GLib.idle_add(Gtk.main_quit)
                return

            if not self.ipc.socket_path.exists():
                missed += 1
                if missed > 25 and self.daemon_pid > 0 and not _pid_alive(self.daemon_pid):
                    GLib.idle_add(Gtk.main_quit)
                    return
                self._stop_event.wait(0.3)
                continue

            missed = 0
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(1.0)
            try:
                sock.connect(str(self.ipc.socket_path))
                sock.sendall(b'{"cmd": "subscribe", "role": "tray"}\n')
                buf = b""
                while not self._stop_event.is_set():
                    if not _pid_alive(self.daemon_pid):
                        GLib.idle_add(Gtk.main_quit)
                        return
                    try:
                        chunk = sock.recv(4096)
                    except socket.timeout:
                        continue
                    if not chunk:
                        if self.daemon_pid > 0 and not _pid_alive(self.daemon_pid):
                            GLib.idle_add(Gtk.main_quit)
                            return
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        raw = line.decode("utf-8", errors="replace").strip()
                        if not raw:
                            continue
                        try:
                            evt = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(evt, dict):
                            continue
                        etype = evt.get("event")
                        if etype == "status":
                            GLib.idle_add(
                                self._update_ui,
                                evt.get("status"),
                                evt.get("listening_enabled")
                                if "listening_enabled" in evt
                                else None,
                                evt.get("stage", ""),
                                evt.get("gui_open") if "gui_open" in evt else None,
                            )
                        elif etype == "listening_toggled":
                            enabled = bool(evt.get("enabled", True))
                            GLib.idle_add(
                                self._update_ui,
                                None,
                                enabled,
                                "" if enabled else "paused",
                                None,
                            )
                        elif etype == "gui_state":
                            GLib.idle_add(
                                self._update_ui,
                                None,
                                None,
                                None,
                                bool(evt.get("gui_open", False)),
                            )
            except OSError:
                self._stop_event.wait(0.5)
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

    def _request_quit(self) -> None:
        self._stop_event.set()
        def _watchdog() -> None:
            time.sleep(1.5)
            os._exit(0)
        threading.Thread(target=_watchdog, daemon=True).start()
        try:
            GLib.idle_add(Gtk.main_quit)
        except Exception:
            os._exit(0)

    def run(self) -> int:
        watcher = threading.Thread(target=self._ipc_watch_loop, name="geno-tray-ipc", daemon=True)
        watcher.start()
        signal.signal(signal.SIGINT, lambda *_: self._request_quit())
        signal.signal(signal.SIGTERM, lambda *_: self._request_quit())
        Gtk.main()
        self._stop_event.set()
        return 0


def _arm_parent_death_signal(daemon_pid: int) -> bool:
    """Safely arm Linux PR_SET_PDEATHSIG after exec() so tray exits if daemon is SIGKILLed."""
    if os.name == "posix" and sys.platform.startswith("linux"):
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6")
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
        except Exception:
            pass
    if daemon_pid > 0 and not _pid_alive(daemon_pid):
        return False
    return True


def main(argv=None) -> int:
    if not TRAY_AVAILABLE:
        sys.stderr.write("GENO tray unavailable: PyGObject Gtk 3.0 + (Ayatana)AppIndicator3 not installed.\n")
        return 1

    parser = argparse.ArgumentParser(description="GENO Ubuntu Top Bar Tray Indicator")
    parser.add_argument("--socket", required=True, help="Path to daemon Unix socket")
    parser.add_argument("--icon", required=True, help="Path to GENO PNG icon")
    parser.add_argument("--app-python", default=sys.executable, help="Python executable for GUI")
    parser.add_argument("--main-script", default="", help="Path to main.py")
    parser.add_argument("--src-root", default="", help="Path to src/ directory")
    parser.add_argument("--daemon-pid", type=int, default=0, help="PID of parent geno-daemon")
    args = parser.parse_args(argv)

    if not _arm_parent_death_signal(args.daemon_pid):
        return 0

    # Kernel-level single-instance lock so two tray icons can NEVER appear in the top bar
    lock_fh = None
    try:
        lock_path = Path(args.socket).parent / "tray.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = open(lock_path, "a+", encoding="utf-8")
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock_fh.seek(0)
        lock_fh.truncate()
        lock_fh.write(f"{os.getpid()}\n")
        lock_fh.flush()
    except BlockingIOError:
        if lock_fh is not None:
            try:
                lock_fh.close()
            except OSError:
                pass
        return 0
    except OSError:
        pass

    try:
        app = GenoTrayApp(
            socket_path=Path(args.socket),
            icon_path=Path(args.icon),
            app_python=args.app_python,
            main_script=Path(args.main_script) if args.main_script else None,
            src_root=Path(args.src_root) if args.src_root else None,
            daemon_pid=args.daemon_pid,
        )
        return app.run()
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                lock_fh.close()
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
