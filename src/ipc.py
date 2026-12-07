"""Lightweight Unix Domain Socket IPC bridge between GENO GUI and Background Daemon.

Protocol: newline-delimited JSON objects (JSON Lines) over AF_UNIX stream sockets.
- Request/Response commands: ping, status, send_text, set_listening, shutdown
- Streaming subscription: subscribe (pushes live status/transcript/response/log events
  to any connected GUI process; disconnecting the GUI never affects the daemon).
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from paths import get_ipc_socket_path

log = logging.getLogger("geno.ipc")


class GenoIPCServer:
    """Thread-safe Unix socket server running inside the Background Services Process."""

    def __init__(
        self,
        command_handler: Callable[[Dict[str, Any]], Dict[str, Any]],
        socket_path: Optional[Path] = None,
        on_gui_presence_change: Optional[Callable[[bool], None]] = None,
    ) -> None:
        self._handler = command_handler
        self.socket_path = Path(socket_path) if socket_path is not None else get_ipc_socket_path()
        self._on_gui_presence_change = on_gui_presence_change
        self._server_sock: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._subscribers_lock = threading.Lock()
        self._subscribers: list[socket.socket] = []
        self._subscriber_roles: dict[socket.socket, str] = {}

    def has_gui_connected(self) -> bool:
        with self._subscribers_lock:
            return any(role == "gui" for role in self._subscriber_roles.values())

    def _remove_subscriber(self, conn: socket.socket) -> None:
        notify_closed = False
        with self._subscribers_lock:
            was_gui = self._subscriber_roles.pop(conn, None) == "gui"
            try:
                self._subscribers.remove(conn)
            except ValueError:
                pass
            if was_gui and not any(role == "gui" for role in self._subscriber_roles.values()):
                notify_closed = True
        try:
            conn.close()
        except OSError:
            pass
        if notify_closed and self._on_gui_presence_change is not None:
            try:
                self._on_gui_presence_change(False)
            except Exception:
                pass

    def start(self) -> None:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(self.socket_path))
        try:
            os.chmod(self.socket_path, 0o600)
        except OSError:
            pass
        sock.listen(16)
        sock.settimeout(0.5)
        self._server_sock = sock

        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._accept_loop,
            name="geno-ipc-server",
            daemon=True,
        )
        self._thread.start()
        log.info("IPC server listening on %s", self.socket_path)

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None

        with self._subscribers_lock:
            for conn in self._subscribers:
                try:
                    conn.close()
                except OSError:
                    pass
            self._subscribers.clear()
            self._subscriber_roles.clear()

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

        if self.socket_path.exists():
            try:
                self.socket_path.unlink()
            except OSError:
                pass

    def broadcast(self, event: Dict[str, Any]) -> None:
        """Send an event payload to all connected GUI subscribers."""
        line = (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
        dead: list[socket.socket] = []

        with self._subscribers_lock:
            for conn in list(self._subscribers):
                try:
                    conn.sendall(line)
                except OSError:
                    dead.append(conn)
        for conn in dead:
            self._remove_subscriber(conn)

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            client_thread = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                name="geno-ipc-client",
                daemon=True,
            )
            client_thread.start()

    def _handle_client(self, conn: socket.socket) -> None:
        keep_open = False
        try:
            conn.settimeout(5.0)
            data = b""
            while b"\n" not in data and len(data) < 1048576:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk

            raw = data.decode("utf-8", errors="replace").strip()
            if not raw:
                return

            try:
                request = json.loads(raw)
                if not isinstance(request, dict):
                    request = {}
            except json.JSONDecodeError:
                self._send_json(conn, {"ok": False, "error": "invalid_json"})
                return

            cmd = str(request.get("cmd", "")).strip().lower()
            if cmd == "subscribe":
                role = str(request.get("role", "gui")).strip().lower() or "gui"
                became_open = False
                with self._subscribers_lock:
                    had_gui = any(r == "gui" for r in self._subscriber_roles.values())
                    self._subscribers.append(conn)
                    self._subscriber_roles[conn] = role
                    if role == "gui" and not had_gui:
                        became_open = True

                # Immediately push current status + recent logs snapshot + refresh upon subscribe.
                status_reply = self._handler({"cmd": "status"})
                self._send_json(conn, {"event": "status", **status_reply})
                logs_reply = self._handler({"cmd": "get_logs"})
                if logs_reply and logs_reply.get("ok"):
                    self._send_json(
                        conn,
                        {"event": "logs_snapshot", "logs": logs_reply.get("logs") or []},
                    )
                if role == "gui":
                    self._send_json(
                        conn,
                        {"event": "refresh", "scope": ["history", "profile"], "reason": "connected"},
                    )
                if became_open and self._on_gui_presence_change is not None:
                    try:
                        self._on_gui_presence_change(True)
                    except Exception:
                        pass

                # Watch for immediate client disconnect (0% CPU blocking recv)
                # so the Ubuntu Top Bar tray updates Open/Close GENO within milliseconds.
                keep_open = True
                conn.settimeout(1.0)
                try:
                    while not self._stop_event.is_set():
                        try:
                            chunk = conn.recv(64)
                            if not chunk:
                                break
                        except socket.timeout:
                            continue
                        except OSError:
                            break
                finally:
                    self._remove_subscriber(conn)
                return

            reply = self._handler(request)
            self._send_json(conn, reply)
        except OSError:
            pass
        except Exception as exc:
            log.exception("IPC client handler error")
            try:
                self._send_json(conn, {"ok": False, "error": str(exc)})
            except OSError:
                pass
        finally:
            if not keep_open:
                try:
                    conn.close()
                except OSError:
                    pass

    @staticmethod
    def _send_json(conn: socket.socket, payload: Dict[str, Any]) -> None:
        conn.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))


class GenoIPCClient:
    """Client used by the GUI Process and CLI to communicate with the Background Daemon."""

    def __init__(self, socket_path: Optional[Path] = None) -> None:
        self.socket_path = Path(socket_path) if socket_path is not None else get_ipc_socket_path()

    def request(self, payload: Dict[str, Any], *, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        if not self.socket_path.exists():
            return None
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(str(self.socket_path))
            sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
            data = b""
            while b"\n" not in data and len(data) < 1048576:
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

    def is_daemon_running(self, *, timeout: float = 0.5) -> bool:
        reply = self.request({"cmd": "ping"}, timeout=timeout)
        return bool(reply and reply.get("ok"))

    def get_status(self, *, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "status"}, timeout=timeout)

    def get_logs(self, *, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "get_logs"}, timeout=timeout)

    def emit_log(self, level: str, message: str, *, timeout: float = 0.8) -> Optional[Dict[str, Any]]:
        return self.request(
            {"cmd": "emit_log", "level": level, "message": message},
            timeout=timeout,
        )

    def send_text(self, text: str, *, speak: bool = True, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "send_text", "text": text, "speak": speak}, timeout=timeout)

    def set_listening(self, enabled: bool, *, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "set_listening", "enabled": bool(enabled)}, timeout=timeout)

    def toggle_recording(self, *, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "toggle_recording"}, timeout=timeout)

    def interrupt(self, *, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "interrupt"}, timeout=timeout)

    def shutdown_daemon(self, *, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "shutdown"}, timeout=timeout)

    def notify_gui_refresh(
        self,
        scope: Optional[list[str]] = None,
        *,
        reason: str = "update",
        timeout: float = 1.0,
    ) -> Optional[Dict[str, Any]]:
        return self.request(
            {"cmd": "refresh_gui", "scope": scope or ["history", "profile"], "reason": reason},
            timeout=timeout,
        )

    def reload_settings(
        self,
        changed: Optional[Dict[str, Any]] = None,
        *,
        timeout: float = 1.0,
    ) -> Optional[Dict[str, Any]]:
        return self.request(
            {"cmd": "reload_settings", "changed": changed or {}},
            timeout=timeout,
        )

    def revive_services(
        self,
        *,
        desktop_env: Optional[Dict[str, str]] = None,
        timeout: float = 1.5,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "revive_services"}
        if desktop_env:
            payload["desktop_env"] = {
                str(k): str(v) for k, v in desktop_env.items() if v
            }
        return self.request(payload, timeout=timeout)

    def get_mcp_status(self, *, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        return self.request({"cmd": "mcp_status"}, timeout=timeout)

    def list_mcp_tools(
        self,
        server_id: Optional[str] = None,
        *,
        timeout: float = 3.0,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "mcp_list_tools"}
        if server_id:
            payload["server_id"] = str(server_id)
        return self.request(payload, timeout=timeout)

    def test_mcp_server(
        self,
        server: Optional[Dict[str, Any]] = None,
        *,
        server_id: Optional[str] = None,
        timeout: float = 12.0,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "mcp_test_server", "timeout": float(timeout)}
        if server is not None:
            payload["server"] = dict(server)
        if server_id:
            payload["server_id"] = str(server_id)
        return self.request(payload, timeout=timeout + 2.0)

    def reconnect_mcp_server(
        self,
        server_id: Optional[str] = None,
        *,
        timeout: float = 15.0,
    ) -> Optional[Dict[str, Any]]:
        payload: Dict[str, Any] = {"cmd": "mcp_reconnect"}
        if server_id:
            payload["server_id"] = str(server_id)
        return self.request(payload, timeout=timeout + 2.0)

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        if pid <= 0:
            return True
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def subscribe_background(
        self,
        on_event: Callable[[Dict[str, Any]], None],
        stop_event: threading.Event,
        *,
        role: str = "gui",
    ) -> threading.Thread:
        """Start a daemon thread receiving real-time events from the Background Service.

        Once connected to a running daemon, if that daemon process later exits or is
        killed (including SIGKILL), emits `{"event": "daemon_exited", "pid": <pid>}`
        so the GUI process can close cleanly alongside the daemon.
        """
        sub_payload = (json.dumps({"cmd": "subscribe", "role": role}) + "\n").encode("utf-8")

        def _loop() -> None:
            had_connected = False
            daemon_pid = 0

            while not stop_event.is_set():
                if not self.socket_path.exists():
                    if had_connected and (
                        (daemon_pid > 0 and not self._pid_alive(daemon_pid))
                        or not self.is_daemon_running(timeout=0.3)
                    ):
                        on_event({"event": "daemon_exited", "pid": daemon_pid})
                        return
                    stop_event.wait(0.2)
                    continue

                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(0.5)
                try:
                    sock.connect(str(self.socket_path))
                    sock.sendall(sub_payload)
                    had_connected = True
                    buf = b""
                    while not stop_event.is_set():
                        if daemon_pid > 0 and not self._pid_alive(daemon_pid):
                            on_event({"event": "daemon_exited", "pid": daemon_pid})
                            return
                        try:
                            chunk = sock.recv(4096)
                        except socket.timeout:
                            continue
                        if not chunk:
                            break
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            raw = line.decode("utf-8", errors="replace").strip()
                            if not raw:
                                continue
                            try:
                                evt = json.loads(raw)
                                if isinstance(evt, dict):
                                    pid_val = evt.get("pid")
                                    if isinstance(pid_val, int) and pid_val > 0:
                                        daemon_pid = pid_val
                                    on_event(evt)
                            except json.JSONDecodeError:
                                continue
                except OSError:
                    if not had_connected:
                        stop_event.wait(0.4)
                finally:
                    try:
                        sock.close()
                    except OSError:
                        pass

                if stop_event.is_set():
                    return
                if had_connected:
                    # Brief grace check in case of transient disconnect vs real daemon death
                    stop_event.wait(0.3)
                    if stop_event.is_set():
                        return
                    if (daemon_pid > 0 and not self._pid_alive(daemon_pid)) or not self.is_daemon_running(timeout=0.35):
                        on_event({"event": "daemon_exited", "pid": daemon_pid})
                        return

        thread = threading.Thread(
            target=_loop,
            name="geno-gui-ipc-sub",
            daemon=True,
        )
        thread.start()
        return thread
