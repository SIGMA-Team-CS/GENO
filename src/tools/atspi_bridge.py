"""System-Python AT-SPI2 bridge for portable `.deb` / `AppImage` GENO runtimes.

Why this exists:
  GENO's `.deb` and `AppImage` packages bundle a portable Python 3.14 runtime
  (`/opt/geno/python`), whereas Ubuntu/Debian's `python3-gi` and `python3-pyatspi`
  C-extensions are compiled for the host's `/usr/bin/python3` (e.g., Python 3.12).
  When in-process `dogtail`/`pyatspi` fails due to that ABI mismatch, this bridge
  runs under `/usr/bin/python3` (with bundled `PYTHONHOME`/`LD_LIBRARY_PATH`
  stripped) and executes AT-SPI2 inspection & actions natively using system `pyatspi`.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional

_VALID_ROLES = {
    "push button", "toggle button", "check box", "radio button",
    "menu item", "check menu item", "radio menu item", "menu", "menu bar",
    "text", "entry", "password text", "spin button", "combo box",
    "list item", "tree item", "table cell", "page tab", "link",
    "slider", "scroll bar", "label", "panel", "frame", "dialog",
}
_CLICKABLE_ROLES = {
    "push button", "toggle button", "check box", "radio button",
    "menu item", "check menu item", "radio menu item", "page tab",
    "link", "list item", "tree item", "combo box",
}
_EDITABLE_ROLES = {"text", "entry", "password text", "spin button", "combo box"}
_READABLE_ROLES = {"text", "entry", "label", "table cell", "list item", "push button", "heading"}


def _norm_compact(text: str) -> str:
    return re.sub(r"[^a-z0-9\u0600-\u06ff]+", "", (text or "").strip().lower())


def _fuzzy_name_score(query: str, candidate: str) -> float:
    q = (query or "").strip().lower()
    c = (candidate or "").strip().lower()
    if not q or not c:
        return 0.0
    qc = _norm_compact(q)
    cc = _norm_compact(c)
    if q == c or (qc and qc == cc):
        return 1.0
    if len(qc) >= 3 and (qc in cc or cc in qc):
        return 0.90
    if len(q) >= 3 and (q in c or c in q):
        return 0.88
    return SequenceMatcher(None, qc or q, cc or c).ratio()


def _system_python_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "TCL_LIBRARY", "TK_LIBRARY", "VIRTUAL_ENV"):
        env.pop(key, None)
    for var in (
        "GSETTINGS_SCHEMA_DIR",
        "GTK_PATH",
        "GTK_EXE_PREFIX",
        "GTK_IM_MODULE_FILE",
        "GDK_PIXBUF_MODULEDIR",
        "GDK_PIXBUF_MODULE_FILE",
    ):
        if "/snap/" in env.get(var, ""):
            env.pop(var, None)
    uid = getattr(os, "getuid", lambda: 1000)()
    rt_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
    if os.path.isdir(rt_dir):
        env.setdefault("XDG_RUNTIME_DIR", rt_dir)
        bus_sock = os.path.join(rt_dir, "bus")
        if os.path.exists(bus_sock):
            env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus_sock}")
    return env


def is_system_atspi_available() -> bool:
    """Return True if host `/usr/bin/python3` can import `pyatspi`."""
    if not os.path.isfile("/usr/bin/python3"):
        return False
    try:
        proc = subprocess.run(
            ["/usr/bin/python3", "-c", "import pyatspi"],
            env=_system_python_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def call_system_atspi(payload: Dict[str, Any], *, timeout: float = 12.0) -> Dict[str, Any]:
    """Invoke this script under host `/usr/bin/python3` and return its JSON response."""
    if not os.path.isfile("/usr/bin/python3"):
        return {"ok": False, "error": "Host /usr/bin/python3 not found."}
    script_path = str(Path(__file__).resolve())
    try:
        proc = subprocess.run(
            ["/usr/bin/python3", script_path],
            input=json.dumps(payload, ensure_ascii=False),
            env=_system_python_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "AT-SPI2 bridge timed out."}
    except OSError as exc:
        return {"ok": False, "error": f"Failed to run AT-SPI2 bridge: {exc}"}

    raw = (proc.stdout or "").strip()
    if not raw:
        err = (proc.stderr or "").strip() or f"exit code {proc.returncode}"
        return {"ok": False, "error": err}
    try:
        # Take the last JSON line in case GTK/AT-SPI emitted warnings to stdout
        last_line = [ln for ln in raw.splitlines() if ln.strip()][-1]
        data = json.loads(last_line)
        return data if isinstance(data, dict) else {"ok": False, "error": "Invalid JSON bridge output."}
    except Exception as exc:
        return {"ok": False, "error": f"Malformed AT-SPI2 bridge output: {exc}"}


# ---------------------------------------------------------------------------
# Host `/usr/bin/python3` execution body (runs using system `pyatspi`)
# ---------------------------------------------------------------------------

def _safe_name(node: Any) -> str:
    try:
        return str(getattr(node, "name", "") or "").strip()
    except Exception:
        return ""


def _safe_role(node: Any) -> str:
    try:
        return str(node.getRoleName() or "").strip()
    except Exception:
        return ""


def _safe_text(node: Any) -> str:
    try:
        txt_iface = node.queryText()
        n = txt_iface.characterCount
        if n > 0:
            return str(txt_iface.getText(0, min(n, 2000)) or "").strip()
    except Exception:
        pass
    return ""


def _is_showing(node: Any, pyatspi: Any) -> bool:
    try:
        st = node.getState()
        return bool(st.contains(pyatspi.STATE_SHOWING) and st.contains(pyatspi.STATE_VISIBLE))
    except Exception:
        return True


def _is_active(node: Any, pyatspi: Any) -> bool:
    try:
        return bool(node.getState().contains(pyatspi.STATE_ACTIVE))
    except Exception:
        return False


def _node_label(node: Any) -> str:
    name = _safe_name(node)
    if name:
        return name
    try:
        desc = str(getattr(node, "description", "") or "").strip()
        if desc:
            return desc
    except Exception:
        pass
    txt = _safe_text(node)
    return txt[:80] if txt else ""


def _iter_children(node: Any) -> List[Any]:
    out: List[Any] = []
    try:
        count = int(node.childCount)
    except Exception:
        return out
    for i in range(min(count, 250)):
        try:
            ch = node[i]
            if ch is not None:
                out.append(ch)
        except Exception:
            continue
    return out


def _find_app_node(desktop: Any, app_name: str) -> Optional[Any]:
    best_node = None
    best_score = 0.0
    for app in _iter_children(desktop):
        aname = _safe_name(app)
        score = _fuzzy_name_score(app_name, aname)
        if score > best_score:
            best_score = score
            best_node = app
        for child in _iter_children(app):
            if _safe_role(child).lower() in {"frame", "window", "dialog"}:
                tscore = _fuzzy_name_score(app_name, _safe_name(child))
                if tscore > best_score:
                    best_score = tscore
                    best_node = app
    return best_node if best_score >= 0.72 else None


def _walk_nodes(node: Any, pyatspi: Any, *, max_depth: int = 12, max_nodes: int = 1200) -> List[Any]:
    collected: List[Any] = []
    stack: List[tuple[Any, int]] = [(node, 0)]
    while stack and len(collected) < max_nodes:
        cur, depth = stack.pop()
        if depth > max_depth:
            continue
        collected.append(cur)
        children = _iter_children(cur)
        for ch in reversed(children):
            stack.append((ch, depth + 1))
    return collected


def _find_element(app: Any, element_name: str, action: str, pyatspi: Any) -> Optional[Any]:
    target = element_name.strip().lower()
    if action in {"click", "double_click", "right_click"}:
        preferred = _CLICKABLE_ROLES
    elif action == "type":
        preferred = _EDITABLE_ROLES
    elif action == "read":
        preferred = _READABLE_ROLES
    else:
        preferred = _VALID_ROLES

    nodes = _walk_nodes(app, pyatspi)
    best_el = None
    best_rank = -1.0
    for node in nodes:
        role = _safe_role(node).lower()
        if role not in _VALID_ROLES:
            continue
        label = _node_label(node)
        if not label:
            continue
        sim = _fuzzy_name_score(target, label)
        if sim < 0.72:
            continue
        rank = sim
        if role in preferred:
            rank += 0.25
        if _is_showing(node, pyatspi):
            rank += 0.15
        if rank > best_rank:
            best_rank = rank
            best_el = node
    return best_el


def _click_target(element: Any) -> Any:
    role = _safe_role(element).lower()
    parent = getattr(element, "parent", None)
    if role in {"label", "text"} and parent is not None:
        prole = _safe_role(parent).lower()
        if any(k in prole for k in ("button", "menu item", "switch", "tab")):
            return parent
    return element


def _run_action_on_app(
    app: Any,
    action: str,
    element_name: str,
    text_data: str,
    max_elements: int,
    pyatspi: Any,
) -> tuple[bool, str]:
    action = (action or "").strip().lower()

    if action in {"open", "launch", "focus"}:
        for ch in _iter_children(app):
            if _safe_role(ch).lower() in {"frame", "window", "dialog"}:
                try:
                    ch.queryComponent().grabFocus()
                    break
                except Exception:
                    pass
        return True, f"Opened '{_safe_name(app) or 'application'}'."

    if action == "explore":
        items: List[str] = []
        for node in _walk_nodes(app, pyatspi):
            role = _safe_role(node)
            if role.lower() not in _VALID_ROLES or not _is_showing(node, pyatspi):
                continue
            name = _node_label(node)
            if not name:
                continue
            line = f"[{role}] {name}"
            if role.lower() in {"text", "entry", "label"}:
                live = _safe_text(node)
                if live and live != name:
                    line += f" = {live!r}"
            items.append(line)
        unique = list(dict.fromkeys(items))
        if not unique:
            return True, "The application is visible, but no interactive elements were found."
        out = "Available UI Elements:\n" + "\n".join(unique[:max_elements])
        if len(unique) > max_elements:
            out += f"\n... (showing {max_elements} of {len(unique)} elements)"
        return True, out

    if action not in {"click", "double_click", "right_click", "type", "read"}:
        return False, f"Error: Unsupported AT-SPI2 action '{action}'."
    if not element_name.strip():
        return False, f"Error: 'element_name' is required for '{action}'."

    el = _find_element(app, element_name, action, pyatspi)
    if el is None:
        return False, f"Error: Element '{element_name}' not found. Try 'explore' first."

    if action == "click":
        target = _click_target(el)
        try:
            act = target.queryAction()
            n_act = int(act.nActions)
            act_map = {str(act.getName(i) or "").lower(): i for i in range(n_act)}
            for pref in ("press", "click", "activate", "toggle"):
                if pref in act_map:
                    act.doAction(act_map[pref])
                    return True, f"Clicked '{element_name}' (action: {pref})."
            if n_act > 0:
                act.doAction(0)
                return True, f"Clicked '{element_name}'."
        except Exception:
            pass
        try:
            comp = target.queryComponent()
            ext = comp.getExtents(pyatspi.DESKTOP_COORDS)
            cx, cy = int(ext.x + ext.width / 2), int(ext.y + ext.height / 2)
            pyatspi.Registry.generateMouseEvent(cx, cy, "b1c")
            return True, f"Clicked '{element_name}' (mouse {cx},{cy})."
        except Exception as exc:
            return False, f"Failed to click '{element_name}': {exc}"

    if action in {"double_click", "right_click"}:
        target = _click_target(el)
        try:
            ext = target.queryComponent().getExtents(pyatspi.DESKTOP_COORDS)
            cx, cy = int(ext.x + ext.width / 2), int(ext.y + ext.height / 2)
            ev = "b1d" if action == "double_click" else "b3c"
            pyatspi.Registry.generateMouseEvent(cx, cy, ev)
            return True, f"{'Double' if action == 'double_click' else 'Right'}-clicked '{element_name}'."
        except Exception as exc:
            return False, f"Failed to {action} '{element_name}': {exc}"

    if action == "type":
        if not text_data:
            return False, "Error: 'text_data' is required for 'type'."
        try:
            el.queryEditableText().setTextContents(text_data)
            return True, f"Typed into '{element_name}' (EditableText)."
        except Exception as exc:
            return False, f"Failed to type into '{element_name}': {exc}"

    if action == "read":
        val = _safe_text(el) or _node_label(el)
        return True, f"Read '{element_name}': {val}"

    return False, f"Error: Unhandled action '{action}'."


def _handle_request(req: Dict[str, Any]) -> Dict[str, Any]:
    try:
        import pyatspi  # type: ignore[import-not-found]
    except Exception as exc:
        return {"ok": False, "error": f"pyatspi unavailable: {exc}"}

    try:
        desktop = pyatspi.Registry.getDesktop(0)
    except Exception as exc:
        return {"ok": False, "error": f"AT-SPI2 desktop unavailable: {exc}"}

    op = str(req.get("op") or "").strip().lower()

    if op == "list_apps":
        apps_out: List[Dict[str, Any]] = []
        for app in _iter_children(desktop):
            aname = _safe_name(app)
            if not aname:
                continue
            frames: List[Dict[str, Any]] = []
            for ch in _iter_children(app):
                if _safe_role(ch).lower() in {"frame", "window", "dialog"}:
                    frames.append({"name": _safe_name(ch), "active": _is_active(ch, pyatspi)})
            apps_out.append({"name": aname, "frames": frames})
        return {"ok": True, "apps": apps_out}

    if op == "dock_slots":
        shell = None
        for app in _iter_children(desktop):
            if _safe_name(app).lower() == "gnome-shell":
                shell = app
                break
        if shell is None:
            return {"ok": True, "buttons": []}
        dock_buttons: List[str] = []

        def _scan(node: Any, depth: int = 0) -> None:
            if depth > 13 or dock_buttons:
                return
            if _safe_role(node).lower() == "toggle button" and _safe_name(node) == "Show Apps":
                parent = getattr(node, "parent", None)
                while parent is not None:
                    found: List[str] = []

                    def _collect(x: Any, d: int = 0) -> None:
                        if d > 5:
                            return
                        if _safe_role(x).lower() == "button":
                            bn = _safe_name(x)
                            if bn:
                                found.append(bn)
                        for ch in _iter_children(x):
                            _collect(ch, d + 1)

                    _collect(parent)
                    if len(found) >= 2:
                        dock_buttons.extend(found)
                        return
                    parent = getattr(parent, "parent", None)
                return
            for ch in _iter_children(node):
                if _safe_name(ch) in {"Overview", "Window group", "Top window group", "Feedback group"}:
                    continue
                _scan(ch, depth + 1)

        _scan(shell)
        return {"ok": True, "buttons": dock_buttons[:9]}

    if op in {"explore", "action"}:
        app_name = str(req.get("app_name") or "").strip()
        app = _find_app_node(desktop, app_name)
        if app is None:
            return {"ok": False, "error": f"Application '{app_name}' not visible in AT-SPI2."}
        act = "explore" if op == "explore" else str(req.get("action") or "")
        ok, msg = _run_action_on_app(
            app,
            action=act,
            element_name=str(req.get("element_name") or ""),
            text_data=str(req.get("text_data") or ""),
            max_elements=int(req.get("max_elements") or 80),
            pyatspi=pyatspi,
        )
        return {"ok": ok, "message": msg}

    if op == "sequence":
        app_name = str(req.get("app_name") or "").strip()
        app = _find_app_node(desktop, app_name)
        if app is None:
            return {"ok": False, "error": f"Application '{app_name}' not visible in AT-SPI2."}
        steps = req.get("steps") or []
        delay = float(req.get("delay") or 0.15)
        stop_on_error = bool(req.get("stop_on_error", True))
        max_elements = int(req.get("max_elements") or 80)
        results: List[str] = []
        total = len(steps)
        for idx, step in enumerate(steps, start=1):
            if not isinstance(step, dict) or not step.get("action"):
                results.append(f"Step {idx}/{total} failed: missing 'action'.")
                if stop_on_error:
                    break
                continue
            sa = str(step["action"]).strip().lower()
            if sa == "wait":
                secs = max(0.0, min(float(step.get("seconds", 0.5)), 10.0))
                time.sleep(secs)
                results.append(f"Step {idx}/{total}: Waited {secs}s.")
                continue
            el_name = ""
            for k in ("element_name", "element", "target", "name", "field", "label", "placeholder", "input"):
                if step.get(k):
                    el_name = str(step[k])
                    break
            txt = ""
            for k in ("text_data", "key", "keys", "shortcut", "text", "value"):
                if step.get(k):
                    txt = str(step[k])
                    break
            ok, msg = _run_action_on_app(app, sa, el_name, txt, max_elements, pyatspi)
            results.append(f"Step {idx}/{total}: {msg}")
            if not ok and stop_on_error:
                break
            if idx < total and delay > 0:
                time.sleep(delay)
        return {"ok": True, "message": "\n".join(results)}

    return {"ok": False, "error": f"Unknown op: {op}"}


if __name__ == "__main__":
    try:
        raw_in = sys.stdin.read().strip()
        payload = json.loads(raw_in) if raw_in else {"op": "list_apps"}
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"Invalid stdin JSON: {exc}"}))
        sys.exit(0)
    print(json.dumps(_handle_request(payload), ensure_ascii=False))
