"""TOOL: reminder_tool

Manages voice notes, tasks, and exact-time reminders stored in GENO's local
SQLite database (`database/tasks.py` -> `reminders` table).

Exact-time notification scheduling:
    Instead of polling every N seconds, `start_reminder_watcher()` computes the
    exact seconds until the earliest pending reminder's `due_time` and sleeps on
    a `threading.Event` (0% CPU). Whenever a reminder is added, updated, deleted,
    or uncompleted, the event wakes up immediately and recalculates the next
    target time — so notifications fire on the exact second `due_time` arrives!

Supported actions:
    - add             : Create a reminder/note with `title`, optional `description`,
                        optional `details`, and optional `due_time` (ISO UTC/local)
                        OR relative offset `in_minutes` / `in_seconds`.
    - list            : List all reminders.
    - pending         : List only incomplete reminders ordered by due time.
    - completed       : List only completed reminders.
    - due             : List currently due incomplete reminders (and optionally send
                        desktop notifications when `notify=True`).
    - complete        : Mark `reminder_id` as completed.
    - uncomplete      : Mark `reminder_id` as pending again.
    - update          : Update `title`, `description`, `details`, `due_time`, or
                        `in_minutes` of `reminder_id`.
    - delete          : Delete a reminder by `reminder_id`.
    - clear_completed : Delete all completed reminders.

Parameters:
    action      (str)        : One of the supported actions above.
    title       (str)        : Reminder title (required for `add`).
    description (str | None) : Short summary/subtitle of the reminder.
    details     (str | None) : Detailed notes, steps, links, or extra context.
    due_time    (str | None) : Explicit due timestamp (`YYYY-MM-DDTHH:MM:SSZ` or
                               local `YYYY-MM-DD HH:MM`).
    in_minutes  (float|None) : Relative delay in minutes from now (e.g. `30`).
    in_seconds  (float|None) : Relative delay in seconds from now (e.g. `15`).
    reminder_id (int | None) : Target reminder ID (for `complete`, `uncomplete`,
                               `update`, `delete`).
    notify      (bool)       : Send `notify-send` alerts for `action="due"` (default: False).

Returns:
    str : Human- and LLM-readable confirmation, formatted reminder list, or `"Error: ..."`.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from database.db_manager import DatabaseManager
from database.tasks import TaskManager

_watcher_stop = threading.Event()
_watcher_wakeup = threading.Event()
_watcher_thread: Optional[threading.Thread] = None
_notified_ids: set[int] = set()


def _ensure_db_connected() -> None:
    if not DatabaseManager.is_connected():
        DatabaseManager.connect()


def _format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime to match SQLite's `%Y-%m-%dT%H:%M:%fZ` format."""
    utc_dt = dt.astimezone(timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc_dt.microsecond // 1000:03d}Z"


def _parse_utc_iso(ts: str) -> datetime:
    raw = ts.strip()
    if raw.endswith("Z"):
        return datetime.fromisoformat(raw[:-1] + "+00:00")
    dt = datetime.fromisoformat(raw.replace(" ", "T"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_natural_due_time(raw: str) -> Optional[datetime]:
    """Parse common Arabic/English natural due expressions (e.g. 'Saturday 13:00', 'يوم السبت الساعة 1')."""
    import re

    text = raw.strip().lower()
    now_local = datetime.now().astimezone()

    # Weekday map (Monday=0 .. Sunday=6)
    weekdays = {
        "monday": 0, "mon": 0, "الاثنين": 0, "الإثنين": 0, "الاتنين": 0,
        "tuesday": 1, "tue": 1, "الثلاثاء": 1, "التلات": 1,
        "wednesday": 2, "wed": 2, "الاربعاء": 2, "الأربعاء": 2, "الاربع": 2,
        "thursday": 3, "thu": 3, "الخميس": 3,
        "friday": 4, "fri": 4, "الجمعة": 4, "الجمعه": 4,
        "saturday": 5, "sat": 5, "السبت": 5,
        "sunday": 6, "sun": 6, "الاحد": 6, "الأحد": 6, "الحد": 6,
    }

    target_date = None
    if any(k in text for k in ("tomorrow", "غدا", "غداً", "بكرة", "بكره")):
        target_date = (now_local + timedelta(days=1)).date()
    elif any(k in text for k in ("today", "اليوم", "النهاردة", "النهارده")):
        target_date = now_local.date()
    else:
        for name, wd in weekdays.items():
            if name in text:
                delta = (wd - now_local.weekday()) % 7
                if delta == 0:
                    delta = 7
                target_date = (now_local + timedelta(days=delta)).date()
                break

    if target_date is None:
        return None

    # Extract hour:minute (default 09:00 if only a day was mentioned)
    hour, minute = 9, 0
    m_time = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|ص|م|صباحا|صباحاً|مساء|مساءً|الضهر|الظهر)?\b", text)
    if m_time:
        hour = int(m_time.group(1))
        minute = int(m_time.group(2) or 0)
        mer = (m_time.group(3) or "").strip()
        if mer in ("pm", "م", "مساء", "مساءً") and 1 <= hour < 12:
            hour += 12
        elif mer in ("am", "ص", "صباحا", "صباحاً") and hour == 12:
            hour = 0

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None

    return datetime(
        target_date.year,
        target_date.month,
        target_date.day,
        hour,
        minute,
        tzinfo=now_local.tzinfo,
    )


def _resolve_due_time(
    due_time: Optional[str],
    in_minutes: Optional[float],
    in_seconds: Optional[float],
) -> Optional[str]:
    """Convert relative offsets, ISO timestamps, or natural Arabic/English day/time phrases into UTC ISO-8601."""
    if in_minutes is not None or in_seconds is not None:
        total_seconds = float(in_minutes or 0) * 60.0 + float(in_seconds or 0)
        if total_seconds < 0:
            raise ValueError("Relative reminder delay must be non-negative.")
        target = datetime.now(timezone.utc) + timedelta(seconds=total_seconds)
        return _format_utc_iso(target)

    if due_time is None or not str(due_time).strip():
        return None

    raw = str(due_time).strip()
    if raw.endswith("Z"):
        parsed = datetime.fromisoformat(raw[:-1] + "+00:00")
        return _format_utc_iso(parsed)

    try:
        parsed = datetime.fromisoformat(raw.replace(" ", "T"))
        if parsed.tzinfo is None:
            local_tz = datetime.now().astimezone().tzinfo
            parsed = parsed.replace(tzinfo=local_tz)
        return _format_utc_iso(parsed)
    except ValueError:
        natural = _parse_natural_due_time(raw)
        if natural is not None:
            return _format_utc_iso(natural)
        raise


def _format_reminder(rem: dict[str, Any]) -> str:
    state = "DONE" if rem["is_completed"] else "PENDING"
    parts = [f"[#{rem['id']}] ({state}) {rem['title']}"]
    if rem.get("due_time"):
        parts.append(f"due: {rem['due_time']}")
    if rem.get("description"):
        parts.append(f"desc: {rem['description']}")
    if rem.get("details"):
        parts.append(f"details: {rem['details']}")
    return " | ".join(parts)


def _clean_notify_env() -> dict[str, str]:
    """Ensure desktop notification env vars exist even when daemon started at boot via systemd."""
    import os

    env = os.environ.copy()
    uid = getattr(os, "getuid", lambda: 1000)()
    rt_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}"
    if Path(rt_dir).is_dir():
        env.setdefault("XDG_RUNTIME_DIR", rt_dir)
        bus = Path(rt_dir) / "bus"
        if bus.exists():
            env.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path={bus}")
        if not env.get("WAYLAND_DISPLAY"):
            for cand in ("wayland-0", "wayland-1"):
                if (Path(rt_dir) / cand).exists():
                    env["WAYLAND_DISPLAY"] = cand
                    break
    if not env.get("DISPLAY") and Path("/tmp/.X11-unix/X0").exists():
        env["DISPLAY"] = ":0"
    return env


def notify_reminder(reminder: dict[str, Any]) -> bool:
    """Send an Ubuntu desktop notification for a reminder via `notify-send`."""
    if not shutil.which("notify-send"):
        return False
    is_missed = bool(reminder.get("_missed"))
    prefix = "GENO Missed Reminder" if is_missed else "GENO Reminder"
    title = f"{prefix}: {reminder['title']}"
    body_lines = [p for p in (reminder.get("description"), reminder.get("details")) if p]
    body = "\n".join(body_lines) if body_lines else f"Due: {reminder.get('due_time', 'now')}"
    try:
        subprocess.run(
            ["notify-send", "-u", "normal", "-i", "io.github.sigma_team_cs.Geno", title, body],
            env=_clean_notify_env(),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return True
    except Exception:
        return False


def _wake_watcher() -> None:
    """Signal the watcher thread to immediately recalculate the next due time."""
    _watcher_wakeup.set()


def start_reminder_watcher(
    on_due: Optional[Callable[[Any], None]] = None,
    idle_check_seconds: float = 30.0,
    is_busy: Optional[Callable[[], bool]] = None,
    post_busy_delay: float = 3.0,
    startup_delay: float = 3.5,
) -> None:
    """Start an event-driven daemon thread that fires reminders at their exact `due_time`.

    Features:
      - Startup catch-up: waits `startup_delay` seconds so audio/desktop are ready, then
        announces any missed/overdue reminders whose time passed while the PC was off.
      - Busy deferral: if `is_busy()` is True (an active voice/AI turn is in progress),
        holds due reminders until the turn finishes PLUS `post_busy_delay` seconds, then
        delivers them cleanly without interrupting the user.
    """
    global _watcher_thread
    if _watcher_thread is not None and _watcher_thread.is_alive():
        _wake_watcher()
        return

    _watcher_stop.clear()
    _watcher_wakeup.clear()

    def _wait_until_idle() -> bool:
        """Wait until GENO is idle + `post_busy_delay` quiet seconds. Returns False if stopping."""
        if is_busy is None:
            return not _watcher_stop.is_set()
        was_busy = False
        while not _watcher_stop.is_set():
            try:
                busy_now = bool(is_busy())
            except Exception:
                busy_now = False
            if busy_now:
                was_busy = True
                _watcher_stop.wait(timeout=0.35)
                continue
            if not was_busy:
                return True
            # Active command just finished: wait a polite `post_busy_delay` seconds,
            # resetting if another command starts during the cooldown.
            quiet_left = max(0.0, float(post_busy_delay))
            re_busied = False
            while quiet_left > 0.0 and not _watcher_stop.is_set():
                step = min(0.25, quiet_left)
                _watcher_stop.wait(timeout=step)
                quiet_left -= step
                try:
                    if bool(is_busy()):
                        re_busied = True
                        break
                except Exception:
                    pass
            if not re_busied:
                return not _watcher_stop.is_set()
        return False

    def _loop() -> None:
        # Give audio/PipeWire and desktop session a moment to settle on startup/boot
        if startup_delay > 0:
            _watcher_stop.wait(timeout=float(startup_delay))

        while not _watcher_stop.is_set():
            wait_seconds = idle_check_seconds
            due_batch: list[dict[str, Any]] = []
            try:
                if not DatabaseManager.is_connected():
                    DatabaseManager.connect()
                pending = TaskManager.get_pending_reminders()
                now_utc = datetime.now(timezone.utc)
                next_delay: Optional[float] = None

                for rem in pending:
                    rid = rem["id"]
                    due_str = rem.get("due_time")
                    if not due_str or rid in _notified_ids:
                        continue
                    try:
                        due_dt = _parse_utc_iso(due_str)
                    except ValueError:
                        continue

                    remaining = (due_dt - now_utc).total_seconds()
                    if remaining <= 0.5:
                        rem_copy = dict(rem)
                        # Mark as missed/overdue if its scheduled time passed > 90s ago
                        rem_copy["_missed"] = remaining < -90.0
                        due_batch.append(rem_copy)
                    elif next_delay is None or remaining < next_delay:
                        next_delay = remaining

                if due_batch:
                    if not _wait_until_idle():
                        break
                    # Re-check DB in case the user completed/deleted a reminder while waiting
                    fresh_pending = {r["id"]: r for r in TaskManager.get_pending_reminders()}
                    ready_batch: list[dict[str, Any]] = []
                    for rem in due_batch:
                        rid = rem["id"]
                        if rid in fresh_pending and rid not in _notified_ids:
                            merged = dict(fresh_pending[rid])
                            merged["_missed"] = bool(rem.get("_missed"))
                            _notified_ids.add(rid)
                            ready_batch.append(merged)

                    if ready_batch:
                        if on_due is not None:
                            try:
                                on_due(ready_batch)
                            except Exception:
                                for r in ready_batch:
                                    notify_reminder(r)
                        else:
                            for r in ready_batch:
                                notify_reminder(r)

                if next_delay is not None:
                    wait_seconds = min(next_delay, idle_check_seconds)
            except Exception:
                wait_seconds = 5.0

            # Sleep for the exact seconds until the next due reminder, waking instantly on DB changes
            _watcher_wakeup.wait(timeout=max(0.2, wait_seconds))
            _watcher_wakeup.clear()

    _watcher_thread = threading.Thread(target=_loop, name="geno-reminder-watcher", daemon=True)
    _watcher_thread.start()


def stop_reminder_watcher() -> None:
    """Stop the background reminder scheduler cleanly."""
    _watcher_stop.set()
    _watcher_wakeup.set()
    if _watcher_thread is not None and _watcher_thread.is_alive():
        _watcher_thread.join(timeout=2.0)


def reminder_tool(
    action: str,
    title: str = "",
    description: Optional[str] = None,
    details: Optional[str] = None,
    due_time: Optional[str] = None,
    in_minutes: Optional[float] = None,
    in_seconds: Optional[float] = None,
    reminder_id: Optional[int] = None,
    notify: bool = False,
) -> str:
    """Execute a reminder/task action against GENO's local SQLite database."""
    act = action.strip().lower()
    _ensure_db_connected()

    try:
        if act in {"add", "create"}:
            if not title.strip():
                return "Error: 'title' is required to create a reminder."
            resolved_due = _resolve_due_time(due_time, in_minutes, in_seconds)
            rem = TaskManager.create_reminder(
                title=title.strip(),
                description=description,
                details=details,
                due_time=resolved_due,
            )
            _wake_watcher()
            return f"Reminder created: {_format_reminder(rem)}"

        if act == "list":
            rows = TaskManager.get_reminders()
            if not rows:
                return "No reminders found."
            return "All Reminders:\n" + "\n".join(_format_reminder(r) for r in rows)

        if act == "pending":
            rows = TaskManager.get_pending_reminders()
            if not rows:
                return "No pending reminders."
            return "Pending Reminders:\n" + "\n".join(_format_reminder(r) for r in rows)

        if act == "completed":
            rows = TaskManager.get_reminders(is_completed=True)
            if not rows:
                return "No completed reminders."
            return "Completed Reminders:\n" + "\n".join(_format_reminder(r) for r in rows)

        if act == "due":
            rows = TaskManager.get_due_reminders()
            if not rows:
                return "No due reminders right now."
            if notify:
                for rem in rows:
                    notify_reminder(rem)
                    _notified_ids.add(rem["id"])
            return "Due Reminders:\n" + "\n".join(_format_reminder(r) for r in rows)

        if act in {"complete", "uncomplete"}:
            if reminder_id is None:
                return f"Error: 'reminder_id' is required for '{act}'."
            updated = TaskManager.mark_completed(int(reminder_id), completed=(act == "complete"))
            if updated is None:
                return f"Error: Reminder #{reminder_id} not found."
            if act == "uncomplete":
                _notified_ids.discard(int(reminder_id))
            _wake_watcher()
            return f"Updated reminder: {_format_reminder(updated)}"

        if act == "update":
            if reminder_id is None:
                return "Error: 'reminder_id' is required for 'update'."
            kwargs: dict[str, Any] = {}
            if title.strip():
                kwargs["title"] = title.strip()
            if description is not None:
                kwargs["description"] = description
            if details is not None:
                kwargs["details"] = details
            if due_time is not None or in_minutes is not None or in_seconds is not None:
                kwargs["due_time"] = _resolve_due_time(due_time, in_minutes, in_seconds)
                _notified_ids.discard(int(reminder_id))
            updated = TaskManager.update_reminder(int(reminder_id), **kwargs)
            if updated is None:
                return f"Error: Reminder #{reminder_id} not found."
            _wake_watcher()
            return f"Updated reminder: {_format_reminder(updated)}"

        if act == "delete":
            if reminder_id is None:
                return "Error: 'reminder_id' is required for 'delete'."
            deleted = TaskManager.delete_reminder(int(reminder_id))
            _notified_ids.discard(int(reminder_id))
            if not deleted:
                return f"Error: Reminder #{reminder_id} not found."
            _wake_watcher()
            return f"Deleted reminder #{reminder_id}."

        if act == "clear_completed":
            count = TaskManager.delete_completed_reminders()
            return f"Cleared {count} completed reminder(s)."

        return (
            f"Error: Unknown action '{action}'. "
            "Valid actions: add, list, pending, completed, due, complete, uncomplete, update, delete, clear_completed."
        )
    except ValueError as exc:
        return f"Error: {exc}"
    except Exception as exc:
        return f"Failed to execute reminder action '{act}': {exc}"


if __name__ == "__main__":
    import tempfile
    import time

    print("=== Running reminder_tool self-tests ===")
    with tempfile.TemporaryDirectory() as tmpdir:
        DatabaseManager.configure(Path(tmpdir) / "geno_test.db")
        DatabaseManager.connect()
        _notified_ids.clear()
        try:
            # 1. Add reminders with description + details
            res1 = reminder_tool(
                "add",
                title="Study Python",
                description="Review SQLite",
                details="Focus on triggers, WAL mode, and indexes",
                in_minutes=30,
            )
            assert "[#1]" in res1 and "details: Focus on triggers" in res1, res1
            print("[PASS] 1. Add reminder with description & details")

            # 2. Test exact-time watcher firing a 1-second reminder on time
            fired: list[dict[str, Any]] = []
            fired_event = threading.Event()

            def _on_due(rem: Any) -> None:
                if isinstance(rem, list):
                    fired.extend(rem)
                else:
                    fired.append(rem)
                fired_event.set()

            start_reminder_watcher(on_due=_on_due, startup_delay=0.0)
            start_ts = time.monotonic()
            reminder_tool("add", title="Exact Timer", details="Should fire in ~1s", in_seconds=1)
            assert fired_event.wait(timeout=3.0), "Reminder watcher did not fire on time!"
            elapsed = time.monotonic() - start_ts
            stop_reminder_watcher()
            assert fired[0]["title"] == "Exact Timer" and fired[0]["details"] == "Should fire in ~1s"
            assert 0.8 <= elapsed <= 2.2, f"Unexpected fire delay: {elapsed:.2f}s"
            print(f"[PASS] 2. Exact-time watcher fired in {elapsed:.2f}s (target: 1.0s)")

            # 3. Update details & complete
            upd = reminder_tool(
                "update",
                reminder_id=1,
                title="Study GENO",
                details="Updated detailed notes",
            )
            assert "Study GENO" in upd and "Updated detailed notes" in upd, upd
            comp = reminder_tool("complete", reminder_id=2)
            assert "(DONE)" in comp, comp
            print("[PASS] 3. Update details & mark completed")

            # 4. Clear completed & delete
            assert "Cleared 1" in reminder_tool("clear_completed")
            assert "Deleted reminder #1" in reminder_tool("delete", reminder_id=1)
            assert reminder_tool("list") == "No reminders found."
            print("[PASS] 4. Clear completed & delete")
        finally:
            stop_reminder_watcher()
            DatabaseManager.close()

    print("=== All reminder_tool self-tests passed! ===")
