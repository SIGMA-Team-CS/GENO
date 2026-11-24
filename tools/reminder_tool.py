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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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


def _resolve_due_time(
    due_time: Optional[str],
    in_minutes: Optional[float],
    in_seconds: Optional[float],
) -> Optional[str]:
    """Convert relative offsets or local timestamps into normalized UTC ISO-8601."""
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

    parsed = datetime.fromisoformat(raw.replace(" ", "T"))
    if parsed.tzinfo is None:
        local_tz = datetime.now().astimezone().tzinfo
        parsed = parsed.replace(tzinfo=local_tz)
    return _format_utc_iso(parsed)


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


def notify_reminder(reminder: dict[str, Any]) -> bool:
    """Send an Ubuntu desktop notification for a reminder via `notify-send`."""
    if not shutil.which("notify-send"):
        return False
    title = f"GENO Reminder: {reminder['title']}"
    body_lines = [p for p in (reminder.get("description"), reminder.get("details")) if p]
    body = "\n".join(body_lines) if body_lines else f"Due: {reminder.get('due_time', 'now')}"
    try:
        subprocess.run(
            ["notify-send", "-u", "normal", title, body],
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
    on_due: Optional[Callable[[dict[str, Any]], None]] = None,
    idle_check_seconds: float = 60.0,
) -> None:
    """Start an event-driven daemon thread that fires reminders at their exact `due_time`.

    Args:
        on_due: Optional callback invoked with the reminder dict when due
                (e.g. to speak the reminder via TTS in addition to `notify-send`).
        idle_check_seconds: Fallback sleep duration when no timed reminders exist.
    """
    global _watcher_thread
    if _watcher_thread is not None and _watcher_thread.is_alive():
        _wake_watcher()
        return

    _watcher_stop.clear()
    _watcher_wakeup.clear()

    def _loop() -> None:
        while not _watcher_stop.is_set():
            wait_seconds = idle_check_seconds
            try:
                if DatabaseManager.is_connected():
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
                        if remaining <= 0:
                            _notified_ids.add(rid)
                            notify_reminder(rem)
                            if on_due is not None:
                                try:
                                    on_due(rem)
                                except Exception:
                                    pass
                        elif next_delay is None or remaining < next_delay:
                            next_delay = remaining

                    if next_delay is not None:
                        wait_seconds = min(next_delay, idle_check_seconds)
            except Exception:
                wait_seconds = 5.0

            # Sleep for the exact seconds until the next due reminder, waking instantly on DB changes
            _watcher_wakeup.wait(timeout=max(0.05, wait_seconds))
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

            def _on_due(rem: dict[str, Any]) -> None:
                fired.append(rem)
                fired_event.set()

            start_reminder_watcher(on_due=_on_due)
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
