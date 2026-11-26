"""Static CRUD operations for voice notes and reminders (`reminders`) table.

Fields: `id`, `title`, `description`, `due_time`, `is_completed`,
`created_at`, `updated_at` (timestamps managed automatically by SQLite).
"""

from __future__ import annotations

from typing import Any, Optional

try:
    from .db_manager import DatabaseManager, utc_now_iso
except ImportError:
    from db_manager import DatabaseManager, utc_now_iso  # type: ignore[no-redef]

_UNSET = object()

_SELECT_COLUMNS = (
    "id, title, description, details, due_time, is_completed, created_at, updated_at"
)


def _normalize_reminder(row: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Convert SQLite integer boolean (`0`/`1`) into Python `bool`."""
    if row is None:
        return None
    row["is_completed"] = bool(row["is_completed"])
    return row


class TaskManager:
    """Static CRUD interface for notes and alarms in the `reminders` table."""

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------
    @staticmethod
    def create_reminder(
        title: str,
        description: Optional[str] = None,
        details: Optional[str] = None,
        due_time: Optional[str] = None,
        is_completed: bool = False,
    ) -> dict[str, Any]:
        """Insert a new reminder/voice note and return it as a dict."""
        cleaned_title = title.strip()
        if not cleaned_title:
            raise ValueError("title must be a non-empty string.")

        completed_flag = 1 if is_completed else 0
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO reminders (title, description, details, due_time, is_completed)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cleaned_title, description, details, due_time, completed_flag),
            )
            reminder_id = cursor.lastrowid
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM reminders WHERE id = ?",
                (reminder_id,),
            ).fetchone()
        return _normalize_reminder(row)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    @staticmethod
    def get_reminder(reminder_id: int) -> Optional[dict[str, Any]]:
        """Retrieve a single reminder by ID, or None if not found."""
        with DatabaseManager.get_connection() as conn:
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM reminders WHERE id = ?",
                (reminder_id,),
            ).fetchone()
        return _normalize_reminder(row)

    @staticmethod
    def get_reminders(
        *,
        is_completed: Optional[bool] = None,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List reminders with optional completion status filter and pagination."""
        query = f"SELECT {_SELECT_COLUMNS} FROM reminders"
        params: list[Any] = []

        if is_completed is not None:
            query += " WHERE is_completed = ?"
            params.append(1 if is_completed else 0)

        query += " ORDER BY (due_time IS NULL) ASC, due_time ASC, created_at ASC, id ASC"

        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset > 0:
            query += " LIMIT -1 OFFSET ?"
            params.append(offset)

        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_normalize_reminder(row) for row in rows if row is not None]  # type: ignore[misc]

    @staticmethod
    def get_pending_reminders() -> list[dict[str, Any]]:
        """Return all incomplete reminders ordered by due time."""
        return TaskManager.get_reminders(is_completed=False)

    @staticmethod
    def get_due_reminders(
        before_time: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Return incomplete reminders whose `due_time` <= `before_time` (default: now UTC)."""
        cutoff = before_time or utc_now_iso()
        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM reminders
                WHERE is_completed = 0
                  AND due_time IS NOT NULL
                  AND due_time <= ?
                ORDER BY due_time ASC, id ASC
                """,
                (cutoff,),
            ).fetchall()
        return [_normalize_reminder(row) for row in rows if row is not None]  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    @staticmethod
    def update_reminder(
        reminder_id: int,
        *,
        title: Optional[str] = None,
        description: Any = _UNSET,
        details: Any = _UNSET,
        due_time: Any = _UNSET,
        is_completed: Optional[bool] = None,
    ) -> Optional[dict[str, Any]]:
        """Update fields of a reminder. SQLite auto-updates `updated_at`.

        Pass `description=None`, `details=None`, or `due_time=None` to clear them.
        """
        updates: list[str] = []
        params: list[Any] = []

        if title is not None:
            cleaned_title = title.strip()
            if not cleaned_title:
                raise ValueError("title must be a non-empty string.")
            updates.append("title = ?")
            params.append(cleaned_title)

        if description is not _UNSET:
            updates.append("description = ?")
            params.append(description)

        if details is not _UNSET:
            updates.append("details = ?")
            params.append(details)

        if due_time is not _UNSET:
            updates.append("due_time = ?")
            params.append(due_time)

        if is_completed is not None:
            updates.append("is_completed = ?")
            params.append(1 if is_completed else 0)

        if not updates:
            return TaskManager.get_reminder(reminder_id)

        params.append(reminder_id)
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                f"UPDATE reminders SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM reminders WHERE id = ?",
                (reminder_id,),
            ).fetchone()
        return _normalize_reminder(row)

    @staticmethod
    def mark_completed(
        reminder_id: int,
        completed: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Mark a reminder as completed (or incomplete when `completed=False`)."""
        return TaskManager.update_reminder(reminder_id, is_completed=completed)

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------
    @staticmethod
    def delete_reminder(reminder_id: int) -> bool:
        """Delete a reminder by ID. Returns True if a row was deleted."""
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM reminders WHERE id = ?",
                (reminder_id,),
            )
            return cursor.rowcount > 0

    @staticmethod
    def delete_completed_reminders() -> int:
        """Delete all completed reminders and return the count of deleted rows."""
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute("DELETE FROM reminders WHERE is_completed = 1")
            return cursor.rowcount

    @staticmethod
    def clear_reminders() -> int:
        """Delete all reminders and return the count of deleted rows."""
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute("DELETE FROM reminders")
            return cursor.rowcount


# Direct module-level function aliases
create_reminder = TaskManager.create_reminder
get_reminder = TaskManager.get_reminder
get_reminders = TaskManager.get_reminders
get_pending_reminders = TaskManager.get_pending_reminders
get_due_reminders = TaskManager.get_due_reminders
update_reminder = TaskManager.update_reminder
mark_completed = TaskManager.mark_completed
delete_reminder = TaskManager.delete_reminder
delete_completed_reminders = TaskManager.delete_completed_reminders
clear_reminders = TaskManager.clear_reminders
