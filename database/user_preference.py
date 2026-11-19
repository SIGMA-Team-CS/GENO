"""Static CRUD operations for user settings and facts (`preferences`) table.

`created_at` and `updated_at` are maintained automatically by SQLite defaults
and the `trg_preferences_updated_at` trigger.
"""

from __future__ import annotations

from typing import Any, Optional

try:
    from .db_manager import DatabaseManager
except ImportError:
    from db_manager import DatabaseManager  # type: ignore[no-redef]


_SELECT_COLUMNS = "key, value, created_at, updated_at"


class UserPreferenceManager:
    """Static key-value CRUD interface for the `preferences` table."""

    # ------------------------------------------------------------------
    # Create / Upsert
    # ------------------------------------------------------------------
    @staticmethod
    def create_preference(key: str, value: Any) -> dict[str, Any]:
        """Insert a new preference key-value pair.

        Raises `sqlite3.IntegrityError` if `key` already exists.
        Use `set_preference` for insert-or-update behavior.
        """
        cleaned_key = key.strip()
        if not cleaned_key:
            raise ValueError("key must be a non-empty string.")

        stored_value = str(value)
        with DatabaseManager.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value)
                VALUES (?, ?)
                """,
                (cleaned_key, stored_value),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (cleaned_key,),
            ).fetchone()
        return row  # type: ignore[return-value]

    @staticmethod
    def set_preference(key: str, value: Any) -> dict[str, Any]:
        """Create a preference or update it if the key already exists (upsert)."""
        cleaned_key = key.strip()
        if not cleaned_key:
            raise ValueError("key must be a non-empty string.")

        stored_value = str(value)
        with DatabaseManager.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value
                """,
                (cleaned_key, stored_value),
            )
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (cleaned_key,),
            ).fetchone()
        return row  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    @staticmethod
    def get_preference(key: str) -> Optional[dict[str, Any]]:
        """Retrieve a preference record (`key`, `value`, `created_at`, `updated_at`) or None."""
        with DatabaseManager.get_connection() as conn:
            return conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (key,),
            ).fetchone()

    @staticmethod
    def get_value(key: str, default: Optional[str] = None) -> Optional[str]:
        """Retrieve only the stored value for `key`, or `default` if missing."""
        record = UserPreferenceManager.get_preference(key)
        return record["value"] if record is not None else default

    @staticmethod
    def get_all_preferences() -> list[dict[str, Any]]:
        """Return all preference records ordered alphabetically by key."""
        with DatabaseManager.get_connection() as conn:
            return conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences ORDER BY key ASC"
            ).fetchall()

    @staticmethod
    def get_preferences_map() -> dict[str, str]:
        """Return all preferences as a simple `{key: value}` dictionary."""
        return {
            row["key"]: row["value"]
            for row in UserPreferenceManager.get_all_preferences()
        }

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    @staticmethod
    def update_preference(key: str, value: Any) -> Optional[dict[str, Any]]:
        """Update an existing preference's value. SQLite auto-updates `updated_at`."""
        stored_value = str(value)
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE preferences
                SET value = ?
                WHERE key = ?
                """,
                (stored_value, key),
            )
            if cursor.rowcount == 0:
                return None
            return conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM preferences WHERE key = ?",
                (key,),
            ).fetchone()

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------
    @staticmethod
    def delete_preference(key: str) -> bool:
        """Delete a preference by key. Returns True if a row was deleted."""
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM preferences WHERE key = ?",
                (key,),
            )
            return cursor.rowcount > 0

    @staticmethod
    def clear_preferences() -> int:
        """Delete all preferences and return the count of deleted rows."""
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute("DELETE FROM preferences")
            return cursor.rowcount


# Direct module-level function aliases
create_preference = UserPreferenceManager.create_preference
set_preference = UserPreferenceManager.set_preference
get_preference = UserPreferenceManager.get_preference
get_value = UserPreferenceManager.get_value
get_all_preferences = UserPreferenceManager.get_all_preferences
get_preferences_map = UserPreferenceManager.get_preferences_map
update_preference = UserPreferenceManager.update_preference
delete_preference = UserPreferenceManager.delete_preference
clear_preferences = UserPreferenceManager.clear_preferences
