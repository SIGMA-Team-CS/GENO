"""Static CRUD operations for user settings and facts (`preferences`) table."""

from __future__ import annotations

from typing import Any, Optional

try:
    from .db_manager import DatabaseManager, utc_now_iso
except ImportError:
    from db_manager import DatabaseManager, utc_now_iso  # type: ignore[no-redef]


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

        now = utc_now_iso()
        stored_value = str(value)
        with DatabaseManager.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                """,
                (cleaned_key, stored_value, now),
            )
            row = conn.execute(
                "SELECT key, value, updated_at FROM preferences WHERE key = ?",
                (cleaned_key,),
            ).fetchone()
        return row  # type: ignore[return-value]

    @staticmethod
    def set_preference(key: str, value: Any) -> dict[str, Any]:
        """Create a preference or update it if the key already exists (upsert)."""
        cleaned_key = key.strip()
        if not cleaned_key:
            raise ValueError("key must be a non-empty string.")

        now = utc_now_iso()
        stored_value = str(value)
        with DatabaseManager.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (cleaned_key, stored_value, now),
            )
            row = conn.execute(
                "SELECT key, value, updated_at FROM preferences WHERE key = ?",
                (cleaned_key,),
            ).fetchone()
        return row  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    @staticmethod
    def get_preference(key: str) -> Optional[dict[str, Any]]:
        """Retrieve a preference record (`key`, `value`, `updated_at`) or None."""
        with DatabaseManager.get_connection() as conn:
            return conn.execute(
                "SELECT key, value, updated_at FROM preferences WHERE key = ?",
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
                "SELECT key, value, updated_at FROM preferences ORDER BY key ASC"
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
        """Update an existing preference's value. Returns updated dict or None."""
        now = utc_now_iso()
        stored_value = str(value)
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE preferences
                SET value = ?, updated_at = ?
                WHERE key = ?
                """,
                (stored_value, now, key),
            )
            if cursor.rowcount == 0:
                return None
            return conn.execute(
                "SELECT key, value, updated_at FROM preferences WHERE key = ?",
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
