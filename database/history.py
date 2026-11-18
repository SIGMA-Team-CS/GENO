"""Static CRUD operations for the conversation history (`messages`) table."""

from __future__ import annotations

from typing import Any, Optional

try:
    from .db_manager import DatabaseManager, utc_now_iso
except ImportError:
    from db_manager import DatabaseManager, utc_now_iso


class HistoryManager:
    """Static CRUD interface for chat/voice messages in the `messages` table."""

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------
    @staticmethod
    def add_message(
        role: str,
        content: str,
        timestamp: Optional[str] = None,
    ) -> dict[str, Any]:
        """Insert a new message and return the created record as a dict."""
        cleaned_role = role.strip()
        if not cleaned_role:
            raise ValueError("role must be a non-empty string.")
        if content is None:
            raise ValueError("content must not be None.")

        created_timestamp = timestamp or utc_now_iso()
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (role, content, timestamp)
                VALUES (?, ?, ?)
                """,
                (cleaned_role, content, created_timestamp),
            )
            message_id = cursor.lastrowid
            row = conn.execute(
                "SELECT id, role, content, timestamp FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
        return row  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    @staticmethod
    def get_message(message_id: int) -> Optional[dict[str, Any]]:
        """Retrieve a single message by ID, or None if not found."""
        with DatabaseManager.get_connection() as conn:
            return conn.execute(
                "SELECT id, role, content, timestamp FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()

    @staticmethod
    def get_messages(
        *,
        role: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        ascending: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve messages with optional role filter, ordering, and pagination."""
        order = "ASC" if ascending else "DESC"
        query = "SELECT id, role, content, timestamp FROM messages"
        params: list[Any] = []

        if role is not None:
            query += " WHERE role = ?"
            params.append(role)

        query += f" ORDER BY timestamp {order}, id {order}"

        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset > 0:
            query += " LIMIT -1 OFFSET ?"
            params.append(offset)

        with DatabaseManager.get_connection() as conn:
            return conn.execute(query, params).fetchall()

    @staticmethod
    def get_recent_messages(limit: int = 20) -> list[dict[str, Any]]:
        """Return the latest `limit` messages ordered oldest-to-newest."""
        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, timestamp
                FROM messages
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        rows.reverse()
        return rows

    @staticmethod
    def search_messages(query: str, limit: int = 50) -> list[dict[str, Any]]:
        """Search messages whose content matches `query` (case-insensitive)."""
        pattern = f"%{query}%"
        with DatabaseManager.get_connection() as conn:
            return conn.execute(
                """
                SELECT id, role, content, timestamp
                FROM messages
                WHERE content LIKE ?
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (pattern, limit),
            ).fetchall()

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    @staticmethod
    def update_message(
        message_id: int,
        *,
        role: Optional[str] = None,
        content: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Update a message's role and/or content. Returns updated dict or None."""
        updates: list[str] = []
        params: list[Any] = []

        if role is not None:
            cleaned_role = role.strip()
            if not cleaned_role:
                raise ValueError("role must be a non-empty string.")
            updates.append("role = ?")
            params.append(cleaned_role)

        if content is not None:
            updates.append("content = ?")
            params.append(content)

        if not updates:
            return HistoryManager.get_message(message_id)

        params.append(message_id)
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                f"UPDATE messages SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            if cursor.rowcount == 0:
                return None
            return conn.execute(
                "SELECT id, role, content, timestamp FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------
    @staticmethod
    def delete_message(message_id: int) -> bool:
        """Delete a message by ID. Returns True if a row was deleted."""
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE id = ?",
                (message_id,),
            )
            return cursor.rowcount > 0

    @staticmethod
    def clear_history() -> int:
        """Delete all messages and return the count of deleted rows."""
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute("DELETE FROM messages")
            return cursor.rowcount


# Direct module-level function aliases
add_message = HistoryManager.add_message
get_message = HistoryManager.get_message
get_messages = HistoryManager.get_messages
get_recent_messages = HistoryManager.get_recent_messages
search_messages = HistoryManager.search_messages
update_message = HistoryManager.update_message
delete_message = HistoryManager.delete_message
clear_history = HistoryManager.clear_history
