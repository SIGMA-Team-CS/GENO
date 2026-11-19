"""Static CRUD operations for the conversation history (`messages`) table.

Each record stores a complete interaction:
- `user_request`: transcribed user speech text (e.g. from Groq STT)
- `tools_used`: list of dicts describing every tool invoked by the AI (stored as JSON)
- `ai_response`: final assistant response text
- `created_at` / `updated_at`: UTC timestamps maintained automatically by SQLite
"""

from __future__ import annotations

import json
from typing import Any, Optional

try:
    from .db_manager import DatabaseManager
except ImportError:
    from db_manager import DatabaseManager  # type: ignore[no-redef]


_SELECT_COLUMNS = (
    "id, user_request, tools_used, ai_response, created_at, updated_at"
)


def _serialize_tools(tools_used: Optional[list[dict[str, Any]]]) -> str:
    """Validate and serialize a list of tool dictionaries to JSON text."""
    if tools_used is None:
        return "[]"
    if not isinstance(tools_used, list) or not all(
        isinstance(item, dict) for item in tools_used
    ):
        raise ValueError("tools_used must be a list of dictionaries.")
    return json.dumps(tools_used, ensure_ascii=False)


def _deserialize_message(row: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Decode `tools_used` JSON string back into a Python list of dicts."""
    if row is None:
        return None
    raw_tools = row.get("tools_used")
    if isinstance(raw_tools, str):
        row["tools_used"] = json.loads(raw_tools)
    elif raw_tools is None:
        row["tools_used"] = []
    return row


class HistoryManager:
    """Static CRUD interface for interactions in the `messages` table."""

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------
    @staticmethod
    def add_message(
        user_request: str,
        tools_used: Optional[list[dict[str, Any]]] = None,
        ai_response: str = "",
    ) -> dict[str, Any]:
        """Insert a new interaction record and return it as a dict."""
        cleaned_request = user_request.strip()
        if not cleaned_request:
            raise ValueError("user_request must be a non-empty string.")
        if ai_response is None:
            raise ValueError("ai_response must not be None.")

        serialized_tools = _serialize_tools(tools_used)
        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO messages (user_request, tools_used, ai_response)
                VALUES (?, ?, ?)
                """,
                (cleaned_request, serialized_tools, ai_response),
            )
            message_id = cursor.lastrowid
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
        return _deserialize_message(row)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    @staticmethod
    def get_message(message_id: int) -> Optional[dict[str, Any]]:
        """Retrieve a single message by ID, or None if not found."""
        with DatabaseManager.get_connection() as conn:
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
        return _deserialize_message(row)

    @staticmethod
    def get_messages(
        *,
        limit: Optional[int] = None,
        offset: int = 0,
        ascending: bool = True,
    ) -> list[dict[str, Any]]:
        """Retrieve messages with optional ordering and pagination."""
        order = "ASC" if ascending else "DESC"
        query = (
            f"SELECT {_SELECT_COLUMNS} FROM messages "
            f"ORDER BY created_at {order}, id {order}"
        )
        params: list[Any] = []

        if limit is not None:
            query += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        elif offset > 0:
            query += " LIMIT -1 OFFSET ?"
            params.append(offset)

        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [_deserialize_message(row) for row in rows if row is not None]  # type: ignore[misc]

    @staticmethod
    def get_recent_messages(limit: int = 20) -> list[dict[str, Any]]:
        """Return the latest `limit` messages ordered oldest-to-newest."""
        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM messages
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        rows.reverse()
        return [_deserialize_message(row) for row in rows if row is not None]  # type: ignore[misc]

    @staticmethod
    def search_messages(query: str, limit: int = 50) -> list[dict[str, Any]]:
        """Search messages matching `query` in `user_request` or `ai_response`."""
        pattern = f"%{query}%"
        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM messages
                WHERE user_request LIKE ? OR ai_response LIKE ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
        return [_deserialize_message(row) for row in rows if row is not None]  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    @staticmethod
    def update_message(
        message_id: int,
        *,
        user_request: Optional[str] = None,
        tools_used: Optional[list[dict[str, Any]]] = None,
        ai_response: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Update fields of a message. SQLite automatically updates `updated_at`."""
        updates: list[str] = []
        params: list[Any] = []

        if user_request is not None:
            cleaned_request = user_request.strip()
            if not cleaned_request:
                raise ValueError("user_request must be a non-empty string.")
            updates.append("user_request = ?")
            params.append(cleaned_request)

        if tools_used is not None:
            updates.append("tools_used = ?")
            params.append(_serialize_tools(tools_used))

        if ai_response is not None:
            updates.append("ai_response = ?")
            params.append(ai_response)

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
            row = conn.execute(
                f"SELECT {_SELECT_COLUMNS} FROM messages WHERE id = ?",
                (message_id,),
            ).fetchone()
        return _deserialize_message(row)

    @staticmethod
    def append_tool_usage(
        message_id: int,
        tool: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        """Append a single tool dict to an existing message's `tools_used` list."""
        if not isinstance(tool, dict):
            raise ValueError("tool must be a dictionary.")
        existing = HistoryManager.get_message(message_id)
        if existing is None:
            return None
        updated_tools = list(existing["tools_used"])
        updated_tools.append(tool)
        return HistoryManager.update_message(message_id, tools_used=updated_tools)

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
append_tool_usage = HistoryManager.append_tool_usage
delete_message = HistoryManager.delete_message
clear_history = HistoryManager.clear_history
