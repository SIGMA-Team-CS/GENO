"""Centralized SQLite database manager for GENO.

Lifecycle:
    1. Call `DatabaseManager.connect()` ONCE when the application starts
       (already wired in `main.py`).
    2. Use any static CRUD method in `HistoryManager`, `UserPreferenceManager`,
       or `TaskManager` directly — they all reuse `DatabaseManager._connection`.
    3. Call `DatabaseManager.close()` ONCE when the application shuts down
       (already wired in `main.py`'s `finally:` block).
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_DB_PATH: Path = Path.home() / ".local" / "share" / "geno" / "geno.db"

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        timestamp TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_messages_timestamp
    ON messages (timestamp);
    """,
    """
    CREATE TABLE IF NOT EXISTS preferences (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS reminders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        due_time TEXT,
        is_completed INTEGER NOT NULL DEFAULT 0 CHECK (is_completed IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_reminders_due_time
    ON reminders (due_time);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_reminders_is_completed
    ON reminders (is_completed);
    """,
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dict_factory(cursor: sqlite3.Cursor, row: tuple[Any, ...]) -> dict[str, Any]:
    """SQLite row_factory that returns each row as a Python dictionary."""
    return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}


class DatabaseManager:
    """Shared SQLite manager holding one persistent connection (`_connection`)."""

    _db_path: Path = DEFAULT_DB_PATH
    _connection: Optional[sqlite3.Connection] = None
    _timeout: float = 30.0
    _lock: threading.RLock = threading.RLock()

    @classmethod
    def get_db_path(cls) -> Path:
        """Return the active SQLite database file path."""
        return cls._db_path

    @classmethod
    def is_connected(cls) -> bool:
        """Return True if the shared database connection is currently open."""
        return cls._connection is not None

    @classmethod
    def configure(
        cls,
        db_path: Optional[Path | str] = None,
        *,
        timeout: float = 30.0,
    ) -> Path:
        """Change the database path (closes any currently open connection)."""
        with cls._lock:
            cls.close()
            cls._db_path = (
                Path(db_path).expanduser() if db_path is not None else DEFAULT_DB_PATH
            )
            cls._timeout = timeout
            return cls._db_path

    @classmethod
    def _create_tables(cls, connection: sqlite3.Connection) -> None:
        with connection:
            for statement in _SCHEMA_STATEMENTS:
                connection.execute(statement)

    @classmethod
    def connect(cls) -> sqlite3.Connection:
        """Open the shared SQLite connection once and initialize all tables."""
        with cls._lock:
            if cls._connection is None:
                cls._db_path.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(
                    cls._db_path,
                    timeout=cls._timeout,
                    check_same_thread=False,
                )
                connection.row_factory = dict_factory
                connection.execute("PRAGMA foreign_keys = ON;")
                connection.execute("PRAGMA journal_mode = WAL;")
                connection.execute(f"PRAGMA busy_timeout = {int(cls._timeout * 1000)};")
                cls._create_tables(connection)
                cls._connection = connection
            return cls._connection

    @classmethod
    def init_db(cls) -> Path:
        """Ensure the database connection is open and all tables exist."""
        with cls._lock:
            connection = cls.connect()
            cls._create_tables(connection)
            return cls._db_path

    @classmethod
    @contextmanager
    def get_connection(cls) -> Iterator[sqlite3.Connection]:
        """Yield the already-open `_connection` inside `with connection:` (commit/rollback).

        Raises `RuntimeError` if `DatabaseManager.connect()` has not been called yet.
        """
        with cls._lock:
            if cls._connection is None:
                raise RuntimeError(
                    "Database is not connected. Call DatabaseManager.connect() once at startup."
                )
            with cls._connection:
                yield cls._connection

    @classmethod
    def close(cls) -> None:
        """Close the shared SQLite connection."""
        with cls._lock:
            if cls._connection is not None:
                cls._connection.close()
                cls._connection = None


# Direct module-level shortcuts
connect = DatabaseManager.connect
get_connection = DatabaseManager.get_connection
init_db = DatabaseManager.init_db
configure = DatabaseManager.configure
get_db_path = DatabaseManager.get_db_path
is_connected = DatabaseManager.is_connected
close = DatabaseManager.close


if __name__ == "__main__":
    created_path = DatabaseManager.init_db()
    DatabaseManager.close()
    print(f"GENO database initialized at: {created_path}")
