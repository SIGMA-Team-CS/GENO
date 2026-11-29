"""Centralized SQLite database manager for GENO.

Lifecycle:
    1. Call `DatabaseManager.connect()` ONCE when the application starts.
    2. Use any static CRUD method in `HistoryManager`, `UserPreferenceManager`,
       or `TaskManager` directly — they all reuse `DatabaseManager._connection`.
    3. Call `DatabaseManager.close()` ONCE when the application shuts down.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from paths import get_data_dir

DEFAULT_DB_PATH: Path = get_data_dir() / "geno.db"

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_request TEXT NOT NULL,
        tools_used TEXT NOT NULL DEFAULT '[]',
        ai_response TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_messages_created_at
    ON messages (created_at);
    """,
    """
    CREATE TABLE IF NOT EXISTS preferences (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
    );
    """,
    """CREATE TABLE IF NOT EXISTS ai_memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,

    memory_type TEXT NOT NULL
        CHECK (memory_type IN ('long_term', 'learning')),

    category TEXT NOT NULL,

    subject TEXT NOT NULL DEFAULT 'general',

    context_or_issue TEXT,

    content TEXT NOT NULL,

    priority INTEGER NOT NULL DEFAULT 5
        CHECK (priority BETWEEN 1 AND 10),

    confidence REAL NOT NULL DEFAULT 1.0
        CHECK (confidence BETWEEN 0.0 AND 1.0),

    source TEXT NOT NULL DEFAULT 'user_explicit',

    usage_count INTEGER NOT NULL DEFAULT 0,

    is_active INTEGER NOT NULL DEFAULT 1
        CHECK (is_active IN (0, 1)),

    last_used_at TEXT,

    created_at TEXT NOT NULL DEFAULT
        (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),

    updated_at TEXT NOT NULL DEFAULT
        (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),

    expires_at TEXT
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_type_active
    ON ai_memory (memory_type, is_active);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_category
    ON ai_memory (category);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_subject
    ON ai_memory (subject);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_priority
    ON ai_memory (priority DESC);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_expires
    ON ai_memory (expires_at)
    WHERE expires_at IS NOT NULL;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_memory_last_used
    ON ai_memory (last_used_at);
    """,
    """
    CREATE TABLE IF NOT EXISTS reminders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        description TEXT,
        details TEXT,
        due_time TEXT,
        is_completed INTEGER NOT NULL DEFAULT 0 CHECK (is_completed IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
        updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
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
    # ------------------------------------------------------------------
    # Triggers to automatically maintain `updated_at` in SQLite
    # ------------------------------------------------------------------
    """
    CREATE TRIGGER IF NOT EXISTS trg_ai_memory_updated_at
    AFTER UPDATE ON ai_memory
    FOR EACH ROW
    WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE ai_memory
        SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        WHERE id = OLD.id;
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_messages_updated_at
    AFTER UPDATE ON messages
    FOR EACH ROW
    WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE messages
        SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        WHERE id = OLD.id;
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_preferences_updated_at
    AFTER UPDATE ON preferences
    FOR EACH ROW
    WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE preferences
        SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        WHERE key = OLD.key;
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_reminders_updated_at
    AFTER UPDATE ON reminders
    FOR EACH ROW
    WHEN NEW.updated_at = OLD.updated_at
    BEGIN
        UPDATE reminders
        SET updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
        WHERE id = OLD.id;
    END;
    """,
)


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format with milliseconds."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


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
    def _table_columns(cls, connection: sqlite3.Connection, table_name: str) -> set[str]:
        rows = connection.execute(f"PRAGMA table_info({table_name});").fetchall()
        return {row["name"] for row in rows}

    @classmethod
    def _migrate_existing_tables(cls, connection: sqlite3.Connection) -> None:
        """Upgrade older local GENO schemas cleanly if they already exist on disk."""
        msg_cols = cls._table_columns(connection, "messages")
        if msg_cols and "user_request" not in msg_cols:
            connection.execute("DROP TABLE messages;")

        pref_cols = cls._table_columns(connection, "preferences")
        if pref_cols and "created_at" not in pref_cols:
            connection.execute("ALTER TABLE preferences ADD COLUMN created_at TEXT;")
            connection.execute(
                """
                UPDATE preferences
                SET created_at = COALESCE(updated_at, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                WHERE created_at IS NULL;
                """
            )

        rem_cols = cls._table_columns(connection, "reminders")
        if rem_cols:
            if "description" not in rem_cols:
                connection.execute("ALTER TABLE reminders ADD COLUMN description TEXT;")
            if "details" not in rem_cols:
                connection.execute("ALTER TABLE reminders ADD COLUMN details TEXT;")
            if "updated_at" not in rem_cols:
                connection.execute("ALTER TABLE reminders ADD COLUMN updated_at TEXT;")
                connection.execute(
                    """
                    UPDATE reminders
                    SET updated_at = COALESCE(created_at, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                    WHERE updated_at IS NULL;
                    """
                )

    @classmethod
    def _seed_initial_backend_url(cls, connection: sqlite3.Connection) -> None:
        """Seed `preferences.backend_url` on initial DB creation if missing/empty."""
        try:
            row = connection.execute(
                "SELECT value FROM preferences WHERE key = 'backend_url';"
            ).fetchone()
            existing = (row["value"] or "").strip() if row else ""
            if existing:
                return
            from backend_client import get_default_backend_url

            default_url = get_default_backend_url()
            if default_url:
                connection.execute(
                    """
                    INSERT INTO preferences (key, value)
                    VALUES ('backend_url', ?)
                    ON CONFLICT(key) DO UPDATE SET value = excluded.value
                    WHERE TRIM(COALESCE(preferences.value, '')) = ''
                    """,
                    (default_url,),
                )
        except Exception:
            pass

    @classmethod
    def _create_tables(cls, connection: sqlite3.Connection) -> None:
        with connection:
            cls._migrate_existing_tables(connection)
            for statement in _SCHEMA_STATEMENTS:
                connection.execute(statement)
            cls._seed_initial_backend_url(connection)

    @classmethod
    def connect(cls) -> sqlite3.Connection:
        """Open the shared SQLite connection once and initialize all tables & triggers."""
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
        """Ensure the database connection is open and all tables & triggers exist."""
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
