"""Unit tests for the GENO SQLite database layer."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure project root is on sys.path even when running this file directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database import (
    DEFAULT_DB_PATH,
    DatabaseManager,
    HistoryManager,
    TaskManager,
    UserPreferenceManager,
)


class TestDatabaseLayer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp_dir.name) / "geno" / "geno.db"
        DatabaseManager.configure(self.db_path)
        DatabaseManager.connect()

    def tearDown(self) -> None:
        DatabaseManager.close()
        DatabaseManager.configure(DEFAULT_DB_PATH)
        self._tmp_dir.cleanup()

    def test_default_db_path(self) -> None:
        expected = Path.home() / ".local" / "share" / "geno" / "geno.db"
        self.assertEqual(DEFAULT_DB_PATH, expected)

    def test_auto_directory_and_table_creation(self) -> None:
        self.assertTrue(self.db_path.exists())
        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        table_names = {row["name"] for row in rows}
        self.assertTrue({"messages", "preferences", "reminders"}.issubset(table_names))

    def test_single_shared_connection_and_explicit_lifecycle(self) -> None:
        self.assertTrue(DatabaseManager.is_connected())
        with DatabaseManager.get_connection() as conn1:
            pass
        with DatabaseManager.get_connection() as conn2:
            pass
        self.assertIs(conn1, conn2)
        self.assertIs(conn1, DatabaseManager._connection)

        DatabaseManager.close()
        self.assertFalse(DatabaseManager.is_connected())
        self.assertIsNone(DatabaseManager._connection)

        # Calling CRUD or get_connection after close raises RuntimeError until connect() is called
        with self.assertRaises(RuntimeError):
            HistoryManager.get_messages()

        # Reconnecting once restores access
        DatabaseManager.connect()
        self.assertTrue(DatabaseManager.is_connected())
        self.assertEqual(HistoryManager.get_messages(), [])

    def test_connection_context_manager_rollback(self) -> None:
        with self.assertRaises(RuntimeError):
            with DatabaseManager.get_connection() as conn:
                conn.execute(
                    "INSERT INTO preferences (key, value) VALUES (?, ?)",
                    ("temp_key", "temp_value"),
                )
                raise RuntimeError("force rollback")

        self.assertIsNone(UserPreferenceManager.get_preference("temp_key"))

    def test_history_crud(self) -> None:
        # Create
        m1 = HistoryManager.add_message("user", "Hey Geno, set an alarm")
        m2 = HistoryManager.add_message("assistant", "Sure! For what time?")
        self.assertIsInstance(m1, dict)
        self.assertEqual(m1["role"], "user")
        self.assertEqual(m1["content"], "Hey Geno, set an alarm")
        self.assertTrue(m1["timestamp"])

        # Read
        self.assertEqual(HistoryManager.get_message(m1["id"]), m1)
        self.assertEqual(len(HistoryManager.get_messages()), 2)
        self.assertEqual(len(HistoryManager.get_messages(role="assistant")), 1)
        self.assertEqual(
            [m["id"] for m in HistoryManager.get_recent_messages(limit=2)],
            [m1["id"], m2["id"]],
        )
        self.assertEqual(len(HistoryManager.search_messages("alarm")), 1)

        # Update
        updated = HistoryManager.update_message(
            m1["id"], content="Hey Geno, set an alarm for 7 AM"
        )
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["content"], "Hey Geno, set an alarm for 7 AM")
        self.assertIsNone(HistoryManager.update_message(9999, content="nope"))

        # Delete
        self.assertTrue(HistoryManager.delete_message(m1["id"]))
        self.assertFalse(HistoryManager.delete_message(m1["id"]))
        self.assertIsNone(HistoryManager.get_message(m1["id"]))
        self.assertEqual(HistoryManager.clear_history(), 1)
        self.assertEqual(HistoryManager.get_messages(), [])

    def test_user_preferences_crud(self) -> None:
        # Create & Upsert
        created = UserPreferenceManager.create_preference("user_name", "Ahmed")
        self.assertIsInstance(created, dict)
        self.assertEqual(created["key"], "user_name")
        self.assertEqual(created["value"], "Ahmed")
        self.assertTrue(created["updated_at"])

        with self.assertRaises(sqlite3.IntegrityError):
            UserPreferenceManager.create_preference("user_name", "Duplicate")

        upserted = UserPreferenceManager.set_preference("user_name", "Mohamed")
        self.assertEqual(upserted["value"], "Mohamed")
        UserPreferenceManager.set_preference("language", "ar")

        # Read
        self.assertEqual(UserPreferenceManager.get_value("user_name"), "Mohamed")
        self.assertEqual(
            UserPreferenceManager.get_value("missing", default="en"), "en"
        )
        self.assertEqual(
            UserPreferenceManager.get_preferences_map(),
            {"language": "ar", "user_name": "Mohamed"},
        )
        self.assertEqual(len(UserPreferenceManager.get_all_preferences()), 2)

        # Update
        updated = UserPreferenceManager.update_preference("language", "en")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["value"], "en")
        self.assertIsNone(UserPreferenceManager.update_preference("nonexistent", "x"))

        # Delete
        self.assertTrue(UserPreferenceManager.delete_preference("language"))
        self.assertFalse(UserPreferenceManager.delete_preference("language"))
        self.assertEqual(UserPreferenceManager.clear_preferences(), 1)
        self.assertEqual(UserPreferenceManager.get_all_preferences(), [])

    def test_tasks_reminders_crud(self) -> None:
        # Create
        r1 = TaskManager.create_reminder("Buy milk", due_time="2026-11-19T08:00:00Z")
        r2 = TaskManager.create_reminder(
            "Call doctor", due_time="2026-11-19T12:00:00Z"
        )
        r3 = TaskManager.create_reminder("Voice note without due time")

        self.assertIsInstance(r1, dict)
        self.assertEqual(r1["title"], "Buy milk")
        self.assertIs(r1["is_completed"], False)
        self.assertIsNone(r3["due_time"])

        # Read
        self.assertEqual(TaskManager.get_reminder(r1["id"]), r1)
        self.assertEqual(len(TaskManager.get_reminders()), 3)
        self.assertEqual(len(TaskManager.get_pending_reminders()), 3)
        due = TaskManager.get_due_reminders(before_time="2026-11-19T09:00:00Z")
        self.assertEqual([r["id"] for r in due], [r1["id"]])

        # Update
        updated = TaskManager.update_reminder(
            r1["id"], title="Buy almond milk", due_time=None
        )
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["title"], "Buy almond milk")
        self.assertIsNone(updated["due_time"])

        completed = TaskManager.mark_completed(r2["id"], True)
        self.assertIsNotNone(completed)
        assert completed is not None
        self.assertIs(completed["is_completed"], True)
        self.assertEqual(len(TaskManager.get_reminders(is_completed=True)), 1)
        self.assertEqual(len(TaskManager.get_pending_reminders()), 2)
        self.assertIsNone(TaskManager.update_reminder(9999, title="none"))

        # Delete
        self.assertEqual(TaskManager.delete_completed_reminders(), 1)
        self.assertTrue(TaskManager.delete_reminder(r1["id"]))
        self.assertFalse(TaskManager.delete_reminder(r1["id"]))
        self.assertEqual(TaskManager.clear_reminders(), 1)
        self.assertEqual(TaskManager.get_reminders(), [])


if __name__ == "__main__":
    unittest.main()
