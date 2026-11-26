"""Unit tests for the GENO SQLite database layer."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Ensure src directory is on sys.path even when running this file directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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

    def test_tables_and_triggers_created(self) -> None:
        self.assertTrue(self.db_path.exists())
        with DatabaseManager.get_connection() as conn:
            table_rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
            trigger_rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            ).fetchall()

        table_names = {row["name"] for row in table_rows}
        trigger_names = {row["name"] for row in trigger_rows}

        self.assertTrue({"messages", "preferences", "reminders"}.issubset(table_names))
        self.assertTrue(
            {
                "trg_messages_updated_at",
                "trg_preferences_updated_at",
                "trg_reminders_updated_at",
            }.issubset(trigger_names)
        )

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

        with self.assertRaises(RuntimeError):
            HistoryManager.get_messages()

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

    def test_history_crud_and_auto_updated_at(self) -> None:
        tools = [
            {"name": "open_app", "args": {"app": "firefox"}, "status": "ok"},
            {"name": "set_volume", "args": {"level": 50}, "status": "ok"},
        ]

        # Create
        m1 = HistoryManager.add_message(
            user_request="افتح فايرفوكس وخلي الصوت 50%",
            tools_used=tools,
            ai_response="تم فتح فايرفوكس وضبط الصوت على 50%.",
        )
        m2 = HistoryManager.add_message(
            user_request="الساعة كام دلوقتي؟",
            ai_response="الساعة العاشرة مساءً.",
        )

        self.assertIsInstance(m1, dict)
        self.assertEqual(m1["user_request"], "افتح فايرفوكس وخلي الصوت 50%")
        self.assertEqual(m1["tools_used"], tools)
        self.assertEqual(m1["ai_response"], "تم فتح فايرفوكس وضبط الصوت على 50%.")
        self.assertTrue(m1["created_at"])
        self.assertTrue(m1["updated_at"])
        self.assertEqual(m2["tools_used"], [])

        # Validation: tools_used must be list of dicts
        with self.assertRaises(ValueError):
            HistoryManager.add_message("bad tools", tools_used=["not_a_dict"])  # type: ignore[list-item]

        # Read
        self.assertEqual(HistoryManager.get_message(m1["id"]), m1)
        self.assertEqual(len(HistoryManager.get_messages()), 2)
        self.assertEqual(
            [m["id"] for m in HistoryManager.get_recent_messages(limit=2)],
            [m1["id"], m2["id"]],
        )
        self.assertEqual(len(HistoryManager.search_messages("فايرفوكس")), 1)
        self.assertEqual(len(HistoryManager.search_messages("العاشرة")), 1)

        # Update & SQLite auto updated_at trigger
        time.sleep(0.02)
        updated = HistoryManager.update_message(
            m1["id"],
            ai_response="تم فتح المتصفح وضبط مستوى الصوت.",
        )
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["created_at"], m1["created_at"])
        self.assertGreater(updated["updated_at"], m1["updated_at"])
        self.assertIsNone(HistoryManager.update_message(9999, ai_response="nope"))

        # Append a tool dict
        time.sleep(0.02)
        appended = HistoryManager.append_tool_usage(
            m2["id"],
            {"name": "get_time", "args": {}, "result": "22:00"},
        )
        self.assertIsNotNone(appended)
        assert appended is not None
        self.assertEqual(len(appended["tools_used"]), 1)
        self.assertEqual(appended["tools_used"][0]["name"], "get_time")
        self.assertGreater(appended["updated_at"], m2["updated_at"])

        # Delete
        self.assertTrue(HistoryManager.delete_message(m1["id"]))
        self.assertFalse(HistoryManager.delete_message(m1["id"]))
        self.assertIsNone(HistoryManager.get_message(m1["id"]))
        self.assertEqual(HistoryManager.clear_history(), 1)
        self.assertEqual(HistoryManager.get_messages(), [])

    def test_user_preferences_crud_and_auto_updated_at(self) -> None:
        # Create
        created = UserPreferenceManager.create_preference("user_name", "Ahmed")
        self.assertIsInstance(created, dict)
        self.assertEqual(created["key"], "user_name")
        self.assertEqual(created["value"], "Ahmed")
        self.assertTrue(created["created_at"])
        self.assertTrue(created["updated_at"])

        with self.assertRaises(sqlite3.IntegrityError):
            UserPreferenceManager.create_preference("user_name", "Duplicate")

        # Upsert triggers updated_at automatically while preserving created_at
        time.sleep(0.02)
        upserted = UserPreferenceManager.set_preference("user_name", "Mohamed")
        self.assertEqual(upserted["value"], "Mohamed")
        self.assertEqual(upserted["created_at"], created["created_at"])
        self.assertGreater(upserted["updated_at"], created["updated_at"])

        lang = UserPreferenceManager.set_preference("language", "ar")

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

        # Update triggers updated_at automatically
        time.sleep(0.02)
        updated = UserPreferenceManager.update_preference("language", "en")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["value"], "en")
        self.assertEqual(updated["created_at"], lang["created_at"])
        self.assertGreater(updated["updated_at"], lang["updated_at"])
        self.assertIsNone(UserPreferenceManager.update_preference("nonexistent", "x"))

        # Delete
        self.assertTrue(UserPreferenceManager.delete_preference("language"))
        self.assertFalse(UserPreferenceManager.delete_preference("language"))
        self.assertEqual(UserPreferenceManager.clear_preferences(), 1)
        self.assertEqual(UserPreferenceManager.get_all_preferences(), [])

    def test_tasks_reminders_crud_with_description_and_auto_updated_at(self) -> None:
        # Create
        r1 = TaskManager.create_reminder(
            title="Buy milk",
            description="Low-fat milk from the corner market",
            details="Prefer 1L carton, check expiry date",
            due_time="2026-11-19T08:00:00Z",
        )
        r2 = TaskManager.create_reminder(
            title="Call doctor",
            description="Confirm Thursday appointment",
            due_time="2026-11-19T12:00:00Z",
        )
        r3 = TaskManager.create_reminder(title="Voice note without description or due time")

        self.assertIsInstance(r1, dict)
        self.assertEqual(r1["title"], "Buy milk")
        self.assertEqual(r1["description"], "Low-fat milk from the corner market")
        self.assertEqual(r1["details"], "Prefer 1L carton, check expiry date")
        self.assertIs(r1["is_completed"], False)
        self.assertTrue(r1["created_at"])
        self.assertTrue(r1["updated_at"])
        self.assertIsNone(r3["description"])
        self.assertIsNone(r3["details"])
        self.assertIsNone(r3["due_time"])

        # Read
        self.assertEqual(TaskManager.get_reminder(r1["id"]), r1)
        self.assertEqual(len(TaskManager.get_reminders()), 3)
        self.assertEqual(len(TaskManager.get_pending_reminders()), 3)
        due = TaskManager.get_due_reminders(before_time="2026-11-19T09:00:00Z")
        self.assertEqual([r["id"] for r in due], [r1["id"]])

        # Update title, description, details, due_time & check auto updated_at
        time.sleep(0.02)
        updated = TaskManager.update_reminder(
            r1["id"],
            title="Buy almond milk",
            description="Unsweetened almond milk",
            details="2 cartons from supermarket",
            due_time=None,
        )
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["title"], "Buy almond milk")
        self.assertEqual(updated["description"], "Unsweetened almond milk")
        self.assertEqual(updated["details"], "2 cartons from supermarket")
        self.assertIsNone(updated["due_time"])
        self.assertEqual(updated["created_at"], r1["created_at"])
        self.assertGreater(updated["updated_at"], r1["updated_at"])

        # Clear description and details explicitly
        cleared = TaskManager.update_reminder(r1["id"], description=None, details=None)
        assert cleared is not None
        self.assertIsNone(cleared["description"])
        self.assertIsNone(cleared["details"])

        # Mark completed triggers updated_at
        time.sleep(0.02)
        completed = TaskManager.mark_completed(r2["id"], True)
        self.assertIsNotNone(completed)
        assert completed is not None
        self.assertIs(completed["is_completed"], True)
        self.assertGreater(completed["updated_at"], r2["updated_at"])
        self.assertEqual(len(TaskManager.get_reminders(is_completed=True)), 1)
        self.assertEqual(len(TaskManager.get_pending_reminders()), 2)
        self.assertIsNone(TaskManager.update_reminder(9999, title="none"))

        # Delete
        self.assertEqual(TaskManager.delete_completed_reminders(), 1)
        self.assertTrue(TaskManager.delete_reminder(r1["id"]))
        self.assertFalse(TaskManager.delete_reminder(r1["id"]))
        self.assertEqual(TaskManager.clear_reminders(), 1)
        self.assertEqual(TaskManager.get_reminders(), [])

    def test_migrates_legacy_schema_cleanly(self) -> None:
        legacy_path = Path(self._tmp_dir.name) / "legacy" / "geno.db"
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(legacy_path)
        with conn:
            conn.executescript(
                """
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
                CREATE TABLE preferences (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                INSERT INTO preferences (key, value, updated_at)
                VALUES ('theme', 'dark', '2026-01-01T00:00:00Z');
                CREATE TABLE reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    due_time TEXT,
                    is_completed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                INSERT INTO reminders (title, created_at)
                VALUES ('Old task', '2026-01-01T00:00:00Z');
                """
            )
        conn.close()

        DatabaseManager.configure(legacy_path)
        DatabaseManager.connect()

        msg = HistoryManager.add_message(
            user_request="hello",
            tools_used=[{"name": "greet"}],
            ai_response="hi",
        )
        self.assertEqual(msg["tools_used"], [{"name": "greet"}])

        pref = UserPreferenceManager.get_preference("theme")
        assert pref is not None
        self.assertEqual(pref["created_at"], "2026-01-01T00:00:00Z")

        rem = TaskManager.get_reminders()[0]
        self.assertEqual(rem["title"], "Old task")
        self.assertIsNone(rem["description"])
        self.assertEqual(rem["updated_at"], "2026-01-01T00:00:00Z")


if __name__ == "__main__":
    unittest.main()
