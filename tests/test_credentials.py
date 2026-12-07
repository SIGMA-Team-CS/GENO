"""Unit tests for utilities.credentials (Ubuntu Keyring CRUD)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import utilities.credentials as creds_module
from utilities.credentials import (
    DEFAULT_SERVICE_NAME,
    CredentialsError,
    CredentialsManager,
    PasswordDeleteError,
)


class _FakeKeyring:
    """In-memory stand-in for Ubuntu SecretService keyring."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], str] = {}

    def get_keyring(self):
        return self

    def set_password(self, service: str, username: str, password: str) -> None:
        self._store[(service, username)] = password

    def get_password(self, service: str, username: str):
        return self._store.get((service, username))

    def delete_password(self, service: str, username: str) -> None:
        key = (service, username)
        if key not in self._store:
            raise PasswordDeleteError("not found")
        del self._store[key]


class TestCredentialsManager(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_kr = _FakeKeyring()
        CredentialsManager.set_service_name(DEFAULT_SERVICE_NAME)
        self._patcher = patch.object(creds_module, "_keyring", self.fake_kr)
        self._patcher.start()

    def tearDown(self) -> None:
        self._patcher.stop()
        CredentialsManager.set_service_name(DEFAULT_SERVICE_NAME)

    def test_crud_operations(self) -> None:
        # Create
        CredentialsManager.create_secret("GROQ_API_KEY", "gsk_123")
        self.assertTrue(CredentialsManager.has_secret("GROQ_API_KEY"))
        self.assertEqual(CredentialsManager.get_secret("GROQ_API_KEY"), "gsk_123")

        # Duplicate create fails
        with self.assertRaises(FileExistsError):
            CredentialsManager.create_secret("GROQ_API_KEY", "gsk_456")

        # Read missing with default
        self.assertIsNone(CredentialsManager.get_secret("MISSING_KEY"))
        self.assertEqual(
            CredentialsManager.get_secret("MISSING_KEY", default="fallback"),
            "fallback",
        )

        # Update existing & non-existing
        self.assertTrue(CredentialsManager.update_secret("GROQ_API_KEY", "gsk_new"))
        self.assertEqual(CredentialsManager.get_secret("GROQ_API_KEY"), "gsk_new")
        self.assertFalse(CredentialsManager.update_secret("MISSING_KEY", "val"))

        # Upsert via set_secret
        CredentialsManager.set_secret("OPENAI_API_KEY", "sk_abc")
        CredentialsManager.set_secret("OPENAI_API_KEY", "sk_xyz")
        self.assertEqual(CredentialsManager.get_secret("OPENAI_API_KEY"), "sk_xyz")

        # Delete existing & already-deleted
        self.assertTrue(CredentialsManager.delete_secret("GROQ_API_KEY"))
        self.assertFalse(CredentialsManager.delete_secret("GROQ_API_KEY"))
        self.assertFalse(CredentialsManager.has_secret("GROQ_API_KEY"))

    def test_validation_and_backend_name(self) -> None:
        self.assertTrue(CredentialsManager.get_backend_name().endswith("._FakeKeyring"))
        with self.assertRaises(ValueError):
            CredentialsManager.set_secret("   ", "secret")
        with self.assertRaises(ValueError):
            CredentialsManager.set_secret("KEY", "")

    def test_get_or_env_fallback(self) -> None:
        with patch.dict(os.environ, {"TEST_GENO_ENV_KEY": "from_env"}, clear=False):
            self.assertEqual(
                CredentialsManager.get_or_env("TEST_GENO_ENV_KEY"),
                "from_env",
            )
            CredentialsManager.set_secret("TEST_GENO_ENV_KEY", "from_keyring")
            self.assertEqual(
                CredentialsManager.get_or_env("TEST_GENO_ENV_KEY"),
                "from_keyring",
            )

    def test_missing_keyring_package_raises_clear_error(self) -> None:
        with patch.object(creds_module, "_keyring", None):
            with self.assertRaises(CredentialsError):
                CredentialsManager.get_secret("GROQ_API_KEY")


if __name__ == "__main__":
    unittest.main()
