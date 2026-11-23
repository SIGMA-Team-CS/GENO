"""CRUD interface for storing GENO secrets in Ubuntu Keyring (GNOME Secret Service).

Requires the `keyring` package (and `secretstorage` on Linux/Ubuntu):
    pip install keyring secretstorage

On Ubuntu desktop, secrets are stored securely in GNOME Keyring (accessible via
the "Passwords and Keys" / Seahorse app) under the service name `"geno"`.
"""

from __future__ import annotations

import os
from typing import Any, Optional

try:
    import keyring as _keyring
    from keyring.errors import KeyringError, PasswordDeleteError
except ImportError:  # pragma: no cover - handled cleanly at runtime
    _keyring = None  # type: ignore[assignment]

    class KeyringError(Exception):  # type: ignore[no-redef]
        """Fallback base error when `keyring` is not installed."""

    class PasswordDeleteError(KeyringError):  # type: ignore[no-redef]
        """Fallback delete error when `keyring` is not installed."""


DEFAULT_SERVICE_NAME: str = "geno"


class CredentialsError(RuntimeError):
    """Raised when the Ubuntu/system keyring is unavailable or fails."""


def _require_keyring() -> Any:
    if _keyring is None:
        raise CredentialsError(
            "The 'keyring' package is not installed. "
            "Install it with: pip install keyring secretstorage"
        )
    return _keyring


def _validate_key(key: str) -> str:
    cleaned = key.strip()
    if not cleaned:
        raise ValueError("key must be a non-empty string.")
    return cleaned


def _validate_value(value: str) -> str:
    if value is None or not isinstance(value, str) or not value:
        raise ValueError("value must be a non-empty string.")
    return value


class CredentialsManager:
    """Static CRUD manager for sensitive credentials stored in Ubuntu Keyring."""

    _service_name: str = DEFAULT_SERVICE_NAME

    @classmethod
    def get_service_name(cls) -> str:
        """Return the default keyring service namespace (default: 'geno')."""
        return cls._service_name

    @classmethod
    def set_service_name(cls, service_name: str) -> str:
        """Change the default keyring service namespace."""
        cleaned = service_name.strip()
        if not cleaned:
            raise ValueError("service_name must be a non-empty string.")
        cls._service_name = cleaned
        return cls._service_name

    @classmethod
    def _resolve_service(cls, service_name: Optional[str]) -> str:
        if service_name is None:
            return cls._service_name
        cleaned = service_name.strip()
        if not cleaned:
            raise ValueError("service_name must be a non-empty string.")
        return cleaned

    @staticmethod
    def get_backend_name() -> str:
        """Return the full name of the active keyring backend (e.g. SecretService on Ubuntu)."""
        kr = _require_keyring()
        try:
            backend = kr.get_keyring()
            return f"{type(backend).__module__}.{type(backend).__name__}"
        except KeyringError as exc:
            raise CredentialsError(f"Failed to detect keyring backend: {exc}") from exc

    # ------------------------------------------------------------------
    # Create / Upsert
    # ------------------------------------------------------------------
    @classmethod
    def create_secret(
        cls,
        key: str,
        value: str,
        *,
        service_name: Optional[str] = None,
    ) -> None:
        """Create a new secret in Ubuntu Keyring.

        Raises `FileExistsError` if `key` already exists. Use `set_secret` for upsert.
        """
        cleaned_key = _validate_key(key)
        cleaned_value = _validate_value(value)
        service = cls._resolve_service(service_name)

        if cls.has_secret(cleaned_key, service_name=service):
            raise FileExistsError(
                f"Credential '{cleaned_key}' already exists in service '{service}'."
            )

        kr = _require_keyring()
        try:
            kr.set_password(service, cleaned_key, cleaned_value)
        except KeyringError as exc:
            raise CredentialsError(
                f"Failed to create credential '{cleaned_key}': {exc}"
            ) from exc

    @classmethod
    def set_secret(
        cls,
        key: str,
        value: str,
        *,
        service_name: Optional[str] = None,
    ) -> None:
        """Create or overwrite a secret in Ubuntu Keyring (upsert)."""
        cleaned_key = _validate_key(key)
        cleaned_value = _validate_value(value)
        service = cls._resolve_service(service_name)

        kr = _require_keyring()
        try:
            kr.set_password(service, cleaned_key, cleaned_value)
        except KeyringError as exc:
            raise CredentialsError(
                f"Failed to save credential '{cleaned_key}': {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    @classmethod
    def get_secret(
        cls,
        key: str,
        default: Optional[str] = None,
        *,
        service_name: Optional[str] = None,
    ) -> Optional[str]:
        """Retrieve a secret from Ubuntu Keyring, or `default` if not found."""
        cleaned_key = _validate_key(key)
        service = cls._resolve_service(service_name)

        kr = _require_keyring()
        try:
            value = kr.get_password(service, cleaned_key)
        except KeyringError as exc:
            raise CredentialsError(
                f"Failed to read credential '{cleaned_key}': {exc}"
            ) from exc
        return value if value is not None else default

    @classmethod
    def has_secret(
        cls,
        key: str,
        *,
        service_name: Optional[str] = None,
    ) -> bool:
        """Return True if a secret exists for `key` in Ubuntu Keyring."""
        return cls.get_secret(key, service_name=service_name) is not None

    @classmethod
    def get_or_env(
        cls,
        key: str,
        env_var: Optional[str] = None,
        default: Optional[str] = None,
        *,
        service_name: Optional[str] = None,
    ) -> Optional[str]:
        """Read a secret from Ubuntu Keyring first, falling back to an env variable."""
        try:
            secret = cls.get_secret(key, service_name=service_name)
            if secret is not None:
                return secret
        except CredentialsError:
            pass
        return os.environ.get(env_var or key, default)

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------
    @classmethod
    def update_secret(
        cls,
        key: str,
        value: str,
        *,
        service_name: Optional[str] = None,
    ) -> bool:
        """Update an existing secret. Returns True if updated, False if missing."""
        cleaned_key = _validate_key(key)
        cleaned_value = _validate_value(value)
        service = cls._resolve_service(service_name)

        if not cls.has_secret(cleaned_key, service_name=service):
            return False

        kr = _require_keyring()
        try:
            kr.set_password(service, cleaned_key, cleaned_value)
        except KeyringError as exc:
            raise CredentialsError(
                f"Failed to update credential '{cleaned_key}': {exc}"
            ) from exc
        return True

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------
    @classmethod
    def delete_secret(
        cls,
        key: str,
        *,
        service_name: Optional[str] = None,
    ) -> bool:
        """Delete a secret from Ubuntu Keyring. Returns True if deleted, False if missing."""
        cleaned_key = _validate_key(key)
        service = cls._resolve_service(service_name)

        kr = _require_keyring()
        try:
            kr.delete_password(service, cleaned_key)
            return True
        except PasswordDeleteError:
            return False
        except KeyringError as exc:
            raise CredentialsError(
                f"Failed to delete credential '{cleaned_key}': {exc}"
            ) from exc


# Direct module-level function aliases
create_secret = CredentialsManager.create_secret
set_secret = CredentialsManager.set_secret
get_secret = CredentialsManager.get_secret
has_secret = CredentialsManager.has_secret
get_or_env = CredentialsManager.get_or_env
update_secret = CredentialsManager.update_secret
delete_secret = CredentialsManager.delete_secret
get_backend_name = CredentialsManager.get_backend_name


if __name__ == "__main__":
    test_key = "GENO_KEYRING_TEST_KEY"

    try:
        print(f"Active Keyring Backend: {CredentialsManager.get_backend_name()}")

        # Clean up any leftover test key first
        CredentialsManager.delete_secret(test_key)

        # 1. Create
        CredentialsManager.create_secret(test_key, "initial_secret_123")
        print(f"[CREATE] Created '{test_key}'")

        # 2. Read
        value = CredentialsManager.get_secret(test_key)
        print(f"[READ]   Value: {value} | Exists: {CredentialsManager.has_secret(test_key)}")

        # 3. Update
        updated = CredentialsManager.update_secret(test_key, "updated_secret_456")
        print(f"[UPDATE] Updated: {updated} | New Value: {CredentialsManager.get_secret(test_key)}")

        # 4. Delete
        deleted = CredentialsManager.delete_secret(test_key)
        print(f"[DELETE] Deleted: {deleted} | Value after delete: {CredentialsManager.get_secret(test_key)}")

    except CredentialsError as exc:
        print(f"[ERROR] {exc}")
    finally:
        # Ensure test key is never left behind in Ubuntu Keyring
        try:
            CredentialsManager.delete_secret(test_key)
        except CredentialsError:
            pass
