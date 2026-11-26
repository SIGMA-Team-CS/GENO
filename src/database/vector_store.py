"""
GENO - Vector Store
===================

SQLite Vector Search using sqlite-vec.

Responsibilities:
    - Load sqlite-vec extension.
    - Initialize vector storage.
    - Generate and validate embeddings.
    - Insert and update memory vectors.
    - Delete memory vectors.
    - Perform semantic similarity search.
    - Rebuild the vector index.

Design:
    - Reuses DatabaseManager's persistent connection.
    - Supports injected embedding models.
    - Keeps vector operations inside existing SQLite transactions.
    - Avoids embedding generation while holding database locks.

Requirements:
    pip install sqlite-vec
"""

from __future__ import annotations

import math
import sqlite3
import threading
from typing import Any, Optional, Sequence

import sqlite_vec

from database.db_manager import DatabaseManager


class VectorStore:
    """Manage GENO's vector storage and semantic search."""

    TABLE_NAME = "ai_memory_vectors"
    METADATA_TABLE = "geno_vector_metadata"

    MAX_RESULTS = 1000

    # One extension load per active SQLite connection.
    _extension_lock = threading.RLock()
    _loaded_connection: Optional[sqlite3.Connection] = None

    # ---------------------------------------------------------
    # Initialization
    # ---------------------------------------------------------

    def __init__(
        self,
        embedding_model: Any,
        embedding_dim: int,
        *,
        max_candidates: int = 1000,
    ) -> None:
        """
        Initialize VectorStore.

        Args:
            embedding_model:
                Callable model or object implementing embed_query().

            embedding_dim:
                Exact number of dimensions returned by the model.

            max_candidates:
                Maximum number of vector candidates per search.
        """
        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim <= 0
        ):
            raise ValueError("embedding_dim must be a positive integer.")

        if (
            isinstance(max_candidates, bool)
            or not isinstance(max_candidates, int)
            or not 1 <= max_candidates <= self.MAX_RESULTS
        ):
            raise ValueError(
                f"max_candidates must be between 1 and {self.MAX_RESULTS}."
            )

        has_embed_query = callable(
            getattr(embedding_model, "embed_query", None)
        )

        if not callable(embedding_model) and not has_embed_query:
            raise TypeError(
                "Embedding model must be callable or implement embed_query()."
            )

        self.embedding_model = embedding_model
        self.embedding_dim = embedding_dim
        self.max_candidates = max_candidates

        self._initialized = False
        self._instance_lock = threading.RLock()

    # ---------------------------------------------------------
    # Extension Loading
    # ---------------------------------------------------------

    def _load_extension(self, connection: sqlite3.Connection) -> None:
        """Load sqlite-vec once for the active connection."""
        with self._extension_lock:
            if self.__class__._loaded_connection is connection:
                return

            connection.enable_load_extension(True)
            try:
                sqlite_vec.load(connection)
            finally:
                connection.enable_load_extension(False)

            self.__class__._loaded_connection = connection

    # ---------------------------------------------------------
    # Database Initialization
    # ---------------------------------------------------------

    def initialize(self) -> None:
        """
        Initialize the vector extension and storage tables.

        Safe to call multiple times.
        """
        with self._instance_lock:
            connection = DatabaseManager.connect()
            self._load_extension(connection)

            with DatabaseManager.get_connection() as conn:
                conn.execute(
                    f"""
                    CREATE TABLE IF NOT EXISTS {self.METADATA_TABLE} (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )

                metadata = conn.execute(
                    f"""
                    SELECT value
                    FROM {self.METADATA_TABLE}
                    WHERE key = 'embedding_dim'
                    """
                ).fetchone()

                if metadata is not None:
                    stored_dimension = int(metadata["value"])
                    if stored_dimension != self.embedding_dim:
                        raise ValueError(
                            "Embedding dimension mismatch. "
                            f"Database: {stored_dimension}, "
                            f"Current model: {self.embedding_dim}. "
                            "Rebuild vector storage using the new model."
                        )

                conn.execute(
                    f"""
                    CREATE VIRTUAL TABLE IF NOT EXISTS {self.TABLE_NAME}
                    USING vec0(
                        memory_id INTEGER PRIMARY KEY,
                        embedding FLOAT[{self.embedding_dim}]
                    )
                    """
                )

                if metadata is None:
                    conn.execute(
                        f"""
                        INSERT INTO {self.METADATA_TABLE}
                        (key, value)
                        VALUES ('embedding_dim', ?)
                        """,
                        (str(self.embedding_dim),),
                    )

            self._initialized = True

    def _ensure_initialized(self) -> None:
        """Initialize storage when needed."""
        if not self._initialized:
            self.initialize()

    # ---------------------------------------------------------
    # Embedding Generation
    # ---------------------------------------------------------

    def embed_text(self, text: str) -> list[float]:
        """Generate an embedding from text using model(text) or model.embed_query(text)."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Embedding input must be a non-empty string.")

        if callable(getattr(self.embedding_model, "embed_query", None)):
            vector = self.embedding_model.embed_query(text)
        else:
            vector = self.embedding_model(text)

        return self._validate_vector(vector)

    def _validate_vector(self, vector: Sequence[float]) -> list[float]:
        """Validate dimensions and numeric values."""
        try:
            result = [float(value) for value in vector]
        except (TypeError, ValueError) as exc:
            raise ValueError("Embedding must contain numeric values.") from exc

        if len(result) != self.embedding_dim:
            raise ValueError(
                f"Expected {self.embedding_dim} dimensions, received {len(result)}."
            )

        if not all(math.isfinite(value) for value in result):
            raise ValueError("Embedding contains NaN or infinite values.")

        return result

    @staticmethod
    def _serialize(vector: Sequence[float]) -> bytes:
        """Convert an embedding into sqlite-vec float32 format."""
        return sqlite_vec.serialize_float32(list(vector))

    # ---------------------------------------------------------
    # Insert / Update Embedding
    # ---------------------------------------------------------

    def upsert_embedding(
        self,
        memory_id: int,
        embedding: Sequence[float],
        *,
        connection: Optional[sqlite3.Connection] = None,
    ) -> None:
        """Insert or replace a memory embedding inside a transaction."""
        self._ensure_initialized()

        if memory_id <= 0:
            raise ValueError("memory_id must be a positive integer.")

        vector = self._validate_vector(embedding)
        serialized = self._serialize(vector)

        def execute(conn: sqlite3.Connection) -> None:
            conn.execute(
                f"""
                DELETE FROM {self.TABLE_NAME}
                WHERE memory_id = ?
                """,
                (memory_id,),
            )
            conn.execute(
                f"""
                INSERT INTO {self.TABLE_NAME} (
                    memory_id,
                    embedding
                )
                VALUES (?, ?)
                """,
                (memory_id, serialized),
            )

        if connection is not None:
            execute(connection)
        else:
            with DatabaseManager.get_connection() as conn:
                execute(conn)

    # ---------------------------------------------------------
    # Delete Embedding
    # ---------------------------------------------------------

    def delete_embedding(
        self,
        memory_id: int,
        *,
        connection: Optional[sqlite3.Connection] = None,
    ) -> bool:
        """Delete an embedding using its associated memory ID."""
        self._ensure_initialized()

        def execute(conn: sqlite3.Connection) -> bool:
            cursor = conn.execute(
                f"""
                DELETE FROM {self.TABLE_NAME}
                WHERE memory_id = ?
                """,
                (memory_id,),
            )
            return cursor.rowcount > 0

        if connection is not None:
            return execute(connection)

        with DatabaseManager.get_connection() as conn:
            return execute(conn)

    # ---------------------------------------------------------
    # Semantic Search
    # ---------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Search vectors using nearest-neighbor similarity."""
        self._ensure_initialized()

        if not 1 <= limit <= self.MAX_RESULTS:
            raise ValueError(
                f"limit must be between 1 and {self.MAX_RESULTS}."
            )

        query_vector = self.embed_text(query)
        serialized_query = self._serialize(query_vector)

        sql = f"""
            SELECT
                memory_id,
                distance
            FROM {self.TABLE_NAME}
            WHERE embedding MATCH ?
              AND k = ?
            ORDER BY distance
        """

        with DatabaseManager.get_connection() as conn:
            rows = conn.execute(
                sql,
                (serialized_query, limit),
            ).fetchall()

        return [
            {
                "memory_id": int(row["memory_id"]),
                "distance": float(row["distance"]),
            }
            for row in rows
        ]

    # ---------------------------------------------------------
    # Vector Count
    # ---------------------------------------------------------

    def count(self) -> int:
        """Return the total number of stored embeddings."""
        self._ensure_initialized()

        with DatabaseManager.get_connection() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS total
                FROM {self.TABLE_NAME}
                """
            ).fetchone()

        return int(row["total"])

    # ---------------------------------------------------------
    # Vector Synchronization
    # ---------------------------------------------------------

    def rebuild_index(self) -> int:
        """Rebuild all embeddings from ai_memory outside the write transaction."""
        self._ensure_initialized()

        with DatabaseManager.get_connection() as conn:
            memories = conn.execute(
                """
                SELECT id, content
                FROM ai_memory
                ORDER BY id
                """
            ).fetchall()

        embeddings = []
        for memory in memories:
            vector = self.embed_text(memory["content"])
            serialized = self._serialize(vector)
            embeddings.append((memory["id"], serialized))

        with DatabaseManager.get_connection() as conn:
            conn.execute(f"DELETE FROM {self.TABLE_NAME}")
            conn.executemany(
                f"""
                INSERT INTO {self.TABLE_NAME} (
                    memory_id,
                    embedding
                )
                VALUES (?, ?)
                """,
                embeddings,
            )

        return len(embeddings)