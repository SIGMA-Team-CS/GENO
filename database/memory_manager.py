"""
GENO - Memory Manager
====================

Centralized manager for long-term and learning memories.

Responsibilities:
    - Create, retrieve, update and delete memories.
    - Validate memory records.
    - Synchronize SQLite records with vector embeddings.
    - Perform keyword + vector memory retrieval.
    - Track memory usage.
    - Filter inactive and expired memories.

Dependencies:
    - database/db_manager.py
    - database/vector_store.py

Database:
    - ai_memory
    - ai_memory_vectors
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Optional

from database.db_manager import DatabaseManager
from database.vector_store import VectorStore


class MemoryManager:
    """Manage GENO's long-term and learning memory."""

    MEMORY_TYPES = {
        "long_term",
        "learning",
    }

    CATEGORIES = {
        "long_term": {
            "preference",
            "fact",
            "project",
            "rule",
        },
        "learning": {
            "error_fix",
            "workflow",
            "tool_usage",
        },
    }

    SOURCES = {
        "user_explicit",
        "user_correction",
        "ai_inference",
        "system",
    }

    ALLOWED_UPDATE_FIELDS = {
        "memory_type",
        "category",
        "subject",
        "context_or_issue",
        "content",
        "priority",
        "confidence",
        "source",
        "is_active",
        "expires_at",
    }

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        """Initialize MemoryManager with an optional VectorStore instance."""
        self.vector_store = vector_store

    # ---------------------------------------------------------
    # Validation Helpers
    # ---------------------------------------------------------

    @staticmethod
    def _now() -> str:
        """Return current UTC timestamp."""
        return (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )

    @classmethod
    def _validate_memory_type(cls, memory_type: str) -> None:
        if memory_type not in cls.MEMORY_TYPES:
            raise ValueError(f"Unsupported memory type: {memory_type}")

    @classmethod
    def _validate_category(cls, memory_type: str, category: str) -> None:
        cls._validate_memory_type(memory_type)
        if category not in cls.CATEGORIES[memory_type]:
            raise ValueError(
                f"Category '{category}' is not valid for memory type '{memory_type}'."
            )

    @staticmethod
    def _validate_priority(priority: int) -> None:
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError("Priority must be an integer.")
        if not 1 <= priority <= 10:
            raise ValueError("Priority must be between 1 and 10.")

    @staticmethod
    def _validate_confidence(confidence: float) -> None:
        if isinstance(confidence, bool):
            raise TypeError("Confidence must be numeric.")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0.0 and 1.0.")

    @classmethod
    def _validate_source(cls, source: str) -> None:
        if source not in cls.SOURCES:
            raise ValueError(f"Unsupported memory source: {source}")

    @staticmethod
    def _validate_text(value: Optional[str], field_name: str) -> None:
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{field_name} must be a string or None.")

    def _get_vector_store(self) -> VectorStore:
        if self.vector_store is None:
            raise RuntimeError("VectorStore is not configured.")
        return self.vector_store

    @staticmethod
    def _extract_keywords(query: str, max_keywords: int = 8) -> list[str]:
        """Extract meaningful tokens for lightweight SQL keyword matching."""
        cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", " ", (query or "").lower())
        tokens = [
            tok for tok in cleaned.split()
            if len(tok) >= 2 and tok != "context"
        ]
        unique_tokens = list(dict.fromkeys(tokens))
        return unique_tokens[:max_keywords]

    # ---------------------------------------------------------
    # Create Memory
    # ---------------------------------------------------------

    def add_memory(
        self,
        *,
        memory_type: str,
        category: str,
        content: str,
        subject: str = "general",
        context_or_issue: Optional[str] = None,
        priority: int = 5,
        confidence: float = 1.0,
        source: str = "user_explicit",
        expires_at: Optional[str] = None,
        index: bool = True,
    ) -> int:
        """Create a new memory and synchronize its embedding inside one transaction."""
        self._validate_category(memory_type, category)
        self._validate_priority(priority)
        self._validate_confidence(confidence)
        self._validate_source(source)

        self._validate_text(subject, "subject")
        self._validate_text(context_or_issue, "context_or_issue")
        self._validate_text(expires_at, "expires_at")

        content = content.strip() if isinstance(content, str) else ""
        if not content:
            raise ValueError("Memory content cannot be empty.")

        subject = subject.strip() if subject else "general"
        if not subject:
            subject = "general"

        vector_store = self.vector_store if index else None
        embedding = None

        if vector_store is not None:
            vector_store.initialize()
            embedding = vector_store.embed_text(content)

        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO ai_memory (
                    memory_type,
                    category,
                    subject,
                    context_or_issue,
                    content,
                    priority,
                    confidence,
                    source,
                    expires_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_type,
                    category,
                    subject,
                    context_or_issue,
                    content,
                    priority,
                    confidence,
                    source,
                    expires_at,
                ),
            )
            memory_id = int(cursor.lastrowid)

            if embedding is not None and vector_store is not None:
                vector_store.upsert_embedding(
                    memory_id,
                    embedding,
                    connection=conn,
                )

        return memory_id

    # ---------------------------------------------------------
    # Retrieve Single Memory
    # ---------------------------------------------------------

    @staticmethod
    def get_memory(
        memory_id: int,
        *,
        active_only: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Retrieve a memory by its primary key."""
        query = """
            SELECT *
            FROM ai_memory
            WHERE id = ?
        """
        if active_only:
            query += " AND is_active = 1"

        with DatabaseManager.get_connection() as conn:
            return conn.execute(query, (memory_id,)).fetchone()

    # ---------------------------------------------------------
    # Retrieve Multiple Memories
    # ---------------------------------------------------------

    @classmethod
    def get_memories(
        cls,
        *,
        memory_type: Optional[str] = None,
        category: Optional[str] = None,
        subject: Optional[str] = None,
        active_only: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve memories using SQL filters."""
        if limit < 1 or offset < 0:
            raise ValueError("Invalid limit or offset.")

        if memory_type is not None:
            cls._validate_memory_type(memory_type)

        if category is not None and memory_type is not None:
            cls._validate_category(memory_type, category)

        conditions = []
        params: list[Any] = []

        if active_only:
            conditions.append("is_active = 1")

        if memory_type is not None:
            conditions.append("memory_type = ?")
            params.append(memory_type)

        if category is not None:
            conditions.append("category = ?")
            params.append(category)

        if subject is not None:
            conditions.append("subject = ?")
            params.append(subject)

        where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"""
            SELECT *
            FROM ai_memory
            {where_clause}
            ORDER BY priority DESC, created_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend((limit, offset))

        with DatabaseManager.get_connection() as conn:
            return conn.execute(query, tuple(params)).fetchall()

    # ---------------------------------------------------------
    # Update Memory
    # ---------------------------------------------------------

    def update_memory(
        self,
        memory_id: int,
        **updates: Any,
    ) -> bool:
        """Update an existing memory and re-index content changes inside one transaction."""
        if not updates:
            return False

        invalid_fields = set(updates) - self.ALLOWED_UPDATE_FIELDS
        if invalid_fields:
            raise ValueError(f"Unsupported fields: {sorted(invalid_fields)}")

        if "memory_type" in updates:
            self._validate_memory_type(updates["memory_type"])

        if "priority" in updates:
            self._validate_priority(updates["priority"])

        if "confidence" in updates:
            self._validate_confidence(updates["confidence"])

        if "source" in updates:
            self._validate_source(updates["source"])

        if "content" in updates:
            self._validate_text(updates["content"], "content")
            updates["content"] = updates["content"].strip()
            if not updates["content"]:
                raise ValueError("Memory content cannot be empty.")

        if "subject" in updates:
            self._validate_text(updates["subject"], "subject")
            if updates["subject"] is not None:
                updates["subject"] = updates["subject"].strip() or "general"

        if "context_or_issue" in updates:
            self._validate_text(updates["context_or_issue"], "context_or_issue")

        if "expires_at" in updates:
            self._validate_text(updates["expires_at"], "expires_at")

        if "is_active" in updates:
            if updates["is_active"] not in (True, False, 0, 1):
                raise ValueError("is_active must be a boolean value.")
            updates["is_active"] = int(updates["is_active"])

        if "memory_type" in updates or "category" in updates:
            current = self.get_memory(memory_id)
            if current is None:
                return False
            final_type = updates.get("memory_type", current["memory_type"])
            final_category = updates.get("category", current["category"])
            self._validate_category(final_type, final_category)

        vector_store = self.vector_store if "content" in updates else None
        embedding = None

        if vector_store is not None:
            vector_store.initialize()
            embedding = vector_store.embed_text(updates["content"])

        assignments = ", ".join(f"{field} = ?" for field in updates)
        values = list(updates.values())

        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                f"""
                UPDATE ai_memory
                SET {assignments}
                WHERE id = ?
                """,
                (*values, memory_id),
            )
            if cursor.rowcount == 0:
                return False

            if embedding is not None and vector_store is not None:
                vector_store.upsert_embedding(
                    memory_id,
                    embedding,
                    connection=conn,
                )

        return True

    # ---------------------------------------------------------
    # Delete Memory
    # ---------------------------------------------------------

    def delete_memory(self, memory_id: int) -> bool:
        """Permanently delete a memory and its vector in one transaction."""
        vector_store = self.vector_store
        if vector_store is not None:
            vector_store.initialize()

        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                DELETE FROM ai_memory
                WHERE id = ?
                """,
                (memory_id,),
            )
            if cursor.rowcount == 0:
                return False

            if vector_store is not None:
                vector_store.delete_embedding(
                    memory_id,
                    connection=conn,
                )

        return True

    # ---------------------------------------------------------
    # Activate / Deactivate
    # ---------------------------------------------------------

    @staticmethod
    def set_active(memory_id: int, active: bool) -> bool:
        """Activate or deactivate a memory without deleting its vector."""
        if not isinstance(active, bool):
            raise TypeError("active must be a boolean.")

        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE ai_memory
                SET is_active = ?
                WHERE id = ?
                """,
                (int(active), memory_id),
            )

        return cursor.rowcount > 0

    # ---------------------------------------------------------
    # Usage Tracking
    # ---------------------------------------------------------

    @staticmethod
    def mark_used(memory_ids: list[int]) -> None:
        """Increment usage counters for retrieved memories."""
        ids = list(dict.fromkeys(memory_ids))
        if not ids:
            return

        if any(
            isinstance(memory_id, bool) or not isinstance(memory_id, int)
            for memory_id in ids
        ):
            raise TypeError("Memory IDs must be integers.")

        now = MemoryManager._now()
        placeholders = ",".join("?" for _ in ids)

        with DatabaseManager.get_connection() as conn:
            conn.execute(
                f"""
                UPDATE ai_memory
                SET
                    usage_count = usage_count + 1,
                    last_used_at = ?
                WHERE id IN ({placeholders})
                """,
                (now, *ids),
            )

    # ---------------------------------------------------------
    # Hybrid Search (Keyword SQL + Vector Similarity)
    # ---------------------------------------------------------

    def search_memories(
        self,
        query: str,
        *,
        limit: int = 5,
        memory_type: Optional[str] = None,
        category: Optional[str] = None,
        subject: Optional[str] = None,
        candidate_multiplier: int = 4,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant memories using SQL keyword matching + vector similarity."""
        if limit < 1:
            raise ValueError("Limit must be greater than zero.")
        if candidate_multiplier < 1:
            raise ValueError("candidate_multiplier must be positive.")

        if memory_type is not None:
            self._validate_memory_type(memory_type)
        if category is not None and memory_type is not None:
            self._validate_category(memory_type, category)

        now = self._now()
        base_conditions = [
            "is_active = 1",
            "(expires_at IS NULL OR expires_at > ?)",
        ]
        base_params: list[Any] = [now]

        if memory_type is not None:
            base_conditions.append("memory_type = ?")
            base_params.append(memory_type)
        if category is not None:
            base_conditions.append("category = ?")
            base_params.append(category)
        if subject is not None:
            base_conditions.append("subject = ?")
            base_params.append(subject)

        results_by_id: dict[int, dict[str, Any]] = {}
        ordered_results: list[dict[str, Any]] = []

        keywords = self._extract_keywords(query)
        if keywords:
            kw_clauses = []
            kw_params: list[Any] = []
            for kw in keywords:
                pattern = f"%{kw}%"
                kw_clauses.append(
                    "(LOWER(content) LIKE ? OR LOWER(subject) LIKE ? OR LOWER(COALESCE(context_or_issue, '')) LIKE ?)"
                )
                kw_params.extend((pattern, pattern, pattern))

            sql_kw = f"""
                SELECT *
                FROM ai_memory
                WHERE {" AND ".join(base_conditions)}
                  AND ({" OR ".join(kw_clauses)})
                ORDER BY priority DESC, confidence DESC, created_at DESC
                LIMIT ?
            """
            with DatabaseManager.get_connection() as conn:
                kw_rows = conn.execute(
                    sql_kw,
                    (*base_params, *kw_params, limit),
                ).fetchall()

            for row in kw_rows:
                rec = dict(row)
                rec["distance"] = 0.0
                results_by_id[rec["id"]] = rec
                ordered_results.append(rec)

        if len(ordered_results) < limit and self.vector_store is not None:
            candidate_limit = min(
                limit * candidate_multiplier,
                self.vector_store.max_candidates,
            )
            matches = self.vector_store.search(query, limit=candidate_limit)

            missing_ids = [
                item["memory_id"]
                for item in matches
                if item["memory_id"] not in results_by_id
            ]

            if missing_ids:
                placeholders = ",".join("?" for _ in missing_ids)
                vec_conditions = [f"id IN ({placeholders})", *base_conditions]
                vec_params = [*missing_ids, *base_params]

                with DatabaseManager.get_connection() as conn:
                    vec_rows = conn.execute(
                        f"""
                        SELECT *
                        FROM ai_memory
                        WHERE {" AND ".join(vec_conditions)}
                        """,
                        tuple(vec_params),
                    ).fetchall()

                records = {row["id"]: dict(row) for row in vec_rows}
                for match in matches:
                    if len(ordered_results) >= limit:
                        break
                    mem = records.get(match["memory_id"])
                    if mem is None or mem["id"] in results_by_id:
                        continue
                    mem["distance"] = match["distance"]
                    results_by_id[mem["id"]] = mem
                    ordered_results.append(mem)

        if not ordered_results:
            sql_top = f"""
                SELECT *
                FROM ai_memory
                WHERE {" AND ".join(base_conditions)}
                ORDER BY priority DESC, created_at DESC
                LIMIT ?
            """
            with DatabaseManager.get_connection() as conn:
                top_rows = conn.execute(
                    sql_top,
                    (*base_params, limit),
                ).fetchall()

            for row in top_rows:
                rec = dict(row)
                rec["distance"] = 1.0
                ordered_results.append(rec)

        final_results = ordered_results[:limit]
        if final_results:
            self.mark_used([item["id"] for item in final_results])

        return final_results

    # ---------------------------------------------------------
    # Expired Memory Management
    # ---------------------------------------------------------

    @staticmethod
    def deactivate_expired() -> int:
        """Deactivate expired memories while preserving their vectors."""
        now = MemoryManager._now()

        with DatabaseManager.get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE ai_memory
                SET is_active = 0
                WHERE is_active = 1
                  AND expires_at IS NOT NULL
                  AND expires_at <= ?
                """,
                (now,),
            )

        return cursor.rowcount

    # ---------------------------------------------------------
    # Statistics
    # ---------------------------------------------------------

    @staticmethod
    def get_statistics() -> dict[str, Any]:
        """Return memory statistics."""
        with DatabaseManager.get_connection() as conn:
            total = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END) AS active,
                    SUM(CASE WHEN is_active = 0 THEN 1 ELSE 0 END) AS inactive,
                    SUM(CASE WHEN memory_type = 'long_term' THEN 1 ELSE 0 END) AS long_term,
                    SUM(CASE WHEN memory_type = 'learning' THEN 1 ELSE 0 END) AS learning
                FROM ai_memory
                """
            ).fetchone()

        return {key: int(value or 0) for key, value in total.items()}