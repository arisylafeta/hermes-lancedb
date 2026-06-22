"""LanceDB store — connection management, schema, CRUD, and hybrid search.

Stores memories as rows in a single ``memories`` table with:
  - vector column for semantic search
  - FTS index on ``content`` for BM25 keyword search
  - metadata columns for filtering (session_id, kind, category, etc.)

Supports three search modes:
  - vector: pure semantic similarity
  - fts: pure BM25 full-text search
  - hybrid: both, fused via RRF reranker (default)
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

TABLE_NAME = "memories"
SCHEMA_VERSION = 1


class LanceDBStore:
    """Manages the LanceDB connection, schema, and search operations."""

    def __init__(self, hermes_home: str, embedder):
        self.db_path = Path(hermes_home) / "lancedb"
        self.embedder = embedder
        self._db = None
        self._table = None
        self._lock = threading.Lock()
        self._write_count = 0
        self._optimize_threshold = 10  # optimize after this many writes

    # -- Connection ----------------------------------------------------------

    def open(self) -> None:
        """Open the database and ensure table + indexes exist."""
        import lancedb

        self.db_path.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(self.db_path))

        try:
            self._table = self._db.open_table(TABLE_NAME)
        except Exception:
            self._table = self._db.create_table(
                TABLE_NAME, schema=self._schema()
            )

        self._ensure_fts_index()

    def close(self) -> None:
        self._table = None
        self._db = None

    # -- Schema --------------------------------------------------------------

    def _schema(self):
        import pyarrow as pa

        return pa.schema([
            pa.field("id", pa.string(), nullable=False),
            pa.field("kind", pa.string(), nullable=False),       # "turn" | "fact" | "summary"
            pa.field("content", pa.string(), nullable=False),     # text to embed & search
            pa.field("vector", pa.list_(pa.float32(), self.embedder.dim), nullable=False),
            pa.field("session_id", pa.string()),
            pa.field("turn_index", pa.int64()),
            pa.field("role", pa.string()),                        # "user" | "assistant" | "system"
            pa.field("category", pa.string()),
            pa.field("tags", pa.list_(pa.string())),
            pa.field("content_hash", pa.string()),
            pa.field("created_at", pa.timestamp("us", tz="UTC")),
            pa.field("schema_version", pa.int64()),
        ])

    def _ensure_fts_index(self) -> None:
        """Create BM25 full-text index on ``content`` if it doesn't exist."""
        if self._table is None:
            return
        try:
            self._table.create_fts_index("content", replace=False)
        except Exception:
            # Index might already exist, or the table is empty.
            # We'll try again with replace=True after the first data write.
            pass

    def _rebuild_fts_index(self) -> None:
        """Force-rebuild the FTS index. Called after writes."""
        if self._table is None:
            return
        try:
            self._table.create_fts_index("content", replace=True)
        except Exception as e:
            logger.debug("LanceDB FTS rebuild failed: %s", e)

    # -- Write ---------------------------------------------------------------

    def add(
        self,
        *,
        id: str,
        kind: str,
        content: str,
        session_id: str = "",
        turn_index: int = 0,
        role: str = "",
        category: str = "",
        tags: Optional[List[str]] = None,
        created_at: Optional[Any] = None,
    ) -> bool:
        """Add a single memory row. Returns True if inserted, False if duplicate."""
        if not content or not content.strip():
            return False

        content_hash = self.embedder.content_hash(content)
        if self._hash_exists(content_hash):
            return False

        if created_at is None:
            from datetime import datetime, timezone
            created_at = datetime.now(timezone.utc)

        vector = self.embedder.embed_one(content)

        row = {
            "id": id,
            "kind": kind,
            "content": content,
            "vector": vector,
            "session_id": session_id,
            "turn_index": turn_index,
            "role": role,
            "category": category,
            "tags": tags or [],
            "content_hash": content_hash,
            "created_at": created_at,
            "schema_version": SCHEMA_VERSION,
        }

        with self._lock:
            self._table.add([row])
            self._write_count += 1
            if self._write_count >= self._optimize_threshold:
                self._write_count = 0
                self._optimize()

        return True

    def add_batch(self, rows: List[Dict[str, Any]]) -> int:
        """Add multiple rows. Embeds in batches for efficiency. Returns count inserted."""
        if not rows:
            return 0

        # Deduplicate against existing hashes
        existing_hashes = self._existing_hashes([r.get("content_hash") or self.embedder.content_hash(r["content"]) for r in rows])
        new_rows = []
        for r in rows:
            ch = r.get("content_hash") or self.embedder.content_hash(r["content"])
            if ch in existing_hashes:
                continue
            existing_hashes.add(ch)
            new_rows.append({**r, "content_hash": ch})

        if not new_rows:
            return 0

        # Batch embed
        texts = [r["content"] for r in new_rows]
        vectors = self.embedder.embed_batch(texts)

        from datetime import datetime, timezone
        for i, row in enumerate(new_rows):
            row["vector"] = vectors[i]
            row.setdefault("id", f"{row.get('session_id', '')}_{row.get('turn_index', i)}")
            row.setdefault("kind", "turn")
            row.setdefault("turn_index", 0)
            row.setdefault("role", "")
            row.setdefault("category", "")
            row.setdefault("tags", [])
            row.setdefault("created_at", datetime.now(timezone.utc))
            row.setdefault("schema_version", SCHEMA_VERSION)

        with self._lock:
            self._table.add(new_rows)
            self._write_count += len(new_rows)
            if self._write_count >= self._optimize_threshold:
                self._write_count = 0
                self._optimize()

        return len(new_rows)

    # -- Search --------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        kind: str = "",
        category: str = "",
        session_id: str = "",
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Search memories.

        Args:
            query: Search text.
            mode: "hybrid" (default), "vector", or "fts".
            kind: Filter by kind ("turn", "fact", "summary").
            category: Filter by category.
            session_id: Filter to a specific session.
            limit: Max results.

        Returns:
            List of result dicts with: id, kind, content, session_id, role,
            category, created_at, score, distance.
        """
        if self._table is None:
            return []

        where = self._build_filter(
            kind=kind, category=category, session_id=session_id
        )

        try:
            if mode == "vector":
                vec = self.embedder.embed_one(query)
                builder = self._table.search(vec, query_type="vector")
            elif mode == "fts":
                builder = self._table.search(query, query_type="fts", fts_columns="content")
            else:  # hybrid
                vec = self.embedder.embed_one(query)
                builder = (
                    self._table.search(query_type="hybrid", vector_column_name="vector", fts_columns="content")
                    .vector(vec)
                    .text(query)
                )

            if where:
                builder = builder.where(where, prefilter=True)

            # Apply RRF reranker for hybrid mode
            if mode == "hybrid":
                try:
                    from lancedb.rerankers import RRFReranker
                    builder = builder.rerank(RRFReranker())
                except Exception:
                    pass  # Reranker not available, use default fusion

            results = builder.limit(limit).to_list()
        except Exception as e:
            logger.error("LanceDB search failed (mode=%s): %s", mode, e)
            return []

        return [self._format_row(r) for r in results]

    # -- Stats ---------------------------------------------------------------

    def stats(self) -> Dict[str, Any]:
        """Return table statistics."""
        if self._table is None:
            return {"count": 0, "table": TABLE_NAME, "path": str(self.db_path)}

        try:
            count = self._table.count_rows()
        except Exception:
            count = 0

        return {
            "count": count,
            "table": TABLE_NAME,
            "path": str(self.db_path),
            "embedding_model": self.embedder.model,
            "embedding_dim": self.embedder.dim,
        }

    # -- Maintenance ---------------------------------------------------------

    def optimize(self) -> None:
        """Compact the table and rebuild indexes."""
        with self._lock:
            self._optimize()

    def _optimize(self) -> None:
        if self._table is None:
            return
        try:
            self._table.optimize()
            # Rebuild FTS index after optimization so new rows are searchable
            self._rebuild_fts_index()
            logger.debug("LanceDB table optimized")
        except Exception as e:
            logger.debug("LanceDB optimize failed: %s", e)

    def delete_by_session(self, session_id: str) -> int:
        """Delete all rows for a session. Returns count deleted."""
        if self._table is None:
            return 0
        try:
            before = self._table.count_rows()
            self._table.delete(f"session_id = '{session_id}'")
            after = self._table.count_rows()
            return before - after
        except Exception as e:
            logger.error("LanceDB delete_by_session failed: %s", e)
            return 0

    # -- Internal ------------------------------------------------------------

    def _build_filter(self, *, kind: str = "", category: str = "", session_id: str = "") -> str:
        clauses = []
        if kind:
            clauses.append(f"kind = '{kind}'")
        if category:
            clauses.append(f"category = '{category}'")
        if session_id:
            clauses.append(f"session_id = '{session_id}'")
        return " AND ".join(clauses)

    def _format_row(self, row: dict) -> Dict[str, Any]:
        """Clean up a LanceDB result row for JSON output."""
        # Extract distance/score before dropping it
        distance = row.pop("_distance", None)
        relevance = row.pop("_relevance_score", None)
        # Drop the vector column — it's huge and useless to the LLM
        row.pop("vector", None)
        # Add a score field (higher = better match)
        if relevance is not None:
            row["score"] = round(float(relevance), 4)
        elif distance is not None:
            row["score"] = round(1.0 - min(float(distance), 1.0), 4)
        # Convert datetime to ISO string for JSON serialization
        created_at = row.get("created_at")
        if created_at is not None and not isinstance(created_at, str):
            try:
                row["created_at"] = created_at.isoformat()
            except Exception:
                row["created_at"] = str(created_at)
        return row

    def _hash_exists(self, content_hash: str) -> bool:
        """Check if a content_hash already exists in the table."""
        if self._table is None:
            return False
        try:
            results = self._table.search().where(f"content_hash = '{content_hash}'").limit(1).to_list()
            return len(results) > 0
        except Exception:
            return False

    def _existing_hashes(self, hashes: List[str]) -> set:
        """Check which content_hashes already exist. Returns set of existing hashes."""
        if not hashes or self._table is None:
            return set()
        try:
            # LanceDB doesn't support IN queries well, so we check in batches
            existing = set()
            for h in hashes:
                if self._hash_exists(h):
                    existing.add(h)
            return existing
        except Exception:
            return set()
