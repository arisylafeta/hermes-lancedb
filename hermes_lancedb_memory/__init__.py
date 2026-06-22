"""LanceDB semantic memory plugin for Hermes Agent.

Provides hybrid vector + BM25 full-text search over session transcripts
and stored facts using LanceDB (embedded, no server required).

Config (in $HERMES_HOME/config.yaml under memory.provider):
  memory:
    provider: lancedb

Embedding config (in $HERMES_HOME/lancedb.json):
  embedding_base_url   Default: http://localhost:11434/v1 (Ollama)
  embedding_model      Default: nomic-embed-text
  embedding_api_key    Default: "ollama"
  embedding_dim        Auto-detected (set manually to skip probe)

Environment overrides:
  LANCEDB_EMBEDDING_BASE_URL
  LANCEDB_EMBEDDING_MODEL
  LANCEDB_EMBEDDING_API_KEY

Tools exposed to the agent:
  memory_search  — semantic/keyword/hybrid search over memories
  memory_store   — store a fact or note for future recall
  memory_stats   — check memory database status

Lifecycle hooks:
  sync_turn()       — auto-indexes each conversation turn
  on_session_end()  — indexes any remaining messages + optimizes
  prefetch()        — recalls relevant context before each LLM call
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider
from tools.registry import tool_error

from .embeddings import Embedder
from .schemas import MEMORY_SEARCH_SCHEMA, MEMORY_STATS_SCHEMA, MEMORY_STORE_SCHEMA
from .store import LanceDBStore

logger = logging.getLogger(__name__)


class LanceDBMemoryProvider(MemoryProvider):
    """Semantic memory provider backed by LanceDB."""

    def __init__(self):
        self._embedder: Optional[Embedder] = None
        self._store: Optional[LanceDBStore] = None
        self._session_id: str = ""
        self._hermes_home: str = ""
        self._turn_counter: int = 0
        self._sync_thread: Optional[threading.Thread] = None
        self._prefetch_cache: str = ""
        self._prefetch_query: str = ""

    # -- Core lifecycle ------------------------------------------------------

    @property
    def name(self) -> str:
        return "lancedb"

    def is_available(self) -> bool:
        """Check if LanceDB is installed and an embedding endpoint is reachable.

        No network calls — just checks if the package is importable.
        The embedding endpoint is validated lazily on first use.
        """
        try:
            import lancedb  # noqa: F401
            return True
        except ImportError:
            return False

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id
        self._hermes_home = str(kwargs.get("hermes_home", ""))

        if not self._hermes_home:
            from hermes_constants import get_hermes_home
            self._hermes_home = str(get_hermes_home())

        self._embedder = Embedder(self._hermes_home)
        self._store = LanceDBStore(self._hermes_home, self._embedder)
        self._store.open()

        logger.info(
            "LanceDB memory initialized: db=%s/lancedb model=%s",
            self._hermes_home,
            self._embedder.model,
        )

    def shutdown(self) -> None:
        if self._store:
            self._store.optimize()
            self._store.close()
        self._store = None
        self._embedder = None

    # -- System prompt -------------------------------------------------------

    def system_prompt_block(self) -> str:
        if not self._store:
            return ""

        try:
            stats = self._store.stats()
            count = stats.get("count", 0)
        except Exception:
            count = 0

        if count == 0:
            return (
                "# Semantic Memory (LanceDB)\n"
                "Active. Memory store is empty — conversations will be auto-indexed.\n"
                "Use memory_search to find past context by meaning, not just keywords.\n"
                "Use memory_store to persist important facts for future recall."
            )

        return (
            f"# Semantic Memory (LanceDB)\n"
            f"Active. {count} memories indexed with hybrid vector + keyword search.\n"
            f"Use memory_search to recall past context (supports semantic, keyword, and hybrid modes).\n"
            f"Use memory_store to persist important facts.\n"
            f"Use memory_stats to check memory status."
        )

    # -- Auto-indexing -------------------------------------------------------

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Index the completed turn in the background.

        Non-blocking — runs in a daemon thread per the MemoryProvider threading contract.
        """
        sid = session_id or self._session_id
        if not sid:
            return

        # Skip non-primary contexts (cron, flush, subagents)
        # The caller passes agent_context in kwargs during initialize,
        # but sync_turn doesn't receive it. We rely on session_id being
        # empty for non-primary contexts.

        def _sync():
            if not self._store:
                return
            try:
                self._turn_counter += 1
                turn_idx = self._turn_counter

                rows = []

                if user_content and user_content.strip():
                    rows.append({
                        "id": f"{sid}_{turn_idx}_user",
                        "kind": "turn",
                        "content": user_content[:8000],  # cap length
                        "session_id": sid,
                        "turn_index": turn_idx,
                        "role": "user",
                    })

                if assistant_content and assistant_content.strip():
                    rows.append({
                        "id": f"{sid}_{turn_idx}_assistant",
                        "kind": "turn",
                        "content": assistant_content[:8000],
                        "session_id": sid,
                        "turn_index": turn_idx,
                        "role": "assistant",
                    })

                if rows:
                    inserted = self._store.add_batch(rows)
                    if inserted:
                        logger.debug("LanceDB indexed %d/%d turn messages", inserted, len(rows))

            except Exception as e:
                logger.warning("LanceDB sync_turn failed: %s", e)

        # Join any previous sync thread (with timeout) before starting a new one
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=5.0)

        self._sync_thread = threading.Thread(target=_sync, daemon=True)
        self._sync_thread.start()

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """Index any remaining messages and optimize the table."""
        if not self._store or not messages:
            return

        # Flush any pending sync thread
        if self._sync_thread and self._sync_thread.is_alive():
            self._sync_thread.join(timeout=10.0)

        # Index any messages not yet captured by sync_turn
        # (e.g. tool call results, system messages)
        try:
            rows = []
            for i, msg in enumerate(messages):
                role = msg.get("role", "")
                content = msg.get("content", "")

                # Handle multi-part content (tool calls, images, etc.)
                if isinstance(content, list):
                    content = " ".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )

                if not isinstance(content, str) or not content.strip():
                    continue
                if role in ("tool", "function"):
                    # Index tool results as assistant context
                    role = "assistant"

                rows.append({
                    "id": f"{self._session_id}_end_{i}_{role}",
                    "kind": "turn",
                    "content": content[:8000],
                    "session_id": self._session_id,
                    "turn_index": i,
                    "role": role,
                })

            if rows:
                inserted = self._store.add_batch(rows)
                if inserted:
                    logger.info("LanceDB indexed %d messages at session end", inserted)

            # Optimize after session end
            self._store.optimize()

        except Exception as e:
            logger.warning("LanceDB on_session_end failed: %s", e)

    # -- Prefetch (pre-LLM recall) ------------------------------------------

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Queue a background recall for the next turn."""
        if not self._store or not query.strip():
            return

        def _prefetch():
            try:
                results = self._store.search(
                    query, mode="hybrid", limit=5
                )
                if results:
                    lines = []
                    for r in results:
                        role = r.get("role", "")
                        content = r.get("content", "")
                        # Truncate long content
                        if len(content) > 300:
                            content = content[:297] + "..."
                        prefix = f"[{role}] " if role else ""
                        lines.append(f"- {prefix}{content}")
                    self._prefetch_cache = "\n".join(lines)
                else:
                    self._prefetch_cache = ""
            except Exception as e:
                logger.debug("LanceDB prefetch failed: %s", e)
                self._prefetch_cache = ""

        # Run in background
        t = threading.Thread(target=_prefetch, daemon=True)
        t.start()

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Return cached prefetch results (if any)."""
        result = self._prefetch_cache
        self._prefetch_cache = ""
        if not result:
            return ""
        return f"## Semantic Memory Recall\n{result}"

    # -- Tools ---------------------------------------------------------------

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [MEMORY_SEARCH_SCHEMA, MEMORY_STORE_SCHEMA, MEMORY_STATS_SCHEMA]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name == "memory_search":
            return self._handle_search(args)
        elif tool_name == "memory_store":
            return self._handle_store(args)
        elif tool_name == "memory_stats":
            return self._handle_stats(args)
        return tool_error(f"Unknown tool: {tool_name}")

    def _handle_search(self, args: dict) -> str:
        if not self._store:
            return tool_error("Memory store not initialized")

        query = args.get("query", "").strip()
        if not query:
            return tool_error("query is required")

        mode = args.get("mode", "hybrid")
        kind = args.get("kind", "")
        category = args.get("category", "")
        session_id = args.get("session_id", "")
        limit = min(int(args.get("limit", 10)), 50)

        try:
            results = self._store.search(
                query,
                mode=mode,
                kind=kind,
                category=category,
                session_id=session_id,
                limit=limit,
            )
            return json.dumps({
                "results": results,
                "count": len(results),
                "mode": mode,
            }, default=str)
        except Exception as e:
            return tool_error(f"Search failed: {e}")

    def _handle_store(self, args: dict) -> str:
        if not self._store:
            return tool_error("Memory store not initialized")

        content = args.get("content", "").strip()
        if not content:
            return tool_error("content is required")

        kind = args.get("kind", "fact")
        category = args.get("category", "general")
        tags = args.get("tags", [])

        try:
            import time
            mem_id = f"manual_{int(time.time() * 1000)}"

            inserted = self._store.add(
                id=mem_id,
                kind=kind,
                content=content,
                session_id=self._session_id,
                category=category,
                tags=tags,
            )

            if inserted:
                return json.dumps({"status": "stored", "id": mem_id, "kind": kind})
            return json.dumps({"status": "duplicate", "message": "Content already exists in memory"})
        except Exception as e:
            return tool_error(f"Store failed: {e}")

    def _handle_stats(self, args: dict) -> str:
        if not self._store:
            return tool_error("Memory store not initialized")

        try:
            stats = self._store.stats()
            return json.dumps(stats, default=str)
        except Exception as e:
            return tool_error(f"Stats failed: {e}")

    # -- Config --------------------------------------------------------------

    def get_config_schema(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": "embedding_base_url",
                "description": "OpenAI-compatible embedding API URL (Ollama: http://localhost:11434/v1, OpenAI: https://api.openai.com/v1)",
                "default": "http://localhost:11434/v1",
            },
            {
                "key": "embedding_model",
                "description": "Embedding model name (e.g. nomic-embed-text, text-embedding-3-small)",
                "default": "nomic-embed-text",
            },
            {
                "key": "embedding_api_key",
                "description": "API key for the embedding endpoint (use 'ollama' for local Ollama)",
                "default": "ollama",
                "secret": True,
                "env_var": "LANCEDB_EMBEDDING_API_KEY",
            },
            {
                "key": "embedding_dim",
                "description": "Embedding dimensions (auto-detected if omitted)",
                "default": "",
            },
        ]

    def save_config(self, values: Dict[str, Any], hermes_home: str) -> None:
        """Write non-secret config to $HERMES_HOME/lancedb.json."""
        from pathlib import Path

        config_path = Path(hermes_home) / "lancedb.json"

        # Merge with existing config
        existing = {}
        if config_path.exists():
            try:
                existing = json.loads(config_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        # Update with new values (skip empty strings)
        for k, v in values.items():
            if v:
                existing[k] = v

        config_path.write_text(
            json.dumps(existing, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # -- Memory write mirroring ---------------------------------------------

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Mirror built-in memory writes (MEMORY.md / USER.md) into LanceDB."""
        if not self._store or action != "add" or not content:
            return

        try:
            import time
            category = "user_pref" if target == "user" else "general"
            mem_id = f"mirror_{int(time.time() * 1000)}"

            self._store.add(
                id=mem_id,
                kind="fact",
                content=content,
                session_id=self._session_id,
                category=category,
            )
        except Exception as e:
            logger.debug("LanceDB memory_write mirror failed: %s", e)


# ---------------------------------------------------------------------------
# Plugin entry point
# ---------------------------------------------------------------------------

def register(ctx) -> None:
    """Register the LanceDB memory provider with the plugin system."""
    ctx.register_memory_provider(LanceDBMemoryProvider())
