"""Embedding client — OpenAI-compatible, works with Ollama, OpenAI, OpenRouter, etc.

Config (read from $HERMES_HOME/lancedb.json):
  embedding_base_url   Default: http://localhost:11434/v1 (Ollama)
  embedding_model      Default: nomic-embed-text
  embedding_api_key    Default: "ollama" (Ollama ignores this; set for OpenAI/OpenRouter)
  embedding_dim        Auto-detected on first embed (cached after)

Environment overrides:
  LANCEDB_EMBEDDING_BASE_URL
  LANCEDB_EMBEDDING_MODEL
  LANCEDB_EMBEDDING_API_KEY
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

# Known embedding dimensions for common models — avoids a probe round-trip.
_KNOWN_DIMS = {
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "bge-m3": 1024,
    "snowflake-arctic-embed": 1024,
}


def _load_config(hermes_home: str) -> dict:
    """Read lancedb.json from the profile directory."""
    config_path = Path(hermes_home) / "lancedb.json"
    if config_path.exists():
        try:
            return json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


class Embedder:
    """OpenAI-compatible embedding client.

    Uses the ``openai`` Python SDK which is already a Hermes dependency.
    Works with any OpenAI-compatible endpoint (Ollama /v1, OpenAI, OpenRouter,
    vLLM, LM Studio, etc.).
    """

    def __init__(self, hermes_home: str):
        cfg = _load_config(hermes_home)

        self.base_url = (
            os.environ.get("LANCEDB_EMBEDDING_BASE_URL")
            or cfg.get("embedding_base_url")
            or "http://localhost:11434/v1"
        )
        self.model = (
            os.environ.get("LANCEDB_EMBEDDING_MODEL")
            or cfg.get("embedding_model")
            or "nomic-embed-text"
        )
        self.api_key = (
            os.environ.get("LANCEDB_EMBEDDING_API_KEY")
            or cfg.get("embedding_api_key")
            or "ollama"
        )

        self._dim: Optional[int] = cfg.get("embedding_dim")
        if self._dim is None:
            for known_name, dim in _KNOWN_DIMS.items():
                if known_name in self.model.lower():
                    self._dim = dim
                    break

        self._client = None

    @property
    def dim(self) -> int:
        """Embedding dimensionality — probes the model on first access if unknown."""
        if self._dim is None:
            vec = self.embed_one("dimension probe")
            self._dim = len(vec)
            logger.info("LanceDB embedder: model=%s dim=%d", self.model, self._dim)
        return self._dim

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=30,
            )
        return self._client

    def embed_one(self, text: str) -> List[float]:
        """Embed a single string."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of strings (up to 64 at a time)."""
        if not texts:
            return []

        client = self._get_client()
        all_vectors: List[List[float]] = []

        batch_size = 64
        for i in range(0, len(texts), batch_size):
            chunk = texts[i : i + batch_size]
            try:
                resp = client.embeddings.create(
                    model=self.model,
                    input=chunk,
                )
                all_vectors.extend([d.embedding for d in resp.data])
            except Exception as e:
                logger.error("LanceDB embedding failed (batch %d-%d): %s", i, i + len(chunk), e)
                # Return zero vectors so the caller doesn't crash — the row
                # will still be stored with content for FTS-only search.
                zero = [0.0] * (self._dim or 768)
                all_vectors.extend([zero] * len(chunk))

        return all_vectors

    @staticmethod
    def content_hash(text: str) -> str:
        """Short SHA-256 hash for deduplication."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
