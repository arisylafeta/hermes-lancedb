# hermes-lancedb

LanceDB-based semantic memory plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent).

It adds a memory provider that stores conversation turns and explicit memories in a local LanceDB database, then exposes hybrid semantic + keyword recall back to Hermes.

## Features

- **Semantic search** — find memories by meaning, not just keywords
- **Hybrid search** — combines vector similarity + BM25 keyword search with RRF reranking (default)
- **Auto-indexing** — conversation turns are automatically embedded and stored in the background
- **Three search modes** — hybrid (default), vector (pure semantic), fts (keyword/BM25)
- **Metadata filtering** — filter by session, kind, category, tags
- **Zero infrastructure** — LanceDB runs embedded, no separate server
- **OpenAI-compatible embeddings** — works with Ollama, OpenAI, OpenRouter, vLLM, LM Studio, etc.
- **Deduplication** — content hashes prevent duplicate storage
- **Profile isolation** — respects HERMES_HOME for multi-profile setups

## Installation

### Option 1: drop-in user plugin

Clone this repo anywhere, then copy the plugin package contents into Hermes' user plugin directory:

```bash
git clone https://github.com/arisylafeta/hermes-lancedb.git
mkdir -p ~/.hermes/plugins/lancedb
cp hermes-lancedb/hermes_lancedb_memory/*.py ~/.hermes/plugins/lancedb/
cp hermes-lancedb/hermes_lancedb_memory/plugin.yaml ~/.hermes/plugins/lancedb/
```

### Option 2: pip install

```bash
pip install git+https://github.com/arisylafeta/hermes-lancedb.git
```

This repo ships Python package metadata and a `hermes_agent.plugins` entry point. Depending on your Hermes version, the drop-in plugin install above is the safest path.

### Runtime dependencies

```bash
pip install lancedb openai
```

If you're using local embeddings with Ollama, also install Ollama and pull a model:

```bash
ollama pull nomic-embed-text
```

## Configuration

### 1. Set as active memory provider

In `~/.hermes/config.yaml`:

```yaml
memory:
  provider: lancedb
```

Or via CLI:

```bash
hermes memory setup
```

### 2. Configure embeddings

Create `~/.hermes/lancedb.json`:

```json
{
  "embedding_base_url": "http://localhost:11434/v1",
  "embedding_model": "nomic-embed-text",
  "embedding_api_key": "ollama"
}
```

**Environment variable overrides:**

| Variable | Default | Description |
|----------|---------|-------------|
| `LANCEDB_EMBEDDING_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible API URL |
| `LANCEDB_EMBEDDING_MODEL` | `nomic-embed-text` | Embedding model name |
| `LANCEDB_EMBEDDING_API_KEY` | `ollama` | API key (use `ollama` for local Ollama) |

### Common embedding setups

**Ollama (local, free):**
```bash
ollama pull nomic-embed-text
# lancedb.json defaults work out of the box
```

**OpenAI:**
```json
{
  "embedding_base_url": "https://api.openai.com/v1",
  "embedding_model": "text-embedding-3-small",
  "embedding_api_key": "sk-..."
}
```

**OpenRouter:**
```json
{
  "embedding_base_url": "https://openrouter.ai/api/v1",
  "embedding_model": "openai/text-embedding-3-small",
  "embedding_api_key": "sk-or-..."
}
```

## Tools

The plugin exposes three tools to the agent:

### `memory_search`

Semantic search over past conversations and stored memories.

```
memory_search(query="what did we discuss about authentication?", mode="hybrid")
memory_search(query="JWT token", mode="fts")
memory_search(query="user preferences", kind="fact", category="user_pref")
memory_search(query="deploy process", session_id="abc123", limit=5)
```

**Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `query` | string | Yes | — | Search text |
| `mode` | enum | No | `hybrid` | `hybrid`, `vector`, or `fts` |
| `kind` | enum | No | all | `turn`, `fact`, or `summary` |
| `category` | string | No | all | Filter by category |
| `session_id` | string | No | all | Restrict to a session |
| `limit` | int | No | 10 | Max results (capped at 50) |

### `memory_store`

Store a fact or note for future recall.

```
memory_store(content="User prefers dark mode and Vim keybindings", category="user_pref")
memory_store(content="Project uses PostgreSQL 16 with pgvector", kind="fact", category="project")
```

### `memory_stats`

Check memory database status.

```
memory_stats()
```

## CLI Commands

```bash
hermes lancedb status     # Show memory database status
hermes lancedb search "authentication" --mode hybrid --limit 5
hermes lancedb optimize   # Compact the database
hermes lancedb stats      # Detailed statistics
```

## How It Works

### Auto-indexing

Every conversation turn is automatically indexed in the background:
1. After each turn, `sync_turn()` runs in a daemon thread
2. User and assistant messages are embedded and stored with metadata
3. Content hashes prevent duplicate storage
4. The table is optimized periodically during writes and at shutdown

Existing `state.db` history is **not** backfilled automatically. The plugin starts indexing new turns once activated.

### Search modes

- **Hybrid (default):** Combines vector similarity search with BM25 full-text search, then fuses results using Reciprocal Rank Fusion (RRF). Best for general queries.
- **Vector:** Pure semantic similarity. Finds conceptually related content even without word overlap. Best for conceptual queries.
- **FTS:** BM25 keyword search. Best for exact terms, names, code identifiers, or error messages.

### Prefetch

Before each LLM call, the plugin can prefetch relevant memories based on the user's message and inject them as context. This happens in the background — the results are cached and returned on the next `prefetch()` call.

## Database

- **Location:** `$HERMES_HOME/lancedb/`
- **Format:** Lance (Apache Arrow columnar)
- **Backup:** Copy the `lancedb/` directory
- **Schema version:** 1 (tracked in `schema_version` column)

## Development

### Project structure

```
.
├── hermes_lancedb_memory/
│   ├── __init__.py   # MemoryProvider implementation + register()
│   ├── plugin.yaml   # Plugin manifest
│   ├── embeddings.py # OpenAI-compatible embedding client
│   ├── store.py      # LanceDB connection, schema, CRUD, search
│   ├── schemas.py    # Tool schemas for the LLM
│   └── cli.py        # hermes lancedb CLI commands
├── pyproject.toml
├── README.md
└── LICENSE
```

### Testing

```bash
# Verify the provider is discoverable
hermes memory setup

# Show memory DB status
hermes lancedb status

# Test recall
hermes lancedb search "test query"
```

## License

MIT
