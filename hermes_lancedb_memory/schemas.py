"""Tool schemas — what the LLM sees."""

MEMORY_SEARCH_SCHEMA = {
    "name": "memory_search",
    "description": (
        "Semantic search over past conversations and stored memories. "
        "Finds relevant context from previous sessions using meaning, not just keywords.\n\n"
        "Use this when:\n"
        "- The user references something discussed before ('remember when...', 'last time we...')\n"
        "- You need context from past sessions to answer accurately\n"
        "- The user asks about preferences, decisions, or facts from earlier\n"
        "- You want to recall what was discussed about a topic\n\n"
        "Search modes:\n"
        "• hybrid (default) — combines semantic + keyword search, best for general queries\n"
        "• vector — pure semantic, finds conceptually similar content even without word overlap\n"
        "• fts — keyword/BM25 search, best for exact terms, names, or code identifiers\n\n"
        "Results include content, session_id, role, and relevance score."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "What to search for — a natural language query or keywords.",
            },
            "mode": {
                "type": "string",
                "enum": ["hybrid", "vector", "fts"],
                "description": "Search mode: hybrid (default), vector (semantic), or fts (keyword).",
            },
            "kind": {
                "type": "string",
                "enum": ["turn", "fact", "summary"],
                "description": "Filter by memory type. 'turn' = conversation messages, 'fact' = extracted facts, 'summary' = session summaries. Omit for all.",
            },
            "category": {
                "type": "string",
                "description": "Filter by category (e.g. 'user_pref', 'project', 'general'). Omit for all.",
            },
            "session_id": {
                "type": "string",
                "description": "Restrict search to a specific session. Omit to search all sessions.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum results to return (default: 10, max: 50).",
            },
        },
        "required": ["query"],
    },
}

MEMORY_STORE_SCHEMA = {
    "name": "memory_store",
    "description": (
        "Store a fact or note in semantic memory for future recall. "
        "Use this to persist important information the user expects you to remember "
        "across sessions — preferences, decisions, project context, key facts.\n\n"
        "This is different from the built-in memory tool (MEMORY.md) which is always "
        "injected into the prompt. Use memory_store for larger, searchable knowledge "
        "that doesn't need to be in every prompt but should be retrievable on demand."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {
                "type": "string",
                "description": "The fact or note to store. Be specific and self-contained.",
            },
            "kind": {
                "type": "string",
                "enum": ["fact", "summary"],
                "description": "Type of memory: 'fact' (default) for standalone facts, 'summary' for session summaries.",
            },
            "category": {
                "type": "string",
                "description": "Category for filtering (e.g. 'user_pref', 'project', 'general'). Default: 'general'.",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional tags for organization.",
            },
        },
        "required": ["content"],
    },
}

MEMORY_STATS_SCHEMA = {
    "name": "memory_stats",
    "description": (
        "Check the status of semantic memory — how many memories are stored, "
        "embedding model, database path. Use when the user asks about memory "
        "status or you want to verify the memory system is working."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}
