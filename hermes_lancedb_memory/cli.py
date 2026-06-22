"""CLI commands for the LanceDB memory plugin.

Registered via the convention-based discovery system:
  hermes lancedb status   — show memory database status
  hermes lancedb search  — search memories from the CLI
  hermes lancedb optimize — compact the database
  hermes lancedb stats    — detailed statistics
"""

from __future__ import annotations

import json
import sys


def lancedb_command(args):
    """Handler dispatched by argparse."""
    sub = getattr(args, "lancedb_subcommand", None)

    if sub == "status":
        _cmd_status(args)
    elif sub == "search":
        _cmd_search(args)
    elif sub == "optimize":
        _cmd_optimize(args)
    elif sub == "stats":
        _cmd_stats(args)
    else:
        print("Usage: hermes lancedb <status|search|optimize|stats>")
        print()
        print("Commands:")
        print("  status    Show memory database status")
        print("  search    Search memories (semantic)")
        print("  optimize  Compact the database and rebuild indexes")
        print("  stats     Detailed statistics")
        sys.exit(1)


def _get_store():
    """Initialize and return the LanceDB store."""
    from hermes_constants import get_hermes_home
    from .embeddings import Embedder
    from .store import LanceDBStore

    hermes_home = str(get_hermes_home())
    embedder = Embedder(hermes_home)
    store = LanceDBStore(hermes_home, embedder)
    store.open()
    return store


def _cmd_status(args):
    """Show memory database status."""
    try:
        store = _get_store()
        stats = store.stats()
        print("LanceDB Memory Status")
        print("=" * 40)
        print(f"  Database:    {stats['path']}")
        print(f"  Table:       {stats['table']}")
        print(f"  Memories:   {stats['count']}")
        print(f"  Embeddings:  {stats['embedding_model']} ({stats.get('embedding_dim', '?')}d)")
        store.close()
    except ImportError:
        print("LanceDB is not installed. Run: pip install lancedb")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def _cmd_search(args):
    """Search memories from the CLI."""
    query = getattr(args, "query", None)
    if not query:
        print("Error: --query is required")
        sys.exit(1)

    mode = getattr(args, "mode", "hybrid")
    limit = getattr(args, "limit", 10)

    try:
        store = _get_store()
        results = store.search(query, mode=mode, limit=limit)

        if not results:
            print("No results found.")
            return

        print(f"Found {len(results)} results (mode={mode}):")
        print("=" * 60)
        for i, r in enumerate(results, 1):
            role = r.get("role", "")
            session = r.get("session_id", "")
            content = r.get("content", "")
            score = r.get("score", "")

            # Truncate long content for terminal display
            if len(content) > 200:
                content = content[:197] + "..."

            print(f"\n[{i}] score={score} role={role} session={session}")
            print(f"    {content}")

        store.close()
    except ImportError:
        print("LanceDB is not installed. Run: pip install lancedb")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def _cmd_optimize(args):
    """Compact the database."""
    try:
        store = _get_store()
        print("Optimizing LanceDB table...")
        store.optimize()
        print("Done.")
        store.close()
    except ImportError:
        print("LanceDB is not installed. Run: pip install lancedb")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def _cmd_stats(args):
    """Show detailed statistics."""
    try:
        store = _get_store()
        stats = store.stats()
        print(json.dumps(stats, indent=2, default=str))
        store.close()
    except ImportError:
        print("LanceDB is not installed. Run: pip install lancedb")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


def register_cli(subparser) -> None:
    """Build the `hermes lancedb` argparse tree.

    Called by discover_plugin_cli_commands() at argparse setup time.
    """
    subs = subparser.add_subparsers(dest="lancedb_subcommand")

    p_status = subs.add_parser("status", help="Show memory database status")

    p_search = subs.add_parser("search", help="Search memories")
    p_search.add_argument("query", help="Search query")
    p_search.add_argument("--mode", default="hybrid", choices=["hybrid", "vector", "fts"])
    p_search.add_argument("--limit", type=int, default=10)

    p_optimize = subs.add_parser("optimize", help="Compact the database")

    p_stats = subs.add_parser("stats", help="Detailed statistics")

    subparser.set_defaults(func=lancedb_command)
