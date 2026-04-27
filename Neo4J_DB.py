"""
neo4j_ingest.py
===============
Pushes the ranked graph JSON (output of pagerank.py) into Neo4j.

Each graph node becomes a Neo4j node labelled by its `kind`:
  :Repository  :File  :Definition  :Import  :Chunk

Each graph edge becomes a Neo4j relationship:
  -[:CONTAINS]->  -[:CALLS]->  -[:IMPORTS]->

All metadata is stored as node properties.
Embeddings are NOT stored here — kept separate in vector DB.

Batched with UNWIND for performance — no N+1 queries.

Usage:
    pip install neo4j

    python neo4j_ingest.py stats_ranked.json
    python neo4j_ingest.py stats_ranked.json --uri bolt://localhost:7687
    python neo4j_ingest.py stats_ranked.json --batch-size 2000
    python neo4j_ingest.py stats_ranked.json --wipe          # clears DB first
"""

import json
import sys
import argparse
import time
from pathlib import Path
from math import ceil

from neo4j import GraphDatabase


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_URI      = "bolt://localhost:7687"
DEFAULT_USER     = "neo4j"
DEFAULT_PASSWORD = "password"
DEFAULT_BATCH    = 1000


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _batches(lst: list, size: int):
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


def _progress(current: int, total: int, label: str):
    pct  = current / total * 100 if total else 100
    done = int(pct / 2)
    bar  = "█" * done + "░" * (50 - done)
    print(f"\r  {label}: [{bar}] {pct:5.1f}%  {current}/{total}", end="", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Schema — constraints + indexes (idempotent, safe to re-run)
# ─────────────────────────────────────────────────────────────────────────────

def create_schema(session):
    """
    One constraint per label on `id` — ensures uniqueness and creates an
    implicit index that MERGE uses for O(log n) lookups.
    """
    labels = ["Repository", "File", "Definition", "Import", "Chunk"]
    for label in labels:
        session.run(
            f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
            f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
        )
    # Generic Node constraint for fast label-less edge lookups
    session.run(
        "CREATE CONSTRAINT node_id IF NOT EXISTS "
        "FOR (n:Node) REQUIRE n.id IS UNIQUE"
    )
    # Extra index on name — used heavily in doc queries
    session.run(
        "CREATE INDEX def_name IF NOT EXISTS "
        "FOR (n:Definition) ON (n.name)"
    )
    session.run(
        "CREATE INDEX file_path IF NOT EXISTS "
        "FOR (n:File) ON (n.path)"
    )
    print("  Schema ready (constraints + indexes)", file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Node ingestion
# ─────────────────────────────────────────────────────────────────────────────

# Map graph `kind` → Neo4j label
_KIND_TO_LABEL = {
    "repository": "Repository",
    "file":       "File",
    "definition": "Definition",
    "import":     "Import",
    "chunk":      "Chunk",
}

# Properties to store on every node (all safe scalar types)
_NODE_PROPS = (
    "id", "kind", "type", "name",
    "start_line", "end_line", "file", "source",
    "path", "language", "scope", "raw",
    "pagerank", "pagerank_percentile", "error",
)


def _clean_node(node: dict) -> dict:
    """Return only storable scalar properties — drop None values."""
    return {
        k: v for k, v in node.items()
        if k in _NODE_PROPS and v is not None
    }


def ingest_nodes(session, nodes: list, batch_size: int):
    # Group by label so each UNWIND batch uses the same label
    by_label: dict[str, list] = {}
    for node in nodes:
        label = _KIND_TO_LABEL.get(node.get("kind", ""), "Definition")
        by_label.setdefault(label, []).append(_clean_node(node))

    total_batches = sum(ceil(len(v) / batch_size) for v in by_label.values())
    done = 0

    for label, label_nodes in by_label.items():
        for batch in _batches(label_nodes, batch_size):
            session.run(
                f"""
                UNWIND $rows AS row
                MERGE (n:{label}:Node {{id: row.id}})
                SET n += row
                """,
                rows=batch,
            )
            done += 1
            _progress(done, total_batches, "Nodes")

    print(f"\r  Nodes: {len(nodes)} ingested{' ' * 30}", file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Edge ingestion
# ─────────────────────────────────────────────────────────────────────────────

# Map relation string → Cypher relationship type
_REL_TYPES = {
    "contains": "CONTAINS",
    "calls":    "CALLS",
    "imports":  "IMPORTS",
}


def ingest_edges(session, edges: list, batch_size: int):
    # Group by relation type — each needs its own Cypher template
    by_rel: dict[str, list] = {}
    for edge in edges:
        rel = _REL_TYPES.get(edge.get("relation", ""), "RELATES_TO")
        by_rel.setdefault(rel, []).append({
            "from_id":   edge["from"],
            "to_id":     edge["to"],
            # store any extra edge props (call_line, callee, etc.)
            **{
                k: v for k, v in edge.items()
                if k not in ("from", "to", "relation") and v is not None
            },
        })

    total_batches = sum(ceil(len(v) / batch_size) for v in by_rel.values())
    done = 0

    for rel_type, rel_edges in by_rel.items():
        for batch in _batches(rel_edges, batch_size):
            session.run(
                f"""
                UNWIND $rows AS row
                MATCH (a:Node {{id: row.from_id}})
                MATCH (b:Node {{id: row.to_id}})
                CREATE (a)-[r:{rel_type}]->(b)
                SET r += row
                """,
                rows=batch,
            )
            done += 1
            _progress(done, total_batches, "Edges")

    total_edges = sum(len(v) for v in by_rel.values())
    print(f"\r  Edges: {total_edges} ingested{' ' * 30}", file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Optional wipe
# ─────────────────────────────────────────────────────────────────────────────

def wipe_db(session):
    print("  Wiping existing graph...", file=sys.stderr)
    session.run("MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS")
    print("  Done.", file=sys.stderr)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    start_time = time.time()
    parser = argparse.ArgumentParser(description="Push ranked graph JSON into Neo4j")
    parser.add_argument("input",                              help="stats_ranked.json from pagerank.py")
    parser.add_argument("--uri",        default=DEFAULT_URI)
    parser.add_argument("--user",       default=DEFAULT_USER)
    parser.add_argument("--password",   default=DEFAULT_PASSWORD)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--wipe",       action="store_true",  help="delete all nodes/edges before ingesting")
    args = parser.parse_args()

    # Load JSON
    print(f"Loading {args.input}...", file=sys.stderr)
    graph = json.loads(Path(args.input).read_text())
    nodes = graph["nodes"]
    edges = graph["edges"]
    print(f"  {len(nodes)} nodes, {len(edges)} edges", file=sys.stderr)

    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))

    with driver.session() as session:
        if args.wipe:
            wipe_db(session)

        print("Creating schema...", file=sys.stderr)
        create_schema(session)

        print("Ingesting nodes...", file=sys.stderr)
        ingest_nodes(session, nodes, args.batch_size)

        print("Ingesting edges...", file=sys.stderr)
        ingest_edges(session, edges, args.batch_size)

    driver.close()

    print(f"\nDone. Open http://localhost:7474 to browse. (Took {time.time() - start_time:.2f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()