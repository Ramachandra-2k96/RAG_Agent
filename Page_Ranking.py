"""
pagerank.py
===========
Weighted PageRank for the codebase graph produced by graph_extractor.py.
Uses NetworkX's proven PageRank implementation internally.

Edge weights reflect documentation importance:
  calls    3.0   called-by-many = core logic, document first
  imports  2.0   imported-by-many = critical shared header/module
  contains 0.5   structural parent-child, weak importance signal

Output: same graph JSON with two extra fields on every node:
  "pagerank"            raw score
  "pagerank_percentile" 0-100, how this node ranks across the whole graph

Usage:
    pip install networkx

    python pagerank.py graph.json
    python pagerank.py graph.json --out ranked.json --top 50
    python pagerank.py graph.json --damping 0.90 --iterations 200
"""

import json
import sys
import argparse
import time
from pathlib import Path

import networkx as nx


# ─────────────────────────────────────────────────────────────────────────────
# Edge weight table — only place you tune importance signals
# ─────────────────────────────────────────────────────────────────────────────
_EDGE_WEIGHTS: dict[str, float] = {
    "calls":    3.0,
    "imports":  2.0,
    "contains": 0.5,
}
_DEFAULT_WEIGHT = 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Build NetworkX graph from your JSON schema
# ─────────────────────────────────────────────────────────────────────────────

def build_nx_graph(graph: dict) -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()

    for node in graph["nodes"]:
        G.add_node(node["id"], **node)

    for edge in graph["edges"]:
        src = edge["from"]
        tgt = edge["to"]
        if src == tgt:          # skip self-loops
            continue
        w = _EDGE_WEIGHTS.get(edge["relation"], _DEFAULT_WEIGHT)
        G.add_edge(src, tgt, weight=w, relation=edge["relation"])

    return G


# ─────────────────────────────────────────────────────────────────────────────
# PageRank + percentile annotation
# ─────────────────────────────────────────────────────────────────────────────

def run_pagerank(
    G:          nx.DiGraph,
    damping:    float = 0.85,
    iterations: int   = 100,
    tol:        float = 1.0e-6,
) -> dict[str, float]:
    """
    NetworkX pagerank with edge weights.
    weight='weight' tells NetworkX to use our per-edge float.
    """
    return nx.pagerank(
        G,
        alpha=damping,
        max_iter=iterations,
        tol=tol,
        weight="weight",        # use our relation-based weights
    )


def _percentile(scores: dict[str, float]) -> dict[str, float]:
    """Map raw scores → 0-100 percentile rank."""
    sorted_ids = sorted(scores, key=scores.__getitem__)
    n = len(sorted_ids)
    return {
        nid: round(rank / (n - 1) * 100, 2) if n > 1 else 100.0
        for rank, nid in enumerate(sorted_ids)
    }


# ─────────────────────────────────────────────────────────────────────────────
# Annotate original graph JSON and return enriched copy
# ─────────────────────────────────────────────────────────────────────────────

def annotate(graph: dict, scores: dict[str, float], percentiles: dict[str, float]) -> dict:
    node_map = {n["id"]: n for n in graph["nodes"]}

    for nid, score in scores.items():
        if nid in node_map:
            node_map[nid]["pagerank"]            = score
            node_map[nid]["pagerank_percentile"] = percentiles[nid]

    graph["nodes"] = list(node_map.values())
    return graph


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    start_time = time.time()
    parser = argparse.ArgumentParser(description="PageRank for codebase graph JSON")
    parser.add_argument("input",                          help="graph.json from graph_extractor.py")
    parser.add_argument("--out",        default=None,     help="output path (default: <input>_ranked.json)")
    parser.add_argument("--top",        type=int, default=20,   help="top N nodes to print to stderr")
    parser.add_argument("--damping",    type=float, default=0.85)
    parser.add_argument("--iterations", type=int,   default=100)
    parser.add_argument("--tol",        type=float, default=1e-6)
    args = parser.parse_args()

    # Load
    print("Loading graph...", file=sys.stderr)
    graph = json.loads(Path(args.input).read_text())
    print(f"  {len(graph['nodes'])} nodes, {len(graph['edges'])} edges", file=sys.stderr)

    # Build
    print("Building NetworkX graph...", file=sys.stderr)
    G = build_nx_graph(graph)
    print(f"  {G.number_of_nodes()} nx-nodes, {G.number_of_edges()} nx-edges", file=sys.stderr)

    # PageRank
    print(f"Running PageRank (damping={args.damping}, max_iter={args.iterations})...", file=sys.stderr)
    try:
        scores = run_pagerank(G, args.damping, args.iterations, args.tol)
    except nx.PowerIterationFailedConvergence as e:
        print(f"WARNING: {e} — using partial result", file=sys.stderr)
        scores = e.args[1] if len(e.args) > 1 else {}

    percentiles = _percentile(scores)

    # Top N to stderr
    top_n = sorted(scores, key=scores.__getitem__, reverse=True)[: args.top]
    print(f"\nTop {args.top} nodes by PageRank:", file=sys.stderr)
    print(f"  {'score':>12}  {'pct':>6}  {'kind':<12}  {'type':<30}  name", file=sys.stderr)
    print(f"  {'-'*12}  {'-'*6}  {'-'*12}  {'-'*30}  ----", file=sys.stderr)
    node_map = {n["id"]: n for n in graph["nodes"]}
    for nid in top_n:
        n    = node_map.get(nid, {})
        kind = n.get("kind", "?")
        typ  = n.get("type", "?")[:30]
        name = n.get("name", "?")
        pct  = percentiles[nid]
        print(f"  {scores[nid]:>12.8f}  {pct:>6.1f}  {kind:<12}  {typ:<30}  {name}", file=sys.stderr)

    # Annotate and write
    graph = annotate(graph, scores, percentiles)

    out_path = args.out or Path(args.input).stem + "_ranked.json"
    Path(out_path).write_text(json.dumps(graph, indent=2))
    print(f"\nWrote ranked graph → {out_path} (Took {time.time() - start_time:.2f}s)", file=sys.stderr)


if __name__ == "__main__":
    main()