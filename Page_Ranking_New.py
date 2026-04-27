"""
ranker.py
=========
Composite documentation-priority scorer for the codebase graph
produced by graph_extractor.py.

WHY NOT PAGERANK / HITS / DEPTH ON THE FULL GRAPH:
  The full graph is dominated by `contains` edges (repo→file→definition)
  which form a pure tree. HITS degenerates on trees. Depth is uniform
  (every definition is exactly 2 hops from root). PageRank floats utilities.

THE RIGHT APPROACH — score on the CALL SUBGRAPH only:
  Extract only `calls` and `imports` edges between `definition` nodes.
  This is the actual dependency graph. Score only on this.

FOUR SIGNALS on the call subgraph:

  1. Betweenness Centrality  (weight 0.35)
     Nodes on the most shortest paths between other nodes.
     Bridges between subsystems score high.
     Utilities called by everyone but connecting nothing score low.
     → NetworkX approximate betweenness (k samples).

  2. In-degree ratio  (weight 0.30)
     in_degree / total_nodes — how widely depended upon.
     Normalised so scale doesn't matter.
     BUT penalised by signal 4 if out_degree is near zero (utilities).

  3. Out-degree ratio  (weight 0.20)
     out_degree / total_nodes — how much this node orchestrates.
     Nodes calling many things = coordinators = document first.

  4. Orchestrator ratio  (weight 0.15)
     out_degree / (in_degree + 1)
     Pure utilities: in=800, out=0  → score ≈ 0
     Orchestrators: in=10, out=40   → score high
     Entry points:  in=1,  out=50   → score very high

All signals min-max normalised to [0,1] before combining.
Only `definition` nodes are scored — file/repo/chunk nodes excluded.

Output fields added to every definition node:
  doc_priority        composite score 0.0–1.0
  doc_percentile      0–100 rank among all definitions
  score_betweenness   normalised betweenness on call subgraph
  score_indegree      normalised in-degree on call subgraph
  score_outdegree     normalised out-degree on call subgraph
  score_orchestrator  normalised out/in ratio

Usage:
    pip install networkx

    python ranker.py graph.json
    python ranker.py graph.json --out ranked.json --top 30
    python ranker.py graph.json --betweenness-samples 1000
    python ranker.py graph.json --w-betweenness 0.4 --w-indegree 0.25 --w-outdegree 0.20 --w-orchestrator 0.15
"""

import json
import sys
import argparse
from pathlib import Path

import networkx as nx


# ─────────────────────────────────────────────────────────────────────────────
# Relations that belong in the call subgraph
# ─────────────────────────────────────────────────────────────────────────────
_CALL_RELATIONS = {"calls", "imports"}


# ─────────────────────────────────────────────────────────────────────────────
# Build full graph + extract call subgraph of definitions only
# ─────────────────────────────────────────────────────────────────────────────

def build_graphs(graph: dict) -> tuple[nx.DiGraph, set[str]]:
    """
    Returns (call_subgraph, definition_node_ids).

    call_subgraph: DiGraph containing only definition nodes connected
                   by calls/imports edges. This is what we score on.
    """
    # Collect definition node ids
    def_ids = {
        n["id"] for n in graph["nodes"]
        if n.get("kind") == "definition"
    }

    # Build call subgraph
    G = nx.DiGraph()
    G.add_nodes_from(def_ids)

    for edge in graph["edges"]:
        if edge.get("relation") not in _CALL_RELATIONS:
            continue
        src = edge["from"]
        tgt = edge["to"]
        if src == tgt:
            continue
        # Only include edges where both endpoints are definitions
        if src in def_ids and tgt in def_ids:
            G.add_edge(src, tgt, relation=edge["relation"])

    return G, def_ids


# ─────────────────────────────────────────────────────────────────────────────
# Min-max normalisation
# ─────────────────────────────────────────────────────────────────────────────

def _minmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo  = min(scores.values())
    hi  = max(scores.values())
    rng = hi - lo
    if rng == 0:
        return {k: 0.0 for k in scores}
    return {k: (v - lo) / rng for k, v in scores.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Signal 1 — Betweenness Centrality on call subgraph
# ─────────────────────────────────────────────────────────────────────────────

def compute_betweenness(G: nx.DiGraph, k: int) -> dict[str, float]:
    n = G.number_of_nodes()
    actual_k = min(k, n)   # can't sample more pivots than nodes exist
    print(f"  Betweenness (k={actual_k} of {n} nodes)...", file=sys.stderr)
    scores = nx.betweenness_centrality(G, k=actual_k, normalized=True, weight=None)
    return _minmax(scores)


# ─────────────────────────────────────────────────────────────────────────────
# Signal 2 — In-degree (how widely depended upon)
# ─────────────────────────────────────────────────────────────────────────────

def compute_indegree(G: nx.DiGraph) -> dict[str, float]:
    print("  In-degree...", file=sys.stderr)
    raw = {nid: G.in_degree(nid) for nid in G.nodes()}
    return _minmax(raw)


# ─────────────────────────────────────────────────────────────────────────────
# Signal 3 — Out-degree (how much this node orchestrates)
# ─────────────────────────────────────────────────────────────────────────────

def compute_outdegree(G: nx.DiGraph) -> dict[str, float]:
    print("  Out-degree...", file=sys.stderr)
    raw = {nid: G.out_degree(nid) for nid in G.nodes()}
    return _minmax(raw)


# ─────────────────────────────────────────────────────────────────────────────
# Signal 4 — Orchestrator ratio out / (in + 1)
# ─────────────────────────────────────────────────────────────────────────────

def compute_orchestrator(G: nx.DiGraph) -> dict[str, float]:
    print("  Orchestrator ratio...", file=sys.stderr)
    raw = {
        nid: G.out_degree(nid) / (G.in_degree(nid) + 1)
        for nid in G.nodes()
    }
    return _minmax(raw)


# ─────────────────────────────────────────────────────────────────────────────
# Composite
# ─────────────────────────────────────────────────────────────────────────────

def composite(
    node_ids:      list[str],
    betweenness:   dict[str, float],
    indegree:      dict[str, float],
    outdegree:     dict[str, float],
    orchestrator:  dict[str, float],
    w_betweenness: float,
    w_indegree:    float,
    w_outdegree:   float,
    w_orchestrator: float,
) -> dict[str, float]:
    return {
        nid: (
            betweenness.get(nid, 0.0)  * w_betweenness
          + indegree.get(nid, 0.0)     * w_indegree
          + outdegree.get(nid, 0.0)    * w_outdegree
          + orchestrator.get(nid, 0.0) * w_orchestrator
        )
        for nid in node_ids
    }


# ─────────────────────────────────────────────────────────────────────────────
# Percentile
# ─────────────────────────────────────────────────────────────────────────────

def percentile(scores: dict[str, float]) -> dict[str, float]:
    sorted_ids = sorted(scores, key=scores.__getitem__)
    n = len(sorted_ids)
    return {
        nid: round(rank / (n - 1) * 100, 2) if n > 1 else 100.0
        for rank, nid in enumerate(sorted_ids)
    }


# ─────────────────────────────────────────────────────────────────────────────
# Annotate graph JSON — only definition nodes get scoring fields
# ─────────────────────────────────────────────────────────────────────────────

def annotate(
    graph:        dict,
    comp:         dict[str, float],
    pcts:         dict[str, float],
    betweenness:  dict[str, float],
    indegree:     dict[str, float],
    outdegree:    dict[str, float],
    orchestrator: dict[str, float],
) -> dict:
    node_map = {n["id"]: n for n in graph["nodes"]}
    for nid, score in comp.items():
        if nid not in node_map:
            continue
        node_map[nid]["doc_priority"]       = round(score, 8)
        node_map[nid]["doc_percentile"]     = pcts[nid]
        node_map[nid]["score_betweenness"]  = round(betweenness.get(nid, 0.0), 8)
        node_map[nid]["score_indegree"]     = round(indegree.get(nid, 0.0), 8)
        node_map[nid]["score_outdegree"]    = round(outdegree.get(nid, 0.0), 8)
        node_map[nid]["score_orchestrator"] = round(orchestrator.get(nid, 0.0), 8)
    graph["nodes"] = list(node_map.values())
    return graph


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Composite doc-priority scorer — runs on call subgraph of definitions only"
    )
    parser.add_argument("input",  help="graph.json from graph_extractor.py")
    parser.add_argument("--out",  default=None)
    parser.add_argument("--top",  type=int, default=20)
    parser.add_argument("--betweenness-samples", type=int, default=500)
    parser.add_argument("--w-betweenness",  type=float, default=0.35)
    parser.add_argument("--w-indegree",     type=float, default=0.30)
    parser.add_argument("--w-outdegree",    type=float, default=0.20)
    parser.add_argument("--w-orchestrator", type=float, default=0.15)
    args = parser.parse_args()

    total_w = args.w_betweenness + args.w_indegree + args.w_outdegree + args.w_orchestrator
    if abs(total_w - 1.0) > 1e-6:
        print(f"ERROR: weights must sum to 1.0 (got {total_w:.4f})", file=sys.stderr)
        sys.exit(1)

    print("Loading graph...", file=sys.stderr)
    graph = json.loads(Path(args.input).read_text())
    print(f"  {len(graph['nodes'])} nodes, {len(graph['edges'])} edges", file=sys.stderr)

    print("Building call subgraph (definitions + calls/imports only)...", file=sys.stderr)
    G, def_ids = build_graphs(graph)
    print(
        f"  {G.number_of_nodes()} definition nodes, "
        f"{G.number_of_edges()} call/import edges",
        file=sys.stderr,
    )

    if G.number_of_edges() == 0:
        print(
            "WARNING: call subgraph has zero edges.\n"
            "  This means no calls/imports edges were extracted between definitions.\n"
            "  Check that graph_extractor.py produced calls edges correctly.",
            file=sys.stderr,
        )

    print("Computing signals...", file=sys.stderr)
    s_betweenness  = compute_betweenness(G, k=args.betweenness_samples)
    s_indegree     = compute_indegree(G)
    s_outdegree    = compute_outdegree(G)
    s_orchestrator = compute_orchestrator(G)

    print("Computing composite doc_priority...", file=sys.stderr)
    node_ids = list(G.nodes())
    comp     = composite(
        node_ids,
        s_betweenness, s_indegree, s_outdegree, s_orchestrator,
        args.w_betweenness, args.w_indegree, args.w_outdegree, args.w_orchestrator,
    )
    pcts = percentile(comp)

    # Print top N with full signal breakdown
    node_map = {n["id"]: n for n in graph["nodes"]}
    top_n    = sorted(comp, key=comp.__getitem__, reverse=True)[: args.top]

    print(f"\nTop {args.top} nodes by doc_priority:", file=sys.stderr)
    print(
        f"  {'priority':>9}  {'pct':>5}  {'btwn':>7}  {'in':>7}  "
        f"{'out':>7}  {'orch':>7}  {'type':<25}  name",
        file=sys.stderr,
    )
    print(
        f"  {'-'*9}  {'-'*5}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*7}  {'-'*25}  ----",
        file=sys.stderr,
    )
    for nid in top_n:
        n = node_map.get(nid, {})
        print(
            f"  {comp[nid]:>9.6f}"
            f"  {pcts[nid]:>5.1f}"
            f"  {s_betweenness.get(nid,0):>7.4f}"
            f"  {s_indegree.get(nid,0):>7.4f}"
            f"  {s_outdegree.get(nid,0):>7.4f}"
            f"  {s_orchestrator.get(nid,0):>7.4f}"
            f"  {n.get('type','?')[:25]:<25}"
            f"  {n.get('name','?')}",
            file=sys.stderr,
        )

    graph    = annotate(graph, comp, pcts, s_betweenness, s_indegree, s_outdegree, s_orchestrator)
    out_path = args.out or (Path(args.input).stem + "_ranked.json")
    Path(out_path).write_text(json.dumps(graph, indent=2))
    print(f"\nWrote → {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()