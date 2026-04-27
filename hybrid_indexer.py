
"""
==================
Three-tier codebase graph extractor.

Tier 1 — tree-sitter   : full AST walk, definitions + calls + imports
Tier 2 — ctags         : ctags --output-format=json run ONCE on whole path
Tier 3 — 200-line chunks: filename as root, chunks as subnodes

Works on a single file OR an entire directory.
JSON schema is IDENTICAL across all three tiers.
Zero hardcoded language/type maps beyond the 7-entry Pygments alias patch.
"""

import json
import hashlib
import subprocess
import concurrent.futures
from collections import defaultdict
from pathlib import Path
from typing import Optional

from pygments.lexers import guess_lexer_for_filename
from pygments.util import ClassNotFound
from tree_sitter_languages import get_parser   # swap import here if you change packages

# ─────────────────────────────────────────────────────────────────────────────
# The ONLY hardcoded thing: 7-entry alias patch for known Pygments ↔ tree-sitter
# name mismatches.  Everything else is driven by the grammar / ctags output.
# ─────────────────────────────────────────────────────────────────────────────
_ALIAS_PATCH: dict[str, str] = {
    "docker":      "dockerfile",
    "cobolfree":   "cobol",
    "c++":         "cpp",
    "objective-c": "objc",
    "vue.js":      "vue",
    "ts":          "typescript",
    "js":          "javascript",
}

CHUNK_SIZE = 200   # lines per chunk node in tier 3

# Node types that represent structural definitions worth indexing.
# Dynamic: matched as substrings against the raw grammar type string.
# No language-specific entries — these patterns appear across all grammars.
_STRUCTURAL_HINTS = (
    "definition", "declaration", "class", "function",
    "method", "struct", "enum", "module", "interface",
    "impl", "trait", "namespace", "object", "constructor",
)

def _is_structural(node_type: str) -> bool:
    t = node_type.lower()
    return any(h in t for h in _STRUCTURAL_HINTS)


# ─────────────────────────────────────────────────────────────────────────────
# Schema helpers — every node/edge produced anywhere must go through these
# ─────────────────────────────────────────────────────────────────────────────

def _sha(file_path: str, kind: str, name: str, line: int) -> str:
    return hashlib.sha1(
        f"{file_path}::{kind}::{name}::{line}".encode()
    ).hexdigest()[:16]


def _node(*, id, kind, type, name, start_line, end_line, file, source, **extra) -> dict:
    base = {
        "id": id, "kind": kind, "type": type, "name": name,
        "start_line": start_line, "end_line": end_line,
        "file": file, "source": source,
    }
    base.update(extra)
    return base


def _edge(from_id: str, to_id: str, relation: str, **extra) -> dict:
    e = {"from": from_id, "to": to_id, "relation": relation}
    e.update(extra)
    return e


# ─────────────────────────────────────────────────────────────────────────────
# Binary-file guard — no hardcoded extension lists
# ─────────────────────────────────────────────────────────────────────────────

def _is_binary(path: Path) -> bool:
    try:
        return b"\x00" in path.read_bytes()[:8192]
    except OSError:
        return True


# ─────────────────────────────────────────────────────────────────────────────
# TIER 1 — tree-sitter
# ─────────────────────────────────────────────────────────────────────────────

def _detect_language(file_path: str, source: str) -> Optional[str]:
    try:
        lexer = guess_lexer_for_filename(file_path, source)
    except ClassNotFound:
        return None
    for alias in lexer.aliases:
        ts_alias = _ALIAS_PATCH.get(alias, alias)
        try:
            get_parser(ts_alias)          # cheap probe; throws if unsupported
            return ts_alias
        except Exception:
            continue
    return None


def _ts_name(node) -> Optional[str]:
    name_node = node.child_by_field_name("name")
    if name_node and name_node.text:
        return name_node.text.decode("utf-8", errors="replace").strip()
    for child in node.children:
        if child.is_named and child.type in (
            "identifier", "type_identifier", "name", "symbol"
        ):
            return child.text.decode("utf-8", errors="replace").strip()
    return None


def _walk_defs(ts_node, file_id, fp, nodes, edges, parent_id, depth=0):
    if depth > 4:   # 4 covers file→class→method→nested class; locals live deeper
        return
    for child in ts_node.children:
        if not child.is_named:
            continue
        cur = parent_id
        # Only create a node for structurally meaningful types.
        # Still recurse into non-structural nodes so nested defs aren't missed.
        if _is_structural(child.type):
            name = _ts_name(child)
            if name:
                sl  = child.start_point[0] + 1
                el  = child.end_point[0] + 1
                nid = _sha(fp, child.type, name, sl)
                nodes.append(_node(
                    id=nid, kind="definition", type=child.type,
                    name=name, start_line=sl, end_line=el,
                    file=file_id, source="treesitter",
                ))
                edges.append(_edge(parent_id, nid, "contains"))
                cur = nid
        _walk_defs(child, file_id, fp, nodes, edges, cur, depth + 1)


def _walk_calls(ts_node, file_id, fp, edges, name_idx, scope_id, depth=0):
    """
    scope_id: the node-id of the definition we are currently inside.
    Starts as file_id and updates whenever we descend into a known definition.
    This is what was missing — without it both from/to were the callee (self-loop).
    """
    if depth > 50:
        return

    # If this node is a definition we already indexed, it becomes the new scope
    current_scope = scope_id
    if _is_structural(ts_node.type):
        name = _ts_name(ts_node)
        if name and name in name_idx:
            current_scope = name_idx[name]

    t = ts_node.type.lower()
    if "call" in t and "back" not in t:
        callee_node = (
            ts_node.child_by_field_name("function")
            or ts_node.child_by_field_name("name")
            or next((c for c in ts_node.children if c.is_named), None)
        )
        if callee_node:
            raw    = callee_node.text.decode("utf-8", errors="replace").strip()
            callee = raw.split(".")[-1]
            callee_id = name_idx.get(callee)
            # Skip if callee unknown or if it would be a self-loop
            if callee_id and callee_id != current_scope:
                edges.append(_edge(
                    current_scope, callee_id, "calls",
                    callee=callee,
                    call_line=ts_node.start_point[0] + 1,
                    caller_file=file_id,
                ))

    for child in ts_node.children:
        _walk_calls(child, file_id, fp, edges, name_idx, current_scope, depth + 1)


def _walk_imports(ts_node, file_id, fp, nodes, edges, depth=0):
    if depth > 10:
        return
    t = ts_node.type.lower()
    if any(k in t for k in ("import", "use_declaration", "require", "include")):
        raw = ts_node.text.decode("utf-8", errors="replace").strip()
        m   = (
            ts_node.child_by_field_name("name")
            or ts_node.child_by_field_name("module")
            or ts_node.child_by_field_name("path")
            or ts_node.child_by_field_name("source")
        )
        mod_name = m.text.decode("utf-8", errors="replace").strip() if m else raw
        nid      = _sha(fp, "import", mod_name, ts_node.start_point[0] + 1)
        nodes.append(_node(
            id=nid, kind="import", type=ts_node.type,
            name=mod_name,
            start_line=ts_node.start_point[0] + 1,
            end_line=ts_node.end_point[0] + 1,
            file=file_id, source="treesitter",
            raw=raw[:200],
        ))
        edges.append(_edge(file_id, nid, "imports"))
    for child in ts_node.children:
        _walk_imports(child, file_id, fp, nodes, edges, depth + 1)


def _tier1(fp: str, source: str, file_id: str) -> Optional[tuple]:
    """Returns (nodes, edges, language) or None."""
    language = _detect_language(fp, source)
    if not language:
        return None
    try:
        tree = get_parser(language).parse(source.encode("utf-8"))
    except Exception:
        return None
    nodes, edges = [], []
    root = tree.root_node
    _walk_defs(root, file_id, fp, nodes, edges, file_id)
    name_idx = {n["name"]: n["id"] for n in nodes if n["kind"] == "definition"}
    _walk_calls(root, file_id, fp, edges, name_idx, scope_id=file_id)
    _walk_imports(root, file_id, fp, nodes, edges)
    return nodes, edges, language


# ─────────────────────────────────────────────────────────────────────────────
# TIER 2 — ctags
# Runs ONCE on the whole path (dir or file).  Per-file work just filters.
# ─────────────────────────────────────────────────────────────────────────────

def _run_ctags(path: str) -> dict:
    """
    Single subprocess call for the whole path.
    Returns {absolute_file_path: [tag_dict, ...]}
    """
    try:
        proc = subprocess.run(
            ["ctags", "--output-format=json", "--fields=+nKz", "-R", path],
            capture_output=True, text=True, timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return {}

    root     = Path(path).resolve()
    by_file  = defaultdict(list)

    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            tag = json.loads(line)
        except json.JSONDecodeError:
            continue
        if tag.get("_type") != "tag":
            continue
        raw_p   = tag.get("path", "")
        abs_p   = str(
            (root / raw_p).resolve()
            if not Path(raw_p).is_absolute()
            else Path(raw_p).resolve()
        )
        by_file[abs_p].append(tag)

    return dict(by_file)


def _tier2(fp: str, file_id: str, tags: list) -> tuple:
    nodes, edges = [], []
    scope_idx: dict[str, str] = {}

    for tag in tags:
        name  = tag.get("name", "")
        kind  = tag.get("kind", "unknown")
        line  = int(tag.get("line", 0))
        scope = tag.get("scope", "")

        nid = _sha(fp, kind, name, line)
        nodes.append(_node(
            id=nid, kind="definition", type=kind,
            name=name, start_line=line, end_line=line,
            file=file_id, source="ctags",
            scope=scope,
        ))
        scope_idx[name] = nid
        parent = scope_idx.get(scope, file_id)
        edges.append(_edge(parent, nid, "contains"))

    return nodes, edges


# ─────────────────────────────────────────────────────────────────────────────
# TIER 3 — 200-line chunks
# ─────────────────────────────────────────────────────────────────────────────

def _tier3(fp: str, file_id: str, source: str) -> tuple:
    nodes, edges = [], []
    lines = source.splitlines()
    for i in range(0, max(len(lines), 1), CHUNK_SIZE):
        sl   = i + 1
        el   = min(i + CHUNK_SIZE, len(lines))
        name = f"chunk_{sl}_{el}"
        nid  = _sha(fp, "chunk", name, sl)
        nodes.append(_node(
            id=nid, kind="chunk", type="chunk",
            name=name, start_line=sl, end_line=el,
            file=file_id, source="chunks",
        ))
        edges.append(_edge(file_id, nid, "contains"))
    return nodes, edges


# ─────────────────────────────────────────────────────────────────────────────
# Per-file orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def _process_file(path: Path, ctags_by_file: dict) -> tuple:
    """Returns (file_node, child_nodes, edges)."""
    fp     = str(path.resolve())
    source = path.read_text(errors="replace")
    lines  = source.count("\n") + 1

    file_id   = _sha(fp, "file", path.name, 0)
    file_node = _node(
        id=file_id, kind="file", type="file",
        name=path.name, start_line=1, end_line=lines,
        file=file_id, source="treesitter",   # overwritten below
        path=fp, language=None,
    )

    # Tier 1
    r = _tier1(fp, source, file_id)
    if r:
        child_nodes, edges, language = r
        file_node["language"] = language
        file_node["source"]   = "treesitter"
        return file_node, child_nodes, edges

    # Tier 2
    tags = ctags_by_file.get(fp, [])
    if tags:
        child_nodes, edges = _tier2(fp, file_id, tags)
        file_node["source"] = "ctags"
        return file_node, child_nodes, edges

    # Tier 3
    child_nodes, edges = _tier3(fp, file_id, source)
    file_node["source"] = "chunks"
    return file_node, child_nodes, edges


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def extract_graph(path: str, max_workers: int = 8) -> dict:
    """
    Parse a file or entire directory. Returns::

        {
          "path":  "<root>",
          "nodes": [ {id, kind, type, name, start_line, end_line, file, source, ...} ],
          "edges": [ {from, to, relation, ...} ],
          "stats": { "files": N, "nodes": N, "edges": N,
                     "by_source": {"treesitter": N, "ctags": N, "chunks": N} }
        }

    Schema is IDENTICAL regardless of which tier handled each file.
    """
    root = Path(path).resolve()

    if root.is_file():
        files = [root] if not _is_binary(root) else []
    else:
        files = [
            f for f in root.rglob("*")
            if f.is_file()
            and not _is_binary(f)
            and not any(part.startswith(".") for part in f.parts)
        ]

    empty_stats = {"files": 0, "nodes": 0, "edges": 0,
                   "by_source": {"treesitter": 0, "ctags": 0, "chunks": 0}}
    if not files:
        return {"path": str(root), "nodes": [], "edges": [], "stats": empty_stats}

    # Repository root node
    repo_id   = _sha(str(root), "repository", root.name, 0)
    repo_node = _node(
        id=repo_id, kind="repository", type="repository",
        name=root.name, start_line=0, end_line=0,
        file=repo_id, source="treesitter",
        path=str(root),
    )
    all_nodes: list = [repo_node]
    all_edges: list = []

    # ctags: ONE subprocess call for the whole path
    ctags_by_file = _run_ctags(str(root))

    # Process files in parallel
    def _task(f: Path):
        try:
            return _process_file(f, ctags_by_file)
        except Exception as exc:
            fid = _sha(str(f), "file", f.name, 0)
            fn  = _node(
                id=fid, kind="file", type="file",
                name=f.name, start_line=1, end_line=0,
                file=fid, source="chunks",
                path=str(f), language=None, error=str(exc),
            )
            return fn, [], []

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_task, files))

    by_source: dict[str, int] = {"treesitter": 0, "ctags": 0, "chunks": 0}

    for file_node, child_nodes, edges in results:
        all_nodes.append(file_node)
        all_nodes.extend(child_nodes)
        all_edges.extend(edges)
        all_edges.append(_edge(repo_id, file_node["id"], "contains"))
        src = file_node["source"]
        by_source[src] = by_source.get(src, 0) + 1

    return {
        "path":  str(root),
        "nodes": all_nodes,
        "edges": all_edges,
        "stats": {
            "files":     len(files),
            "nodes":     len(all_nodes),
            "edges":     len(all_edges),
            "by_source": by_source,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import time
    start_time = time.time()

    if len(sys.argv) < 2:
        print("Usage: python graph_extractor.py <file_or_directory> [max_workers]")
        sys.exit(1)

    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    graph   = extract_graph(sys.argv[1], max_workers=workers)

    # Stats → stderr so stdout stays clean JSON for piping
    print(json.dumps(graph["stats"], indent=2), file=sys.stderr)
    print(json.dumps(graph, indent=2))
    print(f"\nExtraction completed in {time.time() - start_time:.2f}s", file=sys.stderr)