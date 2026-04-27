# Codebase Graph Extraction and Indexing Pipeline

This repository hosts a robust, three-stage pipeline designed to parse source code repositories, compute structural importance using graph algorithms (PageRank), and ingest the structured result into a Neo4j database. This serves as the foundational knowledge graph for advanced Retrieval-Augmented Generation (RAG) agents.

## System Architecture

The following diagram illustrates the end-to-end data flow across the three core modules.

```mermaid
graph TD
    A[Source Code Repository] -->|Parsed by| B(hybrid_indexer.py)
    B -->|Generates| C{Raw Graph <br/> JSON}
    C -->|Processed by| D(Page_Ranking.py)
    D -->|Annotates with <br/> PageRank Scores| E{Ranked Graph <br/> JSON}
    E -->|Ingested by| F(Neo4J_DB.py)
    F -->|UNWIND Batch Insert| G[(Neo4j Graph Database)]

    classDef script fill:#f9f,stroke:#333,stroke-width:2px,color:#000;
    classDef data fill:#bbf,stroke:#333,stroke-width:2px,color:#000;
    classDef db fill:#fbb,stroke:#333,stroke-width:2px,color:#000;

    class B,D,F script;
    class C,E data;
    class G db;
```

---

## 1. Codebase Indexing (`hybrid_indexer.py`)

The extraction engine normalizes any codebase into a single, unified JSON graph structure. It uses a cascading extraction strategy to ensure maximum coverage across different languages and file types without relying on hardcoded mappings.

### Three-Tier Extraction Strategy

1. **Tier 1: Tree-sitter (AST Walk):** 
   - Performs a full Abstract Syntax Tree (AST) walk.
   - Accurately captures structural `definitions` (classes, interfaces, methods).
   - Resolves function/method `calls` and structured `imports` to form complex graph edges.
2. **Tier 2: Universal Ctags:** 
   - Acts as a fallback for languages not natively supported by the localized tree-sitter bindings.
   - Extracts top-level definitions to ensure repository-wide visibility.
3. **Tier 3: Chunking (Fallback):** 
   - Safely splits unstructured or plain-text files into 200-line chunks.
   - Links these chunks structurally back to the original file to ensure no textual context is lost during semantic searches.

```mermaid
flowchart LR
    File[Source File] --> Check{Has AST Support?}
    Check -->|Yes| TS[Tree-sitter Parsing]
    Check -->|No| CT[Ctags Parsing]
    TS --> Extract[Extract Nodes & Edges]
    CT --> Extract
    Extract --> JSON>Export to JSON]
```

---

## 2. Graph Processing and Ranking (`Page_Ranking.py`)

Once the graph is extracted, `Page_Ranking.py` identifies the "core logic" and most important artifacts of the codebase using NetworkX's weighted PageRank implementation. This provides critical context to the RAG agent about which files are utilities versus core domain logic.

### Edge Weighting Heuristics
It evaluates structural connections using specific weights to map "importance":

| Relation | Weight | Architectural Meaning |
|:---|:---:|:---|
| **`calls`** | `3.0` | Strongly signifies highly requested core logic. If many functions call `A()`, `A()` is heavily weighted as important. |
| **`imports`** | `2.0` | Signifies shared, critical headers, utilities, or generic modules. |
| **`contains`** | `0.5` | A weak/structural signal demonstrating a strict parent-child hierarchy. |

### Output Mechanics
The script modifies the original JSON in place (or exports a new one), appending two crucial fields to every node:
- `pagerank`: The raw PageRank centrality score.
- `pagerank_percentile`: A normalized `0-100` score ranking the node's relative importance across the entire graph.

---

## 3. Database Ingestion (`Neo4J_DB.py`)

The final phase involves pushing the page-ranked graph JSON into Neo4j. It translates the abstract JSON structures into optimized graph database labels and relationships, ready for vector retrieval and graph traversals.

### Knowledge Graph Schema

Below is the Entity-Relationship mapping generated within Neo4j:

```mermaid
erDiagram
    Repository ||--o{ File : contains
    File ||--o{ Definition : contains
    File ||--o{ Chunk : contains
    File ||--o{ Import : contains

    Definition }o--o{ Definition : calls
    File }o--o{ Import : imports

    Definition {
        string name
        float pagerank_percentile
        int start_line
        int end_line
    }
```

### Ingestion Optimizations
- **Idempotency:** Prior to ingestion, constraints (Unique IDs) and indexes (`name`, `path`) are heavily enforced to ensure O(log n) lookups.
- **Batch Processing (`UNWIND`):** Nodes and edges are batched (default size ~1000) and executed using Cypher's `UNWIND`. This bypasses the infamous N+1 query problem, exponentially increasing ingestion limits and speed.
- **Neo4j Node Labels:** `:Repository`, `:File`, `:Definition`, `:Import`, `:Chunk`
- **Neo4j Edge Types:** `CONTAINS`, `CALLS`, `IMPORTS`

### Usage Console Commands

To run the ingestion on your local Neo4j instance:

```bash
# Push graph structure to the database
python Neo4J_DB.py stats_ranked.json --uri bolt://localhost:7687

# Wipe the database before a fresh ingestion
python Neo4J_DB.py stats_ranked.json --uri bolt://localhost:7687 --wipe
```
