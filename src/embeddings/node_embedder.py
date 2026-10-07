"""Phase 4 pipeline: nodes.json -> input text -> CodeBERT -> embedding_store.

    nodes.json
        v
    load_nodes
        v
    build_node_text (per node)
        v
    CodeBERTEmbedder (batched)
        v
    embedding per node
        v
    EmbeddingStore.save

Does not read or write edges.json's structure and never mutates nodes.json -
it only reads them. Node processing order is nodes.json's own order, so the
node ID -> embedding row mapping is deterministic and reproducible.
"""
import json
import os

from src.embeddings.codebert import DEFAULT_MODEL_NAME, CodeBERTEmbedder
from src.embeddings.embedding_store import EmbeddingStore
from src.embeddings.text_builder import _FileCache, build_node_text, index_edges_by_target

DEFAULT_GRAPH_DIR = "data/graphs"
DEFAULT_STORE_DIR = "data/embeddings"
DEFAULT_BATCH_SIZE = 16


class NodeEmbedderError(Exception):
    """Raised for problems loading the graph or malformed node data."""


def load_nodes(graph_dir=DEFAULT_GRAPH_DIR):
    path = os.path.join(graph_dir, "nodes.json")
    if not os.path.exists(path):
        raise NodeEmbedderError(
            f"{path} not found. Run the Phase 1-3 pipeline first (python main.py <repo>)."
        )
    with open(path, "r") as f:
        nodes = json.load(f)

    for i, node in enumerate(nodes):
        for field in ("id", "type", "name"):
            if field not in node:
                raise NodeEmbedderError(f"Malformed node at index {i}: missing '{field}' field: {node}")

    ids = [n["id"] for n in nodes]
    if len(set(ids)) != len(ids):
        seen = set()
        dupes = {i for i in ids if i in seen or seen.add(i)}
        raise NodeEmbedderError(f"Duplicate node IDs in nodes.json: {sorted(dupes)}")

    return nodes


def load_edges(graph_dir=DEFAULT_GRAPH_DIR):
    path = os.path.join(graph_dir, "edges.json")
    if not os.path.exists(path):
        return []  # edges are only used for parent-class context; embedding can proceed without them
    with open(path, "r") as f:
        return json.load(f)


def generate_embeddings(
    graph_dir=DEFAULT_GRAPH_DIR,
    repo_root=".",
    embedder=None,
    batch_size=DEFAULT_BATCH_SIZE,
    progress=True,
    hf_token=None,
    log_fn=None,
):
    """Run the full Phase 4 pipeline and return (node_ids, matrix, stats).

    `embedder` can be injected (e.g. a fake/mock) for tests that shouldn't
    download the real CodeBERT model. `hf_token` (Sub-phase 5, Part C) is
    ignored when `embedder` is injected - it only affects the default,
    real `CodeBERTEmbedder()` this function builds when `embedder` is
    `None`.

    `log_fn` (Phase 15, follow-up to Sub-phase 5): optional
    `Callable[[str], None]`, the same hook `src.pipeline.nodes` and
    `src.api.jobs` use for a background job's progress log. When given,
    it receives (a) one line before the real CodeBERT model is loaded
    (that load - possibly a first-run download - is the longest silent
    stretch for `embedder="real"`, and happens BEFORE any batch runs, so
    per-batch progress alone wouldn't cover it) and (b) one line per
    embedded batch. `None` (the default - every existing caller) is a
    complete no-op, same contract as `build_nodes(log_fn=None)`; it is
    independent of the stdout `progress` flag, which is unchanged.
    """
    nodes = load_nodes(graph_dir)
    edges = load_edges(graph_dir)
    edges_by_target = index_edges_by_target(edges)
    file_cache = _FileCache()

    if log_fn and not embedder:
        log_fn("[embed] loading CodeBERT (downloads the model on first use - this can take a few minutes) ...")
    embedder = embedder or CodeBERTEmbedder(hf_token=hf_token)

    node_ids = []
    texts = []
    nodes_with_source = 0

    for node in nodes:
        text, had_source = build_node_text(node, edges_by_target, file_cache, repo_root=repo_root)
        node_ids.append(node["id"])
        texts.append(text)
        if had_source:
            nodes_with_source += 1

    all_vectors = []
    total = len(texts)
    if log_fn:
        log_fn(f"[embed] embedding {total} nodes in batches of {batch_size} ...")
    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        vectors = embedder.embed_batch(batch)
        all_vectors.append(vectors)
        done = min(start + batch_size, total)
        if progress:
            print(f"{done}/{total}")
        if log_fn:
            log_fn(f"[embed] {done}/{total} nodes")

    import numpy as np

    matrix = np.concatenate(all_vectors, axis=0) if all_vectors else np.empty((0, embedder.embedding_dim))

    stats = {
        "num_nodes": len(nodes),
        "embedding_dim": embedder.embedding_dim,
        "nodes_with_source": nodes_with_source,
        "nodes_without_source": len(nodes) - nodes_with_source,
    }
    return node_ids, matrix, stats


def run(graph_dir=DEFAULT_GRAPH_DIR, store_dir=DEFAULT_STORE_DIR, repo_root="."):
    print("Loading graph...")
    nodes = load_nodes(graph_dir)
    edges = load_edges(graph_dir)
    print(f"Nodes: {len(nodes)}")
    print(f"Edges: {len(edges)}")

    print(f"\nLoading {DEFAULT_MODEL_NAME}...")
    embedder = CodeBERTEmbedder()
    print(f"Device: {embedder.device}")

    print("\nGenerating embeddings...")
    node_ids, matrix, stats = generate_embeddings(graph_dir=graph_dir, repo_root=repo_root, embedder=embedder)

    print(f"\nEmbedding dimension: {stats['embedding_dim']}")

    print("\nSaving embeddings...")
    store = EmbeddingStore(store_dir)
    store.save(node_ids, matrix)
    print(f"Saved: {store.embeddings_path}")
    print(f"Saved: {store.index_path}")

    print("\nPhase 4 complete.")
    return node_ids, matrix, stats


if __name__ == "__main__":
    run()
