"""Phase 11 pipeline: run Phases 1-8, unmodified, against the vendored
`tenacity` source instead of `sample_repo`.

Every step below is a thin, real_repo-scoped wrapper around existing
Phase 1-8 functions - no new ingestion/embedding/training logic exists
here, only new *paths* pointing away from sample_repo's `data/` root.
"""
import os

from src.embeddings.embedding_store import EmbeddingStore
from src.embeddings.node_embedder import generate_embeddings
from src.evaluation.hash_embedder import HashEmbedder
from src.gnn.graph_dataset import load_graph_dataset
from src.gnn.node_encoder import run as run_node_encoder
from src.graph.graph_builder import build_graph
from src.graph.graph_exporter import export_json
from src.training.simulated_data import generate_simulated_pairs
from src.training.trainer import build_default_trainer

# Only the actual library package is ingested, not tests/doc/releasenotes -
# see README.md, "Phase 11: Real Codebase Validation", for why: tenacity's
# own test suite is ~3400 LOC in essentially one file (tests/test_tenacity.py,
# 2410 lines) - including it would make the graph mostly one giant test
# module rather than the balanced, multi-file relational structure this
# phase exists to validate against.
DEFAULT_SOURCE_DIR = "real_repo/source/tenacity/tenacity"
DEFAULT_DATA_ROOT = "data/real_repo"


def _paths(data_root=DEFAULT_DATA_ROOT):
    return {
        "graph_dir": os.path.join(data_root, "graphs"),
        "embedding_dir": os.path.join(data_root, "embeddings"),
        "gnn_dir": os.path.join(data_root, "gnn_embeddings"),
        "checkpoint_dir": os.path.join(data_root, "checkpoints"),
    }


def ingest(source_dir=DEFAULT_SOURCE_DIR, data_root=DEFAULT_DATA_ROOT):
    """Phases 1-3: parse `source_dir` and export nodes.json/edges.json under
    `data_root`/graphs/. Returns (graph, stats)."""
    paths = _paths(data_root)
    graph = build_graph(source_dir)
    export_json(graph, paths["graph_dir"])

    relation_counts = {}
    for edge in graph["edges"]:
        relation_counts[edge["relation"]] = relation_counts.get(edge["relation"], 0) + 1

    stats = {
        "num_nodes": len(graph["nodes"]),
        "num_edges": len(graph["edges"]),
        "relation_counts": relation_counts,
        "node_type_counts": _count_by_key(graph["nodes"], "type"),
    }
    return graph, stats


def _count_by_key(items, key):
    counts = {}
    for item in items:
        counts[item[key]] = counts.get(item[key], 0) + 1
    return counts


def embed(data_root=DEFAULT_DATA_ROOT, repo_root=DEFAULT_SOURCE_DIR, embedder=None, hf_token=None, log_fn=None):
    """Phase 4: nodes.json -> embeddings.npy under `data_root`/embeddings/.

    `embedder=None` (the default) uses the real CodeBERTEmbedder, which
    needs huggingface.co access. Pass `embedder=HashEmbedder()` (or any
    object matching its .embed_batch()/.embedding_dim contract) for the
    offline path - see README.md's "Network-Aware Modularity" note.
    `hf_token` (Sub-phase 5, Part C) is only used when `embedder=None`.
    `log_fn` is forwarded to `generate_embeddings()` for per-batch progress
    (see its docstring); `None` is a no-op.
    """
    paths = _paths(data_root)
    node_ids, matrix, stats = generate_embeddings(
        graph_dir=paths["graph_dir"],
        repo_root=repo_root,
        embedder=embedder,
        progress=False,
        hf_token=hf_token,
        log_fn=log_fn,
    )
    store = EmbeddingStore(paths["embedding_dir"])
    store.save(node_ids, matrix)
    return node_ids, matrix, stats


def run_gnn(data_root=DEFAULT_DATA_ROOT):
    """Phase 6: untrained R-GCN forward pass -> gnn_embeddings.npy under
    `data_root`/gnn_embeddings/. Reuses src.gnn.node_encoder.run() as-is."""
    paths = _paths(data_root)
    return run_node_encoder(graph_dir=paths["graph_dir"], embedding_dir=paths["embedding_dir"], store_dir=paths["gnn_dir"])


def train(data_root=DEFAULT_DATA_ROOT, intent_encoder=None, epochs=30, max_positives=6, seed=42):
    """Phase 8: contrastive-train a fresh RGCNModel + IntentProjectionHead
    on generate_simulated_pairs() training pairs, save to
    `data_root`/checkpoints/. Reuses ModelTrainer as-is.

    `max_positives=6` (vs. sample_repo's implicit "no cap") - see
    src.training.simulated_data.generate_simulated_pairs()'s docstring:
    tenacity's files vary from 1 node (`nap.py`) to several dozen
    (`__init__.py`), and letting one training pair's positive set be a
    random subset of a 30+-node file would teach the model "half of this
    huge file is one task", not a plausible intent shape.
    """
    paths = _paths(data_root)
    trainer = build_default_trainer(
        graph_dir=paths["graph_dir"],
        embedding_dir=paths["embedding_dir"],
        intent_encoder=intent_encoder,
        checkpoint_dir=paths["checkpoint_dir"],
        seed=seed,
    )
    pairs = generate_simulated_pairs(graph_dir=paths["graph_dir"], seed=seed, max_positives=max_positives)
    epoch_losses = trainer.train(pairs, epochs=epochs, verbose=False)
    trainer.save()
    return trainer, pairs, epoch_losses


def run_full_pipeline(
    source_dir=DEFAULT_SOURCE_DIR,
    data_root=DEFAULT_DATA_ROOT,
    use_real_embedder=False,
    epochs=30,
    seed=42,
):
    """Ingest -> embed -> GNN forward pass -> train, in order, all scoped
    to `data_root`. Returns a dict of every step's stats for reporting.

    `use_real_embedder=True` uses the real CodeBERTEmbedder for both node
    and intent embeddings (needs huggingface.co access); the default
    (`False`) uses HashEmbedder for both, fully offline.
    """
    from src.intent.intent_encoder import IntentEncoder

    node_embedder = None if use_real_embedder else HashEmbedder()
    intent_encoder = IntentEncoder() if use_real_embedder else IntentEncoder(embedder=HashEmbedder())

    _graph, ingest_stats = ingest(source_dir=source_dir, data_root=data_root)
    _node_ids, _matrix, embed_stats = embed(data_root=data_root, repo_root=source_dir, embedder=node_embedder)
    _gnn_node_ids, _gnn_matrix, gnn_stats = run_gnn(data_root=data_root)
    _trainer, pairs, epoch_losses = train(data_root=data_root, intent_encoder=intent_encoder, epochs=epochs, seed=seed)

    return {
        "ingest": ingest_stats,
        "embed": embed_stats,
        "gnn": gnn_stats,
        "train": {"num_pairs": len(pairs), "epoch_losses": epoch_losses},
    }


if __name__ == "__main__":
    import json

    results = run_full_pipeline()
    print(json.dumps({k: v for k, v in results.items() if k != "train"}, indent=2, default=str))
    print(f"Train: {results['train']['num_pairs']} pairs, "
          f"epoch 1 loss={results['train']['epoch_losses'][0]:.4f}, "
          f"epoch {len(results['train']['epoch_losses'])} loss={results['train']['epoch_losses'][-1]:.4f}")
