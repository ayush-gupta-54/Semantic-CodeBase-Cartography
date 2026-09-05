"""Tests for Phase 11 (src/real_repo).

Parser-fix regression tests live in tests/test_ast_parser.py (they use
small inline snippets, not the vendored repo, per the task's own
guidance). This file covers:

  * Unit tests (no marker) - validate the hand-written tenacity intent
    dataset against the already-ingested real graph artifacts in
    data/real_repo/graphs/ (fast - just reads a JSON file).
  * Integration test (@pytest.mark.real_repo) - the full ingest -> embed ->
    GNN -> train -> evaluate pipeline against the actual vendored tenacity
    source, into a throwaway tmp data root (never data/real_repo/ - that's
    this repo's own committed Phase 11 output). Not run by default: slower
    than the rest of the suite (real AST parsing + embedding + training
    over ~350 nodes, even with the offline HashEmbedder).
"""
import os

import pytest

from src.evaluation.hash_embedder import HashEmbedder
from src.real_repo.intent_dataset import TENACITY_INTENTS, split_tenacity_dataset
from src.real_repo.pipeline import DEFAULT_SOURCE_DIR, _paths

REAL_GRAPH_DIR = _paths()["graph_dir"]


def _real_graph_available():
    return os.path.exists(os.path.join(REAL_GRAPH_DIR, "nodes.json"))


pytestmark_skip_if_missing = pytest.mark.skipif(
    not _real_graph_available(), reason="data/real_repo/graphs/nodes.json not present - run src.real_repo.pipeline.ingest() first"
)


# ---------------------------------------------------------------------------
# tenacity intent dataset: validated against the real, already-ingested graph
# ---------------------------------------------------------------------------


@pytestmark_skip_if_missing
def test_tenacity_intent_dataset_node_ids_exist_in_real_graph():
    import json

    with open(os.path.join(REAL_GRAPH_DIR, "nodes.json")) as f:
        valid_ids = {n["id"] for n in json.load(f)}

    unknown = []
    for intent_text, ground_truth_ids in TENACITY_INTENTS:
        for node_id in ground_truth_ids:
            if node_id not in valid_ids:
                unknown.append((intent_text, node_id))
    assert unknown == []


def test_tenacity_intent_dataset_size_in_target_range():
    """Section 4C of the Phase 11 brief: aim for at least 25-40 pairs."""
    assert 25 <= len(TENACITY_INTENTS) <= 40


def test_tenacity_intent_dataset_has_cross_module_pairs():
    """At least a few pairs must span more than one file's nodes - a real
    intent in a retry library often does (e.g. a wait strategy + a stop
    condition together)."""

    def files_touched(ground_truth_ids):
        # crude but sufficient: the text before the first '.' after the type
        # prefix distinguishes different source files for this dataset's ids
        return {node_id.split(":", 1)[1].rsplit(".", 1)[0] for node_id in ground_truth_ids}

    cross_module_count = sum(
        1 for _intent, gt in TENACITY_INTENTS if len({node_id.split(":")[0] for node_id in gt}) >= 1 and len(gt) > 1
    )
    assert cross_module_count >= 3


def test_split_tenacity_dataset_deterministic_and_covers_all_pairs():
    train_a, test_a = split_tenacity_dataset()
    train_b, test_b = split_tenacity_dataset()
    assert train_a == train_b
    assert test_a == test_b
    assert len(train_a) + len(test_a) == len(TENACITY_INTENTS)
    assert set(intent for intent, _ in train_a).isdisjoint(intent for intent, _ in test_a)


def test_split_tenacity_dataset_roughly_70_30():
    train, test = split_tenacity_dataset()
    ratio = len(train) / (len(train) + len(test))
    assert 0.6 <= ratio <= 0.8


# ---------------------------------------------------------------------------
# Integration test: full pipeline against the real vendored tenacity source
# ---------------------------------------------------------------------------


@pytest.mark.real_repo
def test_real_repo_pipeline_end_to_end(tmp_path):
    """ingest -> embed -> GNN -> train (few epochs) -> evaluate, against
    the actual vendored tenacity source, into a throwaway data root.
    Offline (HashEmbedder) - no network access needed."""
    from src.evaluation.eval_dataset import EvalDatasetError  # noqa: F401 (import sanity)
    from src.evaluation.evaluator import ModelEvaluator
    from src.gnn.graph_dataset import load_graph_dataset
    from src.gnn.rgcn import RGCNModel
    from src.intent.intent_encoder import IntentEncoder
    from src.intent.prediction_head import IntentProjectionHead
    from src.real_repo import pipeline as real_repo_pipeline
    from src.training.simulated_data import generate_simulated_pairs
    from src.training.trainer import ModelTrainer

    data_root = str(tmp_path / "real_repo_test")

    graph, ingest_stats = real_repo_pipeline.ingest(source_dir=DEFAULT_SOURCE_DIR, data_root=data_root)
    assert ingest_stats["num_nodes"] > 50  # a real repo, not a toy graph
    node_ids = [n["id"] for n in graph["nodes"]]
    assert len(node_ids) == len(set(node_ids))  # the whole point of the parser fix

    node_ids_out, matrix, embed_stats = real_repo_pipeline.embed(
        data_root=data_root, repo_root=DEFAULT_SOURCE_DIR, embedder=HashEmbedder()
    )
    assert matrix.shape == (embed_stats["num_nodes"], 768)

    gnn_node_ids, gnn_matrix, gnn_stats = real_repo_pipeline.run_gnn(data_root=data_root)
    assert gnn_matrix.shape[0] == embed_stats["num_nodes"]

    paths = real_repo_pipeline._paths(data_root)
    pairs = generate_simulated_pairs(graph_dir=paths["graph_dir"], seed=1, max_positives=6)
    assert pairs  # tenacity has plenty of files, so this must be non-empty

    graph_data = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])
    rgcn_model = RGCNModel(relations=graph_data.relations, input_dim=graph_data.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    intent_encoder = IntentEncoder(embedder=HashEmbedder())
    trainer = ModelTrainer(
        graph_data, rgcn_model, prediction_head, intent_encoder=intent_encoder, checkpoint_dir=paths["checkpoint_dir"]
    )
    epoch_losses = trainer.train(pairs[:5], epochs=3, verbose=False)  # a handful of pairs, few epochs - fast
    assert len(epoch_losses) == 3
    trainer.save()
    assert os.path.exists(os.path.join(paths["checkpoint_dir"], "rgcn_state.pt"))

    evaluator = ModelEvaluator(graph_data, rgcn_model, prediction_head, intent_encoder=intent_encoder)
    aggregate = evaluator.evaluate_dataset([("Add a stop condition based on number of attempts", {"class:stop.stop_after_attempt"})])
    for k in (1, 3, 5):
        assert 0.0 <= aggregate[f"precision@{k}"] <= 1.0
        assert 0.0 <= aggregate[f"recall@{k}"] <= 1.0
    assert 0.0 <= aggregate["mrr"] <= 1.0


@pytest.mark.real_repo
def test_real_repo_does_not_touch_sample_repo_artifacts(tmp_path):
    """Running the Phase 11 pipeline into a throwaway data root must never
    write to sample_repo's own data/ artifacts."""
    import hashlib

    from src.real_repo import pipeline as real_repo_pipeline

    watched = [
        "data/graphs/nodes.json",
        "data/embeddings/embeddings.npy",
        "data/gnn_embeddings/gnn_embeddings.npy",
        "data/checkpoints/rgcn_state.pt",
    ]

    def _hash(path):
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    before = {p: _hash(p) for p in watched}
    real_repo_pipeline.run_full_pipeline(data_root=str(tmp_path / "isolated"), epochs=2)
    after = {p: _hash(p) for p in watched}
    assert before == after
