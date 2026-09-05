"""Tests for Phase 10 (src/experiments).

Three tiers, matching the convention from test_training.py / test_evaluation.py:

  * Unit tests (no marker) - intent_dataset split determinism/coverage,
    ablation config construction (shapes, relation counts, trainable
    flags) against tiny synthetic graphs. Run on every `pytest`.
  * Integration test (@pytest.mark.experiments) - the full ablation suite
    end-to-end against the real sample_repo graph, offline (HashEmbedder),
    few epochs for speed - proves run_ablation_suite() and
    format_benchmark_table() work against real artifacts without needing
    a network.
  * Gated test (@pytest.mark.model) - exercises the live CodeBERTEmbedder
    path if network/HuggingFace access is available.
"""
import pytest
import torch

from src.evaluation.hash_embedder import HashEmbedder
from src.experiments.ablations import (
    HOMOGENEOUS_RELATION_NAME,
    build_all_ablation_configs,
    build_full_model_config,
    build_homogeneous_gcn_config,
    build_one_hot_features_config,
    build_untrained_baseline_config,
)
from src.experiments.intent_dataset import EXPANDED_INTENTS, split_dataset
from src.experiments.run_ablations import format_benchmark_table, run_ablation_suite
from src.gnn.graph_dataset import GraphData
from src.intent.intent_encoder import IntentEncoder

SAMPLE_GRAPH_DIR = "data/graphs"
SAMPLE_EMBEDDING_DIR = "data/embeddings"


def _toy_graph(num_nodes=6, in_dim=8):
    """Small synthetic graph, matching test_training.py's toy-graph
    convention, so ablation-building logic can be exercised without
    touching the real sample_repo artifacts."""
    torch.manual_seed(0)
    node_ids = [f"node_{i}" for i in range(num_nodes)]
    features = torch.randn(num_nodes, in_dim)
    relations = ["rel_a", "rel_b"]
    edge_index_by_relation = {
        "rel_a": torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long),
        "rel_b": torch.tensor([[3, 4], [4, 5]], dtype=torch.long),
    }
    return GraphData(
        node_ids=node_ids,
        node_id_to_index={node_id: i for i, node_id in enumerate(node_ids)},
        features=features,
        edge_index_by_relation=edge_index_by_relation,
        relations=relations,
    )


# ---------------------------------------------------------------------------
# intent_dataset
# ---------------------------------------------------------------------------


def test_expanded_intents_has_15_to_20_pairs():
    assert 15 <= len(EXPANDED_INTENTS) <= 20


def test_expanded_intents_cover_all_sample_repo_nodes():
    all_node_ids = {
        "module:auth",
        "function:auth.verify_password",
        "function:auth.authenticate",
        "function:auth.login",
        "module:database",
        "class:database.User",
        "function:database.__init__",
        "function:database.get_user",
    }
    covered = {node_id for _, ids in EXPANDED_INTENTS for node_id in ids}
    assert covered == all_node_ids


def test_split_dataset_is_deterministic_with_same_seed():
    train_a, test_a = split_dataset(EXPANDED_INTENTS, seed=7)
    train_b, test_b = split_dataset(EXPANDED_INTENTS, seed=7)
    assert train_a == train_b
    assert test_a == test_b


def test_split_dataset_train_test_are_disjoint_and_cover_everything():
    train, test = split_dataset(EXPANDED_INTENTS, seed=7)
    train_intents = {intent for intent, _ in train}
    test_intents = {intent for intent, _ in test}

    assert train_intents.isdisjoint(test_intents)
    assert train_intents | test_intents == {intent for intent, _ in EXPANDED_INTENTS}


def test_split_dataset_respects_ratio_roughly():
    train, test = split_dataset(EXPANDED_INTENTS, train_ratio=0.7, seed=7)
    assert len(train) == round(len(EXPANDED_INTENTS) * 0.7)
    assert len(train) + len(test) == len(EXPANDED_INTENTS)


def test_split_dataset_rejects_empty_input():
    with pytest.raises(ValueError):
        split_dataset([])


# ---------------------------------------------------------------------------
# ablations: config construction
# ---------------------------------------------------------------------------


def test_full_model_config_uses_all_real_relations():
    graph = _toy_graph()
    config = build_full_model_config(graph=graph)
    assert config.trainable is True
    assert config.graph.relations == graph.relations
    assert config.graph.features.shape == graph.features.shape


def test_homogeneous_config_merges_all_edges_into_one_relation():
    graph = _toy_graph()
    total_edges = sum(edge_index.shape[1] for edge_index in graph.edge_index_by_relation.values())

    config = build_homogeneous_gcn_config(graph=graph)

    assert config.graph.relations == [HOMOGENEOUS_RELATION_NAME]
    assert list(config.graph.edge_index_by_relation.keys()) == [HOMOGENEOUS_RELATION_NAME]
    assert config.graph.edge_index_by_relation[HOMOGENEOUS_RELATION_NAME].shape[1] == total_edges
    # Features must be untouched - this ablation isolates relation
    # structure only.
    assert torch.equal(config.graph.features, graph.features)
    assert config.trainable is True


def test_one_hot_config_replaces_features_only():
    graph = _toy_graph(num_nodes=6, in_dim=8)
    config = build_one_hot_features_config(graph=graph)

    assert config.graph.features.shape == (6, 6)
    assert torch.equal(config.graph.features, torch.eye(6))
    # Relations/edges must be untouched - this ablation isolates features only.
    assert config.graph.relations == graph.relations
    for relation in graph.relations:
        assert torch.equal(config.graph.edge_index_by_relation[relation], graph.edge_index_by_relation[relation])
    assert config.trainable is True


def test_untrained_baseline_config_is_marked_not_trainable():
    graph = _toy_graph()
    config = build_untrained_baseline_config(graph=graph)
    assert config.trainable is False
    assert config.graph.relations == graph.relations
    assert torch.equal(config.graph.features, graph.features)


def test_build_all_ablation_configs_returns_four_distinct_named_configs():
    configs = build_all_ablation_configs(graph_dir=SAMPLE_GRAPH_DIR, embedding_dir=SAMPLE_EMBEDDING_DIR, seed=0)
    names = [c.name for c in configs]
    assert len(names) == 4
    assert len(set(names)) == 4  # all distinct
    trainable_flags = [c.trainable for c in configs]
    assert trainable_flags.count(True) == 3
    assert trainable_flags.count(False) == 1


# ---------------------------------------------------------------------------
# run_ablations: table formatting (no model involved)
# ---------------------------------------------------------------------------


def _fake_metrics(precision=0.5, recall=0.5, mrr=0.5):
    return {
        "precision@1": precision, "precision@3": precision, "precision@5": precision,
        "recall@1": recall, "recall@3": recall, "recall@5": recall,
        "mrr": mrr, "num_queries": 5, "per_query": [],
    }


def test_format_benchmark_table_includes_every_model_name_and_headers():
    results = {
        "Full Model (CodeBERT + R-GCN)": _fake_metrics(0.6, 0.5, 0.7),
        "Ablation 3: Untrained Baseline": _fake_metrics(0.2, 0.1, 0.3),
    }
    table = format_benchmark_table(results, num_test_queries=5)

    for name in results:
        assert name in table
    for header in ("P@1", "P@3", "P@5", "R@1", "R@3", "R@5", "MRR"):
        assert header in table


def test_format_benchmark_table_reports_correct_delta_vs_baseline():
    results = {
        "Full Model (CodeBERT + R-GCN)": _fake_metrics(mrr=0.8),
        "Ablation 3: Untrained Baseline": _fake_metrics(mrr=0.4),
    }
    table = format_benchmark_table(results, num_test_queries=5, baseline_name="Ablation 3: Untrained Baseline")
    assert "+0.400" in table
    assert "+100.0%" in table


# ---------------------------------------------------------------------------
# run_ablation_suite: fast integration test on the real sample_repo graph
# ---------------------------------------------------------------------------


@pytest.mark.experiments
def test_run_ablation_suite_end_to_end_on_sample_repo():
    train_pairs, test_pairs = split_dataset(EXPANDED_INTENTS, seed=7)
    intent_encoder = IntentEncoder(embedder=HashEmbedder())

    results = run_ablation_suite(
        train_pairs=train_pairs,
        test_pairs=test_pairs,
        epochs=3,  # small epoch count - proving the pipeline runs, not benchmarking quality
        intent_encoder=intent_encoder,
        seed=0,
    )

    assert len(results) == 4
    for name, metrics in results.items():
        assert metrics["num_queries"] == len(test_pairs)
        for key in ("precision@1", "precision@3", "precision@5", "recall@1", "recall@3", "recall@5", "mrr"):
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0

    table = format_benchmark_table(results, num_test_queries=len(test_pairs))
    assert "Phase 10 Ablation Benchmark" in table


@pytest.mark.experiments
def test_ablation_training_actually_reduces_loss():
    """Sanity check the trainable ablations aren't silently no-ops: each
    one's loss should drop noticeably over a handful of epochs, same
    reasoning as test_training.py's trainer test."""
    from src.experiments.ablations import build_all_ablation_configs
    from src.training.trainer import ModelTrainer

    train_pairs, _ = split_dataset(EXPANDED_INTENTS, seed=7)
    intent_encoder = IntentEncoder(embedder=HashEmbedder())
    configs = build_all_ablation_configs(seed=0)

    for config in configs:
        if not config.trainable:
            continue
        trainer = ModelTrainer(
            graph=config.graph,
            rgcn_model=config.rgcn_model,
            prediction_head=config.prediction_head,
            intent_encoder=intent_encoder,
            seed=0,
        )
        losses = trainer.train(train_pairs, epochs=10, verbose=False)
        assert losses[-1] < losses[0], f"{config.name}: loss did not decrease ({losses[0]} -> {losses[-1]})"


# ---------------------------------------------------------------------------
# Gated real-model test
# ---------------------------------------------------------------------------


@pytest.mark.model
def test_run_ablation_suite_with_real_codebert():
    """Exercises the live CodeBERTEmbedder path end-to-end. Skipped
    implicitly unless run with `pytest -m model` (network/HuggingFace
    access required)."""
    train_pairs, test_pairs = split_dataset(EXPANDED_INTENTS, seed=7)
    results = run_ablation_suite(train_pairs=train_pairs, test_pairs=test_pairs, epochs=3, seed=0)
    assert len(results) == 4
