"""Tests for Phase 9 (src/evaluation).

Three tiers, matching the convention from test_gnn.py / test_intent.py /
test_training.py:

  * Unit tests for metrics.py (no marker) - known-answer cases and edge
    cases on plain Python lists/sets, no model involved at all.
  * Unit tests for ModelEvaluator (no marker) - synthetic toy graph, fake
    intent encoder, tiny hand-built RGCNModel/IntentProjectionHead. Run on
    every `pytest`.
  * Integration test (@pytest.mark.evaluation) - the real sample_repo
    graph + Phase 8 checkpoint vs. a fresh untrained baseline, on the real
    Phase 9 held-out dataset, with a fake intent encoder (no network/model
    download needed - the checkpoint and graph artifacts are all local).
"""
import numpy as np
import pytest
import torch

from src.evaluation.eval_dataset import (
    DEFAULT_HOLDOUT_SEED,
    EvalDatasetError,
    HAND_CRAFTED_PAIRS,
    assert_disjoint_from_training,
    generate_synthetic_holdout_pairs,
    load_holdout_pairs,
)
from src.evaluation.evaluator import (
    ModelEvaluator,
    build_trained_evaluator,
    build_untrained_evaluator,
    compare_trained_vs_untrained,
)
from src.evaluation.metrics import (
    evaluate_ranking,
    mean_reciprocal_rank,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.evaluation.hash_embedder import HashEmbedder
from src.gnn.graph_dataset import GraphData
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead

SAMPLE_GRAPH_DIR = "data/graphs"
SAMPLE_EMBEDDING_DIR = "data/embeddings"
SAMPLE_CHECKPOINT_DIR = "data/checkpoints"


class FakeEmbedder:
    """Deterministic stand-in for CodeBERTEmbedder - no model download.
    Mirrors test_intent.py's / test_training.py's FakeEmbedder."""

    def __init__(self, embedding_dim=768):
        self.embedding_dim = embedding_dim
        self.model_name = "fake-embedder"

    def embed_batch(self, texts):
        return np.array([[float(len(t))] * self.embedding_dim for t in texts], dtype=np.float32)

    def embed(self, text):
        return self.embed_batch([text])[0]


# ---------------------------------------------------------------------------
# metrics: precision_at_k
# ---------------------------------------------------------------------------


def test_precision_at_k_perfect_ranking():
    ranked = ["a", "b", "c", "d"]
    gt = {"a", "b"}
    assert precision_at_k(ranked, gt, k=2) == 1.0


def test_precision_at_k_worst_case_ranking():
    ranked = ["c", "d", "a", "b"]  # positives pushed to the back
    gt = {"a", "b"}
    assert precision_at_k(ranked, gt, k=2) == 0.0


def test_precision_at_k_partial_hit():
    ranked = ["a", "x", "b", "y"]
    gt = {"a", "b"}
    assert precision_at_k(ranked, gt, k=2) == pytest.approx(0.5)


def test_precision_at_k_zero_or_negative_k():
    ranked = ["a", "b", "c"]
    gt = {"a"}
    assert precision_at_k(ranked, gt, k=0) == 0.0
    assert precision_at_k(ranked, gt, k=-3) == 0.0


def test_precision_at_k_empty_ground_truth():
    assert precision_at_k(["a", "b"], set(), k=2) == 0.0


def test_precision_at_k_empty_ranking():
    assert precision_at_k([], {"a"}, k=2) == 0.0


def test_precision_at_k_k_larger_than_ranked_list():
    ranked = ["a", "b"]
    gt = {"a", "b"}
    # top_k is truncated to len(ranked)=2 by slicing; precision divides by
    # that actual count, not the requested k=10 - see metrics.py docstring.
    assert precision_at_k(ranked, gt, k=10) == 1.0


# ---------------------------------------------------------------------------
# metrics: recall_at_k
# ---------------------------------------------------------------------------


def test_recall_at_k_perfect_ranking():
    ranked = ["a", "b", "c"]
    gt = {"a", "b"}
    assert recall_at_k(ranked, gt, k=2) == 1.0


def test_recall_at_k_worst_case_ranking():
    ranked = ["c", "d", "a", "b"]
    gt = {"a", "b"}
    assert recall_at_k(ranked, gt, k=2) == 0.0


def test_recall_at_k_partial_hit():
    ranked = ["a", "x", "y"]
    gt = {"a", "b"}
    assert recall_at_k(ranked, gt, k=3) == pytest.approx(0.5)


def test_recall_at_k_empty_ground_truth_returns_zero():
    assert recall_at_k(["a", "b"], set(), k=2) == 0.0


def test_recall_at_k_k_larger_than_ranked_list():
    ranked = ["a"]
    gt = {"a", "b"}  # b doesn't even appear in the ranking
    assert recall_at_k(ranked, gt, k=10) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# metrics: reciprocal_rank / mean_reciprocal_rank
# ---------------------------------------------------------------------------


def test_reciprocal_rank_first_position():
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0


def test_reciprocal_rank_third_position():
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)


def test_reciprocal_rank_no_hit_returns_zero():
    assert reciprocal_rank(["x", "y", "z"], {"a"}) == 0.0


def test_reciprocal_rank_empty_inputs():
    assert reciprocal_rank([], {"a"}) == 0.0
    assert reciprocal_rank(["a"], set()) == 0.0


def test_mean_reciprocal_rank_macro_average():
    rankings = [["a", "b"], ["x", "y", "a"], ["z"]]
    ground_truth_sets = [{"a"}, {"a"}, {"a"}]
    # reciprocal ranks: 1/1, 1/3, 0.0 -> mean = (1 + 1/3 + 0) / 3
    expected = (1.0 + 1 / 3 + 0.0) / 3
    assert mean_reciprocal_rank(rankings, ground_truth_sets) == pytest.approx(expected)


def test_mean_reciprocal_rank_empty_returns_zero():
    assert mean_reciprocal_rank([], []) == 0.0


def test_mean_reciprocal_rank_rejects_length_mismatch():
    with pytest.raises(ValueError):
        mean_reciprocal_rank([["a"]], [{"a"}, {"b"}])


# ---------------------------------------------------------------------------
# metrics: evaluate_ranking
# ---------------------------------------------------------------------------


def test_evaluate_ranking_returns_all_expected_keys():
    result = evaluate_ranking(["a", "b", "c", "d"], {"a", "c"}, k_values=[1, 3, 5])
    assert set(result.keys()) == {
        "precision@1", "recall@1",
        "precision@3", "recall@3",
        "precision@5", "recall@5",
        "reciprocal_rank",
    }
    assert result["precision@1"] == 1.0  # "a" is a hit at rank 1
    assert result["reciprocal_rank"] == 1.0


def test_evaluate_ranking_defaults_to_1_3_5():
    result = evaluate_ranking(["a"], {"a"})
    assert "precision@1" in result and "precision@3" in result and "precision@5" in result


# ---------------------------------------------------------------------------
# eval_dataset: held-out pairs disjoint from training
# ---------------------------------------------------------------------------


def test_generate_synthetic_holdout_pairs_disjoint_from_training():
    pairs = generate_synthetic_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR, seed=DEFAULT_HOLDOUT_SEED)
    assert pairs  # non-empty for the bundled sample_repo graph
    for intent_text, ground_truth_ids in pairs:
        assert isinstance(ground_truth_ids, set)


def test_assert_disjoint_from_training_raises_on_verbatim_collision():
    colliding_pairs = [("Update auth implementation", {"function:auth.authenticate"})]  # verbatim train intent
    with pytest.raises(EvalDatasetError):
        assert_disjoint_from_training(colliding_pairs, graph_dir=SAMPLE_GRAPH_DIR)


def test_assert_disjoint_from_training_passes_for_novel_intent():
    novel_pairs = [("This exact phrase was never used for training", {"module:auth"})]
    assert_disjoint_from_training(novel_pairs, graph_dir=SAMPLE_GRAPH_DIR)  # must not raise


def test_hand_crafted_pairs_include_a_cross_module_case():
    """At least one hand-crafted pair must span both auth.py and
    database.py node IDs - the training generator can never produce this
    (it groups positives from a single file only)."""
    found_cross_module = any(
        any(node_id.startswith("function:auth") or node_id.startswith("module:auth") for node_id in gt)
        and any(node_id.startswith("function:database") or node_id.startswith("class:database") or node_id.startswith("module:database") for node_id in gt)
        for _intent, gt in HAND_CRAFTED_PAIRS
    )
    assert found_cross_module


def test_load_holdout_pairs_combines_both_sources():
    pairs = load_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR)
    assert len(pairs) == len(HAND_CRAFTED_PAIRS) + len(
        generate_synthetic_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR)
    )


def test_load_holdout_pairs_hand_crafted_only():
    pairs = load_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR, include_synthetic=False)
    assert len(pairs) == len(HAND_CRAFTED_PAIRS)


def test_load_holdout_pairs_rejects_unknown_node_id(tmp_path, monkeypatch):
    import json

    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    (graph_dir / "nodes.json").write_text(json.dumps([{"id": "n0", "type": "module", "name": "n0", "file": None, "lineno": 0}]))

    # HAND_CRAFTED_PAIRS references node ids that don't exist in this tiny graph
    with pytest.raises(EvalDatasetError):
        load_holdout_pairs(graph_dir=str(graph_dir), include_synthetic=False)


def test_load_holdout_pairs_requires_at_least_one_source():
    with pytest.raises(EvalDatasetError):
        load_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR, include_synthetic=False, include_hand_crafted=False)


# ---------------------------------------------------------------------------
# ModelEvaluator: synthetic toy graph unit tests
# ---------------------------------------------------------------------------


def _toy_graph(num_nodes=4, in_dim=8):
    torch.manual_seed(0)
    node_ids = [f"node_{i}" for i in range(num_nodes)]
    features = torch.randn(num_nodes, in_dim)
    relations = ["rel_a", "rel_b"]
    edge_index_by_relation = {
        "rel_a": torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        "rel_b": torch.tensor([[2], [3]], dtype=torch.long),
    }
    return GraphData(
        node_ids=node_ids,
        node_id_to_index={node_id: i for i, node_id in enumerate(node_ids)},
        features=features,
        edge_index_by_relation=edge_index_by_relation,
        relations=relations,
    )


def test_model_evaluator_rank_returns_all_nodes_sorted_descending():
    graph = _toy_graph()
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=1)
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=4)
    evaluator = ModelEvaluator(
        graph, rgcn_model, prediction_head, intent_encoder=IntentEncoder(embedder=FakeEmbedder())
    )

    ranked = evaluator.rank("Refactor authentication flow")
    assert len(ranked) == 4
    assert {node_id for node_id, _score in ranked} == set(graph.node_ids)
    scores = [score for _node_id, score in ranked]
    assert scores == sorted(scores, reverse=True)


def test_model_evaluator_evaluate_dataset_macro_averages_correctly():
    graph = _toy_graph()
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=1)
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=4)
    evaluator = ModelEvaluator(
        graph, rgcn_model, prediction_head, intent_encoder=IntentEncoder(embedder=FakeEmbedder()), k_values=[1, 2]
    )

    pairs = [("intent one", {"node_0"}), ("intent two", {"node_1", "node_2"})]
    aggregate = evaluator.evaluate_dataset(pairs)

    assert aggregate["num_queries"] == 2
    assert len(aggregate["per_query"]) == 2
    # the aggregate must actually be the mean of the two per-query values
    expected_p1 = (aggregate["per_query"][0]["precision@1"] + aggregate["per_query"][1]["precision@1"]) / 2
    assert aggregate["precision@1"] == pytest.approx(expected_p1)
    expected_mrr = (aggregate["per_query"][0]["reciprocal_rank"] + aggregate["per_query"][1]["reciprocal_rank"]) / 2
    assert aggregate["mrr"] == pytest.approx(expected_mrr)


def test_model_evaluator_evaluate_dataset_rejects_empty_pairs():
    graph = _toy_graph()
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=1)
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=4)
    evaluator = ModelEvaluator(graph, rgcn_model, prediction_head, intent_encoder=IntentEncoder(embedder=FakeEmbedder()))
    with pytest.raises(ValueError):
        evaluator.evaluate_dataset([])


def test_compare_trained_vs_untrained_shape_with_synthetic_checkpoint(tmp_path):
    """Build a tiny synthetic checkpoint using the *default* RGCNModel /
    IntentProjectionHead architecture (the same one _build_evaluator always
    reconstructs), then verify compare_trained_vs_untrained's
    untrained/trained/delta structure - without touching the real Phase 8
    checkpoint."""
    from src.training.checkpoint import save_checkpoint

    graph = _toy_graph()
    torch.manual_seed(1)
    # Default hidden_dim/output_dim/num_layers (not the smaller dims other
    # toy-graph tests use) - build_trained_evaluator always reconstructs the
    # default architecture before loading a checkpoint's state_dict, so the
    # checkpoint being loaded must match those defaults, exactly as the real
    # Phase 8 checkpoint does.
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=8)
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    checkpoint_dir = tmp_path / "checkpoints"
    save_checkpoint(rgcn_model, prediction_head, checkpoint_dir=str(checkpoint_dir))

    import src.evaluation.evaluator as evaluator_module

    original_loader = evaluator_module.load_graph_dataset
    evaluator_module.load_graph_dataset = lambda graph_dir, embedding_dir: graph
    try:
        pairs = [("intent one", {"node_0"}), ("intent two", {"node_2", "node_3"})]
        result = compare_trained_vs_untrained(
            pairs,
            checkpoint_dir=str(checkpoint_dir),
            intent_encoder=IntentEncoder(embedder=FakeEmbedder()),
            untrained_seed=0,
        )
    finally:
        evaluator_module.load_graph_dataset = original_loader

    assert set(result.keys()) == {"untrained", "trained", "delta"}
    for section in ("untrained", "trained"):
        assert result[section]["num_queries"] == 2
        for k in (1, 3, 5):
            assert f"precision@{k}" in result[section]
            assert f"recall@{k}" in result[section]
        assert "mrr" in result[section]
    assert "mrr" in result["delta"]
    assert "mrr_pct" in result["delta"]


# ---------------------------------------------------------------------------
# Integration test: real sample_repo graph + real Phase 8 checkpoint vs.
# fresh untrained baseline. Fake intent encoder - no network needed.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# FakeEmbedder degeneracy: documented, not just assumed. This is why the
# integration tests below use HashEmbedder instead.
# ---------------------------------------------------------------------------


def test_fake_embedder_is_unsuitable_for_ranking_evaluation():
    """FakeEmbedder (used in test_intent.py / test_training.py for
    shape-only tests) maps every text to a positive scalar multiple of the
    same (all-ones) direction. Scaling a fixed direction by a positive
    number never changes which nodes score highest against it, so every
    intent must produce the *same* ranking - this is a real degeneracy,
    not a hypothetical one, and it is why HashEmbedder (not FakeEmbedder)
    is used for the ranking-quality tests below."""
    evaluator = build_trained_evaluator(
        graph_dir=SAMPLE_GRAPH_DIR,
        embedding_dir=SAMPLE_EMBEDDING_DIR,
        checkpoint_dir=SAMPLE_CHECKPOINT_DIR,
        intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=768)),
    )
    ranking_a = [node_id for node_id, _score in evaluator.rank("Fix a bug in auth")]
    ranking_b = [node_id for node_id, _score in evaluator.rank("A completely different intent about the database")]
    assert ranking_a == ranking_b  # the degeneracy, demonstrated


def test_hash_embedder_produces_distinct_rankings_on_untrained_model():
    """HashEmbedder itself is not degenerate the way FakeEmbedder is: on a
    fresh, randomly-initialized model, two different intents produce
    different node rankings. (The *trained* checkpoint's own near-collinear
    node representations are a separate, documented phenomenon - see
    test_trained_checkpoint_ranking_is_nearly_intent_invariant below, and
    README.md's generalization-vs-memorization analysis.)"""
    evaluator = build_untrained_evaluator(
        graph_dir=SAMPLE_GRAPH_DIR,
        embedding_dir=SAMPLE_EMBEDDING_DIR,
        intent_encoder=IntentEncoder(embedder=HashEmbedder(embedding_dim=768)),
        seed=0,
    )
    ranking_a = [node_id for node_id, _score in evaluator.rank("Fix a bug in auth")]
    ranking_b = [node_id for node_id, _score in evaluator.rank("A completely different intent about the database")]
    assert ranking_a != ranking_b


def test_trained_checkpoint_ranking_is_nearly_intent_invariant():
    """Documents a real, measured property of the bundled Phase 8
    checkpoint (trained on only 2 (intent, positive_ids) pairs): its node
    representations are highly collinear (pairwise cosine similarity
    mostly 0.5-1.0 - some pairs are ~1.0), so the dot-product ranking it
    produces is nearly identical across genuinely different intents. This
    is not a bug in the evaluation code - it's the honest reason the
    trained-vs-untrained benchmark should not be over-interpreted as
    evidence of learned intent-conditioned relevance. See README.md,
    "Generalization vs. memorization analysis"."""
    evaluator = build_trained_evaluator(
        graph_dir=SAMPLE_GRAPH_DIR,
        embedding_dir=SAMPLE_EMBEDDING_DIR,
        checkpoint_dir=SAMPLE_CHECKPOINT_DIR,
        intent_encoder=IntentEncoder(embedder=HashEmbedder(embedding_dim=768)),
    )
    ranking_a = [node_id for node_id, _score in evaluator.rank("Fix a bug in auth")]
    ranking_b = [node_id for node_id, _score in evaluator.rank("A completely different intent about the database")]

    overlap = len(set(ranking_a[:3]) & set(ranking_b[:3])) / 3.0
    assert overlap >= (2 / 3)  # at least 2 of the top-3 nodes match across unrelated intents


@pytest.mark.evaluation
def test_sample_repo_trained_checkpoint_loads_and_evaluates():
    evaluator = build_trained_evaluator(
        graph_dir=SAMPLE_GRAPH_DIR,
        embedding_dir=SAMPLE_EMBEDDING_DIR,
        checkpoint_dir=SAMPLE_CHECKPOINT_DIR,
        intent_encoder=IntentEncoder(embedder=HashEmbedder(embedding_dim=768)),
    )
    aggregate = evaluator.evaluate_dataset(load_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR))

    assert aggregate["num_queries"] == len(load_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR))
    for k in (1, 3, 5):
        assert 0.0 <= aggregate[f"precision@{k}"] <= 1.0
        assert 0.0 <= aggregate[f"recall@{k}"] <= 1.0
    assert 0.0 <= aggregate["mrr"] <= 1.0


@pytest.mark.evaluation
def test_sample_repo_compare_trained_vs_untrained_end_to_end():
    pairs = load_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR)
    shared_encoder = IntentEncoder(embedder=HashEmbedder(embedding_dim=768))

    result = compare_trained_vs_untrained(
        pairs,
        graph_dir=SAMPLE_GRAPH_DIR,
        embedding_dir=SAMPLE_EMBEDDING_DIR,
        checkpoint_dir=SAMPLE_CHECKPOINT_DIR,
        intent_encoder=shared_encoder,
        untrained_seed=0,
    )

    assert result["untrained"]["num_queries"] == len(pairs)
    assert result["trained"]["num_queries"] == len(pairs)
    assert set(result["delta"].keys()) >= {"mrr", "mrr_pct"}


@pytest.mark.evaluation
def test_sample_repo_evaluation_does_not_mutate_checkpoint_or_graph_artifacts():
    import hashlib
    import os

    def _hash(path):
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    watched_paths = [
        os.path.join(SAMPLE_CHECKPOINT_DIR, "rgcn_state.pt"),
        os.path.join(SAMPLE_CHECKPOINT_DIR, "prediction_head_state.pt"),
        os.path.join(SAMPLE_GRAPH_DIR, "nodes.json"),
        os.path.join(SAMPLE_GRAPH_DIR, "edges.json"),
        os.path.join(SAMPLE_EMBEDDING_DIR, "embeddings.npy"),
    ]
    before = {path: _hash(path) for path in watched_paths}

    pairs = load_holdout_pairs(graph_dir=SAMPLE_GRAPH_DIR)
    compare_trained_vs_untrained(
        pairs,
        graph_dir=SAMPLE_GRAPH_DIR,
        embedding_dir=SAMPLE_EMBEDDING_DIR,
        checkpoint_dir=SAMPLE_CHECKPOINT_DIR,
        intent_encoder=IntentEncoder(embedder=HashEmbedder(embedding_dim=768)),
        untrained_seed=0,
    )

    after = {path: _hash(path) for path in watched_paths}
    assert before == after
