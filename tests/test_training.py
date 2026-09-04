"""Tests for Phase 8 (src/training).

Two tiers, matching the convention from test_gnn.py / test_intent.py:

  * Unit tests (no marker) - simulated_data reproducibility, negative
    sampling correctness, and loss-function shape/finiteness, all on tiny
    synthetic data. Run on every `pytest`.
  * Integration test (@pytest.mark.training) - a short (5-epoch) training
    loop against a tiny synthetic graph and a fake, network-free intent
    encoder (same FakeEmbedder pattern test_intent.py uses), asserting the
    final epoch's loss is meaningfully lower than the first epoch's.
"""
import random
import tempfile

import numpy as np
import pytest
import torch

from src.gnn.graph_dataset import GraphData
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.loss import contrastive_loss, sample_negatives
from src.training.simulated_data import generate_simulated_pairs, load_nodes_by_file
from src.training.trainer import ModelTrainer

SAMPLE_GRAPH_DIR = "data/graphs"  # bundled sample_repo graph, already built


class FakeEmbedder:
    """Deterministic stand-in for CodeBERTEmbedder - no model download.
    Mirrors test_intent.py's FakeEmbedder."""

    def __init__(self, embedding_dim=768):
        self.embedding_dim = embedding_dim
        self.model_name = "fake-embedder"

    def embed_batch(self, texts):
        return np.array([[float(len(t))] * self.embedding_dim for t in texts], dtype=np.float32)

    def embed(self, text):
        return self.embed_batch([text])[0]


def _toy_graph(num_nodes=6, in_dim=8):
    """Small synthetic graph, matching test_gnn.py's toy-graph convention,
    wrapped in a real GraphData so ModelTrainer can be exercised exactly as
    it would be against the real sample_repo graph."""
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
# simulated_data
# ---------------------------------------------------------------------------


def test_load_nodes_by_file_groups_sample_repo_nodes():
    by_file = load_nodes_by_file(SAMPLE_GRAPH_DIR)
    assert "sample_repo/auth.py" in by_file
    assert "sample_repo/database.py" in by_file
    assert all(isinstance(ids, list) and ids for ids in by_file.values())


def test_generate_simulated_pairs_reproducible_with_same_seed():
    pairs_a = generate_simulated_pairs(SAMPLE_GRAPH_DIR, seed=42)
    pairs_b = generate_simulated_pairs(SAMPLE_GRAPH_DIR, seed=42)
    assert pairs_a == pairs_b


def test_generate_simulated_pairs_different_seeds_can_differ():
    pairs_a = generate_simulated_pairs(SAMPLE_GRAPH_DIR, seed=1)
    pairs_b = generate_simulated_pairs(SAMPLE_GRAPH_DIR, seed=2)
    # Not a strict guarantee for every possible pair of seeds, but true for
    # these two given the templates/sample sizes involved - demonstrates the
    # seed is actually wired into the random choices, not ignored.
    assert pairs_a != pairs_b


def test_generate_simulated_pairs_positive_ids_are_real_subset():
    by_file = load_nodes_by_file(SAMPLE_GRAPH_DIR)
    all_node_ids = {node_id for ids in by_file.values() for node_id in ids}

    pairs = generate_simulated_pairs(SAMPLE_GRAPH_DIR, seed=42)
    assert pairs  # at least one pair for the bundled sample_repo graph

    for intent_text, positive_ids in pairs:
        assert isinstance(intent_text, str) and intent_text.strip()
        assert positive_ids  # non-empty
        assert set(positive_ids).issubset(all_node_ids)


# ---------------------------------------------------------------------------
# loss: negative sampling
# ---------------------------------------------------------------------------


def test_sample_negatives_never_overlaps_positives():
    all_node_ids = [f"n{i}" for i in range(20)]
    positive_ids = ["n0", "n1", "n2"]
    rng = random.Random(0)

    negatives = sample_negatives(all_node_ids, positive_ids, num_negatives=10, rng=rng)

    assert set(negatives).isdisjoint(set(positive_ids))


def test_sample_negatives_respects_requested_count_when_enough_candidates():
    all_node_ids = [f"n{i}" for i in range(20)]
    positive_ids = ["n0"]
    rng = random.Random(0)

    negatives = sample_negatives(all_node_ids, positive_ids, num_negatives=5, rng=rng)
    assert len(negatives) == 5


def test_sample_negatives_caps_at_available_candidates():
    all_node_ids = ["n0", "n1", "n2"]
    positive_ids = ["n0", "n1"]  # only n2 is a valid negative candidate
    rng = random.Random(0)

    negatives = sample_negatives(all_node_ids, positive_ids, num_negatives=10, rng=rng)
    assert negatives == ["n2"]


def test_sample_negatives_returns_empty_when_everything_is_positive():
    all_node_ids = ["n0", "n1"]
    positive_ids = ["n0", "n1"]
    rng = random.Random(0)

    negatives = sample_negatives(all_node_ids, positive_ids, num_negatives=5, rng=rng)
    assert negatives == []


# ---------------------------------------------------------------------------
# loss: contrastive_loss
# ---------------------------------------------------------------------------


def test_contrastive_loss_is_finite_scalar_with_grad():
    scores_by_node_id = {f"n{i}": torch.tensor(float(i), requires_grad=True) for i in range(5)}
    loss = contrastive_loss(scores_by_node_id, positive_ids=["n0", "n1"], negative_ids=["n2", "n3", "n4"])

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert loss.requires_grad


def test_contrastive_loss_rejects_empty_ids():
    with pytest.raises(ValueError):
        contrastive_loss({}, positive_ids=[], negative_ids=[])


def test_contrastive_loss_lower_when_scores_match_labels():
    """Confidently-correct scores (high logit for positives, low for
    negatives) should produce a lower loss than confidently-wrong ones."""
    good_scores = {"pos": torch.tensor(5.0), "neg": torch.tensor(-5.0)}
    bad_scores = {"pos": torch.tensor(-5.0), "neg": torch.tensor(5.0)}

    good_loss = contrastive_loss(good_scores, positive_ids=["pos"], negative_ids=["neg"])
    bad_loss = contrastive_loss(bad_scores, positive_ids=["pos"], negative_ids=["neg"])

    assert good_loss.item() < bad_loss.item()


# ---------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------


def test_checkpoint_save_and_load_round_trip_restores_weights():
    relations = ["rel_a", "rel_b"]
    rgcn_model = RGCNModel(relations=relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=1)
    prediction_head = IntentProjectionHead(intent_dim=8, gnn_dim=4)

    with tempfile.TemporaryDirectory() as tmp:
        save_checkpoint(rgcn_model, prediction_head, checkpoint_dir=tmp)

        fresh_rgcn = RGCNModel(relations=relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=1)
        fresh_head = IntentProjectionHead(intent_dim=8, gnn_dim=4)
        load_checkpoint(fresh_rgcn, fresh_head, checkpoint_dir=tmp)

        for original, restored in zip(rgcn_model.parameters(), fresh_rgcn.parameters()):
            assert torch.equal(original, restored)
        for original, restored in zip(prediction_head.parameters(), fresh_head.parameters()):
            assert torch.equal(original, restored)


# ---------------------------------------------------------------------------
# ModelTrainer: fast integration test on a tiny synthetic graph
# ---------------------------------------------------------------------------


@pytest.mark.training
def test_trainer_short_run_reduces_loss_meaningfully():
    graph = _toy_graph(num_nodes=6, in_dim=8)
    torch.manual_seed(0)
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=2)
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=4)

    pairs = [
        ("Update database schema", ["node_0", "node_1"]),
        ("Refactor authentication flow", ["node_4", "node_5"]),
    ]

    trainer = ModelTrainer(
        graph=graph,
        rgcn_model=rgcn_model,
        prediction_head=prediction_head,
        intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=768)),
        num_negatives=2,
        seed=0,
    )

    epoch_losses = trainer.train(pairs, epochs=5, verbose=False)

    assert len(epoch_losses) == 5
    first_loss, last_loss = epoch_losses[0], epoch_losses[-1]
    # At least 20% lower - not strict monotonic decrease every epoch, since
    # a tiny dataset with fresh random negative sampling each epoch can
    # legitimately fluctuate step to step even while learning overall.
    assert last_loss <= first_loss * 0.8, (
        f"expected epoch 5 loss ({last_loss:.4f}) to be at least 20% below "
        f"epoch 1 loss ({first_loss:.4f})"
    )


@pytest.mark.training
def test_trainer_updates_rgcn_and_prediction_head_weights():
    """Both models' weights should actually change after training - proof
    the optimizer is wired to live parameters, not a detached snapshot."""
    graph = _toy_graph(num_nodes=6, in_dim=8)
    torch.manual_seed(0)
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=2)
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=4)

    rgcn_weights_before = [p.clone() for p in rgcn_model.parameters()]
    head_weights_before = [p.clone() for p in prediction_head.parameters()]

    pairs = [("Update database schema", ["node_0", "node_1"])]
    trainer = ModelTrainer(
        graph=graph,
        rgcn_model=rgcn_model,
        prediction_head=prediction_head,
        intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=768)),
        num_negatives=2,
        seed=0,
    )
    trainer.train(pairs, epochs=3, verbose=False)

    assert any(
        not torch.equal(before, after) for before, after in zip(rgcn_weights_before, rgcn_model.parameters())
    )
    assert any(
        not torch.equal(before, after) for before, after in zip(head_weights_before, prediction_head.parameters())
    )
