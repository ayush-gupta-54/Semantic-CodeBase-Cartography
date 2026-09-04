"""Tests for Phase 7 (src/intent).

Three tiers, extending the convention from test_embeddings.py / test_gnn.py:

  * Unit tests (no marker) - mock the CodeBERT output (FakeEmbedder, reused
    from the same pattern as test_embeddings.py) and use small synthetic
    GNN matrices. Run on every `pytest`.
  * Fast integration test (@pytest.mark.intent) - runs the real Phase 6
    GNNStore artifacts in data/gnn_embeddings/ (the actual sample_repo
    output) through the real IntentPredictor, but with a fake intent
    encoder injected, so it needs no network/model download. Proves the
    projection + scoring + ranking pipeline end-to-end against real data.
  * Real-model integration test (@pytest.mark.model) - the literal
    end-to-end path with the real CodeBERTEmbedder. Skipped unless
    torch/transformers are installed AND the model is reachable, same as
    the existing @pytest.mark.model tests in test_embeddings.py.
"""
import tempfile

import numpy as np
import pytest
import torch

from src.gnn.gnn_store import GNNStore
from src.intent.intent_encoder import IntentEncoder, IntentEncoderError
from src.intent.intent_predictor import IntentPredictor
from src.intent.prediction_head import IntentProjectionHead

try:
    import torch  # noqa: F401,F811
    import transformers  # noqa: F401

    _MODEL_DEPS_AVAILABLE = True
except ImportError:
    _MODEL_DEPS_AVAILABLE = False

requires_model = pytest.mark.skipif(not _MODEL_DEPS_AVAILABLE, reason="torch/transformers not installed")

SAMPLE_GNN_STORE_DIR = "data/gnn_embeddings"  # the bundled sample_repo GNN output, already built


class FakeEmbedder:
    """Deterministic stand-in for CodeBERTEmbedder - no model download.

    Same shape/behavior contract as CodeBERTEmbedder: embed()/embed_batch()
    and an `embedding_dim` attribute. Mirrors test_embeddings.py's FakeEmbedder.
    """

    def __init__(self, embedding_dim=768):
        self.embedding_dim = embedding_dim
        self.model_name = "fake-embedder"

    def embed_batch(self, texts):
        return np.array([[float(len(t))] * self.embedding_dim for t in texts], dtype=np.float32)

    def embed(self, text):
        return self.embed_batch([text])[0]


# ---------------------------------------------------------------------------
# intent_encoder
# ---------------------------------------------------------------------------


def test_intent_encoder_encode_shape_with_fake_embedder():
    encoder = IntentEncoder(embedder=FakeEmbedder(embedding_dim=768))
    vec = encoder.encode("Refactor authentication flow")
    assert vec.shape == (768,)


def test_intent_encoder_encode_batch_shape_with_fake_embedder():
    encoder = IntentEncoder(embedder=FakeEmbedder(embedding_dim=16))
    vecs = encoder.encode_batch(["Update database schema", "Change auth timeout"])
    assert vecs.shape == (2, 16)


def test_intent_encoder_rejects_empty_string():
    encoder = IntentEncoder(embedder=FakeEmbedder())
    with pytest.raises(IntentEncoderError):
        encoder.encode("")
    with pytest.raises(IntentEncoderError):
        encoder.encode("   ")


def test_intent_encoder_rejects_empty_batch():
    encoder = IntentEncoder(embedder=FakeEmbedder())
    with pytest.raises(IntentEncoderError):
        encoder.encode_batch([])


def test_intent_encoder_reports_embedding_dim_from_injected_embedder():
    encoder = IntentEncoder(embedder=FakeEmbedder(embedding_dim=32))
    assert encoder.embedding_dim == 32


def test_intent_encoder_embedding_dim_is_none_until_lazily_built():
    encoder = IntentEncoder()  # no embedder injected
    assert encoder.embedding_dim is None


# ---------------------------------------------------------------------------
# prediction_head: projection + scoring
# ---------------------------------------------------------------------------


def test_projection_head_project_single_vector_shape():
    head = IntentProjectionHead(intent_dim=768, gnn_dim=128)
    intent_vector = np.random.rand(768).astype(np.float32)
    projected = head.project(intent_vector)
    assert projected.shape == (128,)


def test_projection_head_project_batch_shape():
    head = IntentProjectionHead(intent_dim=768, gnn_dim=128)
    batch = np.random.rand(3, 768).astype(np.float32)
    projected = head.project(batch)
    assert projected.shape == (3, 128)


def test_projection_head_score_shape_cosine_and_dot():
    head = IntentProjectionHead(intent_dim=8, gnn_dim=4)
    intent_vector = np.random.rand(8).astype(np.float32)
    node_matrix = np.random.rand(8, 4).astype(np.float32)  # 8 nodes, matches sample_repo size

    cosine_scores = head.score(intent_vector, node_matrix, method="cosine")
    dot_scores = head.score(intent_vector, node_matrix, method="dot")

    assert cosine_scores.shape == (8,)
    assert dot_scores.shape == (8,)
    assert torch.isfinite(cosine_scores).all()
    assert torch.isfinite(dot_scores).all()


def test_projection_head_cosine_scores_are_bounded():
    """Cosine similarity must stay in [-1, 1] regardless of input scale."""
    head = IntentProjectionHead(intent_dim=8, gnn_dim=4)
    intent_vector = np.random.rand(8).astype(np.float32) * 1000  # large scale
    node_matrix = np.random.rand(8, 4).astype(np.float32) * 1000

    scores = head.score(intent_vector, node_matrix, method="cosine")
    assert torch.all(scores >= -1.0001)
    assert torch.all(scores <= 1.0001)


def test_projection_head_rejects_unknown_method():
    head = IntentProjectionHead(intent_dim=8, gnn_dim=4)
    intent_vector = np.random.rand(8).astype(np.float32)
    node_matrix = np.random.rand(3, 4).astype(np.float32)
    with pytest.raises(ValueError):
        head.score(intent_vector, node_matrix, method="euclidean")


def test_projection_head_rejects_dim_mismatch():
    head = IntentProjectionHead(intent_dim=8, gnn_dim=4)
    intent_vector = np.random.rand(8).astype(np.float32)
    wrong_dim_matrix = np.random.rand(3, 999).astype(np.float32)
    with pytest.raises(ValueError):
        head.score(intent_vector, wrong_dim_matrix)


def test_projection_head_relevance_ranking_prefers_aligned_node():
    """A node representation aligned with the projected intent must score
    higher than one that's (near-)orthogonal to it."""
    torch.manual_seed(0)
    head = IntentProjectionHead(intent_dim=8, gnn_dim=4)
    head.eval()

    intent_vector = np.random.rand(8).astype(np.float32)
    with torch.no_grad():
        projected = head.project(intent_vector)

    aligned = (projected * 2.0).unsqueeze(0)  # points the same direction
    orthogonal = torch.randn(1, 4)
    orthogonal = orthogonal - (orthogonal @ projected) / (projected @ projected) * projected  # project out `projected`

    node_matrix = torch.cat([aligned, orthogonal], dim=0)
    with torch.no_grad():
        scores = head.score(intent_vector, node_matrix, method="cosine")

    assert scores[0].item() > scores[1].item()


# ---------------------------------------------------------------------------
# intent_predictor: mocked unit tests (synthetic GNN store)
# ---------------------------------------------------------------------------


def test_intent_predictor_ranks_all_nodes_with_synthetic_store():
    with tempfile.TemporaryDirectory() as tmp:
        store = GNNStore(tmp)
        node_ids = [f"node_{i}" for i in range(5)]
        store.save(node_ids, np.random.rand(5, 16).astype(np.float32))

        predictor = IntentPredictor(
            gnn_store_dir=tmp,
            intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=768)),
            prediction_head=IntentProjectionHead(intent_dim=768, gnn_dim=16),
        )
        ranked = predictor.predict("Refactor authentication flow")

        assert len(ranked) == 5
        assert {node_id for node_id, _score in ranked} == set(node_ids)
        scores = [score for _node_id, score in ranked]
        assert scores == sorted(scores, reverse=True)  # descending order
        for _node_id, score in ranked:
            assert isinstance(score, float)


def test_intent_predictor_top_k_truncates_ranking():
    with tempfile.TemporaryDirectory() as tmp:
        store = GNNStore(tmp)
        node_ids = [f"node_{i}" for i in range(5)]
        store.save(node_ids, np.random.rand(5, 16).astype(np.float32))

        predictor = IntentPredictor(
            gnn_store_dir=tmp,
            intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=768)),
            prediction_head=IntentProjectionHead(intent_dim=768, gnn_dim=16),
        )
        ranked = predictor.predict("Update database schema", top_k=2)
        assert len(ranked) == 2


def test_intent_predictor_row_to_node_id_mapping_is_respected():
    """Scores must line up with the correct node_id even when the store's
    row order is not alphabetical / insertion order."""
    with tempfile.TemporaryDirectory() as tmp:
        store = GNNStore(tmp)
        node_ids = ["zeta", "alpha", "mid"]
        matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)
        store.save(node_ids, matrix)

        predictor = IntentPredictor(
            gnn_store_dir=tmp,
            intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=4)),
            prediction_head=IntentProjectionHead(intent_dim=4, gnn_dim=2),
        )
        ranked = predictor.predict("some intent")
        ranked_ids = {node_id for node_id, _ in ranked}
        assert ranked_ids == {"zeta", "alpha", "mid"}


# ---------------------------------------------------------------------------
# Fast integration test: real sample_repo GNN artifacts + fake intent encoder.
# No network/model download needed.
# ---------------------------------------------------------------------------


@pytest.mark.intent
def test_sample_repo_intent_predictor_returns_ranked_list_of_8_nodes():
    with open("data/gnn_embeddings/gnn_embedding_index.json") as f:
        import json

        expected_node_ids = set(json.load(f).keys())

    predictor = IntentPredictor(
        gnn_store_dir=SAMPLE_GNN_STORE_DIR,
        intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=768)),
    )
    ranked = predictor.predict("Update database schema")

    assert len(ranked) == 8
    assert {node_id for node_id, _score in ranked} == expected_node_ids
    for node_id, score in ranked:
        assert isinstance(node_id, str)
        assert isinstance(score, float)
        assert -1.0001 <= score <= 1.0001  # default method is cosine

    scores = [score for _node_id, score in ranked]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.intent
def test_sample_repo_intent_predictor_top_k():
    predictor = IntentPredictor(
        gnn_store_dir=SAMPLE_GNN_STORE_DIR,
        intent_encoder=IntentEncoder(embedder=FakeEmbedder(embedding_dim=768)),
    )
    ranked = predictor.predict("Refactor authentication flow", top_k=3)
    assert len(ranked) == 3


# ---------------------------------------------------------------------------
# Real CodeBERT model - integration test, skipped unless torch/transformers
# are installed. Run explicitly with: pytest -m model
# (also needs network access to huggingface.co to download the model)
# ---------------------------------------------------------------------------


@pytest.mark.model
@requires_model
def test_real_codebert_intent_encoder_end_to_end_against_sample_repo():
    predictor = IntentPredictor(gnn_store_dir=SAMPLE_GNN_STORE_DIR)  # real IntentEncoder -> real CodeBERTEmbedder
    ranked = predictor.predict("Refactor authentication flow")

    assert len(ranked) == 8
    assert all(isinstance(score, float) for _node_id, score in ranked)
