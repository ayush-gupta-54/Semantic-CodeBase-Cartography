"""Tests for Phase 6 (src/gnn).

Two tiers, matching tests/test_embeddings.py's convention:

  * Unit tests (no marker) - tiny synthetic toy graphs (3-4 nodes, 2 relation
    types, random feature tensors), no real project data. These run on
    every `pytest`.
  * Integration tests (@pytest.mark.gnn) - run the full pipeline against the
    real sample_repo graph (data/graphs/) and Phase 4 CodeBERT embeddings
    (data/embeddings/). No model download needed (Phase 6 only consumes
    already-computed embeddings), so these run without network access.
"""
import json
import os
import tempfile

import numpy as np
import pytest
import torch

from src.gnn.gnn_store import GNNStore, GNNStoreError
from src.gnn.graph_dataset import GraphDatasetError, load_graph_dataset
from src.gnn.node_encoder import NodeEncoder
from src.gnn.rgcn import RGCNLayer, RGCNModel

SAMPLE_GRAPH_DIR = "data/graphs"
SAMPLE_EMBEDDING_DIR = "data/embeddings"


# ---------------------------------------------------------------------------
# rgcn: toy graph unit tests
# ---------------------------------------------------------------------------


def _toy_graph(num_nodes=4, in_dim=8):
    """3-4 node synthetic toy graph, 2 relation types, random features."""
    torch.manual_seed(0)
    x = torch.randn(num_nodes, in_dim)
    relations = ["rel_a", "rel_b"]
    edge_index_by_relation = {
        "rel_a": torch.tensor([[0, 1], [1, 2]], dtype=torch.long),  # 0->1, 1->2
        "rel_b": torch.tensor([[2], [3]], dtype=torch.long),  # 2->3
    }
    return x, edge_index_by_relation, relations


def test_rgcn_layer_output_shape():
    x, edges, relations = _toy_graph(num_nodes=4, in_dim=8)
    layer = RGCNLayer(in_dim=8, out_dim=5, relations=relations)
    out = layer(x, edges)
    assert out.shape == (4, 5)


def test_rgcn_model_output_shape_multi_layer():
    x, edges, relations = _toy_graph(num_nodes=4, in_dim=8)
    model = RGCNModel(relations=relations, input_dim=8, hidden_dim=6, output_dim=3, num_layers=2)
    model.eval()
    with torch.no_grad():
        out = model(x, edges)
    assert out.shape == (4, 3)


def test_rgcn_model_single_layer():
    x, edges, relations = _toy_graph(num_nodes=4, in_dim=8)
    model = RGCNModel(relations=relations, input_dim=8, hidden_dim=6, output_dim=3, num_layers=1)
    model.eval()
    with torch.no_grad():
        out = model(x, edges)
    assert out.shape == (4, 3)


def test_rgcn_model_rejects_zero_layers():
    with pytest.raises(ValueError):
        RGCNModel(relations=["rel_a"], num_layers=0)


def test_rgcn_has_distinct_learnable_matrix_per_relation():
    layer = RGCNLayer(in_dim=8, out_dim=5, relations=["imports", "calls", "contains", "inherits"])
    weights = [layer.relation_transforms[r].weight for r in ["imports", "calls", "contains", "inherits"]]
    for i in range(len(weights)):
        for j in range(i + 1, len(weights)):
            assert weights[i] is not weights[j]
            assert not torch.equal(weights[i], weights[j])  # random init makes equality vanishingly unlikely


def test_relation_type_measurably_changes_output_vs_a_different_relation():
    """Modifying edges of one relation type must measurably change the
    output compared to modifying edges of a different relation type."""
    torch.manual_seed(42)
    x = torch.randn(4, 8)
    relations = ["rel_a", "rel_b"]
    empty = torch.empty((2, 0), dtype=torch.long)
    base_edges = {"rel_a": empty, "rel_b": empty}

    model = RGCNModel(relations=relations, input_dim=8, hidden_dim=6, output_dim=4, num_layers=1, dropout=0.0)
    model.eval()

    edge = torch.tensor([[0], [1]], dtype=torch.long)  # 0 -> 1
    edges_rel_a = {"rel_a": edge, "rel_b": empty}
    edges_rel_b = {"rel_a": empty, "rel_b": edge}

    with torch.no_grad():
        out_base = model(x, base_edges)
        out_rel_a = model(x, edges_rel_a)
        out_rel_b = model(x, edges_rel_b)

    # node 1 receives a message under both, but via a different W_r, so its
    # representation must differ between the two relation assignments
    assert not torch.allclose(out_rel_a[1], out_rel_b[1])
    assert not torch.allclose(out_rel_a[1], out_base[1])
    assert not torch.allclose(out_rel_b[1], out_base[1])


def test_rgcn_handles_relation_with_zero_edges():
    """A relation with no edges at all (like 'inherits' in the sample repo)
    must not crash the forward pass."""
    x = torch.randn(3, 8)
    relations = ["used", "unused"]
    edges = {"used": torch.tensor([[0], [1]], dtype=torch.long), "unused": torch.empty((2, 0), dtype=torch.long)}
    model = RGCNModel(relations=relations, input_dim=8, hidden_dim=4, output_dim=4, num_layers=1)
    model.eval()
    with torch.no_grad():
        out = model(x, edges)
    assert out.shape == (3, 4)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# gnn_store: save/load roundtrip
# ---------------------------------------------------------------------------


def test_gnn_store_save_load_retrieve_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        store = GNNStore(tmp)
        node_ids = ["a", "b", "c"]
        matrix = np.random.rand(3, 128).astype(np.float32)

        store.save(node_ids, matrix)

        reloaded = GNNStore(tmp)
        loaded_matrix, loaded_index = reloaded.load()
        assert loaded_matrix.shape == (3, 128)
        assert loaded_index == {"a": 0, "b": 1, "c": 2}
        np.testing.assert_array_equal(reloaded.get_representation("b"), matrix[1])


def test_gnn_store_rejects_duplicate_node_ids():
    store = GNNStore(tempfile.mkdtemp())
    matrix = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(GNNStoreError):
        store.save(["dup", "dup"], matrix)


def test_gnn_store_rejects_mismatched_lengths():
    store = GNNStore(tempfile.mkdtemp())
    matrix = np.zeros((3, 4), dtype=np.float32)
    with pytest.raises(GNNStoreError):
        store.save(["a", "b"], matrix)


def test_gnn_store_load_missing_files_raises():
    store = GNNStore(tempfile.mkdtemp())
    with pytest.raises(GNNStoreError):
        store.load()


def test_gnn_store_has_representation_and_validate():
    with tempfile.TemporaryDirectory() as tmp:
        store = GNNStore(tmp)
        store.save(["a", "b"], np.zeros((2, 4), dtype=np.float32))
        assert store.has_representation("a") is True
        assert store.has_representation("missing") is False
        result = store.validate_against_node_ids(["a", "b", "c"])
        assert result["missing"] == ["c"]
        assert result["extra"] == []


# ---------------------------------------------------------------------------
# graph_dataset: schema validation on synthetic tmp files
# ---------------------------------------------------------------------------


def _write_toy_project(tmp_path, nodes, edges, embed_node_ids, embed_dim=8):
    graph_dir = tmp_path / "graphs"
    embed_dir = tmp_path / "embeddings"
    graph_dir.mkdir()
    embed_dir.mkdir()
    (graph_dir / "nodes.json").write_text(json.dumps(nodes))
    (graph_dir / "edges.json").write_text(json.dumps(edges))

    from src.embeddings.embedding_store import EmbeddingStore

    EmbeddingStore(str(embed_dir)).save(
        embed_node_ids, np.random.rand(len(embed_node_ids), embed_dim).astype(np.float32)
    )
    return str(graph_dir), str(embed_dir)


def test_load_graph_dataset_toy_files(tmp_path):
    nodes = [
        {"id": "n0", "type": "module", "name": "n0", "file": None, "lineno": 0},
        {"id": "n1", "type": "function", "name": "n1", "file": None, "lineno": 1},
        {"id": "n2", "type": "function", "name": "n2", "file": None, "lineno": 2},
    ]
    edges = [
        {"source": "n0", "target": "n1", "relation": "contains"},
        {"source": "n1", "target": "n2", "relation": "calls"},
    ]
    graph_dir, embed_dir = _write_toy_project(tmp_path, nodes, edges, ["n0", "n1", "n2"])

    graph = load_graph_dataset(
        graph_dir=graph_dir, embedding_dir=embed_dir, relations=["imports", "calls", "contains", "inherits"]
    )
    assert graph.num_nodes == 3
    assert graph.node_ids == ["n0", "n1", "n2"]
    assert graph.features.shape == (3, 8)
    assert graph.edge_index_by_relation["contains"].shape == (2, 1)
    assert graph.edge_index_by_relation["calls"].shape == (2, 1)
    assert graph.edge_index_by_relation["imports"].shape == (2, 0)
    assert graph.edge_index_by_relation["inherits"].shape == (2, 0)


def test_load_graph_dataset_raises_on_missing_embedding(tmp_path):
    nodes = [
        {"id": "n0", "type": "module", "name": "n0", "file": None, "lineno": 0},
        {"id": "n1", "type": "function", "name": "n1", "file": None, "lineno": 1},
    ]
    graph_dir, embed_dir = _write_toy_project(tmp_path, nodes, [], ["n0"])  # n1 has no embedding

    with pytest.raises(GraphDatasetError):
        load_graph_dataset(graph_dir=graph_dir, embedding_dir=embed_dir)


def test_load_graph_dataset_raises_on_unknown_relation(tmp_path):
    nodes = [
        {"id": "n0", "type": "module", "name": "n0", "file": None, "lineno": 0},
        {"id": "n1", "type": "function", "name": "n1", "file": None, "lineno": 1},
    ]
    edges = [{"source": "n0", "target": "n1", "relation": "mystery_relation"}]
    graph_dir, embed_dir = _write_toy_project(tmp_path, nodes, edges, ["n0", "n1"])

    with pytest.raises(GraphDatasetError):
        load_graph_dataset(graph_dir=graph_dir, embedding_dir=embed_dir)


def test_load_graph_dataset_raises_on_unknown_edge_endpoint(tmp_path):
    nodes = [{"id": "n0", "type": "module", "name": "n0", "file": None, "lineno": 0}]
    edges = [{"source": "n0", "target": "ghost", "relation": "calls"}]
    graph_dir, embed_dir = _write_toy_project(tmp_path, nodes, edges, ["n0"])

    with pytest.raises(GraphDatasetError):
        load_graph_dataset(graph_dir=graph_dir, embedding_dir=embed_dir)


def test_load_graph_dataset_raises_on_duplicate_node_ids(tmp_path):
    nodes = [
        {"id": "dup", "type": "module", "name": "n0", "file": None, "lineno": 0},
        {"id": "dup", "type": "function", "name": "n1", "file": None, "lineno": 1},
    ]
    graph_dir, embed_dir = _write_toy_project(tmp_path, nodes, [], ["dup"])

    with pytest.raises(GraphDatasetError):
        load_graph_dataset(graph_dir=graph_dir, embedding_dir=embed_dir)


# ---------------------------------------------------------------------------
# integration: real sample_repo artifacts. No model download needed - Phase 6
# only reads already-computed Phase 4 embeddings.
# ---------------------------------------------------------------------------


@pytest.mark.gnn
def test_sample_repo_end_to_end_pipeline_shapes_and_relation_partition():
    graph = load_graph_dataset(graph_dir=SAMPLE_GRAPH_DIR, embedding_dir=SAMPLE_EMBEDDING_DIR)
    assert graph.num_nodes == 8
    assert graph.features.shape == (8, 768)

    total_edges = sum(edge_index.shape[1] for edge_index in graph.edge_index_by_relation.values())
    assert total_edges == 11
    assert graph.edge_index_by_relation["contains"].shape[1] == 6
    assert graph.edge_index_by_relation["calls"].shape[1] == 4
    assert graph.edge_index_by_relation["imports"].shape[1] == 1
    assert graph.edge_index_by_relation["inherits"].shape[1] == 0


@pytest.mark.gnn
def test_sample_repo_node_encoder_produces_output_matrix_and_does_not_mutate_inputs():
    embeddings_path = os.path.join(SAMPLE_EMBEDDING_DIR, "embeddings.npy")
    index_path = os.path.join(SAMPLE_EMBEDDING_DIR, "embedding_index.json")
    before_embeddings = np.load(embeddings_path).copy()
    with open(index_path) as f:
        before_index = json.load(f)

    encoder = NodeEncoder(
        graph_dir=SAMPLE_GRAPH_DIR, embedding_dir=SAMPLE_EMBEDDING_DIR, hidden_dim=32, output_dim=16, num_layers=2
    )
    node_ids, z, stats = encoder.run()

    assert len(node_ids) == 8
    assert z.shape == (8, 16)
    assert stats["num_nodes"] == 8
    assert stats["output_dim"] == 16

    after_embeddings = np.load(embeddings_path)
    with open(index_path) as f:
        after_index = json.load(f)
    np.testing.assert_array_equal(before_embeddings, after_embeddings)
    assert before_index == after_index


@pytest.mark.gnn
def test_sample_repo_gnn_store_roundtrip_from_real_pipeline():
    encoder = NodeEncoder(
        graph_dir=SAMPLE_GRAPH_DIR, embedding_dir=SAMPLE_EMBEDDING_DIR, hidden_dim=32, output_dim=16, num_layers=2
    )
    node_ids, z, _stats = encoder.run()

    with tempfile.TemporaryDirectory() as tmp:
        store = GNNStore(tmp)
        store.save(node_ids, z.detach().numpy())
        matrix, index = store.load()
        assert matrix.shape == (8, 16)
        assert set(index.keys()) == set(node_ids)
