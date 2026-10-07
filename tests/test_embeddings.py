"""Tests for Phase 4 (src/embeddings).

Two tiers, so the suite stays fast by default:

  * Unit tests (no marker) - use a FakeEmbedder, never touch the network or
    download CodeBERT. These run on every `pytest`.
  * Integration tests (@pytest.mark.model) - load the real
    microsoft/codebert-base via HuggingFace. Run explicitly with:
        pytest -m model
    They're skipped by default (see the skip check below) since downloading
    ~500MB isn't something a normal unit-test run should do.
"""
import json
import os
import tempfile

import numpy as np
import pytest

import src.embeddings.node_embedder as node_embedder_module
from src.embeddings.embedding_store import EmbeddingStore, EmbeddingStoreError
from src.embeddings.node_embedder import NodeEmbedderError, generate_embeddings, load_nodes
from src.embeddings.text_builder import _FileCache, build_node_text, index_edges_by_target

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401

    _MODEL_DEPS_AVAILABLE = True
except ImportError:
    _MODEL_DEPS_AVAILABLE = False

requires_model = pytest.mark.skipif(
    not _MODEL_DEPS_AVAILABLE, reason="torch/transformers not installed"
)


class FakeEmbedder:
    """Deterministic stand-in for CodeBERTEmbedder - no model download."""

    def __init__(self, embedding_dim=768):
        self.embedding_dim = embedding_dim
        self.model_name = "fake-embedder"

    def embed_batch(self, texts):
        # Deterministic vector per text: every value = len(text), so tests
        # can assert on shape/mapping without caring about real semantics.
        return np.array([[float(len(t))] * self.embedding_dim for t in texts], dtype=np.float32)

    def embed(self, text):
        return self.embed_batch([text])[0]


SAMPLE_REPO_GRAPH_DIR = "data/graphs"  # the bundled sample_repo graph, already built


# ---------------------------------------------------------------------------
# text_builder
# ---------------------------------------------------------------------------


def test_build_node_text_includes_real_source_for_function_node():
    node = {
        "id": "function:auth.verify_password",
        "type": "function",
        "name": "verify_password",
        "file": "sample_repo/auth.py",
        "lineno": 4,
    }
    text, had_source = build_node_text(node, edges_by_target={}, file_cache=_FileCache())
    assert had_source is True
    assert "Signature: def verify_password(user, password)" in text
    assert "return user.password_hash" in text
    assert "Name: verify_password" in text


def test_build_node_text_degrades_gracefully_for_external_node():
    node = {"id": "external:os", "type": "external", "name": "os", "file": None, "lineno": None}
    text, had_source = build_node_text(node, edges_by_target={}, file_cache=_FileCache())
    assert had_source is False
    assert "Name: os" in text
    assert "Source:" not in text


def test_build_node_text_includes_parent_class():
    node = {
        "id": "function:database.__init__",
        "type": "function",
        "name": "__init__",
        "file": "sample_repo/database.py",
        "lineno": 2,
    }
    edges = [{"source": "class:database.User", "target": node["id"], "relation": "contains"}]
    text, _ = build_node_text(node, index_edges_by_target(edges), _FileCache())
    assert "Class: User" in text


def test_build_node_text_handles_missing_file_without_crashing():
    node = {
        "id": "function:ghost.vanish",
        "type": "function",
        "name": "vanish",
        "file": "does/not/exist.py",
        "lineno": 3,
    }
    text, had_source = build_node_text(node, {}, _FileCache())
    assert had_source is False
    assert "Name: vanish" in text


# ---------------------------------------------------------------------------
# embedding_store
# ---------------------------------------------------------------------------


def test_embedding_store_save_load_retrieve_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        store = EmbeddingStore(tmp)
        node_ids = ["a", "b", "c"]
        matrix = np.random.rand(3, 768).astype(np.float32)

        store.save(node_ids, matrix)

        reloaded = EmbeddingStore(tmp)
        loaded_matrix, loaded_index = reloaded.load()
        assert loaded_matrix.shape == (3, 768)
        assert loaded_index == {"a": 0, "b": 1, "c": 2}
        np.testing.assert_array_equal(reloaded.get_embedding("b"), matrix[1])


def test_embedding_store_rejects_duplicate_node_ids():
    store = EmbeddingStore(tempfile.mkdtemp())
    matrix = np.zeros((2, 4), dtype=np.float32)
    with pytest.raises(EmbeddingStoreError):
        store.save(["dup", "dup"], matrix)


def test_embedding_store_rejects_mismatched_lengths():
    store = EmbeddingStore(tempfile.mkdtemp())
    matrix = np.zeros((3, 4), dtype=np.float32)
    with pytest.raises(EmbeddingStoreError):
        store.save(["a", "b"], matrix)


def test_embedding_store_has_embedding_and_validate():
    with tempfile.TemporaryDirectory() as tmp:
        store = EmbeddingStore(tmp)
        store.save(["a", "b"], np.zeros((2, 4), dtype=np.float32))
        assert store.has_embedding("a") is True
        assert store.has_embedding("missing") is False
        result = store.validate_against_node_ids(["a", "b", "c"])
        assert result["missing"] == ["c"]
        assert result["extra"] == []


def test_embedding_store_load_missing_files_raises():
    store = EmbeddingStore(tempfile.mkdtemp())
    with pytest.raises(EmbeddingStoreError):
        store.load()


# ---------------------------------------------------------------------------
# node_embedder pipeline (mocked model)
# ---------------------------------------------------------------------------


def test_generate_embeddings_matches_node_count_with_fake_embedder():
    node_ids, matrix, stats = generate_embeddings(
        graph_dir=SAMPLE_REPO_GRAPH_DIR, embedder=FakeEmbedder(embedding_dim=768), progress=False
    )
    assert stats["num_nodes"] == 8
    assert matrix.shape == (8, 768)
    assert len(node_ids) == 8


def test_generate_embeddings_row_order_matches_node_id_order():
    with open(os.path.join(SAMPLE_REPO_GRAPH_DIR, "nodes.json")) as f:
        expected_ids = [n["id"] for n in json.load(f)]

    node_ids, _matrix, _stats = generate_embeddings(
        graph_dir=SAMPLE_REPO_GRAPH_DIR, embedder=FakeEmbedder(), progress=False
    )
    assert node_ids == expected_ids


def test_generate_embeddings_reports_per_batch_progress_via_log_fn():
    """Phase 15 follow-up: `log_fn` gets one line before the batches and
    one per embedded batch - what lets a background job's log show an
    `embedder="real"` run advancing instead of looking hung."""
    with open(os.path.join(SAMPLE_REPO_GRAPH_DIR, "nodes.json")) as f:
        total = len(json.load(f))
    lines = []
    generate_embeddings(
        graph_dir=SAMPLE_REPO_GRAPH_DIR,
        embedder=FakeEmbedder(embedding_dim=16),
        batch_size=3,
        progress=False,
        log_fn=lines.append,
    )
    assert lines[0] == f"[embed] embedding {total} nodes in batches of 3 ..."
    assert lines[1:] == [f"[embed] {min(start + 3, total)}/{total} nodes" for start in range(0, total, 3)]
    # an injected embedder never triggers the real model load, so no load line
    assert not any("loading CodeBERT" in line for line in lines)


def test_generate_embeddings_log_fn_does_not_change_the_result():
    without_log = generate_embeddings(
        graph_dir=SAMPLE_REPO_GRAPH_DIR, embedder=FakeEmbedder(embedding_dim=16), batch_size=3, progress=False
    )
    with_log = generate_embeddings(
        graph_dir=SAMPLE_REPO_GRAPH_DIR,
        embedder=FakeEmbedder(embedding_dim=16),
        batch_size=3,
        progress=False,
        log_fn=lambda line: None,
    )
    assert with_log[0] == without_log[0]
    assert np.array_equal(with_log[1], without_log[1])
    assert with_log[2] == without_log[2]


def test_generate_embeddings_logs_model_load_before_constructing_the_real_embedder(monkeypatch):
    """The real CodeBERT load (possibly a first-run download) happens BEFORE
    any batch runs and is the longest silent stretch for embedder="real" -
    so its log line must come out BEFORE the constructor is invoked, not
    after. Uses a spy in place of CodeBERTEmbedder: no model download."""
    events = []

    class SpyEmbedder(FakeEmbedder):
        def __init__(self, hf_token=None):
            events.append(("construct", hf_token))
            super().__init__(embedding_dim=8)

    monkeypatch.setattr(node_embedder_module, "CodeBERTEmbedder", SpyEmbedder)
    generate_embeddings(
        graph_dir=SAMPLE_REPO_GRAPH_DIR,
        embedder=None,
        progress=False,
        hf_token="hf_spy_token",
        log_fn=lambda line: events.append(("log", line)),
    )
    assert events[0][0] == "log" and "loading CodeBERT" in events[0][1]
    assert events[1] == ("construct", "hf_spy_token")  # the token still reaches the constructor


def test_load_nodes_missing_file_raises():
    with pytest.raises(NodeEmbedderError):
        load_nodes(graph_dir=tempfile.mkdtemp())


def test_load_nodes_rejects_duplicate_ids(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    nodes = [
        {"id": "x", "type": "function", "name": "x", "file": None, "lineno": None},
        {"id": "x", "type": "function", "name": "x2", "file": None, "lineno": None},
    ]
    (graph_dir / "nodes.json").write_text(json.dumps(nodes))
    with pytest.raises(NodeEmbedderError):
        load_nodes(graph_dir=str(graph_dir))


def test_full_pipeline_end_to_end_with_fake_embedder_and_real_store():
    """Exercises nodes.json -> text -> (fake) embed -> store -> retrieve."""
    node_ids, matrix, _stats = generate_embeddings(
        graph_dir=SAMPLE_REPO_GRAPH_DIR, embedder=FakeEmbedder(embedding_dim=16), progress=False
    )
    with tempfile.TemporaryDirectory() as tmp:
        store = EmbeddingStore(tmp)
        store.save(node_ids, matrix)

        validation = store.validate_against_node_ids(node_ids)
        assert validation["missing"] == []
        assert validation["extra"] == []

        for node_id, row in zip(node_ids, matrix):
            np.testing.assert_array_equal(store.get_embedding(node_id), row)


# ---------------------------------------------------------------------------
# Real CodeBERT model - integration tests, skipped unless torch/transformers
# are installed. Run explicitly with: pytest -m model
# ---------------------------------------------------------------------------


@pytest.mark.model
@requires_model
def test_real_codebert_wrapper_loads_and_reports_hidden_size():
    from src.embeddings.codebert import CodeBERTEmbedder

    embedder = CodeBERTEmbedder()
    assert embedder.embedding_dim == 768


@pytest.mark.model
@requires_model
def test_real_codebert_embedding_shape_for_small_snippet():
    from src.embeddings.codebert import CodeBERTEmbedder

    embedder = CodeBERTEmbedder()
    vec = embedder.embed("def add(a, b):\n    return a + b")
    assert vec.shape == (768,)


@pytest.mark.model
@requires_model
def test_real_codebert_padding_does_not_change_pooled_output():
    from src.embeddings.codebert import CodeBERTEmbedder

    embedder = CodeBERTEmbedder()
    short = "def add(a, b): return a + b"
    long_batch = [short, "def much_longer_function_name_padding_filler(x, y, z):\n    return x + y + z"]

    # Embed `short` alone (no padding needed) vs. in a batch where it gets
    # padded to match the longer sequence. Masked mean pooling should make
    # the two nearly identical - padding tokens must not leak into the mean.
    solo = embedder.embed(short)
    batched = embedder.embed_batch(long_batch)[0]

    assert np.allclose(solo, batched, atol=1e-4)


@pytest.mark.model
@requires_model
def test_real_pipeline_against_sample_repo_produces_8x768():
    node_ids, matrix, stats = generate_embeddings(graph_dir=SAMPLE_REPO_GRAPH_DIR, progress=False)
    assert matrix.shape == (8, 768)
    assert stats["embedding_dim"] == 768
    assert len(set(node_ids)) == 8
