"""Phase 15, Sub-phase 1 tests for `src.pipeline.predict.predict_pretrained()`.

The test that actually matters here isn't "does the function run" - it's
proving the core architectural claim end to end: a checkpoint built for
one graph's shape loads and runs correctly against a DIFFERENTLY-SIZED
graph, rather than just asserting that in a docstring. If
`load_checkpoint()` or `RGCNModel.forward()` secretly depended on node
count anywhere, this test would fail with a shape-mismatch error instead
of returning one prediction per node in the SECOND graph.
"""
import os

import pytest

torch = pytest.importorskip("torch", reason="predict_pretrained builds RGCNModel/IntentProjectionHead")

from src.evaluation.hash_embedder import HashEmbedder  # noqa: E402
from src.gnn.graph_dataset import load_graph_dataset  # noqa: E402
from src.gnn.rgcn import RGCNModel  # noqa: E402
from src.intent.prediction_head import IntentProjectionHead  # noqa: E402
from src.pipeline.predict import EmbedderMismatchError, predict_pretrained  # noqa: E402
from src.pipeline.registry import ModelRegistry  # noqa: E402
from src.real_repo import pipeline as real_repo_pipeline  # noqa: E402
from src.training.checkpoint import save_checkpoint  # noqa: E402


def _paths(data_root):
    return real_repo_pipeline._paths(data_root)  # noqa: SLF001 - shared internal helper, same pattern as nodes.py


def test_predict_pretrained_works_across_differently_sized_graphs(tmp_path):
    """Builds a checkpoint shaped for tenacity's ~354-node graph (no
    actual gradient steps needed for this test - only the architecture
    needs to be real, since load_checkpoint()'s only requirement is
    matching shapes, not a trained-vs-untrained distinction), then scores
    the much smaller sample_repo graph with it via predict_pretrained() -
    exactly the "train on one repo, apply to another" scenario Phase 15
    exists for.
    """
    train_data_root = str(tmp_path / "train_side")
    real_repo_pipeline.ingest(source_dir="real_repo/source/tenacity/tenacity", data_root=train_data_root)
    real_repo_pipeline.embed(
        data_root=train_data_root, repo_root="real_repo/source/tenacity/tenacity", embedder=HashEmbedder()
    )

    train_paths = _paths(train_data_root)
    train_graph = load_graph_dataset(train_paths["graph_dir"], train_paths["embedding_dir"])
    assert len(train_graph.node_ids) > 100  # sanity: this really is the bigger graph

    rgcn_model = RGCNModel(relations=train_graph.relations, input_dim=train_graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    checkpoint_dir = str(tmp_path / "checkpoints")
    save_checkpoint(rgcn_model, prediction_head, checkpoint_dir)

    predict_data_root = str(tmp_path / "predict_side")
    result = predict_pretrained(
        source_dir="sample_repo",
        data_root=predict_data_root,
        checkpoint_dir=checkpoint_dir,
        intent_text="Refactor authentication flow",
        embedder="hash",
    )

    predict_paths = _paths(predict_data_root)
    predict_graph = load_graph_dataset(predict_paths["graph_dir"], predict_paths["embedding_dir"])
    assert len(predict_graph.node_ids) < len(train_graph.node_ids)  # confirms this really is the smaller graph
    assert len(result["predictions"]) == len(predict_graph.node_ids)
    assert os.path.exists(result["output_html"])

    # Every node in the smaller graph got scored - not a subset, not padded/truncated
    predicted_ids = {node_id for node_id, _score in result["predictions"]}
    assert predicted_ids == set(predict_graph.node_ids)


def test_predict_pretrained_raises_clear_error_for_missing_checkpoint(tmp_path):
    """No checkpoint at checkpoint_dir should surface a plain
    FileNotFoundError from torch.load(), not a confusing failure deeper
    in the scoring/rendering logic."""
    with pytest.raises(FileNotFoundError):
        predict_pretrained(
            source_dir="sample_repo",
            data_root=str(tmp_path / "data"),
            checkpoint_dir=str(tmp_path / "does-not-exist"),
            intent_text="anything",
            embedder="hash",
        )


def _build_and_register_checkpoint(tmp_path, embedder_label):
    """A minimal, architecturally-real checkpoint (sample_repo-sized -
    small and fast, unlike test_predict_pretrained_works_across_..._graphs
    above which deliberately uses the bigger tenacity graph), registered
    with `embedder_label` as the embedder it was "trained" with."""
    data_root = str(tmp_path / "train_side")
    real_repo_pipeline.ingest(source_dir="sample_repo", data_root=data_root)
    real_repo_pipeline.embed(data_root=data_root, repo_root="sample_repo", embedder=HashEmbedder())

    paths = real_repo_pipeline._paths(data_root)  # noqa: SLF001
    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    checkpoint_dir = str(tmp_path / "checkpoints")
    save_checkpoint(rgcn_model, prediction_head, checkpoint_dir)

    ModelRegistry().register(
        checkpoint_dir, source_repo="sample_repo", embedder=embedder_label,
        epochs=1, seed=1, lr=1e-3, mined_pair_count=1,
    )
    return checkpoint_dir


def test_predict_pretrained_refuses_on_registered_embedder_mismatch(tmp_path):
    """Constraint #1, enforced: a checkpoint registered as trained with
    embedder="hash" must refuse a --predict call requesting "real" -
    a mismatch here would not error downstream, it would just silently
    score with meaningless numbers (see EmbedderMismatchError's
    docstring), which is exactly what this refusal exists to prevent."""
    checkpoint_dir = _build_and_register_checkpoint(tmp_path, embedder_label="hash")

    with pytest.raises(EmbedderMismatchError):
        predict_pretrained(
            source_dir="sample_repo",
            data_root=str(tmp_path / "predict_side"),
            checkpoint_dir=checkpoint_dir,
            intent_text="anything",
            embedder="real",
        )


def test_predict_pretrained_succeeds_when_embedder_matches_registry(tmp_path):
    """The non-mismatch case must NOT be blocked - only a genuine
    disagreement should refuse."""
    checkpoint_dir = _build_and_register_checkpoint(tmp_path, embedder_label="hash")

    result = predict_pretrained(
        source_dir="sample_repo",
        data_root=str(tmp_path / "predict_side"),
        checkpoint_dir=checkpoint_dir,
        intent_text="anything",
        embedder="hash",
    )
    assert result["predictions"]


def test_predict_pretrained_allow_embedder_mismatch_bypasses_the_refusal(tmp_path):
    """The documented escape hatch: allow_embedder_mismatch=True must let
    a real mismatch through instead of refusing. Uses embedder="hash" on
    the calling side (not "real") purely so the test itself stays offline -
    the point under test is the bypass flag, not network access; a
    registered-as-"real" checkpoint being scored with "hash" is just as
    real a mismatch as the reverse."""
    checkpoint_dir = _build_and_register_checkpoint(tmp_path, embedder_label="real")

    result = predict_pretrained(
        source_dir="sample_repo",
        data_root=str(tmp_path / "predict_side"),
        checkpoint_dir=checkpoint_dir,
        intent_text="anything",
        embedder="hash",
        allow_embedder_mismatch=True,
    )
    assert result["predictions"]


def test_predict_pretrained_unregistered_checkpoint_is_never_blocked(tmp_path):
    """A checkpoint with no model.json (e.g. saved directly via
    save_checkpoint() without going through the registry, as in
    test_predict_pretrained_works_across_differently_sized_graphs above)
    has nothing recorded to compare against - the mismatch check must be
    a no-op for it, not a failure. Kept fully offline (embedder="hash"
    throughout) so this doesn't depend on huggingface.co access."""
    data_root = str(tmp_path / "train_side")
    real_repo_pipeline.ingest(source_dir="sample_repo", data_root=data_root)
    real_repo_pipeline.embed(data_root=data_root, repo_root="sample_repo", embedder=HashEmbedder())
    paths = real_repo_pipeline._paths(data_root)  # noqa: SLF001
    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    checkpoint_dir = str(tmp_path / "checkpoints")
    save_checkpoint(rgcn_model, prediction_head, checkpoint_dir)  # note: no registry.register() call

    result = predict_pretrained(
        source_dir="sample_repo",
        data_root=str(tmp_path / "predict_side"),
        checkpoint_dir=checkpoint_dir,
        intent_text="anything",
        embedder="hash",
    )
    assert result["predictions"]