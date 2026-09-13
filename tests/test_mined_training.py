"""Tests for Phase 13 (src/real_repo/mined_training.py, and the miner
threshold expansion in src/mining/commit_miner.py - most of the extraction
unit tests live in tests/test_commit_miner.py alongside Phase 12's
originals; this file covers mined_training.py's own contract plus the
end-to-end integration path).
"""
import pytest

from src.real_repo.mined_training import (
    DEFAULT_MINING_SOURCE_DIR,
    MINED_CHECKPOINT_DIR,
    build_mined_dataset,
)


# ---------------------------------------------------------------------------
# Unit tests: dataset construction and partitioning
# ---------------------------------------------------------------------------


def test_build_mined_dataset_yields_at_least_25_pairs():
    """Section 4C's acceptance criterion, exercised through the actual
    Phase 13 entry point (not just commit_miner.build_dataset directly)."""
    pairs, train, test = build_mined_dataset(persist=False)
    assert len(pairs) >= 25
    assert len(train) + len(test) == len(pairs)


def test_build_mined_dataset_train_test_disjoint():
    _pairs, train, test = build_mined_dataset(persist=False)
    train_intents = {intent for intent, _ in train}
    test_intents = {intent for intent, _ in test}
    assert train_intents.isdisjoint(test_intents)
    assert len(test) > 0  # a real held-out set, not an empty one


def test_build_mined_dataset_roughly_70_30_split():
    _pairs, train, test = build_mined_dataset(persist=False, test_fraction=0.3)
    ratio = len(train) / (len(train) + len(test))
    assert 0.6 <= ratio <= 0.8


def test_build_mined_dataset_deterministic():
    _pairs_a, train_a, test_a = build_mined_dataset(persist=False)
    _pairs_b, train_b, test_b = build_mined_dataset(persist=False)
    assert train_a == train_b
    assert test_a == test_b


def test_mined_checkpoint_dir_is_isolated_from_other_checkpoint_locations():
    """The Phase 13 'blast shield' requirement, pinned down as an actual
    assertion rather than just a docstring promise."""
    assert MINED_CHECKPOINT_DIR == "data/real_repo/checkpoints_mined"
    assert MINED_CHECKPOINT_DIR != "data/real_repo/checkpoints"
    assert MINED_CHECKPOINT_DIR != "data/checkpoints"


def test_mining_source_dir_is_the_repo_root_not_the_inner_package():
    """Regression guard for the actual bug hit while building this: mining
    needs the vendored repo's root (releasenotes/ lives there), not
    src.real_repo.pipeline.DEFAULT_SOURCE_DIR (the inner library package
    used for ingestion) - using the wrong one silently yields zero pairs
    rather than raising, so this is worth pinning down explicitly."""
    assert DEFAULT_MINING_SOURCE_DIR == "real_repo/source/tenacity"
    assert not DEFAULT_MINING_SOURCE_DIR.endswith("/tenacity/tenacity")


# ---------------------------------------------------------------------------
# Integration test: full mined-vs-simulated training + evaluation cycle,
# offline (HashEmbedder) for speed. Gated - trains two models end to end.
# ---------------------------------------------------------------------------


@pytest.mark.real_repo
def test_mined_vs_simulated_comparison_end_to_end_offline():
    from src.evaluation.hash_embedder import HashEmbedder
    from src.intent.intent_encoder import IntentEncoder
    from src.real_repo.mined_training import run_mined_vs_simulated_comparison

    result = run_mined_vs_simulated_comparison(
        intent_encoder=IntentEncoder(embedder=HashEmbedder()), epochs=5, seed=1
    )

    assert result["num_train_mined"] > 0
    assert result["num_train_simulated"] > 0
    assert result["num_test"] > 0

    for config_name in ("mined_trained", "simulated_trained", "untrained"):
        metrics = result[config_name]
        for k in (1, 3, 5):
            assert 0.0 <= metrics[f"precision@{k}"] <= 1.0
            assert 0.0 <= metrics[f"recall@{k}"] <= 1.0
        assert 0.0 <= metrics["mrr"] <= 1.0


@pytest.mark.real_repo
def test_mined_training_checkpoint_saved_to_isolated_dir(tmp_path):
    import os

    from src.evaluation.hash_embedder import HashEmbedder
    from src.gnn.graph_dataset import load_graph_dataset
    from src.intent.intent_encoder import IntentEncoder
    from src.real_repo.mined_training import build_mined_dataset, train_on_pairs
    from src.real_repo.pipeline import _paths

    paths = _paths()
    _pairs, train_pairs, _test_pairs = build_mined_dataset(persist=False)
    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])

    checkpoint_dir = str(tmp_path / "checkpoints_mined_test")
    _trainer, epoch_losses = train_on_pairs(
        graph, train_pairs[:5], IntentEncoder(embedder=HashEmbedder()), epochs=2, checkpoint_dir=checkpoint_dir
    )
    assert len(epoch_losses) == 2
    assert os.path.exists(os.path.join(checkpoint_dir, "rgcn_state.pt"))
    assert os.path.exists(os.path.join(checkpoint_dir, "prediction_head_state.pt"))


@pytest.mark.real_repo
def test_multi_seed_tenacity_revalidation_offline():
    """Assert the multi-seed path runs cleanly and every aggregated metric
    lands in [0, 1] - the actual reproduction of Section 4C's multi-seed
    requirement, kept fast (2 seeds, few epochs) for CI."""
    from src.real_repo.report import run_multi_seed_tenacity

    aggregated, num_test = run_multi_seed_tenacity(seeds=(1, 2), epochs=5)
    assert num_test > 0
    for _config_name, metrics in aggregated.items():
        for _metric_name, stat in metrics.items():
            assert 0.0 <= stat["mean"] <= 1.0
            assert stat["stdev"] >= 0.0
            assert len(stat["values"]) == 2
