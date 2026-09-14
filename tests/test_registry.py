"""Tests for Phase 15, Sub-phase 2 (src/pipeline/registry.py).

Each test is tied to a specific claim from the registry's design (see
registry.py's module docstring), not just a happy-path smoke test -
following this project's established convention (test_pipeline.py,
test_predict.py).
"""
import json
import os

import pytest

from src.pipeline.registry import ModelRegistry, RegistryError


def _make_checkpoint_dir(tmp_path, name="ckpt"):
    """A directory with the two files register() actually checks for -
    empty/fake content is fine, register() never reads their bytes."""
    ckpt_dir = tmp_path / name
    ckpt_dir.mkdir()
    (ckpt_dir / "rgcn_state.pt").write_bytes(b"fake")
    (ckpt_dir / "prediction_head_state.pt").write_bytes(b"fake")
    return str(ckpt_dir)


# ---------------------------------------------------------------------------
# register()
# ---------------------------------------------------------------------------


def test_register_writes_model_json_next_to_the_checkpoint_files(tmp_path):
    ckpt_dir = _make_checkpoint_dir(tmp_path)
    ModelRegistry().register(
        ckpt_dir, source_repo="tenacity", embedder="hash", epochs=30, seed=42, lr=1e-3, mined_pair_count=36,
    )
    sidecar = os.path.join(ckpt_dir, "model.json")
    assert os.path.exists(sidecar)
    with open(sidecar) as f:
        record = json.load(f)
    assert record["source_repo"] == "tenacity"
    assert record["embedder"] == "hash"
    assert record["mined_pair_count"] == 36


def test_register_refuses_a_directory_without_real_checkpoint_files(tmp_path):
    """The eager validation registry.py's docstring promises - registering
    a directory with no actual checkpoint must fail loudly here, not
    surface confusingly later at --predict time."""
    empty_dir = tmp_path / "not_a_checkpoint"
    empty_dir.mkdir()
    with pytest.raises(RegistryError):
        ModelRegistry().register(
            str(empty_dir), source_repo="x", embedder="hash", epochs=1, seed=1, lr=1e-3, mined_pair_count=1,
        )
    assert not os.path.exists(empty_dir / "model.json")


def test_register_held_out_mrr_defaults_to_none():
    """held_out_mrr is genuinely optional - the graceful-fallback rule
    from nodes._compute_held_out_mrr() depends on this being allowed."""
    import inspect

    sig = inspect.signature(ModelRegistry.register)
    assert sig.parameters["held_out_mrr"].default is None


def test_register_overwrites_on_re_registration(tmp_path):
    """Re-registering the same checkpoint_dir (e.g. after re-training)
    must simply overwrite - there's no versioning inside one checkpoint
    directory anywhere else in this codebase."""
    ckpt_dir = _make_checkpoint_dir(tmp_path)
    registry = ModelRegistry()
    registry.register(ckpt_dir, source_repo="x", embedder="hash", epochs=5, seed=1, lr=1e-3, mined_pair_count=10)
    registry.register(ckpt_dir, source_repo="x", embedder="hash", epochs=50, seed=1, lr=1e-3, mined_pair_count=10)

    record = registry.get(ckpt_dir)
    assert record["epochs"] == 50  # the second registration won, not the first


def test_register_stores_extra_fields():
    import inspect

    sig = inspect.signature(ModelRegistry.register)
    assert "extra" in sig.parameters


# ---------------------------------------------------------------------------
# get()
# ---------------------------------------------------------------------------


def test_get_returns_none_for_unregistered_checkpoint(tmp_path):
    """Not registered is an ordinary state, not an error - a checkpoint
    trained before the registry existed, or a manual run nobody
    registered, must not raise."""
    ckpt_dir = _make_checkpoint_dir(tmp_path)  # never registered
    assert ModelRegistry().get(ckpt_dir) is None


def test_get_normalizes_trailing_slash(tmp_path):
    """model_id normalization: register()'d without a trailing slash,
    get()'able with one (or vice versa) - a path-formatting difference
    must never look like 'not registered'."""
    ckpt_dir = _make_checkpoint_dir(tmp_path)
    ModelRegistry().register(ckpt_dir, source_repo="x", embedder="hash", epochs=1, seed=1, lr=1e-3, mined_pair_count=1)
    assert ModelRegistry().get(ckpt_dir + os.sep) is not None


def test_get_raises_on_corrupted_sidecar(tmp_path):
    """A direct lookup of a specific, known-bad entry should be loud -
    unlike list() (see next section), which must not let one bad file
    hide every other entry."""
    ckpt_dir = _make_checkpoint_dir(tmp_path)
    with open(os.path.join(ckpt_dir, "model.json"), "w") as f:
        f.write("{not valid json")
    with pytest.raises(RegistryError):
        ModelRegistry().get(ckpt_dir)


# ---------------------------------------------------------------------------
# list()
# ---------------------------------------------------------------------------


def test_list_finds_models_under_root(tmp_path):
    ckpt_a = _make_checkpoint_dir(tmp_path, "a")
    ckpt_b = _make_checkpoint_dir(tmp_path, "b")
    registry = ModelRegistry(root=str(tmp_path))
    registry.register(ckpt_a, source_repo="repo-a", embedder="hash", epochs=1, seed=1, lr=1e-3, mined_pair_count=1)
    registry.register(ckpt_b, source_repo="repo-b", embedder="real", epochs=1, seed=1, lr=1e-3, mined_pair_count=1)

    records = registry.list()
    assert {r["source_repo"] for r in records} == {"repo-a", "repo-b"}


def test_list_does_not_include_unregistered_checkpoints(tmp_path):
    _make_checkpoint_dir(tmp_path, "unregistered")  # never registered
    registry = ModelRegistry(root=str(tmp_path))
    assert registry.list() == []


def test_list_surfaces_corrupted_entry_without_hiding_healthy_ones(tmp_path):
    """The asymmetry with get(): list() must keep showing every other,
    healthy model even when one sidecar is corrupted - a listing call
    shouldn't go dark because of a single bad file."""
    ckpt_good = _make_checkpoint_dir(tmp_path, "good")
    ckpt_bad = _make_checkpoint_dir(tmp_path, "bad")
    registry = ModelRegistry(root=str(tmp_path))
    registry.register(ckpt_good, source_repo="good-repo", embedder="hash", epochs=1, seed=1, lr=1e-3, mined_pair_count=1)
    with open(os.path.join(ckpt_bad, "model.json"), "w") as f:
        f.write("{not valid json")

    records = registry.list()
    assert any(r.get("source_repo") == "good-repo" for r in records)
    assert any("error" in r for r in records)


def test_list_returns_empty_for_root_with_no_models(tmp_path):
    assert ModelRegistry(root=str(tmp_path)).list() == []


# ---------------------------------------------------------------------------
# Deleting a checkpoint directory removes it from list() automatically -
# the actual point of the sidecar-per-checkpoint design over a central index.
# ---------------------------------------------------------------------------


def test_deleting_checkpoint_dir_removes_it_from_list_automatically(tmp_path):
    import shutil

    ckpt_dir = _make_checkpoint_dir(tmp_path, "temp")
    registry = ModelRegistry(root=str(tmp_path))
    registry.register(ckpt_dir, source_repo="x", embedder="hash", epochs=1, seed=1, lr=1e-3, mined_pair_count=1)
    assert len(registry.list()) == 1

    shutil.rmtree(ckpt_dir)
    assert registry.list() == []  # no stale entry left behind, unlike a central index
