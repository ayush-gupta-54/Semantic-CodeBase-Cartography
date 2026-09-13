"""Phase 14 tests.

Section 5.1/5.2's DAG-logic and caching tests exercise
`src.pipeline.orchestrator` directly with small fake nodes and files under
`tmp_path` - this file has NO torch dependency and runs in every
environment, including one with no `torch`/`transformers` installed,
since the orchestrator itself is pure Python/stdlib (see orchestrator.py's
own docstring: it contains no parsing/embedding/GNN logic).

The node-wiring tests at the bottom (`TestBuildNodes*`) exercise
`src.pipeline.nodes.build_nodes()`'s structure (names, dependency edges,
which nodes are opaque/non-reproducible) without actually running any
node's `run_fn` - constructing the Node objects only touches
`src.gnn.rgcn` etc. at import time (for `RGCNModel`), so this half is
gated behind `pytest.importorskip("torch")`, consistent with this
project's existing pattern of skipping torch/network-gated tests rather
than failing collection outright.
"""
import json
import os
import time

import pytest

from src.pipeline.orchestrator import (
    Node,
    OrchestratorError,
    fingerprint_config,
    read_meta,
    run_pipeline,
    should_skip,
    topological_order,
    write_meta,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _touch(path, content="x"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _make_node(name, tmp_path, depends_on=None, inputs=None, outputs=None, config=None, **kwargs):
    """A fake node whose run_fn just writes its outputs and records that it
    ran (via a mutable `calls` list, returned alongside the node)."""
    calls = []
    outputs = outputs if outputs is not None else [str(tmp_path / f"{name}.out")]

    def run_fn(cfg):
        calls.append(cfg)
        for path in outputs:
            _touch(path, content=json.dumps(cfg, default=str))

    node = Node(
        name=name,
        depends_on=depends_on or [],
        inputs=inputs or [],
        outputs=outputs,
        run_fn=run_fn,
        config_fn=(lambda: config) if config is not None else dict,
        **kwargs,
    )
    return node, calls


# ---------------------------------------------------------------------------
# Section 5.1: DAG logic
# ---------------------------------------------------------------------------


def test_topological_order_respects_dependencies(tmp_path):
    a, _ = _make_node("a", tmp_path)
    b, _ = _make_node("b", tmp_path, depends_on=["a"])
    c, _ = _make_node("c", tmp_path, depends_on=["a", "b"])
    nodes = {"c": c, "a": a, "b": b}  # deliberately out of order

    order = topological_order(nodes)

    assert order.index("a") < order.index("b") < order.index("c")


def test_topological_order_detects_cycle(tmp_path):
    a, _ = _make_node("a", tmp_path, depends_on=["b"])
    b, _ = _make_node("b", tmp_path, depends_on=["a"])
    nodes = {"a": a, "b": b}

    with pytest.raises(OrchestratorError):
        topological_order(nodes)


def test_run_pipeline_executes_in_dependency_order(tmp_path):
    execution_order = []

    def make(name, depends_on):
        node, calls = _make_node(name, tmp_path, depends_on=depends_on)
        original_run_fn = node.run_fn

        def run_fn(cfg):
            execution_order.append(name)
            original_run_fn(cfg)

        node.run_fn = run_fn
        return node

    nodes = {
        "ingest": make("ingest", []),
        "embed": make("embed", ["ingest"]),
        "gnn": make("gnn", ["embed"]),
    }

    run_pipeline(nodes, verbose=False)

    assert execution_order == ["ingest", "embed", "gnn"]


def test_run_pipeline_target_stage_only_runs_its_dependency_prefix(tmp_path):
    execution_order = []

    def make(name, depends_on):
        node, _ = _make_node(name, tmp_path, depends_on=depends_on)
        original_run_fn = node.run_fn

        def run_fn(cfg):
            execution_order.append(name)
            original_run_fn(cfg)

        node.run_fn = run_fn
        return node

    nodes = {
        "ingest": make("ingest", []),
        "embed": make("embed", ["ingest"]),
        "gnn": make("gnn", ["embed"]),
        "mine": make("mine", ["embed"]),
    }

    run_pipeline(nodes, target_stage="gnn", verbose=False)

    assert execution_order == ["ingest", "embed", "gnn"]
    assert "mine" not in execution_order


def test_run_pipeline_unknown_stage_raises():
    with pytest.raises(OrchestratorError):
        run_pipeline({}, target_stage="does-not-exist", verbose=False)


def test_run_pipeline_stage_cutoff_excludes_sibling_branches(tmp_path):
    """Regression test for a real bug: `--stage train` on the actual node
    graph also ran `ablate`, a sibling of `train` off `embed`, purely
    because `ablate` happened to land earlier than `train` in the
    flattened topological order. The cutoff must be the transitive
    dependency closure of the target stage, not a flat prefix."""
    execution_order = []

    def make(name, depends_on):
        node, _ = _make_node(name, tmp_path, depends_on=depends_on)
        original_run_fn = node.run_fn

        def run_fn(cfg):
            execution_order.append(name)
            original_run_fn(cfg)

        node.run_fn = run_fn
        return node

    # Mirrors the real graph's shape: ingest -> embed -+-> gnn
    #                                                   +-> ablate (sibling)
    #                                                   +-> mine -> train
    nodes = {
        "ingest": make("ingest", []),
        "embed": make("embed", ["ingest"]),
        "gnn": make("gnn", ["embed"]),
        "ablate": make("ablate", ["embed"]),
        "mine": make("mine", ["embed"]),
        "train": make("train", ["mine"]),
    }

    run_pipeline(nodes, target_stage="train", verbose=False)

    assert set(execution_order) == {"ingest", "embed", "mine", "train"}
    assert "ablate" not in execution_order
    assert "gnn" not in execution_order


# ---------------------------------------------------------------------------
# Section 5.2: caching
# ---------------------------------------------------------------------------


def test_should_skip_when_output_missing(tmp_path):
    node, _ = _make_node("n", tmp_path, outputs=[str(tmp_path / "missing.out")])
    skip, reason = should_skip(node, force=False)
    assert skip is False
    assert "missing" in reason


def test_should_skip_true_when_fresh_and_fingerprint_matches(tmp_path):
    output = str(tmp_path / "n.out")
    config = {"seed": 42}
    write_meta(output, config)
    _touch(output)  # exists, and (for this test) no inputs to be "newer"

    node, _ = _make_node("n", tmp_path, outputs=[output], config=config)
    skip, reason = should_skip(node, force=False)

    assert skip is True
    assert reason == "cached"


def test_should_skip_false_on_fingerprint_mismatch_even_if_file_is_fresh(tmp_path):
    output = str(tmp_path / "n.out")
    write_meta(output, {"seed": 42})
    _touch(output)

    node, _ = _make_node("n", tmp_path, outputs=[output], config={"seed": 999})
    skip, reason = should_skip(node, force=False)

    assert skip is False
    assert "fingerprint" in reason


def test_should_skip_false_when_no_recorded_fingerprint(tmp_path):
    output = str(tmp_path / "n.out")
    _touch(output)  # exists, but no .meta.json sidecar was ever written

    node, _ = _make_node("n", tmp_path, outputs=[output], config={"seed": 1})
    skip, reason = should_skip(node, force=False)

    assert skip is False
    assert "fingerprint" in reason


def test_should_skip_false_when_input_newer_than_output(tmp_path):
    output = str(tmp_path / "n.out")
    input_path = str(tmp_path / "n.in")
    config = {"seed": 1}

    _touch(output)
    write_meta(output, config)
    time.sleep(0.01)
    _touch(input_path)  # input written AFTER the output -> stale output

    node, _ = _make_node("n", tmp_path, inputs=[input_path], outputs=[output], config=config)
    skip, reason = should_skip(node, force=False)

    assert skip is False
    assert "newer" in reason


def test_should_skip_true_when_output_newer_than_input(tmp_path):
    output = str(tmp_path / "n.out")
    input_path = str(tmp_path / "n.in")
    config = {"seed": 1}

    _touch(input_path)
    time.sleep(0.01)
    _touch(output)
    write_meta(output, config)

    node, _ = _make_node("n", tmp_path, inputs=[input_path], outputs=[output], config=config)
    skip, reason = should_skip(node, force=False)

    assert skip is True


def test_force_always_reruns_even_when_cached(tmp_path):
    output = str(tmp_path / "n.out")
    config = {"seed": 1}
    _touch(output)
    write_meta(output, config)

    node, _ = _make_node("n", tmp_path, outputs=[output], config=config)
    skip, reason = should_skip(node, force=True)

    assert skip is False
    assert reason == "--force"


def test_non_reproducible_node_ignores_fingerprint_mismatch(tmp_path):
    """The GNN stage has no seed anywhere in its call chain - it must be
    cached by file freshness alone, never by a (nonexistent) fingerprint."""
    output = str(tmp_path / "n.out")
    write_meta(output, {"seed": 1})
    _touch(output)

    node, _ = _make_node("n", tmp_path, outputs=[output], config={"seed": 999}, reproducible=False)
    skip, reason = should_skip(node, force=False)

    assert skip is True  # a fingerprint "mismatch" is irrelevant here
    assert reason == "cached"


def test_run_pipeline_skips_cached_nodes_and_reruns_stale_ones(tmp_path):
    """End-to-end version of the two checks above, through run_pipeline()
    rather than should_skip() directly."""
    output_a = str(tmp_path / "a.out")
    output_b = str(tmp_path / "b.out")

    node_a, calls_a = _make_node("a", tmp_path, outputs=[output_a], config={"seed": 1})
    node_b, calls_b = _make_node("b", tmp_path, depends_on=["a"], outputs=[output_b], config={"seed": 1})
    nodes = {"a": node_a, "b": node_b}

    first = run_pipeline(nodes, verbose=False)
    assert first["a"]["ran"] is True
    assert first["b"]["ran"] is True
    assert len(calls_a) == 1
    assert len(calls_b) == 1

    second = run_pipeline(nodes, verbose=False)
    assert second["a"]["ran"] is False
    assert second["b"]["ran"] is False
    assert len(calls_a) == 1  # unchanged - genuinely skipped, not re-run
    assert len(calls_b) == 1

    # Re-run "a" with a different config fingerprint (e.g. a different
    # seed) - Section 6.3's scenario. "a" must re-run even though its file
    # is still fresh; "b" must then ALSO re-run because "a"'s output file
    # just changed underneath it (its input is now newer than its own,
    # still-cached-by-old-fingerprint output).
    node_a2, calls_a2 = _make_node("a", tmp_path, outputs=[output_a], config={"seed": 2})
    node_b2, calls_b2 = _make_node(
        "b", tmp_path, depends_on=["a"], inputs=[output_a], outputs=[output_b], config={"seed": 1}
    )
    nodes2 = {"a": node_a2, "b": node_b2}

    third = run_pipeline(nodes2, verbose=False)
    assert third["a"]["ran"] is True
    assert "fingerprint" in third["a"]["reason"]
    assert third["b"]["ran"] is True
    assert "newer" in third["b"]["reason"]


def test_fingerprint_config_is_order_independent():
    assert fingerprint_config({"a": 1, "b": 2}) == fingerprint_config({"b": 2, "a": 1})


def test_fingerprint_config_differs_on_value_change():
    assert fingerprint_config({"seed": 1}) != fingerprint_config({"seed": 2})


def test_read_meta_returns_none_for_missing_sidecar(tmp_path):
    assert read_meta(str(tmp_path / "does-not-exist.out")) is None


def test_read_meta_returns_none_for_corrupted_sidecar(tmp_path):
    output = str(tmp_path / "n.out")
    _touch(output)
    with open(output + ".meta.json", "w", encoding="utf-8") as f:
        f.write("{not valid json")
    assert read_meta(output) is None


# ---------------------------------------------------------------------------
# Node wiring (src.pipeline.nodes) - gated on torch being installed, same
# pattern this project already uses for other optional-dependency tests.
# ---------------------------------------------------------------------------

torch = pytest.importorskip("torch", reason="src.pipeline.nodes builds RGCNModel at Node-construction time")

from src.pipeline.nodes import _preserve_mtime, build_nodes, resolve_target  # noqa: E402


def test_preserve_mtime_restores_original_mtime_despite_a_rewrite(tmp_path):
    """Regression test for a real bug: evaluate's underlying
    `run_mined_vs_simulated_comparison()` rewrites `mined_pairs.json` as a
    side effect every time it runs (Phase 13's own `persist=True`
    default), which bumped that file's mtime past train's checkpoint and
    made train look stale on the next run for no real reason."""
    path = str(tmp_path / "mined_pairs.json")
    _touch(path, "original")
    original_mtime = os.path.getmtime(path)

    time.sleep(0.01)
    with _preserve_mtime(path):
        _touch(path, "rewritten-with-same-content-but-new-mtime")
        assert os.path.getmtime(path) != original_mtime  # confirm the rewrite really did bump it

    assert os.path.getmtime(path) == original_mtime


def test_preserve_mtime_is_a_noop_when_file_does_not_exist_yet(tmp_path):
    path = str(tmp_path / "does-not-exist-yet.json")
    with _preserve_mtime(path):
        _touch(path, "created inside the context")
    assert os.path.exists(path)  # doesn't erase a file created during the block


def test_build_nodes_wraps_both_evaluate_and_visualize_run_fns_with_preserve_mtime(monkeypatch, tmp_path):
    """Regression test for a bug found by a real run: `visualize`
    (`cartography_pipeline.run_cartography()` -> `mine_training_data()`)
    rewrites `mined_pairs.json` unconditionally (no `persist` flag exists
    on that path at all, unlike `mined_training.build_mined_dataset()`),
    with the exact same mtime-corrupts-train's-freshness-check
    consequence as evaluate's side effect. Both must be wrapped, not just
    evaluate."""
    import src.pipeline.nodes as nodes_module

    cfg = resolve_target("real_repo/source/tenacity", data_root=str(tmp_path))
    mined_pairs_path = os.path.join(cfg.data_root, "mined_pairs.json")
    _touch(mined_pairs_path, "original")
    original_mtime = os.path.getmtime(mined_pairs_path)

    def fake_run_cartography(**kwargs):
        time.sleep(0.02)
        _touch(mined_pairs_path, "rewritten-by-run_cartography")  # the real side effect

    def fake_run_mined_vs_simulated_comparison(**kwargs):
        time.sleep(0.02)
        _touch(mined_pairs_path, "rewritten-by-evaluate")  # the real side effect
        return {"fake": "result"}

    monkeypatch.setattr(nodes_module.cartography_pipeline, "run_cartography", fake_run_cartography)
    monkeypatch.setattr(
        nodes_module.mined_training, "run_mined_vs_simulated_comparison", fake_run_mined_vs_simulated_comparison
    )

    nodes = build_nodes(cfg)
    nodes["visualize"].run_fn({})
    assert os.path.getmtime(mined_pairs_path) == original_mtime, "visualize's side effect leaked through"

    nodes["evaluate"].run_fn({})
    assert os.path.getmtime(mined_pairs_path) == original_mtime, "evaluate's side effect leaked through"


class TestResolveTarget:
    def test_sample_repo_preset(self):
        cfg = resolve_target("sample_repo")
        assert cfg.source_dir == "sample_repo"
        assert cfg.data_root == "data"
        assert cfg.mining_source_dir is None

    def test_tenacity_preset(self):
        cfg = resolve_target("real_repo/source/tenacity")
        assert cfg.source_dir == "real_repo/source/tenacity/tenacity"
        assert cfg.data_root == "data/real_repo"
        assert cfg.mining_source_dir == "real_repo/source/tenacity"

    def test_data_root_override(self):
        cfg = resolve_target("real_repo/source/tenacity", data_root="data/custom")
        assert cfg.data_root == "data/custom"

    def test_unrecognized_target_without_data_root_raises(self):
        with pytest.raises(ValueError):
            resolve_target("some/other/repo")

    def test_unrecognized_target_with_data_root_is_accepted(self):
        cfg = resolve_target("some/other/repo", data_root="data/other")
        assert cfg.source_dir == "some/other/repo"
        assert cfg.mining_source_dir == "some/other/repo"


class TestBuildNodesStructure:
    def test_all_expected_stages_present(self):
        cfg = resolve_target("real_repo/source/tenacity")
        nodes = build_nodes(cfg)
        assert set(nodes) == {"ingest", "embed", "gnn", "mine", "train", "evaluate", "visualize", "ablate"}

    def test_gnn_is_a_leaf_not_on_the_mine_train_branch(self):
        """The key Section 2.6 finding: gnn depends on embed, but nothing
        downstream of mine/train depends on gnn."""
        cfg = resolve_target("real_repo/source/tenacity")
        nodes = build_nodes(cfg)
        assert nodes["gnn"].depends_on == ["embed"]
        for name in ("mine", "train", "evaluate", "visualize"):
            assert "gnn" not in nodes[name].depends_on

    def test_ablate_depends_only_on_embed(self):
        cfg = resolve_target("real_repo/source/tenacity")
        nodes = build_nodes(cfg)
        assert nodes["ablate"].depends_on == ["embed"]

    def test_opaque_nodes(self):
        cfg = resolve_target("real_repo/source/tenacity")
        nodes = build_nodes(cfg)
        assert nodes["evaluate"].opaque is True
        assert nodes["visualize"].opaque is True
        assert nodes["ablate"].opaque is True
        assert nodes["ingest"].opaque is False
        assert nodes["train"].opaque is False

    def test_gnn_node_is_marked_non_reproducible(self):
        cfg = resolve_target("real_repo/source/tenacity")
        nodes = build_nodes(cfg)
        assert nodes["gnn"].reproducible is False

    def test_topological_order_is_acyclic_for_real_graph(self):
        cfg = resolve_target("real_repo/source/tenacity")
        nodes = build_nodes(cfg)
        order = topological_order(nodes)  # raises OrchestratorError on a cycle
        assert order.index("ingest") < order.index("embed") < order.index("train") < order.index("evaluate")

    def test_train_checkpoint_dir_is_derived_from_this_runs_data_root(self):
        cfg = resolve_target("real_repo/source/tenacity", data_root="data/custom_root")
        nodes = build_nodes(cfg)
        assert all("data/custom_root/checkpoints_mined" in path for path in nodes["train"].outputs)