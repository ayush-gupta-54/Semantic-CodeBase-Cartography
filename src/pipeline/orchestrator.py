"""Phase 14: DAG-Orchestrated Pipeline - generic orchestration engine.

This module contains NO parsing/embedding/GNN/training/mining/visualization
logic of its own. Every `Node` below is a thin wrapper around an existing
Phase 1-13 function (see `src/pipeline/nodes.py` for the actual wiring
against this project's real entry points). This file only knows how to:

    1. hold a `Node` (name, dependencies, input/output file paths, a
       `run_fn`, and a `config_fn` describing this run's hyperparameters),
    2. decide whether a node's cached output can be reused, and
    3. execute a set of nodes in dependency order.

Caching decision (see `should_skip()`):
    A node is skipped only if BOTH hold:
      (a) every output file exists and is at least as new as every input
          file, AND
      (b) the `<primary_output>.meta.json` sidecar's recorded config
          fingerprint matches the fingerprint of the config being
          requested for this run.
    If either check fails - including a config fingerprint mismatch on an
    otherwise "fresh" file - the node re-runs.

Two real, pre-existing (not introduced by Phase 14) non-determinism facts
this design deliberately does NOT paper over:

  - RGCNModel / IntentProjectionHead weight initialization is unseeded
    everywhere in this codebase except inside `src.experiments.ablations`'s
    config builders. Every other `seed=` parameter you'll see wired below
    (ModelTrainer, `real_repo.pipeline.train()`, `mined_training.
    train_on_pairs()`) only seeds *negative sampling*, never model
    weight init. A config-fingerprint match on `seed` therefore only
    guarantees "the same negative-sampling schedule was requested" - not a
    bit-identical checkpoint. Nodes built on top of these functions are
    marked `reproducible=True` anyway (the fingerprint is still the right
    re-run trigger for "did the requested config change"), but this
    caveat is real and is repeated in README.md.
  - The GNN stage (`src.gnn.node_encoder`) exposes no seed parameter at
    any level of its call chain - it is fundamentally non-reproducible.
    Its Node is marked `reproducible=False`: it is cached by file
    freshness alone, since there is nothing meaningful to fingerprint.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import Callable, Optional


# ---------------------------------------------------------------------------
# Config fingerprinting
# ---------------------------------------------------------------------------


def fingerprint_config(config: dict) -> str:
    """Stable short hash of a JSON-serializable config dict.

    Key order never affects the result (`sort_keys=True`); non-JSON-native
    values (e.g. a class instance) fall back to `str()` via `default=str`
    so a caller can put things like an embedder object in a config dict
    without this raising.
    """
    encoded = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def meta_path_for(primary_output: str) -> str:
    return primary_output + ".meta.json"


def write_meta(primary_output: str, config: dict) -> None:
    parent = os.path.dirname(primary_output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(meta_path_for(primary_output), "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": config,
                "fingerprint": fingerprint_config(config),
                "written_at": time.time(),
            },
            f,
            indent=2,
            default=str,
        )


def read_meta(primary_output: str) -> Optional[dict]:
    path = meta_path_for(primary_output)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        # A corrupted/unreadable sidecar is treated as "no recorded
        # fingerprint" - should_skip() will then correctly decide to re-run
        # rather than raising in the middle of an orchestration run.
        return None


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


@dataclass
class Node:
    """One pipeline stage.

    Attributes:
        name: unique stage name (e.g. "embed").
        depends_on: list[str] of upstream node names.
        inputs: real filesystem paths this node reads. Used only for the
            file-freshness half of the cache check.
        outputs: real filesystem paths this node is expected to produce.
            `outputs[0]` is the "primary" output and carries the
            `.meta.json` fingerprint sidecar.
        run_fn: `(config: dict) -> None`. Performs the actual work - a
            thin call into an existing Phase 1-13 function - and is
            expected to have written every path in `outputs` by the time
            it returns.
        config_fn: `() -> dict`. Returns this run's fingerprint-relevant
            parameters (seeds, epochs, lr, source paths, embedder kind,
            ...). Called fresh every time (not memoized), since CLI flags
            can change between runs.
        opaque: True for a node that internally performs its own complete
            sweep across several sub-configurations/seeds in one call
            (Evaluate's mined-vs-simulated comparison, Visualize's
            mine->train->render, the ablation suite). An opaque node is
            still cached as a single unit exactly like any other node -
            "opaque" only means that *when it does run*, nothing inside
            it is independently cached, so it always executes in full.
        reproducible: False disables the config-fingerprint half of the
            cache check for this node (used for the GNN stage - see
            module docstring). Such a node is cached by file freshness
            alone.
    """

    name: str
    depends_on: list
    inputs: list
    outputs: list
    run_fn: Callable[[dict], None]
    config_fn: Callable[[], dict] = field(default=dict)
    opaque: bool = False
    reproducible: bool = True


class OrchestratorError(Exception):
    """Raised for cycle detection or other orchestration-level failures."""


# ---------------------------------------------------------------------------
# Caching decision
# ---------------------------------------------------------------------------


def _latest_mtime(paths):
    times = [os.path.getmtime(p) for p in paths if os.path.exists(p)]
    return max(times) if times else None


def _earliest_output_mtime(paths):
    """Returns the earliest mtime among `paths`, or None if any are missing
    (a missing output can never count as "fresh")."""
    times = []
    for p in paths:
        if not os.path.exists(p):
            return None
        times.append(os.path.getmtime(p))
    return min(times) if times else None


def should_skip(node: Node, force: bool) -> tuple:
    """Decide whether `node` can be skipped this run.

    Returns (skip: bool, reason: str) - `reason` is always set, on both
    branches, so callers can log/assert on *why* without re-deriving it.
    """
    if force:
        return False, "--force"

    if not node.outputs or not all(os.path.exists(p) for p in node.outputs):
        return False, "missing output(s)"

    requested_config = node.config_fn()

    if node.reproducible:
        meta = read_meta(node.outputs[0])
        if meta is None:
            return False, "no recorded config fingerprint"
        if meta.get("fingerprint") != fingerprint_config(requested_config):
            return False, "config fingerprint mismatch"

    if node.inputs:
        input_time = _latest_mtime(node.inputs)
        output_time = _earliest_output_mtime(node.outputs)
        if input_time is not None and output_time is not None and input_time > output_time:
            return False, "input(s) newer than output(s)"

    return True, "cached"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


def topological_order(nodes: dict) -> list:
    """nodes: dict[str, Node]. Returns stage names in dependency order.

    Raises OrchestratorError with the offending node(s) on a cycle, rather
    than letting `graphlib.CycleError` (whose message format isn't
    beginner-friendly) propagate directly.
    """
    ts = TopologicalSorter({name: node.depends_on for name, node in nodes.items()})
    try:
        return list(ts.static_order())
    except CycleError as exc:
        cycle_nodes = exc.args[1] if len(exc.args) > 1 else exc.args
        raise OrchestratorError(f"Cycle detected in pipeline graph: {cycle_nodes}") from exc


def _dependency_closure(nodes: dict, target: str) -> set:
    """Every node `target` transitively depends on, plus `target` itself.

    This is deliberately NOT "everything up to `target`'s position in the
    flattened topological order" - a flat prefix over-includes any sibling
    branch that happens to sort earlier than `target` even though `target`
    doesn't depend on it (this is exactly the bug where `--stage train`
    also ran `ablate`, a sibling of `train` off `embed`, only because
    `ablate` happened to land earlier in the flattened order).
    """
    closure = set()
    stack = [target]
    while stack:
        name = stack.pop()
        if name in closure:
            continue
        closure.add(name)
        stack.extend(nodes[name].depends_on)
    return closure


def run_pipeline(
    nodes: dict,
    target_stage: Optional[str] = None,
    force: bool = False,
    verbose: bool = True,
) -> dict:
    """Execute `nodes` (dict[str, Node]) in dependency order.

    Args:
        nodes: the full node set, e.g. from `pipeline.nodes.build_nodes()`.
        target_stage: if given, run only `target_stage` and everything it
            transitively depends on (its dependency prefix in topological
            order); `None` runs every node.
        force: bypass caching for every node that runs in this call.
        verbose: print a `[run]`/`[skip]` line per node.

    Returns:
        dict[str, dict] - `{node_name: {"ran": bool, "reason": str}}`, in
        execution order.

    Raises:
        OrchestratorError: on a dependency cycle, or an unknown
            `target_stage`.
    """
    order = topological_order(nodes)

    if target_stage is not None:
        if target_stage not in nodes:
            raise OrchestratorError(f"Unknown stage '{target_stage}'. Known stages: {list(nodes)}")
        closure = _dependency_closure(nodes, target_stage)
        order = [name for name in order if name in closure]

    results = {}
    for name in order:
        node = nodes[name]
        skip, reason = should_skip(node, force=force)

        if skip:
            if verbose:
                print(f"[skip]  {name:<10} ({reason})")
            results[name] = {"ran": False, "reason": reason}
            continue

        if verbose:
            print(f"[run]   {name:<10} ({reason})")
        config = node.config_fn()
        node.run_fn(config)
        if node.outputs:
            write_meta(node.outputs[0], config)
        results[name] = {"ran": True, "reason": reason}

    return results