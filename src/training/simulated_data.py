"""Phase 8 dataset simulator: (intent_string, positive_node_ids) training pairs.

We don't have a real dataset of historical commits mapping natural-language
intents to the nodes they touched yet - that's a real product data source,
not something Phase 8 can invent from nothing. This module instead builds a
lightweight, reproducible simulator directly from a project's own graph
structure (`nodes.json`): nodes are grouped by the file they live in, and a
random subset of one file's nodes becomes the positive target set for a
templated intent string about that file. A single file's nodes are the
closest proxy we have, absent real commit history, for "things a developer
would touch together for one task".

Every random choice here goes through a dedicated `random.Random(seed)`
instance (never the global `random` module), so the generated pairs - and,
downstream, `src.training.trainer.ModelTrainer`'s per-step negative sampling,
which is seeded the same way - are reproducible across runs.
"""
import json
import os
import random

DEFAULT_SEED = 42
DEFAULT_GRAPH_DIR = "data/graphs"

# Templated so the same file can plausibly generate different-looking
# intents on different seeds/runs, without needing real intent text.
INTENT_TEMPLATES = [
    "Refactor the {module} module",
    "Update {module} implementation",
    "Fix a bug in {module}",
    "Add a new feature to {module}",
    "Improve error handling in {module}",
    "Optimize performance of {module}",
    "Add tests for {module}",
    "Document {module} behavior",
]


def _module_name_from_file(file_path):
    """'sample_repo/database.py' -> 'database'."""
    base = os.path.basename(file_path)
    return os.path.splitext(base)[0]


def load_nodes_by_file(graph_dir=DEFAULT_GRAPH_DIR):
    """Group node ids by the file they belong to.

    Nodes without a `file` field (e.g. unresolved `external` nodes) are
    skipped - there's no file-level intent that could plausibly target them.

    Returns:
        dict[str, list[str]] - file path -> node ids in that file, in
        `nodes.json` order.
    """
    nodes_path = os.path.join(graph_dir, "nodes.json")
    with open(nodes_path, "r") as f:
        nodes = json.load(f)

    by_file = {}
    for node in nodes:
        file = node.get("file")
        if not file:
            continue
        by_file.setdefault(file, []).append(node["id"])
    return by_file


def generate_simulated_pairs(graph_dir=DEFAULT_GRAPH_DIR, seed=DEFAULT_SEED, min_nodes_per_file=1, max_positives=None):
    """Generate one (intent_string, positive_node_ids) pair per file.

    Args:
        graph_dir: directory containing nodes.json.
        seed: seeds a dedicated random.Random instance used for every choice
            below, so the same seed always reproduces the same pairs.
        min_nodes_per_file: files with fewer nodes than this are skipped.
        max_positives: optional cap on how many nodes a single pair's
            positive set can contain. `None` (the default) preserves
            sample_repo-scale behavior exactly - a positive set can be as
            large as the whole file. At real-repo scale a file can hold
            dozens of nodes, and letting one pair's positive set be a random
            subset of all of them would blur "one task touches a handful of
            things" into "one task touches a third of this file" - capping
            keeps generated pairs a plausible task size regardless of how
            large any one file is.

    Returns:
        list[tuple[str, list[str]]], sorted by file path for determinism.
    """
    rng = random.Random(seed)
    by_file = load_nodes_by_file(graph_dir)

    pairs = []
    for file in sorted(by_file):
        node_ids = by_file[file]
        if len(node_ids) < min_nodes_per_file:
            continue

        module = _module_name_from_file(file)
        template = rng.choice(INTENT_TEMPLATES)
        intent = template.format(module=module)

        # A random non-empty subset of the file's nodes - a real intent
        # rarely touches literally every node in a file, so we don't force
        # the full set as the positive target. max_positives, if given,
        # additionally bounds how large that subset can be.
        upper_bound = min(len(node_ids), max_positives) if max_positives is not None else len(node_ids)
        k = rng.randint(1, upper_bound)
        positive_ids = sorted(rng.sample(node_ids, k))
        pairs.append((intent, positive_ids))

    return pairs
