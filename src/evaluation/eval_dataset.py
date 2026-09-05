"""Phase 9 held-out evaluation dataset: (intent_string, ground_truth_ids) pairs
disjoint from the Phase 8 training pairs.

Two sources, combined by default:

1. **Synthetic held-out pairs** - reuses Phase 8's own
   `simulated_data.generate_simulated_pairs()` generator, but with a
   different seed than training (`DEFAULT_HOLDOUT_SEED` != Phase 8's
   `DEFAULT_SEED=42`). This tests *novel phrasing* of an intent about a
   file the model has seen positives for during training - see
   `assert_disjoint_from_training()` below for how "held out" is verified,
   and README.md, "Phase 9 design decisions", for what this axis of
   held-out-ness does and does not tell you.

2. **Hand-crafted pairs** - written specifically against `sample_repo`'s 8
   nodes, deliberately covering ground the synthetic generator can't:
   individual functions never used as the *sole* positive during training
   (e.g. `verify_password`), and genuinely cross-module positive sets
   (nodes from both `auth.py` and `database.py` together) that
   `generate_simulated_pairs()` can never produce, since it only ever
   groups positives from a single file.

Both sources return ground_truth_ids as a `set[str]` (not a list) - order
never matters for a ground-truth set, and `set` makes membership checks in
metrics.py O(1) instead of O(n).
"""
from src.training.simulated_data import DEFAULT_SEED as TRAIN_SEED
from src.training.simulated_data import DEFAULT_GRAPH_DIR, generate_simulated_pairs

DEFAULT_HOLDOUT_SEED = 1  # != TRAIN_SEED (42) - verified disjoint below, see module tests

# Hand-crafted for sample_repo's 8 nodes (data/graphs/nodes.json). Two of
# these are deliberately cross-module (span both auth.py and database.py) -
# a combination the training pairs, which are grouped strictly per-file,
# never contain. See src.training.simulated_data.generate_simulated_pairs -
# it only ever samples positives from within a single file's node list.
HAND_CRAFTED_PAIRS = [
    ("Fix the password verification bug", {"function:auth.verify_password"}),
    ("Document the auth module's public API", {"module:auth"}),
    (
        "Trace how login credentials flow into the database user lookup",
        {"function:auth.login", "function:database.get_user"},  # cross-module
    ),
    (
        "Audit every place user data enters or leaves the system",
        {"function:auth.login", "function:database.get_user", "function:database.__init__"},  # cross-module
    ),
]


class EvalDatasetError(Exception):
    """Raised when a held-out pair references a node ID not in the graph,
    or when the synthetic generator fails to stay disjoint from training."""


def assert_disjoint_from_training(holdout_pairs, graph_dir=DEFAULT_GRAPH_DIR, train_seed=TRAIN_SEED):
    """Raise EvalDatasetError if any holdout intent string exactly matches
    a training-pair intent string.

    This only checks intent *text* - it does not (and cannot) guarantee
    the ground-truth node sets are also disjoint, since a differently-
    phrased held-out intent about the same file will legitimately target
    overlapping nodes. That overlap is expected and is discussed in
    README.md's generalization-vs-memorization analysis; what this
    function guards against is the much cheaper mistake of accidentally
    re-testing on a verbatim training intent.
    """
    train_intents = {intent for intent, _ in generate_simulated_pairs(graph_dir=graph_dir, seed=train_seed)}
    collisions = [intent for intent, _ in holdout_pairs if intent in train_intents]
    if collisions:
        raise EvalDatasetError(
            f"Held-out intent(s) collide verbatim with training-seed ({train_seed}) intents: {collisions}"
        )


def _validate_node_ids(pairs, graph_dir):
    """Raise EvalDatasetError if any pair references a node ID not present
    in graph_dir/nodes.json - catches typos in HAND_CRAFTED_PAIRS early."""
    import json
    import os

    with open(os.path.join(graph_dir, "nodes.json")) as f:
        valid_ids = {n["id"] for n in json.load(f)}

    for intent_text, ground_truth_ids in pairs:
        unknown = set(ground_truth_ids) - valid_ids
        if unknown:
            raise EvalDatasetError(f"Held-out pair {intent_text!r} references unknown node id(s): {sorted(unknown)}")


def generate_synthetic_holdout_pairs(graph_dir=DEFAULT_GRAPH_DIR, seed=DEFAULT_HOLDOUT_SEED, train_seed=TRAIN_SEED):
    """Synthetic held-out pairs: same generator as Phase 8 training, but a
    different seed. Verified disjoint (by intent text) from `train_seed`'s
    pairs before returning.

    Returns list[tuple[str, set[str]]].
    """
    pairs = generate_simulated_pairs(graph_dir=graph_dir, seed=seed)
    assert_disjoint_from_training(pairs, graph_dir=graph_dir, train_seed=train_seed)
    return [(intent, set(positive_ids)) for intent, positive_ids in pairs]


def load_holdout_pairs(
    graph_dir=DEFAULT_GRAPH_DIR,
    include_synthetic=True,
    include_hand_crafted=True,
    synthetic_seed=DEFAULT_HOLDOUT_SEED,
    train_seed=TRAIN_SEED,
):
    """Assemble the full Phase 9 held-out evaluation set.

    Returns list[tuple[str, set[str]]] - (intent_text, ground_truth_ids).

    Raises EvalDatasetError if any pair (from either source) references a
    node ID that doesn't exist in graph_dir/nodes.json, or if the synthetic
    pairs collide verbatim with the training intents.
    """
    pairs = []
    if include_synthetic:
        pairs.extend(generate_synthetic_holdout_pairs(graph_dir=graph_dir, seed=synthetic_seed, train_seed=train_seed))
    if include_hand_crafted:
        pairs.extend(HAND_CRAFTED_PAIRS)

    if not pairs:
        raise EvalDatasetError("load_holdout_pairs: both include_synthetic and include_hand_crafted are False")

    _validate_node_ids(pairs, graph_dir)
    return pairs
