"""Phase 10 expanded intent benchmark dataset: 15-20 semantically diverse,
hand-written developer intents against sample_repo's real 8 nodes, with a
deterministic 70/30 train/test split for the ablation suite.

This is deliberately separate from (not a replacement for) Phase 8's
templated `simulated_data.generate_simulated_pairs()` and Phase 9's
`eval_dataset.HAND_CRAFTED_PAIRS`:

  * Phase 8's generator produces templated, single-file-only intents -
    fine for proving the training mechanism, but not semantically varied.
  * Phase 9's 4 hand-crafted pairs exist to stress specific gaps in the
    Phase 8 generator (a node never used as a sole positive, cross-module
    positive sets) for a held-out *evaluation*.
  * Phase 10 needs enough intents, split into its own train/test halves,
    to actually *train* several ablation model variants from scratch and
    then compare them on a common held-out slice - a different job from
    either of the above, so it gets its own dataset rather than reusing
    Phase 8's training pairs or Phase 9's evaluation-only pairs directly.

All 8 sample_repo nodes appear in at least one pair below; several pairs
deliberately span both auth.py and database.py, since a real intent (e.g.
"the login path talks to the database") often does.
"""
import random

DEFAULT_SPLIT_SEED = 7
DEFAULT_TRAIN_RATIO = 0.7

# (intent_text, ground_truth_ids) - ground_truth_ids as list here (converted
# to set by callers), hand-written against data/graphs/nodes.json's 8 nodes:
#   module:auth, function:auth.verify_password, function:auth.authenticate,
#   function:auth.login, module:database, class:database.User,
#   function:database.__init__, function:database.get_user
EXPANDED_INTENTS = [
    ("Fix the password verification bug", ["function:auth.verify_password"]),
    ("Add rate limiting to the login flow", ["function:auth.login"]),
    (
        "Refactor authenticate to support multi-factor auth",
        ["function:auth.authenticate"],
    ),
    ("Document the auth module's public API", ["module:auth"]),
    ("Add password strength validation", ["function:auth.verify_password"]),
    (
        "Log every failed login attempt",
        ["function:auth.login", "function:auth.authenticate"],
    ),
    (
        "Follow how a user's login credentials reach the database lookup",
        ["function:auth.login", "function:database.get_user"],
    ),
    ("Add caching to the user database lookup", ["function:database.get_user"]),
    (
        "Add a new field to the User model",
        ["class:database.User", "function:database.__init__"],
    ),
    ("Initialize default user roles on account creation", ["function:database.__init__"]),
    (
        "Optimize the database query layer",
        ["module:database", "function:database.get_user"],
    ),
    ("Rename the User class fields for clarity", ["class:database.User"]),
    (
        "Find every function that touches raw user data",
        [
            "function:auth.login",
            "function:database.get_user",
            "function:database.__init__",
        ],
    ),
    (
        "Harden authentication against timing attacks",
        ["function:auth.verify_password", "function:auth.authenticate"],
    ),
    (
        "Write unit tests for the login and authentication flow",
        ["function:auth.login", "function:auth.authenticate"],
    ),
    (
        "Add a docstring to every function in database.py",
        ["module:database", "function:database.__init__", "function:database.get_user"],
    ),
    ("Migrate the User class to use a dataclass", ["class:database.User"]),
    (
        "Ensure authenticate properly propagates database errors",
        ["function:auth.authenticate", "function:database.get_user"],
    ),
]


def split_dataset(pairs=None, train_ratio=DEFAULT_TRAIN_RATIO, seed=DEFAULT_SPLIT_SEED):
    """Deterministically split `pairs` into (train_pairs, test_pairs).

    A dedicated `random.Random(seed)` shuffles a copy of the *indices* (the
    input list itself is never mutated), then the first
    `round(len(pairs) * train_ratio)` shuffled entries become the train
    split and the rest become the test split. Same seed always produces
    the same split, so successive `run_ablations.py` runs compare
    configurations on the exact same held-out set.

    Args:
        pairs: list[tuple[str, list[str]]] - defaults to EXPANDED_INTENTS.
        train_ratio: fraction of pairs assigned to the train split.
        seed: seeds the shuffle.

    Returns:
        (train_pairs, test_pairs) - both list[tuple[str, list[str]]], in
        shuffled (not original) order.
    """
    pairs = list(pairs) if pairs is not None else list(EXPANDED_INTENTS)
    if not pairs:
        raise ValueError("split_dataset needs at least one pair")

    rng = random.Random(seed)
    indices = list(range(len(pairs)))
    rng.shuffle(indices)

    split_point = round(len(pairs) * train_ratio)
    train_indices, test_indices = indices[:split_point], indices[split_point:]

    train_pairs = [pairs[i] for i in train_indices]
    test_pairs = [pairs[i] for i in test_indices]
    return train_pairs, test_pairs
