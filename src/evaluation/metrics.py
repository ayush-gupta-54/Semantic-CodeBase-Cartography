"""Phase 9 ranking metrics: standalone Precision@K, Recall@K, and
(Mean) Reciprocal Rank functions for evaluating a ranked node-ID list
against a ground-truth positive set.

Every function here is a pure function on plain Python data (lists/sets of
strings) - no torch, no model, no I/O - so they can be unit-tested against
known-answer cases independently of anything model-related, and reused by
`evaluator.py` without it needing to duplicate this logic.
"""


def precision_at_k(ranked_node_ids, ground_truth_ids, k):
    """Fraction of the top-K predicted nodes that are in the ground-truth set.

    Edge cases (all return 0.0):
        - k <= 0
        - ranked_node_ids is empty
        - ground_truth_ids is empty

    K larger than len(ranked_node_ids): the "top K" slice is simply
    shorter than K (Python slicing already does this), and precision is
    computed over however many predictions actually exist - dividing by a
    K the model couldn't possibly have filled would penalize a short
    ranked list for reasons unrelated to prediction quality. This is a
    deliberate choice: see README.md, "Phase 9 design decisions", for the
    alternative (dividing by K itself) and why it was rejected here.
    """
    if k <= 0 or not ranked_node_ids or not ground_truth_ids:
        return 0.0

    top_k = ranked_node_ids[:k]
    if not top_k:
        return 0.0

    hits = sum(1 for node_id in top_k if node_id in ground_truth_ids)
    return hits / len(top_k)


def recall_at_k(ranked_node_ids, ground_truth_ids, k):
    """Fraction of ground-truth positive nodes captured in the top-K predictions.

    Returns 0.0 if ground_truth_ids is empty (nothing to recall), or if
    k <= 0 or ranked_node_ids is empty.
    """
    if not ground_truth_ids:
        return 0.0
    if k <= 0 or not ranked_node_ids:
        return 0.0

    top_k = ranked_node_ids[:k]
    hits = sum(1 for node_id in top_k if node_id in ground_truth_ids)
    return hits / len(ground_truth_ids)


def reciprocal_rank(ranked_node_ids, ground_truth_ids):
    """1 / rank of the first relevant node in the ranking (1-indexed).

    Returns 0.0 if no ground-truth item appears anywhere in the ranking,
    or if either input is empty.
    """
    if not ranked_node_ids or not ground_truth_ids:
        return 0.0

    for rank, node_id in enumerate(ranked_node_ids, start=1):
        if node_id in ground_truth_ids:
            return 1.0 / rank
    return 0.0


def mean_reciprocal_rank(rankings, ground_truth_sets):
    """Macro-average of reciprocal_rank() across multiple queries.

    Args:
        rankings: list[list[str]] - one ranked node-ID list per query.
        ground_truth_sets: list[set[str]] - one ground-truth set per query,
            same order/length as `rankings`.

    Returns:
        float - 0.0 if `rankings` is empty (nothing to average).

    Raises:
        ValueError: if len(rankings) != len(ground_truth_sets) - a length
            mismatch means the two lists can't actually be paired up query
            by query, which is a caller bug worth surfacing loudly rather
            than silently zipping to the shorter one.
    """
    if len(rankings) != len(ground_truth_sets):
        raise ValueError(
            f"rankings ({len(rankings)}) and ground_truth_sets ({len(ground_truth_sets)}) "
            "must be the same length"
        )
    if not rankings:
        return 0.0

    scores = [reciprocal_rank(ranked, gt) for ranked, gt in zip(rankings, ground_truth_sets)]
    return sum(scores) / len(scores)


def evaluate_ranking(ranked_node_ids, ground_truth_ids, k_values=None):
    """Compute Precision@K and Recall@K for each K in k_values, plus the
    Reciprocal Rank, for a single query.

    Returns a dict, e.g. for k_values=[1, 3, 5]:
        {
            "precision@1": ..., "recall@1": ...,
            "precision@3": ..., "recall@3": ...,
            "precision@5": ..., "recall@5": ...,
            "reciprocal_rank": ...,
        }
    """
    k_values = list(k_values) if k_values is not None else [1, 3, 5]
    ground_truth_ids = set(ground_truth_ids)

    result = {}
    for k in k_values:
        result[f"precision@{k}"] = precision_at_k(ranked_node_ids, ground_truth_ids, k)
        result[f"recall@{k}"] = recall_at_k(ranked_node_ids, ground_truth_ids, k)
    result["reciprocal_rank"] = reciprocal_rank(ranked_node_ids, ground_truth_ids)
    return result
