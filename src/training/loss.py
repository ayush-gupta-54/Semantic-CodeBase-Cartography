"""Phase 8 contrastive loss: negative sampling + BCEWithLogitsLoss over raw
dot-product similarity scores.

Why dot-product-as-logit (not cosine) for training:
    BCEWithLogitsLoss expects a raw, unbounded logit - it applies sigmoid
    internally. Cosine similarity is already squashed into [-1, 1], which
    is a poor fit for that role: pushing an already-bounded, small-range
    value through another sigmoid saturates weakly and gives the optimizer
    a much smaller effective gradient than an unbounded dot product would.
    Raw dot-product similarity can grow or shrink freely as the projection
    head and R-GCN train, so its scale actually carries information the
    loss can use. See trainer.py / README.md for whether inference-time
    scoring should switch to match.

Why BCEWithLogitsLoss and not sigmoid() followed by BCELoss:
    Computing sigmoid and BCE as two separate ops is numerically unstable
    at the extremes - a very large or very negative logit can saturate a
    standalone sigmoid to exactly 0.0 or 1.0 in floating point, which then
    feeds log(0) = -inf into BCELoss. BCEWithLogitsLoss fuses the two using
    the log-sum-exp trick internally, so it never computes a saturating
    sigmoid on its own; PyTorch's own docs call this out as the numerically
    stable alternative for exactly this reason.
"""
import torch
import torch.nn as nn


def sample_negatives(all_node_ids, positive_ids, num_negatives, rng):
    """Sample up to `num_negatives` node ids that are not positive targets.

    "Not a positive target for this intent" is a label-space notion, not a
    graph-connectivity one: a sampled negative may still be directly
    connected (by a `calls`/`imports`/`contains`/`inherits` edge) to one of
    the positives or to other nodes near them in the graph. That's fine -
    "unconnected" here means "this intent doesn't target it", it does not
    mean "no graph edge exists between them". Those are different concepts
    and this function only encodes the former.

    Args:
        all_node_ids: list[str] - every node id in the graph.
        positive_ids: iterable[str] - this intent's positive targets.
        num_negatives: int - how many negative ids to sample.
        rng: a random.Random instance (caller controls the seed, so
            training runs stay reproducible).

    Returns:
        list[str] of length min(num_negatives, len(candidates)).
    """
    positive_set = set(positive_ids)
    candidates = [node_id for node_id in all_node_ids if node_id not in positive_set]
    if not candidates:
        return []
    num_negatives = min(num_negatives, len(candidates))
    return rng.sample(candidates, num_negatives)


def contrastive_loss(scores_by_node_id, positive_ids, negative_ids):
    """BCEWithLogitsLoss over one intent's positive- and negative-labeled scores.

    Args:
        scores_by_node_id: dict[str, torch.Tensor] - scalar raw dot-product
            similarity (logit) per node id; must contain every id in
            positive_ids and negative_ids.
        positive_ids: iterable[str] - label 1.
        negative_ids: iterable[str] - label 0.

    Returns:
        scalar torch.Tensor loss (keeps its grad_fn - callers backpropagate
        through it directly, they should not call .item() before that).
    """
    positive_ids = list(positive_ids)
    negative_ids = list(negative_ids)
    ids = positive_ids + negative_ids
    if not ids:
        raise ValueError("contrastive_loss needs at least one positive or negative id")

    logits = torch.stack([scores_by_node_id[node_id] for node_id in ids])
    targets = torch.tensor(
        [1.0] * len(positive_ids) + [0.0] * len(negative_ids),
        dtype=logits.dtype,
        device=logits.device,
    )

    loss_fn = nn.BCEWithLogitsLoss()
    return loss_fn(logits, targets)
