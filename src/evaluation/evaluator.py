"""Phase 9 model evaluator: runs the full inference pipeline (RGCNModel ->
IntentProjectionHead -> ranking) against a held-out dataset and computes
macro-averaged ranking metrics, plus a trained-vs-untrained benchmark.

Scoring method defaults to "dot" (not "cosine", which is Phase 7's
inference-time default) - see README.md, "Phase 9 design decisions": raw
dot-product is literally what src.training.loss.contrastive_loss optimizes
against, so evaluating with the same objective the model was trained under
is what makes the trained-vs-untrained comparison meaningful. "cosine" is
still available via the `method` argument for anyone who wants it.
"""
import torch

from src.gnn.graph_dataset import DEFAULT_EMBEDDING_DIR, DEFAULT_GRAPH_DIR, load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead
from src.training.checkpoint import DEFAULT_CHECKPOINT_DIR, load_checkpoint
from src.evaluation.metrics import evaluate_ranking

DEFAULT_K_VALUES = [1, 3, 5]
DEFAULT_METHOD = "dot"


class ModelEvaluator:
    """Evaluates one (RGCNModel, IntentProjectionHead, IntentEncoder) triple
    against a held-out (intent, ground_truth_ids) dataset.

    `intent_encoder` is injectable (same pattern as IntentPredictor /
    ModelTrainer) so tests and offline runs can swap in a fake, network-free
    embedder without changing anything else about the evaluation.
    """

    def __init__(self, graph, rgcn_model, prediction_head, intent_encoder=None, method=DEFAULT_METHOD, k_values=None):
        self.graph = graph
        self.rgcn_model = rgcn_model
        self.prediction_head = prediction_head
        self.intent_encoder = intent_encoder if intent_encoder is not None else IntentEncoder()
        self.method = method
        self.k_values = list(k_values) if k_values is not None else list(DEFAULT_K_VALUES)

    def _node_representations(self):
        """Run the (frozen, eval-mode) R-GCN forward pass once. Not cached
        across calls - graph.features never changes within an evaluator's
        lifetime, but recomputing is cheap at this graph size and avoids
        any risk of serving a stale representation if the model's weights
        are mutated after construction (e.g. mid-test)."""
        self.rgcn_model.eval()
        with torch.no_grad():
            return self.rgcn_model(self.graph.features, self.graph.edge_index_by_relation)

    def rank(self, intent_text):
        """Return ranked [(node_id, score), ...] for one intent, descending by score."""
        node_representations = self._node_representations()
        intent_vector = self.intent_encoder.encode(intent_text)

        self.prediction_head.eval()
        with torch.no_grad():
            scores = self.prediction_head.score(intent_vector, node_representations, method=self.method)

        return sorted(zip(self.graph.node_ids, scores.tolist()), key=lambda pair: pair[1], reverse=True)

    def evaluate_query(self, intent_text, ground_truth_ids):
        """Rank one intent and score that ranking against `ground_truth_ids`.
        Returns the dict evaluate_ranking() produces (per-K precision/recall + MRR)."""
        ranked_ids = [node_id for node_id, _score in self.rank(intent_text)]
        return evaluate_ranking(ranked_ids, set(ground_truth_ids), k_values=self.k_values)

    def evaluate_dataset(self, pairs):
        """Evaluate every (intent_text, ground_truth_ids) pair in `pairs`
        and macro-average the results.

        Returns a dict:
            {"precision@K": ..., "recall@K": ... for each K in self.k_values,
             "mrr": ..., "num_queries": len(pairs),
             "per_query": [evaluate_query() dict for each pair, in order]}
        """
        if not pairs:
            raise ValueError("evaluate_dataset needs at least one (intent, ground_truth_ids) pair")

        per_query = [self.evaluate_query(intent_text, ground_truth_ids) for intent_text, ground_truth_ids in pairs]

        aggregate = {}
        for k in self.k_values:
            aggregate[f"precision@{k}"] = sum(q[f"precision@{k}"] for q in per_query) / len(per_query)
            aggregate[f"recall@{k}"] = sum(q[f"recall@{k}"] for q in per_query) / len(per_query)
        aggregate["mrr"] = sum(q["reciprocal_rank"] for q in per_query) / len(per_query)
        aggregate["num_queries"] = len(per_query)
        aggregate["per_query"] = per_query
        return aggregate


def _build_evaluator(
    graph_dir, embedding_dir, intent_encoder, method, k_values, seed, checkpoint_dir
):
    """Shared construction path for build_untrained_evaluator /
    build_trained_evaluator - same architecture either way, so any future
    architecture-defaults change only needs to happen in one place."""
    if seed is not None:
        torch.manual_seed(seed)
    graph = load_graph_dataset(graph_dir, embedding_dir)
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    if checkpoint_dir is not None:
        load_checkpoint(rgcn_model, prediction_head, checkpoint_dir=checkpoint_dir)
    return ModelEvaluator(graph, rgcn_model, prediction_head, intent_encoder=intent_encoder, method=method, k_values=k_values)


def build_untrained_evaluator(
    graph_dir=DEFAULT_GRAPH_DIR,
    embedding_dir=DEFAULT_EMBEDDING_DIR,
    intent_encoder=None,
    method=DEFAULT_METHOD,
    k_values=None,
    seed=None,
):
    """Fresh, randomly-initialized RGCNModel + IntentProjectionHead - the
    "untrained baseline" half of the Phase 9 benchmark comparison.

    `seed`, if given, seeds torch's global RNG before construction, purely
    so a specific baseline run is reproducible for a test or a report - it
    is not otherwise meaningful (an untrained baseline's exact random
    weights aren't a claim about anything).
    """
    return _build_evaluator(graph_dir, embedding_dir, intent_encoder, method, k_values, seed, checkpoint_dir=None)


def build_trained_evaluator(
    graph_dir=DEFAULT_GRAPH_DIR,
    embedding_dir=DEFAULT_EMBEDDING_DIR,
    checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
    intent_encoder=None,
    method=DEFAULT_METHOD,
    k_values=None,
):
    """Same architecture as build_untrained_evaluator, loaded with the
    Phase 8 checkpoint from `checkpoint_dir` - the "trained model" half of
    the comparison."""
    return _build_evaluator(graph_dir, embedding_dir, intent_encoder, method, k_values, seed=None, checkpoint_dir=checkpoint_dir)


def compare_trained_vs_untrained(
    pairs,
    graph_dir=DEFAULT_GRAPH_DIR,
    embedding_dir=DEFAULT_EMBEDDING_DIR,
    checkpoint_dir=DEFAULT_CHECKPOINT_DIR,
    intent_encoder=None,
    method=DEFAULT_METHOD,
    k_values=None,
    untrained_seed=None,
):
    """Evaluate `pairs` under both an untrained baseline and the trained
    checkpoint, and return a comparative summary.

    A single `intent_encoder` is constructed once (if none is given) and
    shared by both evaluators, rather than each building its own - with the
    real CodeBERT-backed IntentEncoder this avoids loading the model twice
    for what is otherwise the same intent text encoded the same way.

    Returns:
        {
            "untrained": <evaluate_dataset() dict>,
            "trained": <evaluate_dataset() dict>,
            "delta": {metric: trained[metric] - untrained[metric], ...,
                      f"{metric}_pct": percent change (None if untrained value is 0)},
        }
    """
    if intent_encoder is None:
        intent_encoder = IntentEncoder()

    untrained_evaluator = build_untrained_evaluator(
        graph_dir, embedding_dir, intent_encoder=intent_encoder, method=method, k_values=k_values, seed=untrained_seed
    )
    trained_evaluator = build_trained_evaluator(
        graph_dir, embedding_dir, checkpoint_dir, intent_encoder=intent_encoder, method=method, k_values=k_values
    )

    untrained_metrics = untrained_evaluator.evaluate_dataset(pairs)
    trained_metrics = trained_evaluator.evaluate_dataset(pairs)

    metric_keys = [key for key in untrained_metrics if key not in ("per_query", "num_queries")]
    delta = {}
    for key in metric_keys:
        untrained_value = untrained_metrics[key]
        trained_value = trained_metrics[key]
        delta[key] = trained_value - untrained_value
        delta[f"{key}_pct"] = (
            ((trained_value - untrained_value) / untrained_value * 100.0) if untrained_value != 0 else None
        )

    return {"untrained": untrained_metrics, "trained": trained_metrics, "delta": delta}
