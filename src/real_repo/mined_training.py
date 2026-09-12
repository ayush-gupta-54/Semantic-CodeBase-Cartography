"""Phase 13: train the Full Model architecture on real, mined intent pairs
(release-note-derived, src.mining.commit_miner) instead of Phase 8's
per-file simulated pairs - and evaluate both on the SAME mined test split,
to directly test Phase 11's open question: is `generate_simulated_pairs()`'s
per-file grouping "a proxy, not a real record of what changes together"?

Checkpoints from this module go to `data/real_repo/checkpoints_mined/` -
never `data/real_repo/checkpoints/` (reserved for whatever Phase 11/12
already put there) and never `data/checkpoints/` (sample_repo's own).
"""
import os

from src.evaluation.evaluator import ModelEvaluator
from src.gnn.graph_dataset import load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead
from src.mining.commit_miner import build_dataset, deterministic_split, save_dataset
from src.real_repo.pipeline import _paths
from src.training.simulated_data import generate_simulated_pairs
from src.training.trainer import ModelTrainer

DEFAULT_DATA_ROOT = "data/real_repo"
# NOTE: deliberately NOT src.real_repo.pipeline.DEFAULT_SOURCE_DIR - that
# points at the *inner* library package (real_repo/source/tenacity/tenacity,
# what gets ingested into the graph). releasenotes/notes/*.yaml lives one
# level up, at the vendored repo's actual root.
DEFAULT_MINING_SOURCE_DIR = "real_repo/source/tenacity"
MINED_CHECKPOINT_DIR = os.path.join(DEFAULT_DATA_ROOT, "checkpoints_mined")
DEFAULT_TEST_FRACTION = 0.3  # ~70/30, matching Phase 10/11's split convention


def build_mined_dataset(
    source_dir=DEFAULT_MINING_SOURCE_DIR,
    data_root=DEFAULT_DATA_ROOT,
    max_nodes=10,
    test_fraction=DEFAULT_TEST_FRACTION,
    persist=True,
):
    """Mine (intent, positive_node_ids) pairs from tenacity's release notes
    (src.mining.commit_miner.build_dataset - now reading features:/fixes:/
    upgrade:/other: sections, see commit_miner.py's RELEASE_NOTE_SECTIONS),
    split deterministically, and optionally persist to
    data_root/mined_pairs.json.

    Returns (all_pairs, train_pairs, test_pairs).
    """
    paths = _paths(data_root)
    nodes_path = os.path.join(paths["graph_dir"], "nodes.json")
    pairs = build_dataset(source_dir, nodes_path, max_nodes=max_nodes)
    if persist:
        save_dataset(pairs, os.path.join(data_root, "mined_pairs.json"))
    train_pairs, test_pairs = deterministic_split(pairs, test_fraction=test_fraction)
    return pairs, train_pairs, test_pairs


def _fresh_model(graph):
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    return rgcn_model, prediction_head


def train_on_pairs(graph, train_pairs, intent_encoder, epochs=30, seed=42, checkpoint_dir=None, num_negatives=None):
    """Train a fresh Full Model on `train_pairs` against the given (already
    loaded) graph. `checkpoint_dir=None` skips saving entirely - useful for
    the "train on simulated, evaluate on mined test" comparison run, which
    has no reason to persist a checkpoint of its own."""
    rgcn_model, prediction_head = _fresh_model(graph)
    trainer_kwargs = {"seed": seed}
    if checkpoint_dir is not None:
        trainer_kwargs["checkpoint_dir"] = checkpoint_dir
    if num_negatives is not None:
        trainer_kwargs["num_negatives"] = num_negatives
    trainer = ModelTrainer(graph, rgcn_model, prediction_head, intent_encoder=intent_encoder, **trainer_kwargs)
    epoch_losses = trainer.train(train_pairs, epochs=epochs, verbose=False)
    if checkpoint_dir is not None:
        trainer.save()
    return trainer, epoch_losses


def run_mined_vs_simulated_comparison(
    data_root=DEFAULT_DATA_ROOT,
    source_dir=DEFAULT_MINING_SOURCE_DIR,
    intent_encoder=None,
    epochs=30,
    seed=42,
    max_nodes=10,
    max_positives=6,
    k_values=None,
):
    """The core Phase 13 experiment: train on mined pairs vs. train on
    simulated pairs, evaluate BOTH on the same mined test split, plus an
    untrained baseline for reference.

    Returns a dict:
        {
            "mined_trained": <evaluate_dataset() dict>,
            "simulated_trained": <evaluate_dataset() dict>,
            "untrained": <evaluate_dataset() dict>,
            "num_train_mined": int, "num_train_simulated": int, "num_test": int,
        }
    All three configurations are evaluated on the exact same mined test
    split, so any difference between them reflects the training DATA, not
    a different evaluation set.
    """
    paths = _paths(data_root)
    intent_encoder = intent_encoder if intent_encoder is not None else IntentEncoder()

    _all_pairs, mined_train, mined_test = build_mined_dataset(
        source_dir=source_dir, data_root=data_root, max_nodes=max_nodes
    )
    simulated_train = generate_simulated_pairs(graph_dir=paths["graph_dir"], seed=seed, max_positives=max_positives)

    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])

    mined_trainer, _ = train_on_pairs(
        graph, mined_train, intent_encoder, epochs=epochs, seed=seed, checkpoint_dir=MINED_CHECKPOINT_DIR
    )
    simulated_trainer, _ = train_on_pairs(
        graph, simulated_train, intent_encoder, epochs=epochs, seed=seed, checkpoint_dir=None
    )
    untrained_rgcn, untrained_head = _fresh_model(graph)

    mined_evaluator = ModelEvaluator(
        graph, mined_trainer.rgcn_model, mined_trainer.prediction_head, intent_encoder=intent_encoder, k_values=k_values
    )
    simulated_evaluator = ModelEvaluator(
        graph, simulated_trainer.rgcn_model, simulated_trainer.prediction_head, intent_encoder=intent_encoder, k_values=k_values
    )
    untrained_evaluator = ModelEvaluator(
        graph, untrained_rgcn, untrained_head, intent_encoder=intent_encoder, k_values=k_values
    )

    return {
        "mined_trained": mined_evaluator.evaluate_dataset(mined_test),
        "simulated_trained": simulated_evaluator.evaluate_dataset(mined_test),
        "untrained": untrained_evaluator.evaluate_dataset(mined_test),
        "num_train_mined": len(mined_train),
        "num_train_simulated": len(simulated_train),
        "num_test": len(mined_test),
    }
