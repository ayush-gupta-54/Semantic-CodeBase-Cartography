"""Phase 8 training loop: contrastive optimization of RGCNModel +
IntentProjectionHead against simulated (intent, positive_node_ids) pairs.

Every step re-runs RGCNModel.forward(...) live, on Phase 4's frozen CodeBERT
features (data/embeddings/), with gradients enabled - never on
gnn_embeddings.npy, which is a detached, inference-time snapshot from an
untrained (Phase 6) forward pass with no gradient history back into
RGCNModel's weights. See graph_dataset.load_graph_dataset(), which loads the
Phase 4 features this trainer treats as fixed input.
"""
import random

import torch

from src.gnn.graph_dataset import DEFAULT_EMBEDDING_DIR, DEFAULT_GRAPH_DIR, load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead
from src.training.checkpoint import save_checkpoint
from src.training.loss import contrastive_loss, sample_negatives

DEFAULT_LR = 1e-3  # Adam's standard default; 0.01 is unusually high for Adam
# and risks unstable/non-convergent loss on a tiny synthetic dataset.
DEFAULT_NUM_NEGATIVES = 4
DEFAULT_SEED = 42


class ModelTrainer:
    """Orchestrates the Phase 8 contrastive training loop.

    Trains RGCNModel + IntentProjectionHead jointly. CodeBERT (via
    `intent_encoder`) stays frozen throughout - its parameters are never
    handed to the optimizer, and IntentEncoder.encode() returns a detached
    numpy vector by construction, so there's no accidental gradient path
    into it anyway.
    """

    def __init__(
        self,
        graph,
        rgcn_model,
        prediction_head,
        intent_encoder=None,
        lr=DEFAULT_LR,
        num_negatives=DEFAULT_NUM_NEGATIVES,
        seed=DEFAULT_SEED,
        checkpoint_dir="data/checkpoints",
    ):
        """
        Args:
            graph: a GraphData (src.gnn.graph_dataset.load_graph_dataset())
                - `graph.features` are Phase 4's frozen CodeBERT vectors,
                the fixed input to `rgcn_model` every step.
            rgcn_model: an RGCNModel instance (its parameters are trained).
            prediction_head: an IntentProjectionHead instance (its
                parameters are trained).
            intent_encoder: injectable IntentEncoder (or a fake with the
                same `.encode(text) -> (768,)` contract) - defaults to a
                real CodeBERT-backed IntentEncoder, same injection pattern
                Phase 7 uses for testability.
            lr: Adam learning rate.
            num_negatives: negatives sampled per positive training step.
            seed: seeds this trainer's own random.Random instance, used for
                negative sampling - kept separate from any global random
                state, and separate from (but the same value as, by
                default) the seed used to generate the simulated pairs, so
                a full training run is reproducible end to end.
            checkpoint_dir: where save() writes rgcn_state.pt /
                prediction_head_state.pt.
        """
        self.graph = graph
        self.rgcn_model = rgcn_model
        self.prediction_head = prediction_head
        self.intent_encoder = intent_encoder if intent_encoder is not None else IntentEncoder()
        self.num_negatives = num_negatives
        self.checkpoint_dir = checkpoint_dir
        self._rng = random.Random(seed)

        # Only RGCNModel + IntentProjectionHead parameters are optimized -
        # CodeBERT is never included here, so it can't be nudged by
        # backprop even if something upstream changes.
        params = list(self.rgcn_model.parameters()) + list(self.prediction_head.parameters())
        self.optimizer = torch.optim.Adam(params, lr=lr)

    def _step(self, intent_text, positive_ids):
        """One training step for one (intent, positive_ids) pair. Returns the
        scalar loss value (float, after backprop)."""
        self.rgcn_model.train()
        self.prediction_head.train()

        # Live forward pass, gradients enabled - this is what lets
        # backprop reach RGCNModel's weights, unlike a cached .npy snapshot.
        node_representations = self.rgcn_model(
            self.graph.features, self.graph.edge_index_by_relation
        )  # (N, gnn_dim), requires_grad=True

        intent_vector = self.intent_encoder.encode(intent_text)  # frozen CodeBERT, detached numpy
        projected_intent = self.prediction_head.project(intent_vector)  # (gnn_dim,), requires_grad=True

        # Raw dot-product similarity as the training logit (see loss.py).
        scores = node_representations @ projected_intent  # (N,)
        scores_by_node_id = {node_id: scores[i] for i, node_id in enumerate(self.graph.node_ids)}

        negative_ids = sample_negatives(self.graph.node_ids, positive_ids, self.num_negatives, self._rng)
        loss = contrastive_loss(scores_by_node_id, positive_ids, negative_ids)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def train(self, pairs, epochs, verbose=True, progress_callback=None):
        """Run `epochs` passes over `pairs`.

        Args:
            pairs: list[tuple[str, list[str]]] - (intent_text, positive_ids),
                e.g. from src.training.simulated_data.generate_simulated_pairs().
            epochs: number of passes over the full `pairs` list.
            verbose: print per-epoch mean loss.
            progress_callback: optional `Callable[[int, int, float], None]`,
                called once per epoch as `(epoch, epochs, mean_loss)` -
                after that epoch's steps have run, before the next one
                starts. Additive, defaults to `None` (no-op): every
                existing caller (`run()` below, `mined_training.py`,
                every CLI path) is completely unaffected. This is the
                hook Phase 15 Sub-phase 5's background-job progress log
                uses to report live per-epoch status to a polling
                endpoint - see `src.pipeline.nodes`'s `log_fn` threading
                and `src.api.jobs` for the consumer.

        Returns:
            list[float] - mean loss per epoch, in epoch order (length == epochs).
        """
        if not pairs:
            raise ValueError("train() needs at least one (intent, positive_ids) pair")

        epoch_losses = []
        for epoch in range(1, epochs + 1):
            step_losses = [self._step(intent_text, positive_ids) for intent_text, positive_ids in pairs]
            mean_loss = sum(step_losses) / len(step_losses)
            epoch_losses.append(mean_loss)
            if verbose:
                print(f"Epoch {epoch}/{epochs}  loss={mean_loss:.4f}")
            if progress_callback is not None:
                progress_callback(epoch, epochs, mean_loss)
        return epoch_losses

    def save(self):
        """Persist both trained models' weights via
        src.training.checkpoint.save_checkpoint(). Returns (rgcn_path, prediction_head_path)."""
        return save_checkpoint(self.rgcn_model, self.prediction_head, self.checkpoint_dir)


def build_default_trainer(
    graph_dir=DEFAULT_GRAPH_DIR,
    embedding_dir=DEFAULT_EMBEDDING_DIR,
    intent_encoder=None,
    **trainer_kwargs,
):
    """Convenience factory: load the real graph artifacts and construct a
    freshly-initialized RGCNModel + IntentProjectionHead + ModelTrainer,
    matching the "fresh randomly-initialized model unless one is passed in"
    pattern NodeEncoder/IntentPredictor already use.
    """
    graph = load_graph_dataset(graph_dir, embedding_dir)
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    return ModelTrainer(graph, rgcn_model, prediction_head, intent_encoder=intent_encoder, **trainer_kwargs)


def run(
    graph_dir=DEFAULT_GRAPH_DIR,
    embedding_dir=DEFAULT_EMBEDDING_DIR,
    epochs=10,
    seed=DEFAULT_SEED,
):
    """CLI-style entry point: build a fresh trainer against the real
    sample_repo (or whatever graph_dir/embedding_dir point at), generate
    simulated training pairs, train, save checkpoints, and print the
    epoch-by-epoch loss - the Phase 8 counterpart to node_encoder.run() /
    intent_predictor.run().

    Uses the real IntentEncoder (real CodeBERT) by default, so this needs
    huggingface.co access the first time it runs, same as Phase 4/7.
    """
    from src.training.simulated_data import generate_simulated_pairs

    trainer = build_default_trainer(graph_dir=graph_dir, embedding_dir=embedding_dir, seed=seed)
    pairs = generate_simulated_pairs(graph_dir=graph_dir, seed=seed)

    print(f"Loaded graph: {trainer.graph.num_nodes} nodes")
    print("Simulated pairs:")
    for intent_text, positive_ids in pairs:
        print(f"  {intent_text!r} -> {positive_ids}")
    print()
    print(f"Training for {epochs} epochs...")

    epoch_losses = trainer.train(pairs, epochs=epochs)

    rgcn_path, prediction_head_path = trainer.save()

    print()
    print(f"Epoch 1 loss: {epoch_losses[0]:.4f}")
    print(f"Epoch {epochs} loss: {epoch_losses[-1]:.4f}")
    print(f"Saved: {rgcn_path}")
    print(f"Saved: {prediction_head_path}")

    return epoch_losses


if __name__ == "__main__":
    run()