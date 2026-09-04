"""Phase 7 orchestration: natural-language intent -> ranked Node IDs.

Ties intent_encoder.py + prediction_head.py + the Phase 6 GNNStore together
into the single call Phase 8 will eventually build a training loop around.
Nothing here trains anything - a freshly constructed (randomly initialized)
IntentProjectionHead is used unless one is passed in, the same
"untrained forward pass" scope as Phase 6.
"""
import torch

from src.gnn.gnn_store import GNNStore
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import DEFAULT_INTENT_DIM, IntentProjectionHead

DEFAULT_GNN_STORE_DIR = "data/gnn_embeddings"


class IntentPredictor:
    """Runs the Phase 7 pipeline: intent text -> ranked (node_id, score) list."""

    def __init__(
        self,
        gnn_store_dir=DEFAULT_GNN_STORE_DIR,
        intent_encoder=None,
        prediction_head=None,
        intent_dim=DEFAULT_INTENT_DIM,
        method="cosine",
    ):
        self.gnn_store_dir = gnn_store_dir
        self._intent_encoder = intent_encoder if intent_encoder is not None else IntentEncoder()
        self._prediction_head = prediction_head
        self._intent_dim = intent_dim
        self.method = method

    def predict(self, intent_text, top_k=None):
        """Encode `intent_text`, score it against every stored GNN node
        representation, and return a ranked list of (node_id, score).

        Args:
            intent_text: natural-language string, e.g.
                "Refactor authentication flow".
            top_k: optional int - if given, return only the top_k
                highest-scoring nodes instead of all of them.

        Returns:
            list[tuple[str, float]], sorted by score descending.
        """
        store = GNNStore(self.gnn_store_dir)
        matrix, index = store.load()  # (N, gnn_dim), {node_id: row}

        prediction_head = self._prediction_head
        if prediction_head is None:
            prediction_head = IntentProjectionHead(intent_dim=self._intent_dim, gnn_dim=matrix.shape[1])
        prediction_head.eval()

        intent_vector = self._intent_encoder.encode(intent_text)

        with torch.no_grad():
            scores = prediction_head.score(intent_vector, matrix, method=self.method)

        row_to_node_id = {row: node_id for node_id, row in index.items()}
        node_ids = [row_to_node_id[i] for i in range(matrix.shape[0])]

        ranked = sorted(zip(node_ids, scores.tolist()), key=lambda pair: pair[1], reverse=True)
        if top_k is not None:
            ranked = ranked[:top_k]
        return ranked


def run(intent_text, gnn_store_dir=DEFAULT_GNN_STORE_DIR, top_k=None):
    """CLI-style entry point: run the Phase 7 pipeline and print the ranking."""
    predictor = IntentPredictor(gnn_store_dir=gnn_store_dir)
    ranked = predictor.predict(intent_text, top_k=top_k)

    print(f"Intent: {intent_text!r}")
    print(f"Ranked {len(ranked)} node(s):")
    for node_id, score in ranked:
        print(f"  {score:+.4f}  {node_id}")

    return ranked


if __name__ == "__main__":
    import sys

    text = " ".join(sys.argv[1:]) or "Refactor authentication flow"
    run(text)
