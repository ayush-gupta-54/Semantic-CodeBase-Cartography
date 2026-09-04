"""Phase 6 orchestration: load graph + embeddings -> run R-GCN -> refined
node representations.

Ties graph_dataset.load_graph_dataset and rgcn.RGCNModel into the single
call Phase 7 will eventually consume. Nothing here trains anything - a
freshly constructed (randomly initialized) RGCNModel is used unless one is
passed in, matching the "untrained forward pass" scope for Phase 6.
"""
import torch

from src.gnn.graph_dataset import DEFAULT_EMBEDDING_DIR, DEFAULT_GRAPH_DIR, load_graph_dataset
from src.gnn.rgcn import (
    DEFAULT_DROPOUT,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_NUM_LAYERS,
    DEFAULT_OUTPUT_DIM,
    RGCNModel,
)


class NodeEncoder:
    """Runs the Phase 6 pipeline: graph artifacts -> (node_ids, Z, stats)."""

    def __init__(
        self,
        graph_dir=DEFAULT_GRAPH_DIR,
        embedding_dir=DEFAULT_EMBEDDING_DIR,
        model=None,
        hidden_dim=DEFAULT_HIDDEN_DIM,
        output_dim=DEFAULT_OUTPUT_DIM,
        num_layers=DEFAULT_NUM_LAYERS,
        dropout=DEFAULT_DROPOUT,
    ):
        self.graph_dir = graph_dir
        self.embedding_dir = embedding_dir
        self._model = model
        self._hidden_dim = hidden_dim
        self._output_dim = output_dim
        self._num_layers = num_layers
        self._dropout = dropout

    def run(self):
        """Load the graph + embeddings and produce refined representations.

        Returns:
            node_ids: list[str], row order of Z.
            z: torch.Tensor of shape (num_nodes, output_dim).
            stats: dict with num_nodes, input_dim, output_dim, and
                edges_by_relation (relation -> edge count) - useful for
                reporting/verification without recomputing from graph_dir.
        """
        graph = load_graph_dataset(self.graph_dir, self.embedding_dir)

        model = self._model
        if model is None:
            model = RGCNModel(
                relations=graph.relations,
                input_dim=graph.features.shape[1],
                hidden_dim=self._hidden_dim,
                output_dim=self._output_dim,
                num_layers=self._num_layers,
                dropout=self._dropout,
            )
        model.eval()

        with torch.no_grad():
            z = model(graph.features, graph.edge_index_by_relation)

        stats = {
            "num_nodes": graph.num_nodes,
            "input_dim": graph.features.shape[1],
            "output_dim": z.shape[1],
            "edges_by_relation": {
                relation: edge_index.shape[1] for relation, edge_index in graph.edge_index_by_relation.items()
            },
        }
        return graph.node_ids, z, stats


def run(graph_dir=DEFAULT_GRAPH_DIR, embedding_dir=DEFAULT_EMBEDDING_DIR, store_dir="data/gnn_embeddings"):
    """CLI-style entry point: run the Phase 6 pipeline and persist output."""
    from src.gnn.gnn_store import GNNStore

    encoder = NodeEncoder(graph_dir=graph_dir, embedding_dir=embedding_dir)
    node_ids, z, stats = encoder.run()

    print(f"Nodes: {stats['num_nodes']}")
    print(f"Input dim: {stats['input_dim']}  Output dim: {stats['output_dim']}")
    print(f"Edges by relation: {stats['edges_by_relation']}")

    store = GNNStore(store_dir)
    store.save(node_ids, z.detach().numpy())
    print(f"Saved: {store.embeddings_path}")
    print(f"Saved: {store.index_path}")

    return node_ids, z, stats


if __name__ == "__main__":
    run()
