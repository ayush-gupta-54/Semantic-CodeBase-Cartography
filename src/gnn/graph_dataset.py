"""Phase 6 graph data loader: nodes.json + edges.json + embeddings.npy +
embedding_index.json -> tensors ready for the R-GCN.

Converts the arbitrary string node IDs used by Phases 1-5 into contiguous
zero-indexed rows, and partitions edges.json into one edge_index tensor per
relation type (using the vocabulary in src.graph.relation_types), so that
src.gnn.rgcn can perform relation-specific message passing.

Read-only with respect to Phases 1-5: this module never writes to
data/graphs/ or data/embeddings/.
"""
import json
import os

import numpy as np
import torch

from src.embeddings.embedding_store import EmbeddingStore
from src.graph.relation_types import RELATIONS

DEFAULT_GRAPH_DIR = "data/graphs"
DEFAULT_EMBEDDING_DIR = "data/embeddings"


class GraphDatasetError(Exception):
    """Raised for missing, malformed, or misaligned graph/embedding artifacts."""


class GraphData:
    """Container for one loaded, tensor-ready graph.

    Attributes:
        node_ids: list[str] in nodes.json order (also the row order of
            `features`).
        node_id_to_index: dict[str, int] mapping node id -> contiguous row.
        features: torch.FloatTensor of shape (N, D).
        edge_index_by_relation: dict[str, torch.LongTensor], each of shape
            (2, E_r) holding [source_indices; target_indices]. Every relation
            in `relations` is always present as a key, even with zero edges
            (as an empty (2, 0) tensor), so the model can rely on a stable
            key set regardless of what appears in this particular graph.
        relations: list[str], the full relation vocabulary in a fixed order
            (this order is what ties a relation name to its W_r in the
            model, so it must stay stable across load/model construction).
        num_nodes: int
    """

    def __init__(self, node_ids, node_id_to_index, features, edge_index_by_relation, relations):
        self.node_ids = node_ids
        self.node_id_to_index = node_id_to_index
        self.features = features
        self.edge_index_by_relation = edge_index_by_relation
        self.relations = relations
        self.num_nodes = len(node_ids)


def _load_json(path):
    if not os.path.exists(path):
        raise GraphDatasetError(f"{path} not found.")
    with open(path, "r") as f:
        return json.load(f)


def load_graph_dataset(graph_dir=DEFAULT_GRAPH_DIR, embedding_dir=DEFAULT_EMBEDDING_DIR, relations=None):
    """Load nodes/edges/embeddings and build a GraphData ready for the R-GCN.

    Args:
        graph_dir: directory containing nodes.json and edges.json.
        embedding_dir: directory containing embeddings.npy and
            embedding_index.json (read via EmbeddingStore).
        relations: optional override of the relation vocabulary (defaults to
            src.graph.relation_types.RELATIONS). Tests use this to supply a
            smaller toy vocabulary.

    Raises:
        GraphDatasetError: on missing files, duplicate node ids, an edge
            using a relation outside the vocabulary, an edge referencing an
            unknown node id, or a node with no stored embedding.
    """
    relations = list(relations) if relations is not None else list(RELATIONS)

    nodes_path = os.path.join(graph_dir, "nodes.json")
    edges_path = os.path.join(graph_dir, "edges.json")
    nodes = _load_json(nodes_path)
    edges = _load_json(edges_path) if os.path.exists(edges_path) else []

    node_ids = [n["id"] for n in nodes]
    if len(set(node_ids)) != len(node_ids):
        raise GraphDatasetError(f"Duplicate node IDs in {nodes_path}")

    node_id_to_index = {node_id: i for i, node_id in enumerate(node_ids)}

    store = EmbeddingStore(embedding_dir)
    matrix, embed_index = store.load()

    validation = store.validate_against_node_ids(node_ids)
    if validation["missing"]:
        raise GraphDatasetError(
            f"Nodes in {nodes_path} have no stored embedding: {validation['missing']}"
        )
    # validation["extra"] (embeddings for node ids no longer in nodes.json) is
    # fine to ignore - we only require every *node* to have a feature row,
    # not the reverse.

    # Re-project the embedding matrix into nodes.json row order, keyed
    # strictly by node_id via embed_index. EmbeddingStore's own row order is
    # expected to already match nodes.json, but we never assume it, so a
    # future divergence can't silently misalign features and node IDs.
    features = np.zeros((len(node_ids), matrix.shape[1]), dtype=np.float32)
    for i, node_id in enumerate(node_ids):
        features[i] = matrix[embed_index[node_id]]
    features = torch.from_numpy(features)

    edge_index_by_relation = {relation: [] for relation in relations}
    for e_i, edge in enumerate(edges):
        for field in ("source", "target", "relation"):
            if field not in edge:
                raise GraphDatasetError(f"Malformed edge at index {e_i}: missing '{field}': {edge}")

        relation = edge["relation"]
        if relation not in edge_index_by_relation:
            raise GraphDatasetError(
                f"Edge at index {e_i} uses unknown relation '{relation}'; expected one of {relations}"
            )
        for endpoint in ("source", "target"):
            if edge[endpoint] not in node_id_to_index:
                raise GraphDatasetError(
                    f"Edge at index {e_i} references unknown node id '{edge[endpoint]}' (not in {nodes_path})"
                )

        src = node_id_to_index[edge["source"]]
        tgt = node_id_to_index[edge["target"]]
        edge_index_by_relation[relation].append((src, tgt))

    for relation, pairs in edge_index_by_relation.items():
        if pairs:
            edge_index_by_relation[relation] = torch.tensor(pairs, dtype=torch.long).t().contiguous()  # (2, E_r)
        else:
            edge_index_by_relation[relation] = torch.empty((2, 0), dtype=torch.long)

    return GraphData(
        node_ids=node_ids,
        node_id_to_index=node_id_to_index,
        features=features,
        edge_index_by_relation=edge_index_by_relation,
        relations=relations,
    )
