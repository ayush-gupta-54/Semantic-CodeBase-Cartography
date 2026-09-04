"""Persistent storage for GNN-refined node representations (Phase 6 output).

Mirrors src/embeddings/embedding_store.py's "npy matrix + json index"
pattern exactly, but is a separate, independent store - Phase 6 output must
never be confused with, or overwrite, the Phase 4 CodeBERT embeddings.

Layout:

    data/gnn_embeddings/
    ├── gnn_embeddings.npy       - float32 matrix, shape (num_nodes, output_dim)
    └── gnn_embedding_index.json - {node_id: row_index}
"""
import json
import os

import numpy as np

EMBEDDINGS_FILENAME = "gnn_embeddings.npy"
INDEX_FILENAME = "gnn_embedding_index.json"


class GNNStoreError(Exception):
    """Raised for invalid/corrupted GNN representation store state."""


class GNNStore:
    def __init__(self, store_dir="data/gnn_embeddings"):
        self.store_dir = store_dir
        self.embeddings_path = os.path.join(store_dir, EMBEDDINGS_FILENAME)
        self.index_path = os.path.join(store_dir, INDEX_FILENAME)
        self._matrix = None
        self._index = None  # node_id -> row

    # ---- saving -----------------------------------------------------

    def save(self, node_ids, matrix):
        """Save GNN representations. node_ids[i] must correspond to matrix row i.

        Raises GNNStoreError if node_ids and matrix are inconsistent, or if
        node_ids contains duplicates.
        """
        matrix = np.asarray(matrix, dtype=np.float32)

        if matrix.ndim != 2:
            raise GNNStoreError(f"GNN representation matrix must be 2D, got shape {matrix.shape}")

        if len(node_ids) != matrix.shape[0]:
            raise GNNStoreError(
                f"node_ids length ({len(node_ids)}) does not match matrix rows ({matrix.shape[0]})"
            )

        if len(set(node_ids)) != len(node_ids):
            seen = set()
            dupes = {n for n in node_ids if n in seen or seen.add(n)}
            raise GNNStoreError(f"Duplicate node IDs in GNN representation store: {sorted(dupes)}")

        os.makedirs(self.store_dir, exist_ok=True)
        index = {node_id: i for i, node_id in enumerate(node_ids)}

        np.save(self.embeddings_path, matrix)
        with open(self.index_path, "w") as f:
            json.dump(index, f, indent=2)

        self._matrix = matrix
        self._index = index

    # ---- loading ------------------------------------------------------

    def load(self):
        """Load GNN representations + index from disk. Validates consistency."""
        if not os.path.exists(self.embeddings_path):
            raise GNNStoreError(f"No GNN representations found at {self.embeddings_path}")
        if not os.path.exists(self.index_path):
            raise GNNStoreError(f"No GNN representation index found at {self.index_path}")

        matrix = np.load(self.embeddings_path)
        with open(self.index_path, "r") as f:
            index = json.load(f)

        if matrix.ndim != 2:
            raise GNNStoreError(f"GNN representation matrix must be 2D, got shape {matrix.shape}")

        if len(index) != matrix.shape[0]:
            raise GNNStoreError(
                f"Index has {len(index)} entries but matrix has {matrix.shape[0]} rows"
            )

        max_row = max(index.values()) if index else -1
        if max_row != matrix.shape[0] - 1 or sorted(index.values()) != list(range(len(index))):
            raise GNNStoreError("GNN representation index row numbers are not a contiguous 0..N-1 range")

        self._matrix = matrix
        self._index = index
        return matrix, index

    def _ensure_loaded(self):
        if self._matrix is None or self._index is None:
            self.load()

    # ---- queries --------------------------------------------------------

    def has_representation(self, node_id):
        self._ensure_loaded()
        return node_id in self._index

    def get_representation(self, node_id):
        self._ensure_loaded()
        if node_id not in self._index:
            raise GNNStoreError(f"No GNN representation stored for node id: {node_id}")
        return self._matrix[self._index[node_id]]

    def get_matrix(self):
        self._ensure_loaded()
        return self._matrix

    def get_index(self):
        self._ensure_loaded()
        return dict(self._index)

    def validate_against_node_ids(self, node_ids):
        """Check that the store has exactly one representation per given node ID.

        Returns a dict with 'missing' (node ids with no representation) and
        'extra' (represented ids not in node_ids) - both empty means a clean match.
        """
        self._ensure_loaded()
        node_id_set = set(node_ids)
        index_id_set = set(self._index.keys())
        return {
            "missing": sorted(node_id_set - index_id_set),
            "extra": sorted(index_id_set - node_id_set),
        }
