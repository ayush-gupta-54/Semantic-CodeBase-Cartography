"""Persistent storage for node embeddings.

Layout (kept deliberately separate from the graph artifacts):

    data/embeddings/
    ├── embeddings.npy         - float32 matrix, shape (num_nodes, embedding_dim)
    └── embedding_index.json   - {node_id: row_index}

Embeddings are never written into nodes.json - a large float matrix does not
belong in a small, human-readable graph file, and this keeps the embedding
layer free to change independently of the graph layer.
"""
import json
import os

import numpy as np

EMBEDDINGS_FILENAME = "embeddings.npy"
INDEX_FILENAME = "embedding_index.json"


class EmbeddingStoreError(Exception):
    """Raised for invalid/corrupted embedding store state."""


class EmbeddingStore:
    def __init__(self, store_dir="data/embeddings"):
        self.store_dir = store_dir
        self.embeddings_path = os.path.join(store_dir, EMBEDDINGS_FILENAME)
        self.index_path = os.path.join(store_dir, INDEX_FILENAME)
        self._matrix = None
        self._index = None  # node_id -> row

    # ---- saving -----------------------------------------------------

    def save(self, node_ids, matrix):
        """Save embeddings. node_ids[i] must correspond to matrix row i.

        Raises EmbeddingStoreError if node_ids and matrix are inconsistent,
        or if node_ids contains duplicates.
        """
        matrix = np.asarray(matrix, dtype=np.float32)

        if matrix.ndim != 2:
            raise EmbeddingStoreError(f"Embedding matrix must be 2D, got shape {matrix.shape}")

        if len(node_ids) != matrix.shape[0]:
            raise EmbeddingStoreError(
                f"node_ids length ({len(node_ids)}) does not match matrix rows ({matrix.shape[0]})"
            )

        if len(set(node_ids)) != len(node_ids):
            seen = set()
            dupes = {n for n in node_ids if n in seen or seen.add(n)}
            raise EmbeddingStoreError(f"Duplicate node IDs in embedding store: {sorted(dupes)}")

        os.makedirs(self.store_dir, exist_ok=True)
        index = {node_id: i for i, node_id in enumerate(node_ids)}

        np.save(self.embeddings_path, matrix)
        with open(self.index_path, "w") as f:
            json.dump(index, f, indent=2)

        self._matrix = matrix
        self._index = index

    # ---- loading ------------------------------------------------------

    def load(self):
        """Load embeddings + index from disk into memory. Validates consistency."""
        if not os.path.exists(self.embeddings_path):
            raise EmbeddingStoreError(f"No embeddings found at {self.embeddings_path}")
        if not os.path.exists(self.index_path):
            raise EmbeddingStoreError(f"No embedding index found at {self.index_path}")

        matrix = np.load(self.embeddings_path)
        with open(self.index_path, "r") as f:
            index = json.load(f)

        if matrix.ndim != 2:
            raise EmbeddingStoreError(f"Embedding matrix must be 2D, got shape {matrix.shape}")

        if len(index) != matrix.shape[0]:
            raise EmbeddingStoreError(
                f"Index has {len(index)} entries but matrix has {matrix.shape[0]} rows"
            )

        max_row = max(index.values()) if index else -1
        if max_row != matrix.shape[0] - 1 or sorted(index.values()) != list(range(len(index))):
            raise EmbeddingStoreError("Embedding index row numbers are not a contiguous 0..N-1 range")

        self._matrix = matrix
        self._index = index
        return matrix, index

    def _ensure_loaded(self):
        if self._matrix is None or self._index is None:
            self.load()

    # ---- queries --------------------------------------------------------

    def has_embedding(self, node_id):
        self._ensure_loaded()
        return node_id in self._index

    def get_embedding(self, node_id):
        self._ensure_loaded()
        if node_id not in self._index:
            raise EmbeddingStoreError(f"No embedding stored for node id: {node_id}")
        return self._matrix[self._index[node_id]]

    def get_matrix(self):
        self._ensure_loaded()
        return self._matrix

    def get_index(self):
        self._ensure_loaded()
        return dict(self._index)

    def validate_against_node_ids(self, node_ids):
        """Check that the store has exactly one embedding per given node ID.

        Returns a dict with 'missing' (node ids with no embedding) and
        'extra' (embedded ids not in node_ids) - both empty means a clean match.
        """
        self._ensure_loaded()
        node_id_set = set(node_ids)
        index_id_set = set(self._index.keys())
        return {
            "missing": sorted(node_id_set - index_id_set),
            "extra": sorted(index_id_set - node_id_set),
        }
