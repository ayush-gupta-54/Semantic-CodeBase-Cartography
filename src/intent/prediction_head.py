"""Phase 7 dual-encoder prediction head: projects the 768-dim intent vector
into the GNN's 128-dim latent space and scores it against every code
entity's GNN representation.

Training-agnostic: IntentProjectionHead is a single torch.nn.Linear with
randomly initialized (untrained) weights - nothing here learns from data
yet. A loss function, optimizer, and training loop are Phase 8 concerns,
not Phase 7's.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_INTENT_DIM = 768
DEFAULT_GNN_DIM = 128


def _as_tensor(x):
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


class IntentProjectionHead(nn.Module):
    """Linear projection (intent_dim -> gnn_dim) plus similarity scoring.

    A single Linear layer (no hidden layers or activation) is used
    deliberately - Phase 7's job is to prove the projection is
    dimensionally and mechanically sound; a deeper head is a Phase 8
    modeling decision, not an architectural requirement here.
    """

    def __init__(self, intent_dim=DEFAULT_INTENT_DIM, gnn_dim=DEFAULT_GNN_DIM):
        super().__init__()
        self.intent_dim = intent_dim
        self.gnn_dim = gnn_dim
        self.projection = nn.Linear(intent_dim, gnn_dim, bias=True)

    def project(self, intent_vector):
        """Project one (or a batch of) intent vector(s) into gnn_dim space.

        Args:
            intent_vector: (intent_dim,) or (B, intent_dim) - tensor or
                array-like (e.g. the numpy vector IntentEncoder.encode
                returns).

        Returns:
            (gnn_dim,) if given a single vector, else (B, gnn_dim).
        """
        x = _as_tensor(intent_vector)
        squeeze = x.dim() == 1
        if squeeze:
            x = x.unsqueeze(0)
        out = self.projection(x)
        return out.squeeze(0) if squeeze else out

    def score(self, intent_vector, node_matrix, method="cosine"):
        """Project `intent_vector` and score it against every row of `node_matrix`.

        Args:
            intent_vector: (intent_dim,) - one intent's raw CodeBERT vector.
            node_matrix: (N, gnn_dim) - GNN representations, one row per node.
            method: "cosine" (default, scale-invariant) or "dot".

        Returns:
            torch.Tensor of shape (N,) - one relevance score per node, in
            the same row order as `node_matrix`.
        """
        if method not in ("cosine", "dot"):
            raise ValueError(f"Unknown scoring method: {method!r}; expected 'cosine' or 'dot'")

        projected = self.project(intent_vector)  # (gnn_dim,)
        nodes = _as_tensor(node_matrix)  # (N, gnn_dim)

        if projected.shape[-1] != nodes.shape[-1]:
            raise ValueError(
                f"Projected intent dim ({projected.shape[-1]}) does not match "
                f"node representation dim ({nodes.shape[-1]})"
            )

        if method == "dot":
            return nodes @ projected

        projected_norm = F.normalize(projected, dim=-1, eps=1e-12)
        nodes_norm = F.normalize(nodes, dim=-1, eps=1e-12)
        return nodes_norm @ projected_norm
