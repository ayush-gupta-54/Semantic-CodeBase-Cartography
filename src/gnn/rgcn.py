"""Phase 6 R-GCN: pure-PyTorch multi-relational message passing.

No torch-geometric / dgl dependency - neither is installed in this project
(see requirements.txt), and the sample graph (8 nodes / 11 edges) is small
enough that hand-rolled scatter-add aggregation is simpler than adding and
version-pinning a graph library against the installed torch build. See
README.md, "Phase 6 design decisions", for the full trade-off writeup.

Each relation r gets its own learnable transform W_r, plus a self-loop
transform W_self (shared across relations, standard in R-GCN) so a node's
own previous representation always survives message passing even if it has
no incoming edges of any relation. One layer's forward pass, per relation r
with edges (src -> tgt):

    for each edge (s, t) in relation r:
        messages_t += W_r @ x_s

messages are then mean-aggregated per target node (in-degree
normalization - the standard R-GCN choice, keeping scale stable across
nodes with different fan-in), summed across relations, added to
W_self @ x, then (for all but the last layer) activation + dropout.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_HIDDEN_DIM = 256
DEFAULT_OUTPUT_DIM = 128
DEFAULT_NUM_LAYERS = 2
DEFAULT_DROPOUT = 0.1


class RGCNLayer(nn.Module):
    """One relational graph convolution layer.

    Holds a distinct nn.Linear (no bias - bias lives on the shared
    self-loop transform instead) per relation type, plus one shared
    self-loop transform applied to every node's own features regardless of
    its edges.
    """

    def __init__(self, in_dim, out_dim, relations):
        super().__init__()
        self.relations = list(relations)
        self.relation_transforms = nn.ModuleDict(
            {relation: nn.Linear(in_dim, out_dim, bias=False) for relation in self.relations}
        )
        self.self_transform = nn.Linear(in_dim, out_dim, bias=True)

    def forward(self, x, edge_index_by_relation):
        """
        Args:
            x: (N, in_dim) node features.
            edge_index_by_relation: dict[relation] -> (2, E_r) LongTensor of
                [source_indices; target_indices]. A relation may be absent
                or have an empty (2, 0) tensor - both are treated as "no
                edges of this relation".

        Returns:
            (N, out_dim) updated node representations.
        """
        num_nodes = x.size(0)
        out = self.self_transform(x)

        for relation in self.relations:
            edge_index = edge_index_by_relation.get(relation)
            if edge_index is None or edge_index.numel() == 0:
                continue

            src, tgt = edge_index[0], edge_index[1]
            transformed = self.relation_transforms[relation](x[src])  # (E_r, out_dim)

            aggregated = torch.zeros(num_nodes, transformed.size(-1), dtype=transformed.dtype, device=x.device)
            aggregated.index_add_(0, tgt, transformed)

            in_degree = torch.zeros(num_nodes, dtype=transformed.dtype, device=x.device)
            in_degree.index_add_(0, tgt, torch.ones_like(tgt, dtype=transformed.dtype))
            in_degree = in_degree.clamp(min=1.0).unsqueeze(-1)

            out = out + aggregated / in_degree

        return out


class RGCNModel(nn.Module):
    """Stack of RGCNLayer. Training-agnostic: forward(X, edges) -> Z.

    No loss, no optimizer, no training loop, no intent/prediction heads -
    all out of scope for Phase 6. Weights are randomly initialized
    (untrained); this forward pass exists to prove the relation-aware
    architecture and produce representations for Phase 7+ to eventually
    build on.
    """

    def __init__(
        self,
        relations,
        input_dim=768,
        hidden_dim=DEFAULT_HIDDEN_DIM,
        output_dim=DEFAULT_OUTPUT_DIM,
        num_layers=DEFAULT_NUM_LAYERS,
        dropout=DEFAULT_DROPOUT,
        normalize=True,
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        self.relations = list(relations)
        self.num_layers = num_layers
        self.dropout = dropout
        self.normalize = normalize

        dims = [input_dim] + [hidden_dim] * (num_layers - 1) + [output_dim]
        self.layers = nn.ModuleList(
            [RGCNLayer(dims[i], dims[i + 1], self.relations) for i in range(num_layers)]
        )
        if normalize:
            self.norms = nn.ModuleList([nn.LayerNorm(dims[i + 1]) for i in range(num_layers)])

    def forward(self, x, edge_index_by_relation):
        for i, layer in enumerate(self.layers):
            x = layer(x, edge_index_by_relation)
            if self.normalize:
                x = self.norms[i](x)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x
