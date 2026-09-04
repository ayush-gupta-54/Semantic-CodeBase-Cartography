"""Phase 6: Multi-Relational Graph Neural Network (R-GCN).

Converts the Phase 1-5 artifacts (nodes.json, edges.json, embeddings.npy,
embedding_index.json) into tensors, runs a relation-aware R-GCN forward
pass, and persists the resulting node representations to
data/gnn_embeddings/.

Modules:
    graph_dataset  - loads/validates graph + embedding artifacts into tensors
    rgcn           - the R-GCN layer/model (pure PyTorch, no new dependency)
    node_encoder   - orchestration: load -> forward pass -> representations
    gnn_store      - npy + json persistence for the output representations

Training loops, intent encoders, and prediction heads are out of scope for
this phase (see README.md).
"""
