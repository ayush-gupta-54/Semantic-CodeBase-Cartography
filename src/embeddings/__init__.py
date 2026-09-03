"""Phase 4: CodeBERT node embeddings.

Turns the graph produced in Phase 3 (``nodes.json`` / ``edges.json``) into one
semantic embedding per node, using ``microsoft/codebert-base``.

    nodes.json -> text_builder -> codebert -> node_embedder -> embedding_store
                                                                  |
                                                                  v
                                                embeddings.npy + embedding_index.json

This package does not read or modify ``edges.json`` and never changes node
IDs - it only adds a new artifact keyed by the existing node IDs.
"""
