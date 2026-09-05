"""Phase 11: Real Codebase Validation.

Runs the exact same Phases 1-10 pipeline (graph construction, CodeBERT
embeddings, R-GCN, contrastive training, evaluation, ablations) against a
real, vendored open-source Python project (`jd/tenacity`, pinned commit
3e58094d3bc414975aad9eadf343a32bdb3b89b3) instead of the 8-node
`sample_repo` toy graph - to check whether everything proven there still
holds, mechanically and in terms of measured generalization, at real-repo
scale.

Every artifact this package produces lives under `data/real_repo/` -
`sample_repo`'s own `data/graphs/`, `data/embeddings/`,
`data/gnn_embeddings/`, `data/checkpoints/` are never read for writing and
never modified.

Modules:
    pipeline       - ingest -> embed -> GNN forward pass -> train, for the
                     vendored real repo
    intent_dataset - a hand-written held-out (intent, ground_truth_ids)
                     dataset against tenacity's real node IDs, mirroring
                     Phase 10's intent_dataset.py structure
    report         - side-by-side benchmark: sample_repo (Phase 10) vs.
                     tenacity (Phase 11)

Network-aware, like Phases 9-10: everything here defaults to `HashEmbedder`
(offline) and accepts a real `IntentEncoder`/`CodeBERTEmbedder` wherever
network access is available.
"""
