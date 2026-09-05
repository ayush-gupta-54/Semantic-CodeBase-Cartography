"""Phase 9: Evaluation & Benchmarking.

Measures ranking quality of the Phase 6/7/8 pipeline (RGCNModel +
IntentProjectionHead) against held-out (intent, ground_truth_ids) pairs,
using standard information-retrieval metrics, and compares an untrained
baseline against the Phase 8 checkpoint.

Modules:
    metrics       - standalone Precision@K / Recall@K / MRR functions
    eval_dataset  - held-out (intent, ground_truth_ids) pairs, disjoint from
                    the Phase 8 training pairs
    evaluator     - ModelEvaluator + trained-vs-untrained benchmark runner

No training happens here - this phase only measures the models Phase 6/7/8
already produced (see README.md, "Phase 9: Evaluation").
"""
