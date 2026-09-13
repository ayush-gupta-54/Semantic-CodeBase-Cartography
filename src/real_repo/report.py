"""Phase 11/13 comparative report.

Phase 11 added: sample_repo (Phase 10) vs. tenacity (Phase 11), Full Model
vs. the three ablations, side by side, offline (HashEmbedder) for an
apples-to-apples comparison, plus the real-CodeBERT sample_repo numbers
quoted as an unreproduced reference (see "Why two sample_repo rows" below).

Phase 13 adds: multi-seed revalidation (mitigates the single-run noise
Phase 11 flagged as its main open question) and the mined-vs-simulated
training-data comparison (src.real_repo.mined_training) - both offline in
this sandbox, both with `use_real_embedder=True` support and documented
repro commands for real CodeBERT elsewhere. See README.md, "Phase 13:
Mined-Data Training & Real-Embedder Revalidation".
"""
import statistics

from src.evaluation.hash_embedder import HashEmbedder
from src.experiments.intent_dataset import EXPANDED_INTENTS
from src.experiments.intent_dataset import split_dataset as split_sample_repo_dataset
from src.experiments.run_ablations import format_benchmark_table, run_ablation_suite
from src.intent.intent_encoder import IntentEncoder
from src.real_repo.intent_dataset import TENACITY_INTENTS, split_tenacity_dataset
from src.real_repo.mined_training import run_mined_vs_simulated_comparison
from src.real_repo.pipeline import _paths

DEFAULT_SEEDS = (42, 123, 999)

# Quoted verbatim from the Phase 10 task brief that kicked off Phase 11 -
# NOT reproduced by this sandbox (no huggingface.co access). Shown for
# context only; the apples-to-apples comparison below uses the two
# HashEmbedder rows instead. See the module docstring above.
SAMPLE_REPO_REAL_CODEBERT_REFERENCE = {
    "source": "Phase 10 task brief (real CodeBERT embedder, different environment)",
    "full_model_mrr": 0.707,
    "untrained_mrr": 0.517,
    "full_model_p1": 0.600,
    "untrained_p1": 0.200,
}


def run_sample_repo_offline(epochs=50, seed=42):
    """sample_repo's own Phase 10 ablation suite, run here with the offline
    HashEmbedder (not real CodeBERT) - see module docstring for why."""
    train, test = split_sample_repo_dataset(EXPANDED_INTENTS)
    results = run_ablation_suite(train, test, epochs=epochs, seed=seed)
    return results, len(test)


def run_tenacity_offline(epochs=50, seed=42):
    """tenacity's Phase 11 ablation suite, offline HashEmbedder."""
    paths = _paths()
    train, test = split_tenacity_dataset()
    results = run_ablation_suite(
        train, test, epochs=epochs, seed=seed, graph_dir=paths["graph_dir"], embedding_dir=paths["embedding_dir"]
    )
    return results, len(test)


def print_comparative_report(epochs=50, seed=42):
    """Run both suites and print: the real-CodeBERT sample_repo reference
    (quoted, not reproduced), then both repos' offline HashEmbedder
    benchmark tables side by side for the actual apples-to-apples
    comparison."""
    ref = SAMPLE_REPO_REAL_CODEBERT_REFERENCE
    print("=" * 88)
    print("Reference only (NOT reproduced in this sandbox - no huggingface.co access):")
    print(f"  {ref['source']}")
    print(f"  sample_repo, real CodeBERT: Full Model MRR={ref['full_model_mrr']:.3f} "
          f"vs. Untrained MRR={ref['untrained_mrr']:.3f}  "
          f"(P@1 {ref['full_model_p1']:.3f} vs. {ref['untrained_p1']:.3f})")
    print("=" * 88)
    print()

    print("sample_repo (8 nodes) - offline HashEmbedder, reproduced in this sandbox:")
    sample_results, sample_n = run_sample_repo_offline(epochs=epochs, seed=seed)
    print(format_benchmark_table(sample_results, num_test_queries=sample_n))
    print()

    print("tenacity (354 nodes) - offline HashEmbedder:")
    tenacity_results, tenacity_n = run_tenacity_offline(epochs=epochs, seed=seed)
    print(format_benchmark_table(tenacity_results, num_test_queries=tenacity_n))

    return {"sample_repo": sample_results, "tenacity": tenacity_results}


def _make_intent_encoder(use_real_embedder):
    """`use_real_embedder=True` needs huggingface.co access (real
    CodeBERTEmbedder for both node and intent embeddings elsewhere in the
    pipeline, and here for the intent side specifically). `False` (the
    default) uses HashEmbedder - fully offline, deterministic, but
    non-semantic; see README.md's repeated caveat on what this can and
    can't tell you about real generalization."""
    return IntentEncoder() if use_real_embedder else IntentEncoder(embedder=HashEmbedder())


def run_multi_seed_tenacity(seeds=DEFAULT_SEEDS, epochs=50, use_real_embedder=False):
    """Phase 13: re-run tenacity's ablation suite across multiple seeds and
    report mean +/- spread per metric per config - mitigates exactly the
    single-run-noise problem Phase 11 flagged as its main open question
    (a 10-15 query test set has enormous run-to-run variance from
    random init and negative sampling alone, before training data quality
    ever enters the picture).

    Returns dict[config_name] -> dict[metric_name] -> {"mean", "stdev",
    "min", "max", "values"} (stdev is 0.0 with a single seed; "values" is
    every per-seed value, for full transparency rather than only a
    collapsed summary).
    """
    paths = _paths()
    train, test = split_tenacity_dataset()
    intent_encoder = _make_intent_encoder(use_real_embedder)

    per_seed_results = []
    for seed in seeds:
        results = run_ablation_suite(
            train, test, epochs=epochs, seed=seed, intent_encoder=intent_encoder,
            graph_dir=paths["graph_dir"], embedding_dir=paths["embedding_dir"],
        )
        per_seed_results.append(results)

    config_names = list(per_seed_results[0].keys())
    metric_names = [k for k in per_seed_results[0][config_names[0]] if k not in ("per_query", "num_queries")]

    aggregated = {}
    for config_name in config_names:
        aggregated[config_name] = {}
        for metric_name in metric_names:
            values = [r[config_name][metric_name] for r in per_seed_results]
            aggregated[config_name][metric_name] = {
                "mean": statistics.mean(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
                "values": values,
            }
    return aggregated, len(test)


def format_multi_seed_table(aggregated, num_test_queries, seeds=DEFAULT_SEEDS):
    """Render aggregated multi-seed results as mean +/- stdev per metric."""
    lines = [f"(seeds={list(seeds)}, {num_test_queries} test queries per run)"]
    header = f"{'Config':<32}" + "".join(f"{m:>16}" for m in ("P@1", "P@3", "P@5", "R@1", "R@3", "R@5", "MRR"))
    lines.append(header)
    metric_order = ["precision@1", "precision@3", "precision@5", "recall@1", "recall@3", "recall@5", "mrr"]
    for config_name, metrics in aggregated.items():
        cells = []
        for metric in metric_order:
            stat = metrics[metric]
            cells.append(f"{stat['mean']:.3f}\u00b1{stat['stdev']:.3f}")
        lines.append(f"{config_name:<32}" + "".join(f"{c:>16}" for c in cells))
    return "\n".join(lines)


def print_mined_vs_simulated_report(epochs=30, seed=42, use_real_embedder=False):
    """Phase 13: train on mined pairs vs. train on simulated pairs,
    evaluated on the SAME mined test split - the direct test of Phase 11's
    open question about generate_simulated_pairs()'s per-file grouping
    being "a proxy, not a real record of what changes together"."""
    intent_encoder = _make_intent_encoder(use_real_embedder)
    result = run_mined_vs_simulated_comparison(intent_encoder=intent_encoder, epochs=epochs, seed=seed)

    print(f"Mined train pairs: {result['num_train_mined']}  "
          f"Simulated train pairs: {result['num_train_simulated']}  "
          f"Test pairs (mined, held out): {result['num_test']}")
    print(f"{'Training data':<24}{'P@1':>8}{'P@3':>8}{'P@5':>8}{'R@1':>8}{'R@3':>8}{'R@5':>8}{'MRR':>8}")
    for label, key in (("Mined", "mined_trained"), ("Simulated", "simulated_trained"), ("Untrained", "untrained")):
        m = result[key]
        print(f"{label:<24}" + "".join(
            f"{m[metric]:>8.3f}" for metric in
            ("precision@1", "precision@3", "precision@5", "recall@1", "recall@3", "recall@5", "mrr")
        ))
    return result


if __name__ == "__main__":
    print_comparative_report()
