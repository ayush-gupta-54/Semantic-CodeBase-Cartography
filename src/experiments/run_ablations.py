"""Phase 10 master experiment runner: trains the trainable ablation
configs, evaluates every config (trainable or not) against the same
held-out test split, and prints a comparative ASCII benchmark table.

Network-aware by default: `run_ablation_suite()` and the CLI entry point
both default to `HashEmbedder` (deterministic, offline, but content-
sensitive - see src/evaluation/hash_embedder.py for why it, not the
simpler length-only FakeEmbedder, is the right offline stand-in for a
*ranking* benchmark). Pass `intent_encoder=IntentEncoder()` (or run with
`--real-embedder`) to use live CodeBERT when network/HuggingFace access is
available - nothing else about the suite changes.
"""
import argparse

from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.hash_embedder import HashEmbedder
from src.experiments.ablations import build_all_ablation_configs
from src.experiments.intent_dataset import DEFAULT_SPLIT_SEED, EXPANDED_INTENTS, split_dataset
from src.intent.intent_encoder import IntentEncoder
from src.training.trainer import ModelTrainer

DEFAULT_EPOCHS = 50
DEFAULT_K_VALUES = [1, 3, 5]
METRIC_COLUMNS = ["precision@1", "precision@3", "precision@5", "recall@1", "recall@3", "recall@5", "mrr"]
COLUMN_HEADERS = ["P@1", "P@3", "P@5", "R@1", "R@3", "R@5", "MRR"]


def run_ablation_suite(
    train_pairs=None,
    test_pairs=None,
    epochs=DEFAULT_EPOCHS,
    intent_encoder=None,
    k_values=None,
    seed=42,
    graph_dir=None,
    embedding_dir=None,
):
    """Train every trainable ablation config on `train_pairs`, then
    evaluate every config (trained or not) on `test_pairs`.

    A single `intent_encoder` is built once (if none is given) and shared
    across every config's trainer/evaluator - same rationale as
    `evaluator.compare_trained_vs_untrained`: with a real CodeBERT-backed
    encoder this avoids loading the model once per ablation for what is
    otherwise the same intent text encoded the same way every time.

    Args:
        train_pairs / test_pairs: lists of (intent_text, ground_truth_ids)
            - defaults to `intent_dataset.split_dataset()`'s default split
            if either is omitted.
        epochs: training epochs for each trainable config.
        intent_encoder: injectable IntentEncoder - defaults to a
            HashEmbedder-backed one (offline, content-sensitive).
        k_values: K values for Precision@K / Recall@K - defaults to [1, 3, 5].
        seed: seeds each ablation config's random initialization (same
            seed across configs - see ablations.build_all_ablation_configs)
            and the trainer's negative-sampling RNG.
        graph_dir / embedding_dir: forwarded to
            `ablations.build_all_ablation_configs()` - lets the whole suite
            target a data root other than sample_repo's default
            `data/graphs` / `data/embeddings` (e.g. `data/real_repo/...`)
            without any other change. `None` (the default) falls through to
            `build_all_ablation_configs()`'s own defaults, so existing
            sample_repo callers are unaffected.

    Returns:
        dict[str, dict] - ablation name -> its evaluate_dataset() metrics
        dict (precision@K / recall@K / mrr / num_queries / per_query), in
        report order (Full Model, Ablation 1, Ablation 2, Ablation 3).
    """
    if train_pairs is None or test_pairs is None:
        default_train, default_test = split_dataset(EXPANDED_INTENTS)
        train_pairs = train_pairs if train_pairs is not None else default_train
        test_pairs = test_pairs if test_pairs is not None else default_test

    intent_encoder = intent_encoder if intent_encoder is not None else IntentEncoder(embedder=HashEmbedder())
    k_values = list(k_values) if k_values is not None else list(DEFAULT_K_VALUES)

    config_kwargs = {"seed": seed}
    if graph_dir is not None:
        config_kwargs["graph_dir"] = graph_dir
    if embedding_dir is not None:
        config_kwargs["embedding_dir"] = embedding_dir
    configs = build_all_ablation_configs(**config_kwargs)

    results = {}
    for config in configs:
        if config.trainable:
            trainer = ModelTrainer(
                graph=config.graph,
                rgcn_model=config.rgcn_model,
                prediction_head=config.prediction_head,
                intent_encoder=intent_encoder,
                seed=seed,
            )
            # Ablation runs are for benchmarking only - never persisted to
            # data/checkpoints/, which is Phase 8's canonical trained
            # checkpoint. trainer.save() is deliberately never called here.
            trainer.train(train_pairs, epochs=epochs, verbose=False)

        evaluator = ModelEvaluator(
            graph=config.graph,
            rgcn_model=config.rgcn_model,
            prediction_head=config.prediction_head,
            intent_encoder=intent_encoder,
            k_values=k_values,
        )
        results[config.name] = evaluator.evaluate_dataset(test_pairs)

    return results


def format_benchmark_table(results, num_test_queries, baseline_name="Ablation 3: Untrained Baseline"):
    """Render `results` (as returned by run_ablation_suite()) as a
    fixed-width ASCII table, plus a delta-vs-baseline summary line per
    metric for the Full Model.

    Args:
        results: dict[str, dict] from run_ablation_suite().
        num_test_queries: len(test_pairs), shown in the table header.
        baseline_name: which config's row the delta summary is computed
            against - defaults to the untrained baseline, so the delta
            answers "what did training + architecture actually buy us".

    Returns:
        str - the full table, ready to print.
    """
    name_width = max(len(name) for name in results) + 2
    header = f"{'Model':<{name_width}}" + "".join(f"{h:>8}" for h in COLUMN_HEADERS)
    rule = "=" * len(header)

    lines = [
        rule,
        f"Phase 10 Ablation Benchmark  (test set: {num_test_queries} queries, dot-product scoring)",
        rule,
        header,
        "-" * len(header),
    ]

    for name, metrics in results.items():
        row = f"{name:<{name_width}}" + "".join(f"{metrics[col]:>8.3f}" for col in METRIC_COLUMNS)
        lines.append(row)

    lines.append("-" * len(header))

    if baseline_name in results:
        full_model_name = next(iter(results))  # first entry is always the Full Model
        if full_model_name != baseline_name:
            lines.append(f"Delta: {full_model_name!r} vs {baseline_name!r}:")
            baseline_metrics = results[baseline_name]
            full_metrics = results[full_model_name]
            for col, header_label in zip(METRIC_COLUMNS, COLUMN_HEADERS):
                delta = full_metrics[col] - baseline_metrics[col]
                pct = (delta / baseline_metrics[col] * 100.0) if baseline_metrics[col] != 0 else None
                pct_str = f"{pct:+.1f}%" if pct is not None else "n/a (baseline=0)"
                lines.append(f"  {header_label:<4} {delta:+.3f}  ({pct_str})")

    lines.append(rule)
    return "\n".join(lines)


def run(epochs=DEFAULT_EPOCHS, use_real_embedder=False, seed=42):
    """CLI-style entry point: split the dataset, run the full ablation
    suite, print the benchmark table."""
    train_pairs, test_pairs = split_dataset(EXPANDED_INTENTS, seed=DEFAULT_SPLIT_SEED)

    intent_encoder = IntentEncoder() if use_real_embedder else IntentEncoder(embedder=HashEmbedder())

    print(f"Dataset: {len(EXPANDED_INTENTS)} intents -> {len(train_pairs)} train / {len(test_pairs)} test "
          f"(split seed={DEFAULT_SPLIT_SEED})")
    print(f"Embedder: {'real CodeBERT' if use_real_embedder else 'HashEmbedder (offline)'}")
    print(f"Epochs per trainable config: {epochs}")
    print()

    results = run_ablation_suite(train_pairs, test_pairs, epochs=epochs, intent_encoder=intent_encoder, seed=seed)

    print(format_benchmark_table(results, num_test_queries=len(test_pairs)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 10 ablation benchmark suite")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--real-embedder", action="store_true", help="Use live CodeBERT instead of HashEmbedder")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run(epochs=args.epochs, use_real_embedder=args.real_embedder, seed=args.seed)
