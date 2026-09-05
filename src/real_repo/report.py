"""Phase 11 comparative report: sample_repo (Phase 10) vs. tenacity
(Phase 11), Full Model vs. the three ablations, side by side.

Two sample_repo reference rows are shown, not one, and this is deliberate
(see README.md, "Phase 11: Real Codebase Validation" -> "Why two
sample_repo rows"): the real-CodeBERT sample_repo numbers this project
already reported in Phase 10 came from an environment with
huggingface.co access; this sandbox does not have that access (confirmed:
huggingface.co returns HTTP 403 host_not_allowed here), so this report
cannot regenerate them. What it CAN do is run sample_repo through the exact
same offline HashEmbedder path used for tenacity, which is the only way to
get a same-embedder, apples-to-apples comparison between the two repos.
Mixing an offline tenacity number against an online sample_repo number
would conflate "different repo" with "different embedder" - exactly the
comparison this report exists to avoid.
"""
from src.evaluation.hash_embedder import HashEmbedder
from src.experiments.intent_dataset import EXPANDED_INTENTS
from src.experiments.intent_dataset import split_dataset as split_sample_repo_dataset
from src.experiments.run_ablations import format_benchmark_table, run_ablation_suite
from src.intent.intent_encoder import IntentEncoder
from src.real_repo.intent_dataset import TENACITY_INTENTS, split_tenacity_dataset
from src.real_repo.pipeline import _paths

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


if __name__ == "__main__":
    print_comparative_report()
