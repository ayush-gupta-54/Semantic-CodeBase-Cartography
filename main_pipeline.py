"""Phase 14: unified, dependency-tracked, cacheable pipeline CLI.

    Repository -> Ingest -> Embed -+-> GNN
                                    +-> Mine -> Train -+-> Evaluate
                                                        +-> Visualize
    (Ablate: opaque, off Embed directly)

See src/pipeline/nodes.py for why this is the real dependency graph
(GNN is a leaf; Evaluate/Visualize/Ablate are opaque) rather than the
naive linear chain, and README.md's "Phase 14" section for the full
inspection report.

Usage:
    # run the entire pipeline end-to-end against the vendored tenacity repo
    python main_pipeline.py --target real_repo/source/tenacity --all

    # run up to (and including) a specific stage
    python main_pipeline.py --target real_repo/source/tenacity --stage visualize

    # bypass caching entirely
    python main_pipeline.py --target real_repo/source/tenacity --all --force

    # try it on the bundled sample repo (ingest/embed/gnn/ablate only -
    # sample_repo has no git history or release notes to mine)
    python main_pipeline.py --target sample_repo --stage gnn

Stages, in dependency order: ingest, embed, gnn, mine, train, evaluate,
visualize, ablate. `--stage ablate` and `--stage gnn` each pull in only
their own real dependency prefix (ingest+embed), not the mine/train
branch.
"""
import argparse
import sys

from src.pipeline.nodes import PipelineConfig, build_nodes, resolve_target
from src.pipeline.orchestrator import OrchestratorError, run_pipeline

STAGE_CHOICES = ["ingest", "embed", "gnn", "mine", "train", "evaluate", "visualize", "ablate"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 14: DAG-orchestrated pipeline")
    parser.add_argument(
        "--target",
        default="real_repo/source/tenacity",
        help="Repo root to run against: 'sample_repo', 'real_repo/source/tenacity', "
        "or a custom path (requires --data-root). Default: real_repo/source/tenacity",
    )
    parser.add_argument("--data-root", default=None, help="Override the resolved data root.")

    stage_group = parser.add_mutually_exclusive_group()
    stage_group.add_argument("--all", action="store_true", help="Run every stage.")
    stage_group.add_argument("--stage", choices=STAGE_CHOICES, help="Run up to and including this stage.")

    parser.add_argument("--force", action="store_true", help="Bypass caching; re-run every executed stage.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-nodes", type=int, default=10, help="Max nodes per mined commit/release-note pair.")
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument(
        "--embedder",
        choices=["hash", "real"],
        default="hash",
        help="'hash' = offline HashEmbedder (default); 'real' = CodeBERT (needs huggingface.co access).",
    )
    parser.add_argument("--intent-text", default="Add retry timeout support", help="Intent for the visualize stage.")

    args = parser.parse_args(argv)
    if not args.all and not args.stage:
        parser.error("pass --all or --stage <name>")
    return args


def main(argv=None):
    args = parse_args(argv)

    try:
        cfg = resolve_target(args.target, data_root=args.data_root)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    cfg.embedder = args.embedder
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.lr = args.lr
    cfg.max_nodes = args.max_nodes
    cfg.test_fraction = args.test_fraction
    cfg.intent_text = args.intent_text

    nodes = build_nodes(cfg)
    target_stage = None if args.all else args.stage

    print(f"Target: {cfg.target}  (source_dir={cfg.source_dir}, data_root={cfg.data_root})")
    if cfg.mining_source_dir is None:
        print("Note: no mining source for this target - mine/train/evaluate/visualize will error if reached.")
    print()

    try:
        results = run_pipeline(nodes, target_stage=target_stage, force=args.force)
    except OrchestratorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    ran = [name for name, r in results.items() if r["ran"]]
    skipped = [name for name, r in results.items() if not r["ran"]]
    print()
    print(f"Ran: {ran or '(none - everything cached)'}")
    print(f"Skipped (cached): {skipped or '(none)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
