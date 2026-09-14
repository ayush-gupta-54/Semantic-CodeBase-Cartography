"""Phase 14: unified, dependency-tracked, cacheable pipeline CLI.

    Repository -> Ingest -> Embed -+-> GNN
                                    +-> Mine -> Train -+-> Evaluate
                                                        +-> Visualize
    (Ablate: opaque, off Embed directly)

See src/pipeline/nodes.py for why this is the real dependency graph
(GNN is a leaf; Evaluate/Visualize/Ablate are opaque) rather than the
naive linear chain, and README.md's "Phase 14" section for the full
inspection report.

Phase 15, Sub-phase 1 adds `--predict`: score ANY repo against an
already-trained checkpoint, with no mining/training and no DAG caching
involved - see src/pipeline/predict.py's module docstring for why this
needs no `.git` history on the repo being analyzed.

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

    # score ANY repo (no .git needed) against an existing checkpoint
    python main_pipeline.py --predict \\
        --source-dir /path/to/some/repo \\
        --checkpoint-dir data/real_repo/checkpoints_mined \\
        --intent-text "Add retry timeout support" \\
        --embedder real

Stages, in dependency order: ingest, embed, gnn, mine, train, evaluate,
visualize, ablate. `--stage ablate` and `--stage gnn` each pull in only
their own real dependency prefix (ingest+embed), not the mine/train
branch.
"""
import argparse
import os
import sys

from src.pipeline.nodes import PipelineConfig, build_nodes, resolve_target
from src.pipeline.orchestrator import OrchestratorError, run_pipeline
from src.pipeline.predict import EmbedderMismatchError, predict_pretrained
from src.pipeline.registry import ModelRegistry

STAGE_CHOICES = ["ingest", "embed", "gnn", "mine", "train", "evaluate", "visualize", "ablate"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 14/15: DAG-orchestrated pipeline + pretrained inference")
    parser.add_argument(
        "--target",
        default="real_repo/source/tenacity",
        help="Repo root to run against: 'sample_repo', 'real_repo/source/tenacity', "
        "or a custom path (requires --data-root). Default: real_repo/source/tenacity. Ignored with --predict.",
    )
    parser.add_argument("--data-root", default=None, help="Override the resolved data root.")

    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--all", action="store_true", help="Run every DAG stage.")
    mode_group.add_argument("--stage", choices=STAGE_CHOICES, help="Run up to and including this DAG stage.")
    mode_group.add_argument(
        "--predict",
        action="store_true",
        help="Score --source-dir against --checkpoint-dir (or --model-id) for --intent-text. "
        "No DAG, no mining/training, no .git history required on --source-dir.",
    )
    mode_group.add_argument(
        "--list-models",
        action="store_true",
        help="List every registered trained model (source repo, embedder, hyperparameters, held-out MRR) and exit.",
    )

    parser.add_argument("--force", action="store_true", help="Bypass caching; re-run every executed DAG stage.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-nodes", type=int, default=10, help="Max nodes per mined commit/release-note pair.")
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument(
        "--embedder",
        choices=["hash", "real"],
        default=None,
        help="'hash' = offline HashEmbedder; 'real' = CodeBERT (needs huggingface.co access). "
        "Defaults to 'hash' for the DAG, 'real' for --predict (see src/pipeline/predict.py "
        "for why --predict needs to match whatever trained --checkpoint-dir).",
    )
    parser.add_argument("--intent-text", default="Add retry timeout support", help="Intent to score against.")
    parser.add_argument("--source-dir", default=None, help="(--predict only) repo to analyze - no .git needed.")
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="(--predict only) directory with rgcn_state.pt + prediction_head_state.pt, "
        "e.g. data/real_repo/checkpoints_mined. Ignored if --model-id is given.",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="(--predict only) look up --checkpoint-dir via the model registry instead of passing it directly "
        "- see --list-models. A model_id IS its checkpoint_dir path, so this is a convenience lookup, "
        "not a separate ID space.",
    )
    parser.add_argument(
        "--allow-embedder-mismatch",
        action="store_true",
        help="(--predict only) bypass the hard refusal when --embedder disagrees with the registry's "
        "recorded embedder for this checkpoint. Only for deliberate testing/debugging - see "
        "src/pipeline/predict.py's EmbedderMismatchError docstring for why this defaults to a refusal.",
    )

    args = parser.parse_args(argv)
    if not args.all and not args.stage and not args.predict and not args.list_models:
        parser.error("pass --all, --stage <name>, --predict, or --list-models")
    if args.predict and not args.source_dir:
        parser.error("--predict requires --source-dir")
    if args.predict and not args.checkpoint_dir and not args.model_id:
        parser.error("--predict requires --checkpoint-dir or --model-id")
    return args


def _run_list_models(args) -> int:
    records = ModelRegistry().list()
    if not records:
        print("No registered models found under data/. Run --stage train (or --all) first.")
        return 0

    print(f"{'model_id':<45}{'source_repo':<28}{'embedder':<10}{'epochs':>7}{'MRR':>9}")
    for record in records:
        if "error" in record:
            print(f"  [unreadable] {record['checkpoint_dir']}: {record['error']}")
            continue
        mrr = record.get("held_out_mrr")
        mrr_str = f"{mrr:.4f}" if mrr is not None else "n/a"
        print(
            f"{record['model_id']:<45}{record['source_repo']:<28}{record['embedder']:<10}"
            f"{record['epochs']:>7}{mrr_str:>9}"
        )
    return 0


def _run_predict(args) -> int:
    embedder = args.embedder or "real"
    checkpoint_dir = args.checkpoint_dir
    if args.model_id:
        entry = ModelRegistry().get(args.model_id)
        if entry is None:
            print(f"error: no registered model with model_id {args.model_id!r} - see --list-models", file=sys.stderr)
            return 1
        checkpoint_dir = entry["checkpoint_dir"]

    data_root = args.data_root or os.path.join(
        "data", "predict_" + os.path.basename(os.path.normpath(args.source_dir))
    )

    print(f"Analyzing: {args.source_dir}")
    print(f"Checkpoint: {checkpoint_dir}  (embedder={embedder})")
    print(f"Scratch data_root: {data_root}")
    if embedder != "real":
        print(
            "Warning: --embedder hash only produces meaningful scores if the checkpoint "
            "was ALSO trained with --embedder hash - see src/pipeline/predict.py."
        )
    print()

    try:
        result = predict_pretrained(
            source_dir=args.source_dir,
            data_root=data_root,
            checkpoint_dir=checkpoint_dir,
            intent_text=args.intent_text,
            embedder=embedder,
            allow_embedder_mismatch=args.allow_embedder_mismatch,
        )
    except FileNotFoundError as exc:
        print(f"error: no checkpoint found in {checkpoint_dir!r} - {exc}", file=sys.stderr)
        return 1
    except EmbedderMismatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Intent: {args.intent_text!r}")
    print("Top 10 nodes by predicted relevance:")
    for node_id, score in result["predictions"][:10]:
        print(f"  {score:+.4f}  {node_id}")
    print(f"\nWrote: {result['output_html']}")
    return 0


def _run_pipeline(args) -> int:
    try:
        cfg = resolve_target(args.target, data_root=args.data_root)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    cfg.embedder = args.embedder or "hash"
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


def main(argv=None):
    args = parse_args(argv)
    if args.list_models:
        return _run_list_models(args)
    if args.predict:
        return _run_predict(args)
    return _run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())