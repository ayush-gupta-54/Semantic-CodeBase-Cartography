"""Phase 14: wires this project's real Phase 1-13 entry points into
`orchestrator.Node` objects.

Every `run_fn` below is a thin, in-process call into an existing,
unmodified Phase 1-13 function - see README.md's "Phase 14" section for
the full inspection report this wiring is based on. Nothing here
re-implements ingestion/embedding/GNN/training/mining/visualization logic.

Real dependency graph (verified by reading the code, not assumed from the
"Ingest -> Embed -> GNN -> Mine -> Train -> Evaluate -> Visualize" prose
order):

    ingest -> embed -+-> gnn        (LEAF: only src.intent.intent_predictor
                      |               reads gnn_embeddings.npy; it is not
                      |               an input to mine/train/evaluate/
                      |               visualize - every one of those runs
                      |               a LIVE R-GCN forward pass over
                      |               embeddings.npy instead, every step)
                      |
                      +-> mine -> train -+-> evaluate   (opaque)
                                         +-> visualize  (opaque)

    ablate: opaque, depends only on embed - builds its own fresh models,
    never touches mine/train's outputs.

"Opaque" (evaluate, visualize, ablate) means the node internally performs
its own complete mine/train/evaluate/render sweep in one call into
unmodified Phase 12/13 code - decomposing it further into independently
cacheable sub-nodes would mean rewriting that code, which is out of
Phase 14's scope. Each opaque node is still cached as a single unit; the
"opaque" behavior only governs what happens *inside* it once it runs.
"""
from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field
from typing import Optional

from src.evaluation.evaluator import ModelEvaluator
from src.evaluation.hash_embedder import HashEmbedder
from src.gnn.graph_dataset import load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead
from src.pipeline.orchestrator import Node
from src.pipeline.registry import ModelRegistry
from src.real_repo import cartography_pipeline
from src.real_repo import mined_training
from src.real_repo import pipeline as real_repo_pipeline
from src.experiments import intent_dataset as sample_intent_dataset
from src.experiments.run_ablations import run_ablation_suite
from src.training.checkpoint import save_checkpoint
from src.training.trainer import ModelTrainer

try:
    from src.real_repo import intent_dataset as tenacity_intent_dataset
except ImportError:  # pragma: no cover - defensive; module exists in-repo
    tenacity_intent_dataset = None


def _list_py_files(root: str) -> list:
    """Every `.py` file under `root`, used as a Node's `inputs` so ingest's
    cache check reacts to source changes. Sorted for determinism."""
    if not os.path.isdir(root):
        return []
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", "node_modules", "build"}]
        for name in filenames:
            if name.endswith(".py"):
                found.append(os.path.join(dirpath, name))
    return sorted(found)


@dataclass
class PipelineConfig:
    """Everything a run of the DAG needs, gathered in one place so
    `build_nodes()` and `main_pipeline.py`'s CLI share a single source of
    truth for what's fingerprint-relevant.

    `target` is the raw value the user passed (e.g. "sample_repo" or
    "real_repo/source/tenacity"); `source_dir`/`mining_source_dir`/
    `data_root` are resolved from it - see `resolve_target()`. This keeps
    ingest/embed/gnn genuinely reusable against ANY target (Section 2.4's
    "parameterization uniformity" requirement) while mine/train/evaluate/
    visualize simply no-op-to-empty when `mining_source_dir` has no git
    history or release notes (true for sample_repo today - it never had a
    mining phase; nothing here hardcodes that, it falls out of
    `commit_miner.build_dataset()`'s own behavior).
    """

    target: str
    source_dir: str
    data_root: str
    mining_source_dir: Optional[str] = None
    embedder: str = "hash"  # "hash" (offline HashEmbedder) or "real" (CodeBERT)
    seed: int = 42
    epochs: int = 30
    lr: float = 1e-3
    max_nodes: int = 10
    test_fraction: float = 0.3
    num_negatives: Optional[int] = None
    intent_text: str = "Add retry timeout support"
    hf_token: Optional[str] = None  # Sub-phase 5, Part C - only used when embedder == "real"


def resolve_target(target: str, data_root: Optional[str] = None) -> PipelineConfig:
    """Resolve a `--target` string into concrete paths.

    Two presets match the paths already used throughout Phases 11-13:
      - "sample_repo"                -> source_dir="sample_repo",
                                         data_root="data" (main.py's own
                                         default output location),
                                         no mining source (sample_repo has
                                         no git history or release notes).
      - "real_repo/source/tenacity"  -> source_dir=".../tenacity" (the
                                         inner package - real_repo.pipeline.
                                         DEFAULT_SOURCE_DIR), mining_source_
                                         dir="real_repo/source/tenacity"
                                         (the vendored repo root, where
                                         releasenotes/ lives - see
                                         mined_training.py's own docstring
                                         on why these two differ),
                                         data_root="data/real_repo".
    Anything else is treated as a custom repo root: it's used as both the
    ingestion source and the mining root, with `data_root` required via
    the override (raises if not given), since there's no existing
    convention for a data root outside these two presets to fall back to.
    """
    if target.rstrip("/") == "sample_repo":
        return PipelineConfig(
            target=target,
            source_dir="sample_repo",
            data_root=data_root or "data",
            mining_source_dir=None,
        )

    if target.rstrip("/").endswith("real_repo/source/tenacity"):
        return PipelineConfig(
            target=target,
            source_dir=os.path.join(target.rstrip("/"), "tenacity"),
            data_root=data_root or real_repo_pipeline.DEFAULT_DATA_ROOT,
            mining_source_dir=target.rstrip("/"),
        )

    if data_root is None:
        raise ValueError(
            f"Unrecognized --target {target!r} - pass --data-root explicitly "
            "for any target other than 'sample_repo' or 'real_repo/source/tenacity'."
        )
    return PipelineConfig(target=target, source_dir=target, data_root=data_root, mining_source_dir=target)


def _paths(data_root: str) -> dict:
    return real_repo_pipeline._paths(data_root)  # noqa: SLF001 - shared internal helper, see mined_training.py's own use


def _build_intent_encoder(cfg: PipelineConfig) -> IntentEncoder:
    # cfg.hf_token deliberately never appears in any node's config_fn()
    # fingerprint dict below - those get written to disk verbatim by
    # orchestrator.write_meta() (<output>.meta.json), and a secret token
    # has no business ending up in a cache-fingerprint file on disk.
    if cfg.embedder == "real":
        return IntentEncoder(hf_token=cfg.hf_token)
    return IntentEncoder(embedder=HashEmbedder())


@contextlib.contextmanager
def _preserve_mtime(path: str):
    """Both `evaluate` (`mined_training.run_mined_vs_simulated_comparison()`)
    and `visualize` (`cartography_pipeline.run_cartography()` ->
    `mine_training_data()`) rewrite `mined_pairs.json` as an internal side
    effect every time they run - Phase 13's version behind a `persist=True`
    default, Phase 12's version unconditionally, with no flag at all. Left
    alone, either rewrite bumps `mined_pairs.json`'s mtime to after
    `train`'s already-current checkpoint, making `train` look stale (and
    re-run) on the next pipeline invocation - not because anything `train`
    actually depends on changed, but purely because `evaluate`/`visualize`
    ran. Restoring the original mtime afterward neutralizes that side
    effect without touching `mined_training.py` or `cartography_pipeline.py`.
    """
    before = os.path.getmtime(path) if os.path.exists(path) else None
    try:
        yield
    finally:
        if before is not None and os.path.exists(path):
            os.utime(path, (before, before))


def _mined_checkpoint_dir(cfg: PipelineConfig) -> str:
    """`data_root/checkpoints_mined` - same convention as
    `mined_training.MINED_CHECKPOINT_DIR`, but derived from THIS run's
    `data_root` instead of that module's hardcoded `data/real_repo`
    constant, so it stays correct for any target (Section 2.4)."""
    return os.path.join(cfg.data_root, "checkpoints_mined")


def _compute_held_out_mrr(graph, rgcn_model, prediction_head, intent_encoder, test_pairs) -> Optional[float]:
    """Best-effort held-out MRR for the checkpoint `_build_train_node` just
    produced, using `mine`'s own test split and the model already sitting
    in memory - see README's "Phase 15, Sub-phase 2" section for why this
    lives in `train`, not `evaluate`: `evaluate` is opaque and trains its
    OWN separate model internally (see `_build_evaluate_node`'s
    docstring) - it never touches the checkpoint `train` writes, so
    nothing else in this codebase ever computes an MRR for THIS specific
    checkpoint. Doing it here costs one extra forward pass over an
    already-loaded graph and already-encoded test intents - not a second
    train/eval cycle.

    Returns `None` (never raises) if `test_pairs` is empty or evaluation
    fails for any reason - a registry entry with no MRR is a normal,
    expected outcome (e.g. a target with too few mined pairs to hold any
    out), not a training failure worth crashing the whole `train` stage
    over. This is the "graceful fallback" the registry's `held_out_mrr`
    field is documented to allow.
    """
    if not test_pairs:
        return None
    try:
        evaluator = ModelEvaluator(graph, rgcn_model, prediction_head, intent_encoder=intent_encoder)
        return evaluator.evaluate_dataset(test_pairs)["mrr"]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Node builders
# ---------------------------------------------------------------------------


def _build_ingest_node(cfg: PipelineConfig, log_fn=None) -> Node:
    paths = _paths(cfg.data_root)

    def run_fn(config):
        if log_fn:
            log_fn(f"[ingest] parsing {cfg.source_dir} ...")
        _graph, stats = real_repo_pipeline.ingest(source_dir=cfg.source_dir, data_root=cfg.data_root)
        if log_fn:
            log_fn(f"[ingest] done: {stats['num_nodes']} nodes, {stats['num_edges']} edges")

    return Node(
        name="ingest",
        depends_on=[],
        inputs=_list_py_files(cfg.source_dir),
        outputs=[
            os.path.join(paths["graph_dir"], "nodes.json"),
            os.path.join(paths["graph_dir"], "edges.json"),
        ],
        run_fn=run_fn,
        config_fn=lambda: {"source_dir": cfg.source_dir, "data_root": cfg.data_root},
    )


def _build_embed_node(cfg: PipelineConfig, log_fn=None) -> Node:
    paths = _paths(cfg.data_root)

    def run_fn(config):
        if log_fn:
            log_fn(f"[embed] embedding nodes ({cfg.embedder}) ...")
        embedder = None if cfg.embedder == "real" else HashEmbedder()
        real_repo_pipeline.embed(
            data_root=cfg.data_root,
            repo_root=cfg.source_dir,
            embedder=embedder,
            hf_token=cfg.hf_token,
            log_fn=log_fn,
        )
        if log_fn:
            log_fn("[embed] done")

    return Node(
        name="embed",
        depends_on=["ingest"],
        inputs=[
            os.path.join(paths["graph_dir"], "nodes.json"),
            os.path.join(paths["graph_dir"], "edges.json"),
        ],
        outputs=[
            os.path.join(paths["embedding_dir"], "embeddings.npy"),
            os.path.join(paths["embedding_dir"], "embedding_index.json"),
        ],
        run_fn=run_fn,
        config_fn=lambda: {"data_root": cfg.data_root, "repo_root": cfg.source_dir, "embedder": cfg.embedder},
    )


def _build_gnn_node(cfg: PipelineConfig) -> Node:
    paths = _paths(cfg.data_root)

    def run_fn(config):
        real_repo_pipeline.run_gnn(data_root=cfg.data_root)

    return Node(
        name="gnn",
        depends_on=["embed"],
        inputs=[
            os.path.join(paths["embedding_dir"], "embeddings.npy"),
            os.path.join(paths["embedding_dir"], "embedding_index.json"),
        ],
        outputs=[
            os.path.join(paths["gnn_dir"], "gnn_embeddings.npy"),
            os.path.join(paths["gnn_dir"], "gnn_embedding_index.json"),
        ],
        run_fn=run_fn,
        config_fn=dict,  # nothing to fingerprint - see reproducible=False below
        reproducible=False,  # NodeEncoder/run_gnn expose no seed anywhere
    )


def _build_mine_node(cfg: PipelineConfig, log_fn=None) -> Node:
    paths = _paths(cfg.data_root)
    mined_pairs_path = os.path.join(cfg.data_root, "mined_pairs.json")

    def run_fn(config):
        if log_fn:
            log_fn("[mine] mining commit/release-note history for training pairs ...")
        pairs, train_pairs, test_pairs = mined_training.build_mined_dataset(
            source_dir=cfg.mining_source_dir,
            data_root=cfg.data_root,
            max_nodes=cfg.max_nodes,
            test_fraction=cfg.test_fraction,
            persist=True,
        )
        if log_fn:
            log_fn(f"[mine] done: {len(pairs)} pairs mined ({len(train_pairs)} train / {len(test_pairs)} test)")

    return Node(
        name="mine",
        depends_on=["embed"],
        inputs=[os.path.join(paths["graph_dir"], "nodes.json")],
        outputs=[mined_pairs_path],
        run_fn=run_fn,
        config_fn=lambda: {
            "source_dir": cfg.mining_source_dir,
            "max_nodes": cfg.max_nodes,
            "test_fraction": cfg.test_fraction,
        },
    )


def _build_train_node(cfg: PipelineConfig, log_fn=None) -> Node:
    """Trains the Full Model on Mine's train split.

    Deviates from "call the existing wrapper as-is" in one place:
    `mined_training.train_on_pairs()` doesn't forward `lr` to
    `ModelTrainer`, so this constructs `RGCNModel` / `IntentProjectionHead`
    / `ModelTrainer` directly (all public classes `mined_training.py`
    itself builds the exact same way - see its `_fresh_model()`) purely to
    thread `lr` through end-to-end, per the CLI requirement. No Phase 13
    file is modified to do this.

    `log_fn`, if given, also becomes `ModelTrainer.train()`'s
    `progress_callback` - one epoch-granular log line per epoch, not just
    a stage-start/stage-end pair like the other three node builders. This
    is the one stage in `/api/train`'s job that can run for minutes, so
    it's the one that needs finer-than-stage-level visibility - see
    README's "Phase 15, Sub-phase 5" section for the reasoning.
    """
    checkpoint_dir = _mined_checkpoint_dir(cfg)
    rgcn_path = os.path.join(checkpoint_dir, "rgcn_state.pt")
    prediction_head_path = os.path.join(checkpoint_dir, "prediction_head_state.pt")
    paths = _paths(cfg.data_root)

    def run_fn(config):
        all_pairs, train_pairs, test_pairs = mined_training.build_mined_dataset(
            source_dir=cfg.mining_source_dir,
            data_root=cfg.data_root,
            max_nodes=cfg.max_nodes,
            test_fraction=cfg.test_fraction,
            persist=False,
        )
        if not train_pairs:
            raise ValueError(
                f"No mined training pairs available for target {cfg.target!r} - "
                "mining needs either a .git history or releasenotes/notes/*.yaml "
                "under the mining source dir."
            )

        if log_fn:
            log_fn(f"[train] starting training on {len(train_pairs)} pairs for {cfg.epochs} epochs ...")

        graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])
        rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
        prediction_head = IntentProjectionHead(
            intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features
        )
        trainer_kwargs = {"seed": cfg.seed, "lr": cfg.lr, "checkpoint_dir": checkpoint_dir}
        if cfg.num_negatives is not None:
            trainer_kwargs["num_negatives"] = cfg.num_negatives
        intent_encoder = _build_intent_encoder(cfg)
        trainer = ModelTrainer(
            graph, rgcn_model, prediction_head, intent_encoder=intent_encoder, **trainer_kwargs
        )

        progress_callback = None
        if log_fn:
            def progress_callback(epoch, epochs, mean_loss):
                log_fn(f"[train] epoch {epoch}/{epochs} loss={mean_loss:.4f}")

        trainer.train(train_pairs, epochs=cfg.epochs, verbose=False, progress_callback=progress_callback)
        save_checkpoint(trainer.rgcn_model, trainer.prediction_head, checkpoint_dir)

        if log_fn:
            log_fn("[train] evaluating held-out MRR ...")
        held_out_mrr = _compute_held_out_mrr(
            graph, trainer.rgcn_model, trainer.prediction_head, intent_encoder, test_pairs
        )
        ModelRegistry().register(
            checkpoint_dir,
            source_repo=cfg.target,
            embedder=cfg.embedder,
            epochs=cfg.epochs,
            seed=cfg.seed,
            lr=cfg.lr,
            mined_pair_count=len(train_pairs),
            held_out_mrr=held_out_mrr,
            extra={
                "num_mined_pairs_total": len(all_pairs),
                "num_test_pairs": len(test_pairs),
                "num_negatives": cfg.num_negatives,
            },
        )
        if log_fn:
            mrr_text = f"{held_out_mrr:.4f}" if held_out_mrr is not None else "n/a"
            log_fn(f"[train] done: registered {checkpoint_dir} (held_out_mrr={mrr_text})")

    return Node(
        name="train",
        depends_on=["mine"],
        inputs=[
            os.path.join(paths["embedding_dir"], "embeddings.npy"),
            os.path.join(cfg.data_root, "mined_pairs.json"),
        ],
        outputs=[rgcn_path, prediction_head_path, os.path.join(checkpoint_dir, "model.json")],
        run_fn=run_fn,
        config_fn=lambda: {
            "seed": cfg.seed,
            "epochs": cfg.epochs,
            "lr": cfg.lr,
            "num_negatives": cfg.num_negatives,
            "embedder": cfg.embedder,
            "max_nodes": cfg.max_nodes,
            "test_fraction": cfg.test_fraction,
        },
    )


def _build_evaluate_node(cfg: PipelineConfig) -> Node:
    """Opaque: `mined_training.run_mined_vs_simulated_comparison()` mines
    and trains its OWN mined/simulated trainers internally rather than
    reusing `train`'s saved checkpoint - see module docstring. Its output
    is a new artifact (`mined_vs_simulated_report.json`); Phase 13 itself
    never persisted this, it only printed a table."""
    report_path = os.path.join(cfg.data_root, "mined_vs_simulated_report.json")
    train_checkpoint = os.path.join(_mined_checkpoint_dir(cfg), "rgcn_state.pt")
    mined_pairs_path = os.path.join(cfg.data_root, "mined_pairs.json")

    def run_fn(config):
        with _preserve_mtime(mined_pairs_path):
            result = mined_training.run_mined_vs_simulated_comparison(
                data_root=cfg.data_root,
                source_dir=cfg.mining_source_dir,
                intent_encoder=_build_intent_encoder(cfg),
                epochs=cfg.epochs,
                seed=cfg.seed,
                max_nodes=cfg.max_nodes,
            )
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)

    return Node(
        name="evaluate",
        depends_on=["train"],
        inputs=[train_checkpoint],
        outputs=[report_path],
        run_fn=run_fn,
        config_fn=lambda: {
            "seed": cfg.seed,
            "epochs": cfg.epochs,
            "embedder": cfg.embedder,
            "max_nodes": cfg.max_nodes,
        },
        opaque=True,
    )


def _build_visualize_node(cfg: PipelineConfig) -> Node:
    """Opaque: `cartography_pipeline.run_cartography()` mines, trains its
    own trainer, predicts, and renders in one call - it does not consume
    `train`'s checkpoint either (same reason as evaluate).

    Its internal `mine_training_data()` (Phase 12's OWN mining wrapper -
    distinct from Phase 13's `mined_training.build_mined_dataset()` that
    `mine`/`train` use) has no `persist` flag at all: it unconditionally
    calls `save_dataset()` and rewrites `mined_pairs.json` every time this
    runs. Wrapped in `_preserve_mtime()` for the same reason as `evaluate`
    - without it, running `visualize` bumps `mined_pairs.json`'s mtime
    past `train`'s checkpoint and makes `train` look stale on the very
    next pipeline run, for no real reason.
    """
    output_html = os.path.join(cfg.data_root, "cartography_map.html")
    train_checkpoint = os.path.join(_mined_checkpoint_dir(cfg), "rgcn_state.pt")
    mined_pairs_path = os.path.join(cfg.data_root, "mined_pairs.json")

    def run_fn(config):
        with _preserve_mtime(mined_pairs_path):
            cartography_pipeline.run_cartography(
                intent_text=cfg.intent_text,
                source_repo=cfg.mining_source_dir,
                data_root=cfg.data_root,
                epochs=cfg.epochs,
                seed=cfg.seed,
                output_html=output_html,
            )

    return Node(
        name="visualize",
        depends_on=["train"],
        inputs=[train_checkpoint],
        outputs=[output_html],
        run_fn=run_fn,
        config_fn=lambda: {"intent_text": cfg.intent_text, "seed": cfg.seed, "epochs": cfg.epochs},
        opaque=True,
    )



def _build_ablate_node(cfg: PipelineConfig) -> Node:
    """Opaque: the Phase 10 ablation sweep. Uses `cfg.mining_source_dir`
    only to decide which hand-written intent dataset applies (tenacity's
    vs. sample_repo's) - the sweep itself reads `embed`'s graph/embedding
    dirs directly and never touches mine/train's outputs."""
    paths = _paths(cfg.data_root)
    report_path = os.path.join(cfg.data_root, "ablation_report.json")

    def run_fn(config):
        if cfg.mining_source_dir is not None and tenacity_intent_dataset is not None:
            train_pairs, test_pairs = tenacity_intent_dataset.split_tenacity_dataset(seed=cfg.seed)
        else:
            train_pairs, test_pairs = sample_intent_dataset.split_dataset(
                sample_intent_dataset.EXPANDED_INTENTS, seed=cfg.seed
            )
        results = run_ablation_suite(
            train_pairs,
            test_pairs,
            epochs=cfg.epochs,
            intent_encoder=_build_intent_encoder(cfg),
            seed=cfg.seed,
            graph_dir=paths["graph_dir"],
            embedding_dir=paths["embedding_dir"],
        )
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)

    return Node(
        name="ablate",
        depends_on=["embed"],
        inputs=[
            os.path.join(paths["embedding_dir"], "embeddings.npy"),
            os.path.join(paths["graph_dir"], "nodes.json"),
        ],
        outputs=[report_path],
        run_fn=run_fn,
        config_fn=lambda: {"seed": cfg.seed, "epochs": cfg.epochs, "embedder": cfg.embedder, "target": cfg.target},
        opaque=True,
    )


def build_nodes(cfg: PipelineConfig, log_fn=None) -> dict:
    """Build the full node set for one run configuration.

    `mine`/`train`/`evaluate`/`visualize` are still built (and included in
    the returned dict/topological order) even when `cfg.mining_source_dir`
    is None (e.g. the `sample_repo` target) - their `run_fn` will raise a
    clear `ValueError` if actually invoked with no mineable history,
    rather than being silently absent from `--all`/`--stage` cutoffs.

    `log_fn`, if given, is an optional `Callable[[str], None]` forwarded
    to `ingest`/`embed`/`mine`/`train` only (Phase 15 Sub-phase 5's
    background-job progress log - see `src.api.jobs`). `None` (the
    default, used by every existing CLI call in `main_pipeline.py`) is a
    complete no-op: none of those four node builders' behavior changes
    beyond skipping the `if log_fn:` blocks entirely.
    """
    nodes = [
        _build_ingest_node(cfg, log_fn=log_fn),
        _build_embed_node(cfg, log_fn=log_fn),
        _build_gnn_node(cfg),
        _build_mine_node(cfg, log_fn=log_fn),
        _build_train_node(cfg, log_fn=log_fn),
        _build_evaluate_node(cfg),
        _build_visualize_node(cfg),
        _build_ablate_node(cfg),
    ]
    return {node.name: node for node in nodes}