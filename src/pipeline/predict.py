"""Phase 15, Sub-phase 1: score ANY repo against an already-trained
checkpoint - zero mining, zero training, no `.git` history or release
notes required for the repo being analyzed.

This is the piece that makes "send a repo, get blast-radius highlights"
work on a repo the model never trained on. It rests on two facts, both
already true of this codebase, not new model logic:

  1. `RGCNModel`'s weight matrices are per-relation-type and fixed-shape
     (`768 -> hidden -> 128`), independent of how many nodes a graph has
     (see `src/gnn/rgcn.py`) - architecturally inductive, not tied to a
     specific graph.
  2. `src.training.checkpoint.load_checkpoint()` (Phase 8) already
     restores saved weights into a freshly-constructed model of the same
     architecture - it doesn't care whether that model's about to run
     forward() over the graph it was trained on or a different one.

Composing those two facts - ingest+embed a new repo, build a fresh model
shell, load a pretrained checkpoint into it, run inference - is the
entire trick.

**The one constraint that actually matters, not a nitpick:** whatever
embedder (`hash` vs real CodeBERT) produced `checkpoint_dir`'s training
data MUST be the same embedder used here. `IntentProjectionHead`'s
learned weights live in that specific encoder's vector space - passing a
mismatched embedder won't raise an error, it will just silently produce
meaningless scores. `embedder="real"` is the default for exactly this
reason: it's the only choice that has a chance of generalizing to a repo
the checkpoint never saw (see README's Phase 15 section for why).

**Phase 15, Sub-phase 3 note:** `predict_pretrained()` is a one-shot
convenience (ingest+embed+score+render) that isn't reusable if a caller
already has a loaded graph and just wants to try a second intent against
it - re-ingesting/re-embedding for every intent query would be wasteful.
`score_against_checkpoint()` below is the pulled-out piece that makes
that split possible: it takes an already-loaded graph and does only the
model-construction/checkpoint-load/scoring part. `predict_pretrained()`
is now a thin composition of ingest+embed+`score_against_checkpoint()`+
render, not a separate implementation - the two never drift apart.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from src.evaluation.hash_embedder import HashEmbedder
from src.gnn.graph_dataset import load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead
from src.pipeline.registry import ModelRegistry
from src.real_repo import pipeline as real_repo_pipeline
from src.real_repo.cartography_pipeline import _graph_data, predict_with_trained_trainer
from src.training.checkpoint import load_checkpoint
from src.visualization.cartographer_ui import render_cartography_map


class EmbedderMismatchError(Exception):
    """Raised by `predict_pretrained()` when `embedder` disagrees with
    what the registry recorded for `checkpoint_dir` at training time (see
    the module docstring's "one constraint that actually matters" and
    README's "Phase 15, Sub-phase 2" section).

    This is a hard refusal, not a warning, on purpose: a mismatch here
    does not raise on its own downstream - `IntentProjectionHead.score()`
    happily runs and returns numbers - it just silently returns
    meaningless relevance scores, because those weights live in a
    specific encoder's vector space that a different embedder's output
    doesn't share. A wrong-but-plausible-looking number is a worse
    failure mode than a loud error, so this refuses by default; pass
    `allow_embedder_mismatch=True` (CLI: `--allow-embedder-mismatch`) for
    the rare case you deliberately want to override it (e.g. testing).
    """


@dataclass
class InferenceBundle:
    """Duck-types the exact 4 attributes
    `cartography_pipeline.predict_with_trained_trainer()` reads off a
    `ModelTrainer` (`.graph`, `.rgcn_model`, `.prediction_head`,
    `.intent_encoder`) - deliberately NOT a real `ModelTrainer`, since
    inference needs no optimizer, no seed, no checkpoint_dir of its own.
    Building a real `ModelTrainer` here would work too (duck typing), but
    would construct and immediately discard an Adam optimizer for no
    reason.
    """

    graph: object
    rgcn_model: RGCNModel
    prediction_head: IntentProjectionHead
    intent_encoder: object


def _paths(data_root: str) -> dict:
    return real_repo_pipeline._paths(data_root)  # noqa: SLF001 - shared internal helper, same pattern as nodes.py


def _check_embedder_mismatch(checkpoint_dir: str, embedder: str, allow_embedder_mismatch: bool) -> None:
    """Raises `EmbedderMismatchError` if `checkpoint_dir` is registered
    and its recorded embedder disagrees with `embedder` - see that
    exception's own docstring for why this is a hard refusal by default.
    A no-op if `allow_embedder_mismatch` is True or `checkpoint_dir` was
    never registered (nothing recorded to compare against).

    Factored out from `predict_pretrained()` so `score_against_checkpoint()`
    below and Sub-phase 3's API layer can both call it explicitly at
    their own entry point, rather than either duplicating the check or
    silently inheriting it from a function that also does unrelated work
    (ingest/embed). "Should this operation even be attempted" is a
    caller-level policy decision, not something the scoring logic itself
    should own.
    """
    if allow_embedder_mismatch:
        return
    registered = ModelRegistry().get(checkpoint_dir)
    if registered is not None and registered.get("embedder") not in (None, embedder):
        raise EmbedderMismatchError(
            f"checkpoint_dir {checkpoint_dir!r} was registered as trained with "
            f"embedder={registered['embedder']!r}, but embedder={embedder!r} was "
            "requested. IntentProjectionHead's learned weights live in that "
            "specific encoder's vector space - scoring with a different embedder "
            "will not raise on its own, it will just silently produce meaningless "
            "relevance scores. Pass allow_embedder_mismatch=True (CLI: "
            "--allow-embedder-mismatch) if you deliberately intend this."
        )


def score_against_checkpoint(graph, checkpoint_dir: str, intent_text: str, embedder: str, hf_token: Optional[str] = None) -> list:
    """Score an already-ingested-and-embedded `graph` (e.g. from
    `load_graph_dataset()`) against `checkpoint_dir`, with no disk I/O of
    its own for ingestion/embedding.

    This is the piece `predict_pretrained()` and Sub-phase 3's
    `POST /api/analyze/{session_id}/intent` both need - factored out so a
    second intent query against an already-loaded graph doesn't have to
    re-ingest/re-embed anything, and so the two callers share one
    implementation of "build a model shell, load a checkpoint into it,
    score" instead of drifting apart.

    Does NOT check for an embedder mismatch itself - call
    `_check_embedder_mismatch()` first if that's wanted (both
    `predict_pretrained()` and the API layer do). Kept separate on
    purpose: a pure scoring function shouldn't also own the "is this
    operation allowed" policy decision.

    `hf_token` (Sub-phase 5, Part C): only used when `embedder == "real"`
    - this function builds a FRESH `IntentEncoder` on every call (it has
    to: intent text differs per call), so every real-embedder call needs
    the token threaded through here too, not just at `/api/analyze` time.
    Found as a real gap during review: `/api/analyze` correctly threads
    `hf_token` into the graph's own embedding, but the original version
    of this function had no way to receive one at all - meaning every
    `/intent` call for a real-embedder session silently fell back to
    env-var-only auth, undermining the UI token specifically for the
    request pattern (repeated intent queries against one session) most
    likely to accumulate toward `huggingface.co`'s unauthenticated rate
    limit. Defaults to `None` - fully backward-compatible, matches every
    existing caller's behavior when no token is available.

    Returns: `[(node_id, score), ...]`, as `predict_with_trained_trainer()`
    returns it.

    Raises:
        FileNotFoundError: if `checkpoint_dir` doesn't contain a valid
            checkpoint (from `torch.load()` inside `load_checkpoint()`).
    """
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    load_checkpoint(rgcn_model, prediction_head, checkpoint_dir)

    intent_encoder = IntentEncoder(hf_token=hf_token) if embedder == "real" else IntentEncoder(embedder=HashEmbedder())
    bundle = InferenceBundle(
        graph=graph, rgcn_model=rgcn_model, prediction_head=prediction_head, intent_encoder=intent_encoder
    )
    return predict_with_trained_trainer(bundle, intent_text)


def predict_pretrained(
    source_dir: str,
    data_root: str,
    checkpoint_dir: str,
    intent_text: str,
    embedder: str = "real",
    output_html: Optional[str] = None,
    allow_embedder_mismatch: bool = False,
    hf_token: Optional[str] = None,
) -> dict:
    """Ingest + embed ANY repo, score it against an already-trained
    checkpoint, and render the result.

    Args:
        source_dir: path to the repo to analyze - no `.git` history or
            release notes needed, unlike `train`/`mine`.
        data_root: scratch output location for THIS repo's graph/
            embeddings. Keep it separate from wherever `checkpoint_dir`'s
            own training data_root was, so re-running this against a
            different repo doesn't clobber another repo's ingested graph.
        checkpoint_dir: directory containing `rgcn_state.pt` +
            `prediction_head_state.pt` from a previous `train` run, e.g.
            `data/real_repo/checkpoints_mined`. Also doubles as this
            checkpoint's registry `model_id`, if it was registered - see
            `src.pipeline.registry`.
        intent_text: the natural-language intent to score every node
            against.
        embedder: "hash" or "real" - MUST match whatever embedder
            produced `checkpoint_dir`'s training data (see module
            docstring). Defaults to "real". Checked against the registry
            (if `checkpoint_dir` was registered) before anything else
            runs - see `allow_embedder_mismatch`.
        output_html: where to write the rendered map. Defaults to
            `<data_root>/cartography_map.html`.
        allow_embedder_mismatch: if `False` (the default), raises
            `EmbedderMismatchError` when `checkpoint_dir` is registered
            and its recorded `embedder` disagrees with `embedder`. An
            unregistered `checkpoint_dir` (no `model.json` present) is
            never blocked by this check - there's nothing recorded to
            compare against, so the pre-registry behavior (trust the
            caller) applies unchanged.
        hf_token: Sub-phase 5, Part C - only used when `embedder ==
            "real"`, passed through to both the node-embedding step
            (`real_repo_pipeline.embed()`) and the intent-encoding step
            (`score_against_checkpoint()`). Defaults to `None` (env-var/
            cache auto-detection only), fully backward-compatible.

    Returns:
        {"predictions": [(node_id, score), ...], "output_html": str}

    Raises:
        EmbedderMismatchError: see `allow_embedder_mismatch` above. Raised
            BEFORE ingest/embed run (fail fast on an operation that's
            already known to be pointless), same order as before this
            function was split into `score_against_checkpoint()`.
        FileNotFoundError: if `checkpoint_dir` doesn't contain a valid
            checkpoint (surfaced directly from `torch.load()` inside
            `load_checkpoint()` - not caught/reworded here, so the
            original path shows up in the traceback).
    """
    _check_embedder_mismatch(checkpoint_dir, embedder, allow_embedder_mismatch)

    real_repo_pipeline.ingest(source_dir=source_dir, data_root=data_root)
    embedder_obj = None if embedder == "real" else HashEmbedder()
    real_repo_pipeline.embed(data_root=data_root, repo_root=source_dir, embedder=embedder_obj, hf_token=hf_token)

    paths = _paths(data_root)
    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])

    predictions = score_against_checkpoint(graph, checkpoint_dir, intent_text, embedder, hf_token=hf_token)

    output_html = output_html or os.path.join(data_root, "cartography_map.html")
    render_cartography_map(_graph_data(paths["graph_dir"]), predictions, output_html, title=intent_text)

    return {"predictions": predictions, "output_html": output_html}