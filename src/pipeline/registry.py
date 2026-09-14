"""Phase 15, Sub-phase 2: model registry - makes "a trained model" a
first-class, listable artifact instead of a directory path you have to
remember.

Design (see README.md's "Phase 15, Sub-phase 2" section for the full
writeup and the inspection this was based on):

  - One JSON sidecar per checkpoint (`<checkpoint_dir>/model.json`),
    colocated with `rgcn_state.pt`/`prediction_head_state.pt` - the same
    "metadata lives right next to the artifact it describes" pattern
    `orchestrator.write_meta()`/`read_meta()` already use for
    `<primary_output>.meta.json`. This is a sibling of an existing
    convention, not a new one.
  - `model_id` IS the checkpoint_dir path (normalized), not a generated
    ID. `checkpoint_dir` is already the sole identity a trained model has
    everywhere else in this codebase - `save_checkpoint()`,
    `load_checkpoint()`, and `predict_pretrained()` all key off it
    directly. A second, generated ID scheme would just be a second
    identity that can drift from the first.
  - `list()` globs the filesystem for `model.json` files under a root,
    rather than reading one central index file. Trade-off, stated
    plainly: this makes `list()` O(directories-on-disk) instead of O(1) -
    fine at the scale this project actually has (dozens of checkpoints,
    not millions) - and it buys real correctness a central index can't:
    delete a checkpoint directory by hand, and its registry entry
    disappears with it automatically. A central index would keep listing
    a model that no longer exists until something remembers to prune it.
  - This module contains NO training/evaluation logic of its own -
    `held_out_mrr` arrives as a plain, already-computed (or already-None)
    argument. Computing it (and deciding when to give up and record None)
    is `src.pipeline.nodes`'s job, since that's the only place with the
    live model + test pairs in scope right after training. Same
    separation of concerns as `orchestrator.py` containing no
    ingestion/embedding/training logic of its own.
"""
from __future__ import annotations

import glob
import json
import os
import time
from typing import Optional

MODEL_SIDECAR_FILENAME = "model.json"
DEFAULT_REGISTRY_ROOT = "data"


class RegistryError(Exception):
    """Raised for an invalid registration (no real checkpoint files at
    `checkpoint_dir`) or a corrupted `model.json` this module can't
    safely interpret."""


def _model_id(checkpoint_dir: str) -> str:
    """Normalize checkpoint_dir into the stable key used as model_id -
    forward slashes, no trailing slash, so register()/get() agree on the
    same string regardless of how a caller happened to write the path
    (e.g. a trailing "/" or Windows-style separators)."""
    return os.path.normpath(checkpoint_dir).replace(os.sep, "/")


class ModelRegistry:
    """Reads/writes `model.json` sidecars under one or more checkpoint
    directories. Stateless beyond `root` (used only by `list()` to know
    where to search) - `register()`/`get()` both take a `checkpoint_dir`
    explicitly, so they work for any checkpoint regardless of `root`.
    """

    def __init__(self, root: str = DEFAULT_REGISTRY_ROOT):
        self.root = root

    def _sidecar_path(self, checkpoint_dir: str) -> str:
        return os.path.join(checkpoint_dir, MODEL_SIDECAR_FILENAME)

    def register(
        self,
        checkpoint_dir: str,
        *,
        source_repo: str,
        embedder: str,
        epochs: int,
        seed: int,
        lr: float,
        mined_pair_count: int,
        held_out_mrr: Optional[float] = None,
        extra: Optional[dict] = None,
    ) -> dict:
        """Register (or re-register) the checkpoint at `checkpoint_dir`.

        Args:
            checkpoint_dir: directory containing `rgcn_state.pt` +
                `prediction_head_state.pt` - checked eagerly (raises
                RegistryError if either is missing), rather than letting
                a bad registration surface later as a confusing failure
                at `--predict` time.
            source_repo: what repo trained this (`PipelineConfig.target`).
            embedder: "hash" or "real" - this is the field that closes
                constraint #1 (embedder/checkpoint mismatch); see
                `src.pipeline.predict`'s use of this.
            epochs, seed, lr: training hyperparameters, as-run (not just
                requested - these should be the actual `PipelineConfig`
                values at train time).
            mined_pair_count: the number of pairs actually used to train
                THIS checkpoint - i.e. `len(train_pairs)`, not the total
                mined dataset size (that larger number, if wanted, belongs
                in `extra` - see `nodes.py`'s call site for exactly what
                it puts there). "How much data actually shaped these
                weights" is the more directly useful number to promote to
                a top-level field.
            held_out_mrr: this checkpoint's MRR on its own held-out mined
                test split, or `None` if that couldn't be computed
                (empty test split, evaluation failure, etc. - see
                `nodes._compute_held_out_mrr()`). `None` is a normal,
                expected value here, not a sign anything went wrong.
            extra: any additional fields worth recording that don't merit
                their own top-level, permanent schema slot.

        Re-registering the same `checkpoint_dir` (e.g. after re-training)
        simply overwrites its `model.json` - there's no versioning inside
        one checkpoint directory anywhere else in this codebase (a
        checkpoint IS its directory's current contents), so the registry
        doesn't invent one either.

        Returns the full record written (the same dict `get()` would
        return for this `checkpoint_dir` afterward).
        """
        rgcn_path = os.path.join(checkpoint_dir, "rgcn_state.pt")
        head_path = os.path.join(checkpoint_dir, "prediction_head_state.pt")
        if not (os.path.exists(rgcn_path) and os.path.exists(head_path)):
            raise RegistryError(
                f"Refusing to register {checkpoint_dir!r}: missing rgcn_state.pt / "
                "prediction_head_state.pt - this isn't a real checkpoint directory."
            )

        record = {
            "model_id": _model_id(checkpoint_dir),
            "checkpoint_dir": checkpoint_dir,
            "source_repo": source_repo,
            "embedder": embedder,
            "epochs": epochs,
            "seed": seed,
            "lr": lr,
            "mined_pair_count": mined_pair_count,
            "held_out_mrr": held_out_mrr,
            "trained_at": time.time(),
        }
        if extra:
            record["extra"] = extra

        with open(self._sidecar_path(checkpoint_dir), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, default=str)

        return record

    def get(self, model_id: str) -> Optional[dict]:
        """Look up one registered model by its model_id (== its
        checkpoint_dir - trailing slashes/separators are normalized the
        same way on both `register()` and `get()`, so either form works).

        Returns `None` if no `model.json` exists there - this is an
        ordinary, expected state (a checkpoint from before the registry
        existed, or a manual training run nobody registered), not an
        error condition.
        """
        sidecar = self._sidecar_path(model_id)
        if not os.path.exists(sidecar):
            return None
        try:
            with open(sidecar, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            raise RegistryError(f"Corrupted registry entry at {sidecar!r}: {exc}") from exc

    def list(self) -> list:
        """Every registered model found under `self.root` (default
        `data/`, which covers both `data/checkpoints/` and any
        `data/real_repo/.../checkpoints*/` tree in one call).

        A corrupted individual `model.json` is recorded as an `"error"`
        entry rather than raising and hiding every other, healthy model
        from a caller just trying to see what's available - `get()` on
        that same path would still raise, since a direct lookup of a
        known-bad entry SHOULD be loud; a listing that surfaces dozens of
        entries should not go dark because of one bad file.
        """
        records = []
        pattern = os.path.join(self.root, "**", MODEL_SIDECAR_FILENAME)
        for sidecar in sorted(glob.glob(pattern, recursive=True)):
            try:
                with open(sidecar, "r", encoding="utf-8") as f:
                    records.append(json.load(f))
            except (json.JSONDecodeError, OSError) as exc:
                records.append(
                    {"model_id": None, "checkpoint_dir": os.path.dirname(sidecar), "error": str(exc)}
                )
        return records
