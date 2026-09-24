"""Phase 15, Sub-phase 3: FastAPI backend - a thin HTTP layer over the
EXISTING pipeline (`src/pipeline/{orchestrator,nodes,predict,registry}.py`),
the same relationship `main_pipeline.py`'s CLI already has to that code.
Nothing here re-implements ingestion, embedding, training, or scoring
logic - every endpoint below composes calls this project already had.

Four endpoints:

    POST /api/train                         -> runs ingest->embed->mine->
                                                train on an uploaded repo,
                                                returns the registered
                                                model's record
    GET  /api/models                         -> ModelRegistry().list()
    POST /api/analyze                        -> ingest+embed only, on ANY
                                                uploaded repo (no .git
                                                needed) - returns a
                                                session_id + the graph
    POST /api/analyze/{session_id}/intent    -> scores the SAME already-
                                                loaded graph against a
                                                chosen model - no re-
                                                ingest/re-embed

**Why /api/analyze is split from its own /intent endpoint, not one call
like predict_pretrained()**: `predict_pretrained()` is a one-shot
convenience - fine for a CLI invocation, wasteful for an interactive
tool where someone wants to try several intents against the repo they
just uploaded. `src.pipeline.predict.score_against_checkpoint()` is the
piece that makes the split possible: it scores an already-loaded graph
with no ingestion/embedding of its own. `/api/analyze` runs ingest+embed
once and stashes the resulting graph in `src.api.sessions.SESSIONS`;
`/api/analyze/{session_id}/intent` calls `score_against_checkpoint()`
directly against that cached graph - one forward pass per intent query,
not a full re-ingest.

**Synchronous by design, stated explicitly per the Sub-phase 3 brief:**
every handler below is defined with `def`, not `async def`. FastAPI/
Starlette dispatches a sync `def` handler to a worker thread from its
own thread pool automatically - so a request genuinely blocks until the
full ingest/embed/train/score completes (a `POST /api/train` call can
take minutes), while the server can still handle other concurrent
requests on separate threads. This is deliberately NOT converted to a
background-job-plus-polling pattern here - that's Sub-phase 5's job, not
smuggled in early without saying so.

**Zip upload safety:** every upload goes through
`src.api.zip_utils.safe_extract_zip()`, never a bare
`zipfile.extractall()` - see that module's docstring for the "zip slip"
vulnerability it guards against.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import uuid
from typing import Optional

from fastapi import Cookie, FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.api.github_clone import GithubCloneError, clone_github_repo
from src.api.jobs import JOBS
from src.api.sessions import SESSIONS
from src.api.zip_utils import UnsafeZipError, safe_extract_zip
from src.evaluation.hash_embedder import HashEmbedder
from src.gnn.graph_dataset import load_graph_dataset
from src.pipeline.nodes import PipelineConfig, build_nodes
from src.pipeline.orchestrator import OrchestratorError, run_pipeline
from src.pipeline.predict import (  # noqa: SLF001 - _check_embedder_mismatch is an internal helper reused
    EmbedderMismatchError,          # across modules, same pattern as _paths elsewhere in this project
    _check_embedder_mismatch,
    score_against_checkpoint,
)
from src.pipeline.registry import ModelRegistry
from src.real_repo import pipeline as real_repo_pipeline
from src.real_repo.cartography_pipeline import _graph_data

app = FastAPI(
    title="Semantic Codebase Cartography API",
    description="Phase 15, Sub-phase 3 - train against an uploaded repo, or "
    "analyze any repo and score it against a trained model's blast-radius predictions.",
)

# Phase 15, Sub-phase 4: the frontend (frontend/) runs on its own Vite dev
# server port, not this API's port - a plain browser fetch() from one
# origin to another is blocked by CORS unless the server explicitly opts
# in. CORS_ALLOWED_ORIGINS is an env var (not hardcoded) so this survives
# a different dev port, or a future non-Vite/production frontend, without
# a code change here - only the default needs to match Vite's own default
# dev port (5173). A comma-separated list supports serving more than one
# frontend origin (e.g. a deployed one alongside local dev) without
# further code changes.
CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

API_UPLOAD_ROOT = os.path.join("data", "api_uploads")
# Phase 15, Sub-phase 5, Part B - a new sibling to API_UPLOAD_ROOT, not
# reused: a clone isn't an upload, and keeping them structurally distinct
# matches this project's existing per-purpose-directory convention
# (api_train_*/, api_analyze_*/, etc.). Cleanup is left symmetric with
# API_UPLOAD_ROOT's own (non-)cleanup - neither is actively deleted after
# use today, only gitignored; adding cleanup for one but not the other
# would be a new inconsistency, not a fix.
API_CLONE_ROOT = os.path.join("data", "api_clones")

HF_TOKEN_COOKIE_NAME = "hf_token"


class IntentRequest(BaseModel):
    model_id: str
    intent_text: str
    allow_embedder_mismatch: bool = False


class HfTokenRequest(BaseModel):
    token: str


def _paths(data_root: str) -> dict:
    return real_repo_pipeline._paths(data_root)  # noqa: SLF001 - shared internal helper, same pattern as nodes.py/predict.py


def _resolve_repo_root(extracted_dir: str) -> str:
    """If `extracted_dir` contains EXACTLY one entry and that entry is a
    directory, treat that inner directory as the actual repo root
    instead. This is the common real-world shape produced by zipping a
    folder directly - GitHub's own "Download ZIP" button, and most
    desktop "compress" tools, wrap everything in a single top-level
    folder (`reponame-branch/...` or just `reponame/...`) rather than
    putting the repo's files at the archive root.

    Confirmed as a real, previously-undetected bug via an actual user
    upload, not a hypothetical: zipping `real_repo/source/tenacity/`
    directly (as most people naturally would - right-click, compress)
    produces exactly this shape, with `releasenotes/` sitting one level
    inside a `tenacity/` wrapper. Before this fix, `/api/train` searched
    for `releasenotes/` at the extraction root itself, found nothing,
    mined zero pairs, and returned a technically-correct-but-misleading
    "no mineable history" 400 for a repo that very much has mineable
    history - it was just one directory level away from where the code
    was looking.

    Deliberately only descends ONE level, and only when unambiguous
    (exactly one top-level entry, and it's a directory) - anything else
    (multiple top-level files/folders, a genuinely flat repo root with
    no wrapper) is left as-is. Guessing further, or descending when
    there's more than one entry, risks silently picking the wrong
    directory for a repo that's actually structured that way on purpose.
    """
    entries = os.listdir(extracted_dir)
    if len(entries) == 1:
        candidate = os.path.join(extracted_dir, entries[0])
        if os.path.isdir(candidate):
            return candidate
    return extracted_dir


def _save_and_extract_upload(repo: UploadFile, prefix: str) -> str:
    """Save an uploaded zip to a scratch temp file, safely extract it
    under `data/api_uploads/<prefix>_<uuid>/`, and return the actual
    repo root - auto-descending through a single wrapper folder if the
    upload has one (see `_resolve_repo_root()`), so callers don't each
    need to handle this themselves.
    """
    upload_id = uuid.uuid4().hex
    extract_dir = os.path.join(API_UPLOAD_ROOT, f"{prefix}_{upload_id}")

    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_zip:
        shutil.copyfileobj(repo.file, tmp_zip)
        tmp_zip_path = tmp_zip.name

    try:
        safe_extract_zip(tmp_zip_path, extract_dir)
    finally:
        os.remove(tmp_zip_path)

    return _resolve_repo_root(extract_dir)


def _resolve_source(repo: Optional[UploadFile], github_url: Optional[str], prefix: str) -> str:
    """Shared by `/api/train` and `/api/analyze`: exactly one of `repo`
    (a zip upload) / `github_url` (Sub-phase 5, Part B) must be given.
    Returns the resolved repo root directory either way.

    A zip's root may need `_resolve_repo_root()`'s single-wrapper-folder
    descent (see that function's docstring); a clone's does NOT - `git
    clone <url> <dest>` always puts the repo's own root directly at
    `dest`, so `clone_github_repo()`'s return value is used as-is.

    Raises HTTPException(400) for: both/neither given, an unsafe zip, or
    anything `clone_github_repo()` rejects (bad/non-github.com URL,
    oversized repo, rate-limited size check, clone timeout, clone
    failure) - all real, expected client-facing errors, not server bugs.
    """
    if (repo is None) == (github_url is None):
        raise HTTPException(
            status_code=400, detail="Provide exactly one of a zip file upload or a github_url - not both, not neither."
        )
    if repo is not None:
        try:
            return _save_and_extract_upload(repo, prefix=prefix)
        except UnsafeZipError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    dest_dir = os.path.join(API_CLONE_ROOT, f"{prefix}_{uuid.uuid4().hex}")
    try:
        return clone_github_repo(github_url, dest_dir)
    except GithubCloneError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/train", status_code=202)
def train(
    repo: Optional[UploadFile] = File(None, description="A zip of the repo to train on - needs .git history or "
    "releasenotes/notes/*.yaml somewhere in it, or mining will yield zero pairs and this will fail. "
    "Exactly one of repo/github_url must be given."),
    github_url: Optional[str] = Form(None, description="Alternative to repo: a github.com repo URL, full-cloned "
    "server-side (unlike a zip, this gets real .git history for commit-log mining - see "
    "src/api/github_clone.py). github.com only, for now."),
    embedder: str = Form("hash", description="'hash' (offline) or 'real' (CodeBERT, needs huggingface.co access)."),
    epochs: int = Form(30),
    seed: int = Form(42),
    lr: float = Form(1e-3),
    max_nodes: int = Form(10),
    test_fraction: float = Form(0.3),
    hf_token: Optional[str] = Cookie(default=None, alias=HF_TOKEN_COOKIE_NAME),
) -> dict:
    """Phase 15, Sub-phase 5: extracts the upload (or clones the given
    `github_url` - Part B) synchronously (fast - it's disk/network I/O,
    not model work), then ENQUEUES the actual ingest->embed->mine->train
    run as a background job and returns immediately with a `job_id`.
    Poll `GET /api/jobs/{job_id}` for progress and the final result.

    This is a breaking change from Sub-phase 3-4's synchronous behavior
    (this endpoint used to block and return the full `ModelRecord`
    directly) - deliberate, not accidental; see README's "Phase 15,
    Sub-phase 5" section for why. `src.api.jobs.JobStore` serializes all
    submitted training jobs to run one at a time (see that module's
    docstring), so a second `POST /api/train` while one is already
    running queues behind it rather than running concurrently.

    `hf_token` (Part C): read from the httpOnly cookie set by
    `POST /api/settings/hf-token`, if present - only used when
    `embedder="real"`; ignored (and harmless) otherwise.
    """
    source_dir = _resolve_source(repo, github_url, prefix="train")

    data_root = os.path.join("data", f"api_train_{uuid.uuid4().hex}")
    source_label = f"github:{github_url}" if github_url else f"api-upload:{repo.filename}"
    cfg = PipelineConfig(
        target=source_label,
        source_dir=source_dir,
        mining_source_dir=source_dir,
        data_root=data_root,
        embedder=embedder,
        epochs=epochs,
        seed=seed,
        lr=lr,
        max_nodes=max_nodes,
        test_fraction=test_fraction,
        hf_token=hf_token,
    )
    checkpoint_dir = os.path.join(data_root, "checkpoints_mined")

    def run_training(log_fn):
        """Closed over `cfg`/`checkpoint_dir` above - this is the
        zero-argument-except-log_fn callable `JobStore.enqueue()` expects.
        Runs on the ONE background worker thread, never on a request
        thread - see `src.api.jobs.JobStore._run_worker()`."""
        nodes = build_nodes(cfg, log_fn=log_fn)
        try:
            run_pipeline(nodes, target_stage="train", verbose=False)
        except OrchestratorError as exc:
            raise RuntimeError(str(exc)) from exc
        # a ValueError here (mine yielded zero pairs) is allowed to
        # propagate as-is - JobStore._run_worker() catches any Exception
        # and records it as this job's `error`, so the distinction FastAPI
        # cares about (400 vs 500) doesn't matter once we're off the
        # request thread; see GET /api/jobs/{job_id} for how a client
        # actually learns what went wrong.

        record = ModelRegistry().get(checkpoint_dir)
        if record is None:
            raise RuntimeError("Training completed but no model was registered - this is a bug.")
        return record

    job_id = JOBS.enqueue(run_training)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    """Poll a background training job's status/progress log/result -
    see `POST /api/train` and `src.api.jobs`."""
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No job found for job_id {job_id!r}.")
    return job.to_dict()


@app.get("/api/models")
def list_models() -> list:
    return ModelRegistry().list()


@app.post("/api/analyze")
def analyze(
    repo: Optional[UploadFile] = File(None, description="A zip of ANY repo to analyze - no .git history needed. "
    "Exactly one of repo/github_url must be given."),
    github_url: Optional[str] = Form(None, description="Alternative to repo: a github.com repo URL, cloned "
    "server-side. github.com only, for now - see src/api/github_clone.py."),
    embedder: str = Form(
        "real",
        description="'real' (default, CodeBERT) or 'hash'. MUST match whichever embedder trained the "
        "model you'll later score against, or /intent will refuse it - see src/pipeline/predict.py.",
    ),
    hf_token: Optional[str] = Cookie(default=None, alias=HF_TOKEN_COOKIE_NAME),
) -> dict:
    """Ingest + embed ONLY - no mining, no training. Works on any repo,
    with or without `.git` history, per `src.pipeline.predict`'s core
    premise. Stashes the resulting graph in-memory (see
    `src.api.sessions`) so `/api/analyze/{session_id}/intent` can score
    it repeatedly without repeating this step.

    `hf_token` (Part C): only used when `embedder="real"`.
    """
    extracted_dir = _resolve_source(repo, github_url, prefix="analyze")
    source_label = f"github:{github_url}" if github_url else repo.filename

    data_root = os.path.join("data", f"api_analyze_{uuid.uuid4().hex}")
    real_repo_pipeline.ingest(source_dir=extracted_dir, data_root=data_root)
    embedder_obj = None if embedder == "real" else HashEmbedder()
    real_repo_pipeline.embed(
        data_root=data_root, repo_root=extracted_dir, embedder=embedder_obj, hf_token=hf_token
    )

    paths = _paths(data_root)
    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])

    session = SESSIONS.create(
        graph=graph,
        graph_dir=paths["graph_dir"],
        embedding_dir=paths["embedding_dir"],
        data_root=data_root,
        source_label=source_label,
        embedder=embedder,
    )

    return {
        "session_id": session.session_id,
        "embedder": embedder,
        "graph": _graph_data(paths["graph_dir"]),
    }


@app.post("/api/analyze/{session_id}/intent")
def score_intent(
    session_id: str,
    request: IntentRequest,
    hf_token: Optional[str] = Cookie(default=None, alias=HF_TOKEN_COOKIE_NAME),
) -> dict:
    """Scores the graph already loaded for `session_id` (from a prior
    `/api/analyze` call) against `request.model_id`, for
    `request.intent_text`. Does NOT re-ingest or re-embed anything -
    exactly the point of splitting this from `/api/analyze`.

    `model_id` may be a registered model's ID (== its checkpoint_dir,
    see `/api/models`) or a raw `checkpoint_dir` path directly - same
    duality `main_pipeline.py --predict --model-id` already has; an
    unregistered checkpoint is never blocked by the mismatch check
    below, there's nothing recorded to compare against.

    The embedder used for scoring is NOT a request parameter - it's
    `session.embedder`, whatever embedder actually built this session's
    graph at `/api/analyze` time. There's no other valid choice: the
    graph's node embeddings are already fixed by then, so "which
    embedder to use" isn't a decision left to make per intent query.

    `hf_token` (Part C): read from the same httpOnly cookie
    `/api/analyze`/`/api/train` already use, and passed through to
    `score_against_checkpoint()`. This endpoint builds a FRESH
    `IntentEncoder` on every call (it has to - the intent text differs
    per call), so it needs the token threaded through here too, every
    time, not just once at `/api/analyze` time - the earlier version of
    this handler had no way to receive one at all.
    """
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"No session found for session_id {session_id!r} - "
        "it may have expired, or the server may have restarted (sessions are in-memory only, see "
        "src/api/sessions.py).")

    entry = ModelRegistry().get(request.model_id)
    checkpoint_dir = entry["checkpoint_dir"] if entry is not None else request.model_id

    try:
        _check_embedder_mismatch(checkpoint_dir, session.embedder, request.allow_embedder_mismatch)
        predictions = score_against_checkpoint(
            session.graph, checkpoint_dir, request.intent_text, session.embedder, hf_token=hf_token
        )
    except EmbedderMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No checkpoint found at {checkpoint_dir!r}: {exc}") from exc

    return {
        "session_id": session_id,
        "model_id": checkpoint_dir,
        "intent_text": request.intent_text,
        "predictions": [{"node_id": node_id, "score": score} for node_id, score in predictions],
    }


@app.post("/api/settings/hf-token")
def set_hf_token(request: HfTokenRequest, response: Response) -> dict:
    """Phase 15, Sub-phase 5, Part C: sets (or, with an empty `token`,
    clears) this browser's HF token as a server-set httpOnly/Secure
    cookie - NEVER via `document.cookie` from JS, which would defeat the
    entire point (an httpOnly cookie is unreadable by JS in the first
    place; a JS-writable one would offer no protection a plain
    `localStorage` value doesn't already lack).

    `secure=True` normally requires HTTPS - current major browsers treat
    `localhost` as a "potentially trustworthy origin" and allow `Secure`
    cookies there over plain HTTP too, but this is stated here as what I
    believe based on the spec, NOT as something verified in an actual
    browser - see README's "Phase 15, Sub-phase 5" section for the
    explicit "not yet confirmed" note this carries.

    `samesite="lax"`: the frontend and backend are different origins
    (different ports), so the cookie must be sent on the frontend's
    cross-origin fetch() calls - `lax` allows this for normal same-site-
    style navigation/fetch patterns without opening up the wider CSRF
    surface `samesite="none"` would (this is a local dev tool, but
    "none" would be the wrong default to model regardless).

    The token value is never returned in this or any other response -
    see `GET /api/settings/hf-token` for the only feedback the client
    gets about whether one is set.
    """
    if not request.token.strip():
        response.delete_cookie(key=HF_TOKEN_COOKIE_NAME)
        return {"has_token": False}

    response.set_cookie(
        key=HF_TOKEN_COOKIE_NAME,
        value=request.token.strip(),
        httponly=True,
        secure=True,
        samesite="lax",
    )
    return {"has_token": True}


@app.get("/api/settings/hf-token")
def get_hf_token_status(hf_token: Optional[str] = Cookie(default=None, alias=HF_TOKEN_COOKIE_NAME)) -> dict:
    """Deliberately returns ONLY whether a token is set, computed
    server-side from whether the request carried the cookie - never the
    token's value, which JS could never read from the cookie directly
    anyway (httpOnly), but is worth not accidentally re-exposing through
    a different endpoint either."""
    return {"has_token": hf_token is not None and hf_token != ""}