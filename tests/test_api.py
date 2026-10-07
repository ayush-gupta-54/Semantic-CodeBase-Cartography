"""Phase 15, Sub-phase 3 tests for `src.api.app`.

Uses FastAPI's `TestClient` (real HTTP request/response cycle through
the actual app, not calling the handler functions directly) - this is
the only way to genuinely exercise the file-upload/multipart-form
plumbing, not just the pipeline logic underneath it, which
`tests/test_pipeline.py` and `tests/test_predict.py` already cover.

Gated behind BOTH `torch` (the underlying pipeline needs it) and
`fastapi` (obviously) - same pattern this project already uses for every
other heavy/optional dependency, so a `pytest tests/` run in an
environment missing either skips this file cleanly instead of failing
collection.
"""
import io
import os
import threading
import time
import zipfile
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch", reason="the underlying pipeline builds RGCNModel/IntentProjectionHead")
fastapi = pytest.importorskip("fastapi", reason="src.api.app requires fastapi + python-multipart")

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import app  # noqa: E402
from src.api.zip_utils import UnsafeZipError  # noqa: E402
from src.evaluation.hash_embedder import HashEmbedder  # noqa: E402
from src.gnn.graph_dataset import load_graph_dataset  # noqa: E402
from src.gnn.rgcn import RGCNModel  # noqa: E402
from src.intent.prediction_head import IntentProjectionHead  # noqa: E402
from src.pipeline.registry import ModelRegistry  # noqa: E402
from src.real_repo import pipeline as real_repo_pipeline  # noqa: E402
from src.training.checkpoint import save_checkpoint  # noqa: E402

client = TestClient(app)


def _zip_directory(source_dir: str) -> bytes:
    """Zips `source_dir`'s contents as relative paths, with NO leading
    wrapper folder - i.e. the repo's files sit at the archive root.

    NOTE this is actually the less common real-world shape, not the more
    common one: this docstring previously (incorrectly) claimed it
    "matches how a person zipping their own project folder would
    produce it" - a real bug (see `test_train_handles_a_zip_with_a_
    single_wrapper_folder` below) showed that's backwards. Right-click-
    and-compress, and GitHub's own "Download ZIP" button, both wrap
    everything in a single top-level folder - `_zip_directory_with_
    wrapper()` below is the one that matches real user behavior. This
    unwrapped variant is kept for tests that want to isolate ingestion/
    scoring logic from the wrapper-folder question entirely.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for dirpath, _dirnames, filenames in os.walk(source_dir):
            for filename in filenames:
                full_path = os.path.join(dirpath, filename)
                arcname = os.path.relpath(full_path, source_dir)
                zf.write(full_path, arcname)
    buffer.seek(0)
    return buffer.read()


def _zip_directory_with_wrapper(source_dir: str, wrapper_name: str) -> bytes:
    """Zips `source_dir`'s contents nested one level inside `wrapper_name`
    - `wrapper_name/<source_dir's actual contents>` - the real-world shape
    that caused the bug `_resolve_repo_root()` (src/api/app.py) fixes.
    Confirmed against an actual user-submitted zip of tenacity, not just
    a hypothesis: `releasenotes/` sat at `<wrapper>/releasenotes/`, one
    level below where `/api/train` was looking before the fix.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for dirpath, _dirnames, filenames in os.walk(source_dir):
            for filename in filenames:
                full_path = os.path.join(dirpath, filename)
                arcname = os.path.join(wrapper_name, os.path.relpath(full_path, source_dir))
                zf.write(full_path, arcname)
    buffer.seek(0)
    return buffer.read()


def _make_registered_checkpoint(tmp_path, embedder_label: str) -> str:
    """Same pattern as test_predict.py's _build_and_register_checkpoint -
    a small, architecturally-real, registered checkpoint (sample_repo-
    sized) to score against."""
    data_root = str(tmp_path / "train_side")
    real_repo_pipeline.ingest(source_dir="sample_repo", data_root=data_root)
    real_repo_pipeline.embed(data_root=data_root, repo_root="sample_repo", embedder=HashEmbedder())

    paths = real_repo_pipeline._paths(data_root)  # noqa: SLF001
    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    checkpoint_dir = str(tmp_path / "checkpoints")
    save_checkpoint(rgcn_model, prediction_head, checkpoint_dir)

    ModelRegistry().register(
        checkpoint_dir, source_repo="sample_repo", embedder=embedder_label,
        epochs=1, seed=1, lr=1e-3, mined_pair_count=1,
    )
    return checkpoint_dir


def _poll_job_until_done(job_id: str, timeout_seconds: float = 120.0) -> dict:
    """Polls GET /api/jobs/{job_id} until status is 'done' or 'failed',
    or raises AssertionError on timeout. Real polling against the real
    in-process worker thread (src.api.jobs.JobStore) - not mocked; the
    background thread genuinely runs concurrently with this test process
    via FastAPI's TestClient, same as it would against a real uvicorn
    server."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        response = client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish within {timeout_seconds}s")


def _analyze_sample_repo_via_job(embedder: str = "hash") -> dict:
    """POSTs sample_repo's zip to /api/analyze, asserts the 202 + `{"job_id"}`
    contract, polls the job to completion, and returns the whole finished
    job dict (so a test can read `job["result"]` - `{session_id, embedder,
    graph}` - and `job["log"]`). Replaces what used to be a bare
    `client.post("/api/analyze", ...).json()` before /api/analyze moved onto
    the job queue."""
    zip_bytes = _zip_directory("sample_repo")
    response = client.post(
        "/api/analyze",
        files={"repo": ("sample_repo.zip", io.BytesIO(zip_bytes), "application/zip")},
        data={"embedder": embedder},
    )
    assert response.status_code == 202, response.text
    assert set(response.json()) == {"job_id"}
    job = _poll_job_until_done(response.json()["job_id"])
    assert job["status"] == "done", job["error"]
    return job


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_list_models_returns_a_list():
    response = client.get("/api/models")
    assert response.status_code == 200
    assert isinstance(response.json(), list)


def test_analyze_rejects_a_zip_slip_upload():
    """The API layer, not just safe_extract_zip() in isolation - confirms
    a malicious upload surfaces as a clean 400, not a crash or (worse) a
    silent partial extraction."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("../../../../tmp/PWNED_via_api.txt", "pwned")
    buffer.seek(0)

    response = client.post(
        "/api/analyze",
        files={"repo": ("evil.zip", buffer, "application/zip")},
        data={"embedder": "hash"},
    )
    assert response.status_code == 400
    assert not os.path.exists("/tmp/PWNED_via_api.txt")


def test_analyze_then_intent_end_to_end(tmp_path):
    """The core Sub-phase 3 claim: /api/analyze loads a graph once,
    /api/analyze/{id}/intent scores it WITHOUT re-ingesting - verified by
    checking the returned predictions cover exactly sample_repo's known
    8 nodes, the same assertion style test_predict.py uses for the
    non-API predict_pretrained() path.
    """
    checkpoint_dir = _make_registered_checkpoint(tmp_path, embedder_label="hash")

    job = _analyze_sample_repo_via_job()
    body = job["result"]
    # The job's result must be /api/analyze's own shape (what it returned
    # synchronously before the job-queue conversion) - NOT /api/train's
    # ModelRecord, even though both come back through GET /api/jobs/{id}.
    assert set(body) == {"session_id", "embedder", "graph"}
    assert "model_id" not in body
    assert len(body["graph"]["nodes"]) == 8  # sample_repo's known node count
    assert any(line.startswith("[ingest]") for line in job["log"])
    assert any(line.startswith("[embed]") for line in job["log"])
    analyzed_node_ids = {n["id"] for n in body["graph"]["nodes"]}

    intent_response = client.post(
        f"/api/analyze/{body['session_id']}/intent",
        json={"model_id": checkpoint_dir, "intent_text": "Refactor authentication flow"},
    )
    assert intent_response.status_code == 200  # /intent stays synchronous: a direct 200, not a 202 + job
    assert "job_id" not in intent_response.json()
    predictions = intent_response.json()["predictions"]
    assert len(predictions) == 8
    predicted_ids = {p["node_id"] for p in predictions}
    assert predicted_ids == analyzed_node_ids  # every node /api/analyze returned got scored - no subset, no extras


def test_intent_unknown_session_returns_404(tmp_path):
    checkpoint_dir = _make_registered_checkpoint(tmp_path, embedder_label="hash")
    response = client.post(
        "/api/analyze/not-a-real-session-id/intent",
        json={"model_id": checkpoint_dir, "intent_text": "anything"},
    )
    assert response.status_code == 404


def test_intent_embedder_mismatch_returns_409(tmp_path):
    """A checkpoint registered as embedder="real" scored against a
    session analyzed with embedder="hash" must refuse (409), not
    silently return meaningless scores - the same constraint
    test_predict.py's non-API test enforces, now through the HTTP layer."""
    checkpoint_dir = _make_registered_checkpoint(tmp_path, embedder_label="real")

    session_id = _analyze_sample_repo_via_job()["result"]["session_id"]

    response = client.post(
        f"/api/analyze/{session_id}/intent",
        json={"model_id": checkpoint_dir, "intent_text": "anything"},
    )
    assert response.status_code == 409


def test_intent_allow_embedder_mismatch_bypasses_the_refusal(tmp_path):
    checkpoint_dir = _make_registered_checkpoint(tmp_path, embedder_label="real")

    session_id = _analyze_sample_repo_via_job()["result"]["session_id"]

    response = client.post(
        f"/api/analyze/{session_id}/intent",
        json={"model_id": checkpoint_dir, "intent_text": "anything", "allow_embedder_mismatch": True},
    )
    assert response.status_code == 200
    assert response.json()["predictions"]


def test_intent_unregistered_checkpoint_is_never_blocked(tmp_path):
    """A raw checkpoint_dir with no model.json (never registered) must
    still work as model_id - same backward-compat guarantee
    predict_pretrained() has."""
    data_root = str(tmp_path / "train_side")
    real_repo_pipeline.ingest(source_dir="sample_repo", data_root=data_root)
    real_repo_pipeline.embed(data_root=data_root, repo_root="sample_repo", embedder=HashEmbedder())
    paths = real_repo_pipeline._paths(data_root)  # noqa: SLF001
    graph = load_graph_dataset(paths["graph_dir"], paths["embedding_dir"])
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn_model.layers[-1].self_transform.out_features)
    checkpoint_dir = str(tmp_path / "unregistered_checkpoints")
    save_checkpoint(rgcn_model, prediction_head, checkpoint_dir)  # note: no registry.register() call

    session_id = _analyze_sample_repo_via_job()["result"]["session_id"]

    response = client.post(
        f"/api/analyze/{session_id}/intent",
        json={"model_id": checkpoint_dir, "intent_text": "anything"},
    )
    assert response.status_code == 200



def test_analyze_responds_202_before_the_work_finishes():
    """The whole point of the conversion: the request must return while
    the clone/ingest/embed is still running, not after. Proven by wrapping
    the REAL ingest() in a gate the test controls - the POST has to come
    back (202, job still queued/running, no result yet) while ingest is
    held, and the job only completes once the gate opens."""
    gate = threading.Event()
    real_ingest = real_repo_pipeline.ingest

    def gated_ingest(*args, **kwargs):
        gate.wait(timeout=30)  # bounded, so a failing test can't wedge the shared worker thread forever
        return real_ingest(*args, **kwargs)

    zip_bytes = _zip_directory("sample_repo")
    try:
        with patch("src.api.app.real_repo_pipeline.ingest", side_effect=gated_ingest):
            response = client.post(
                "/api/analyze",
                files={"repo": ("sample_repo.zip", io.BytesIO(zip_bytes), "application/zip")},
                data={"embedder": "hash"},
            )
            assert response.status_code == 202, response.text
            job_id = response.json()["job_id"]

            snapshot = client.get(f"/api/jobs/{job_id}").json()
            assert snapshot["status"] in ("queued", "running")
            assert snapshot["result"] is None

            gate.set()
            job = _poll_job_until_done(job_id)  # still inside the patch: the worker thread is what calls ingest
    finally:
        gate.set()
    assert job["status"] == "done", job["error"]
    assert job["result"]["session_id"]


def test_analyze_failure_is_reported_on_the_job_and_the_worker_survives():
    """An exception inside the analyze job must land on the JOB (status
    'failed', `error` set, `result` None) - there is no request left to
    return a 4xx/5xx on by then - and must not kill the shared worker
    thread: a job submitted afterwards still has to run."""
    zip_bytes = _zip_directory("sample_repo")
    with patch("src.api.app.real_repo_pipeline.ingest", side_effect=RuntimeError("boom during ingest")):
        response = client.post(
            "/api/analyze",
            files={"repo": ("sample_repo.zip", io.BytesIO(zip_bytes), "application/zip")},
            data={"embedder": "hash"},
        )
        assert response.status_code == 202, response.text
        job = _poll_job_until_done(response.json()["job_id"])
    assert job["status"] == "failed"
    assert "boom during ingest" in job["error"]
    assert job["result"] is None

    assert _analyze_sample_repo_via_job()["status"] == "done"  # worker is still alive and serving


@pytest.mark.real_repo
def test_train_end_to_end_against_uploaded_tenacity():
    """The one genuinely heavy test here: a real zip upload -> extract ->
    enqueue -> poll -> ingest -> embed -> mine -> train, through the
    actual HTTP endpoints, against the vendored tenacity repo (has
    releasenotes/ for mining to find, no .git needed - see README's
    Phase 12 section). Kept fast with a small max_nodes and few epochs;
    still a real training run, not a mock. Marked `real_repo`, NOT run by
    default (see pytest.ini's `addopts = "not model and not real_repo"`)
    - same convention every other tenacity-scale integration test in
    this project already uses; run explicitly with `pytest -m real_repo`
    or `pytest tests/test_api.py -m real_repo`.

    Rewritten for Sub-phase 5: POST /api/train now returns a job_id
    (202) instead of blocking and returning the ModelRecord directly -
    this test polls GET /api/jobs/{job_id} instead, and additionally
    asserts the per-epoch progress log actually appeared, since that log
    is the entire point of Sub-phase 5's job queue, not just an
    incidental detail.
    """
    zip_bytes = _zip_directory("real_repo/source/tenacity")
    response = client.post(
        "/api/train",
        files={"repo": ("tenacity.zip", io.BytesIO(zip_bytes), "application/zip")},
        data={"embedder": "hash", "epochs": "3", "max_nodes": "10", "test_fraction": "0.3"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    job = _poll_job_until_done(job_id)
    assert job["status"] == "done", job.get("error")
    record = job["result"]
    assert record["source_repo"].startswith("api-upload:")
    assert record["embedder"] == "hash"
    assert record["mined_pair_count"] > 0

    # The progress log is the actual feature under test here - a plain
    # "done" status with no log would satisfy the assertions above just
    # as well as a real one would, without proving progress reporting
    # itself works.
    assert any("[ingest]" in line for line in job["log"])
    assert any("[embed]" in line for line in job["log"])
    assert any("[mine]" in line for line in job["log"])
    assert any("epoch 1/3" in line for line in job["log"])
    assert any("epoch 3/3" in line for line in job["log"])

    # The registered model should now be immediately usable for scoring -
    # confirms /api/train's registration and /api/models's lookup agree
    # on the same model_id.
    models_response = client.get("/api/models")
    model_ids = [m.get("model_id") for m in models_response.json() if "model_id" in m]
    assert record["model_id"] in model_ids


def test_resolve_repo_root_descends_through_a_single_wrapper_folder(tmp_path):
    """Fast, no-HTTP unit test for `_resolve_repo_root()` in isolation -
    the exact scenario a real user hit: extracting a zip that wraps
    everything in one top-level folder (`tenacity/releasenotes/...`, not
    `releasenotes/...`)."""
    from src.api.app import _resolve_repo_root  # noqa: E402 (imported here, not at module top,

    # so this test's intent - "just testing this one function" - stays obvious at the call site)

    wrapped = tmp_path / "extracted"
    inner = wrapped / "tenacity"
    (inner / "releasenotes" / "notes").mkdir(parents=True)
    (inner / "releasenotes" / "notes" / "example.yaml").write_text("fixes:\n  - a fix\n")

    resolved = _resolve_repo_root(str(wrapped))
    assert resolved == str(inner)
    assert os.path.isdir(os.path.join(resolved, "releasenotes", "notes"))


def test_resolve_repo_root_leaves_a_flat_extraction_alone(tmp_path):
    """The other half of the same function: when there's no single
    wrapper (multiple top-level entries, or the repo genuinely IS the
    extraction root), nothing should change - descending unconditionally
    would risk picking the wrong directory for a repo structured that
    way on purpose."""
    from src.api.app import _resolve_repo_root  # noqa: E402

    flat = tmp_path / "extracted"
    (flat / "releasenotes" / "notes").mkdir(parents=True)
    (flat / "src").mkdir()

    resolved = _resolve_repo_root(str(flat))
    assert resolved == str(flat)


@pytest.mark.real_repo
def test_train_handles_a_zip_with_a_single_wrapper_folder():
    """Regression test for a real bug, found via an actual user upload,
    not invented: zipping `real_repo/source/tenacity/` the way a person
    naturally would (right-click, compress - or, equivalently, GitHub's
    own "Download ZIP" button) wraps everything in a single top-level
    `tenacity/` folder. Before `_resolve_repo_root()` existed,
    `/api/train` searched for `releasenotes/` at the extraction root
    itself, found nothing (it was one level deeper), mined zero pairs,
    and returned a technically-correct-but-misleading 400 for a repo
    that very much has mineable history.

    Same test as `test_train_end_to_end_against_uploaded_tenacity` above,
    except via `_zip_directory_with_wrapper()` instead of `_zip_directory()`
    - the two should behave identically now; before the fix, this one
    would have failed with a 400 (pre-Sub-phase-5) / a "failed" job
    status (post-Sub-phase-5) while the other passed. Also rewritten for
    Sub-phase 5's job-queue response shape, same as the test above.
    """
    zip_bytes = _zip_directory_with_wrapper("real_repo/source/tenacity", wrapper_name="tenacity")
    response = client.post(
        "/api/train",
        files={"repo": ("tenacity.zip", io.BytesIO(zip_bytes), "application/zip")},
        data={"embedder": "hash", "epochs": "3", "max_nodes": "10", "test_fraction": "0.3"},
    )
    assert response.status_code == 202
    job_id = response.json()["job_id"]

    job = _poll_job_until_done(job_id)
    assert job["status"] == "done", job.get("error")
    assert job["result"]["mined_pair_count"] > 0