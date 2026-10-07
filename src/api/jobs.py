"""Phase 15, Sub-phase 5: a background job queue, originally for
`POST /api/train` only. Extended (no logic change here) to `POST
/api/analyze` as well: an analyze of a GitHub URL with `embedder=real`
does a clone plus a full CodeBERT load and gave no feedback for long
enough to look hung - the same problem training had. Both endpoints now
`enqueue()` onto the one shared `JOBS` store below and are polled via
the same `GET /api/jobs/{job_id}`.

**One shared queue, not one per endpoint**: jobs of BOTH kinds run
strictly one at a time, in submission order. The practical consequence,
worth knowing rather than discovering: an analyze submitted while a
(possibly multi-minute) training run is in progress sits in `queued`
status until that run finishes. That's deliberate - an analyze with the
real embedder loads CodeBERT and runs it on the same CPU/GPU a training
job is saturating, so running them concurrently wouldn't make either
faster - and it's the same reasoning the next paragraph gives for
serializing training jobs among themselves.

**Why a stdlib `queue.Queue` + one daemon worker thread, not Celery/
Redis/etc.**: this is a local, single-user tool. A real job broker
solves a distributed-systems problem - multiple producers, multiple
workers, durability across process restarts - none of which exists
here. A single consumer thread pulling from one `Queue` gives exactly
what's actually needed: jobs run strictly one at a time, in
submission order, with no extra locking logic beyond protecting each
`Job`'s own mutable state. Running two PyTorch training jobs
concurrently on one machine wouldn't make either finish faster anyway -
they'd just thrash the same CPU/GPU - so serializing isn't a limitation
being worked around here, it's the actually-correct behavior for this
tool.

**Known MVP limitation, same shape as `sessions.py`'s**: process-local,
in-memory state. A job submitted to one worker process is invisible to
another (`uvicorn --workers > 1` breaks this the same way it breaks
`SessionStore`), and a server restart loses all job history. Out of
scope here for the same reason it's out of scope there.
"""
from __future__ import annotations

import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Optional

STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_DONE = "done"
STATUS_FAILED = "failed"


@dataclass
class Job:
    job_id: str
    status: str = STATUS_QUEUED
    log: list = field(default_factory=list)
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "log": list(self.log),  # a copy - never hand out the live list a worker thread is still appending to
            "result": self.result,
            "error": self.error,
        }


class JobStore:
    """Thread-safe in-memory job store, same locking rationale as
    `SessionStore`: FastAPI dispatches sync `def` handlers to a thread
    pool, so `GET /api/jobs/{id}` reading a `Job` concurrently with the
    one worker thread mutating it is a real scenario, not a hypothetical
    one."""

    def __init__(self):
        self._jobs: dict = {}
        self._lock = threading.Lock()
        self._queue: "queue.Queue" = queue.Queue()
        self._worker = threading.Thread(target=self._run_worker, daemon=True)
        self._worker.start()

    def enqueue(self, run_fn) -> str:
        """`run_fn` is a callable taking a single `log_fn` argument that
        does the actual work - ingest->embed->mine->train for
        `/api/train`, clone->ingest->embed->session for `/api/analyze` -
        and returns the JSON-serializable result dict to store on success
        (or raises on failure). The result's shape is the caller's
        contract, not this class's: a train job's `result` is a
        `ModelRecord`, an analyze job's is `{session_id, embedder,
        graph}`. Building `run_fn` (closing over the specific
        `PipelineConfig`, checkpoint dir, etc.) is the caller's job -
        this class only knows how to run one at a time and record what
        happened; see `app.py`'s `train()`/`analyze()` for what each
        actually closes over.

        Returns the new job's `job_id` immediately - the job itself
        hasn't started yet if another one is already running or queued
        ahead of it (see this class's "one worker thread" design)."""
        job_id = uuid.uuid4().hex
        with self._lock:
            self._jobs[job_id] = Job(job_id=job_id)
        self._queue.put((job_id, run_fn))
        return job_id

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            # Return a snapshot, not the live object - so a caller reading
            # `job.log` can't observe a half-appended state from the
            # worker thread mid-mutation, and can't accidentally mutate
            # the real job's state either.
            return Job(job_id=job.job_id, status=job.status, log=list(job.log), result=job.result, error=job.error)

    def _append_log(self, job_id: str, line: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.log.append(line)

    def _set_status(self, job_id: str, status: str, result=None, error=None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.status = status
                job.result = result
                job.error = error

    def _run_worker(self) -> None:
        """Runs forever in the background thread started by `__init__`.
        Pulls exactly one `(job_id, run_fn)` at a time - this loop body
        IS the "one job at a time" guarantee; there is no other code path
        that starts a job."""
        while True:
            job_id, run_fn = self._queue.get()
            self._set_status(job_id, STATUS_RUNNING)
            try:
                result = run_fn(log_fn=lambda line, _job_id=job_id: self._append_log(_job_id, line))
                self._set_status(job_id, STATUS_DONE, result=result)
            except Exception as exc:  # noqa: BLE001 - a job's own failure must never kill the worker thread,
                # or every job queued after it would silently hang forever with no way to ever run.
                self._append_log(job_id, f"[failed] {exc}")
                self._set_status(job_id, STATUS_FAILED, error=f"{exc}\n\n{traceback.format_exc()}")
            finally:
                self._queue.task_done()


# One process-wide store - see module docstring's MVP limitation note,
# same shape as SESSIONS in sessions.py.
JOBS = JobStore()
