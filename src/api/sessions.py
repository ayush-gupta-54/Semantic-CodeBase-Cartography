"""Phase 15, Sub-phase 3: in-memory session state bridging
`POST /api/analyze` -> `POST /api/analyze/{session_id}/intent`.

An analyzed repo's graph is expensive to produce (ingest + embed) but
cheap to score repeatedly (one forward pass per intent query) - splitting
these into two endpoints only pays off if the second one can reuse what
the first one already built, instead of re-ingesting/re-embedding on
every intent query. This module is the minimum needed to make that reuse
possible: a plain in-memory dict keyed by `session_id`, holding the
already-loaded `GraphDataset` plus enough path info to also render an
HTML map later if wanted.

**Known MVP limitation, stated plainly rather than hidden:** this is
process-local, in-memory state. It does not survive a server restart,
and it will NOT work correctly if the API is ever run with more than one
worker process (`uvicorn --workers > 1`, multiple gunicorn workers,
etc.) - a session created on worker A is invisible to worker B. That's a
deliberate scope limit for a synchronous, single-process MVP (see the
Sub-phase 3 brief and README's "Phase 15" section); a real multi-worker
deployment needs either sticky routing to one worker or an external
session store (Redis, etc.) - out of scope here, not silently glossed
over.
"""
from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Session:
    session_id: str
    graph: object  # a GraphDataset, from load_graph_dataset() - see src/gnn/graph_dataset.py
    graph_dir: str  # for _graph_data()-style JSON/HTML rendering
    embedding_dir: str
    data_root: str
    source_label: str  # what repo this came from (e.g. the uploaded filename) - display only
    embedder: str  # the embedder used to build THIS graph's embeddings - intent
    # scoring at query time MUST use this, not a caller-chosen value; see
    # app.py's intent endpoint for why it's inherited from the session
    # rather than accepted as a request parameter.
    created_at: float = field(default_factory=time.time)


class SessionStore:
    """Thread-safe in-memory store. FastAPI's default `def` (non-async)
    route handlers each run in a worker thread from Starlette's thread
    pool - see app.py's module docstring - so concurrent requests are a
    real possibility even in a single process; the lock isn't defensive
    programming for its own sake."""

    def __init__(self):
        self._sessions: dict = {}
        self._lock = threading.Lock()

    def create(
        self, graph, graph_dir: str, embedding_dir: str, data_root: str, source_label: str, embedder: str
    ) -> Session:
        session = Session(
            session_id=uuid.uuid4().hex,
            graph=graph,
            graph_dir=graph_dir,
            embedding_dir=embedding_dir,
            data_root=data_root,
            source_label=source_label,
            embedder=embedder,
        )
        with self._lock:
            self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> Optional[Session]:
        with self._lock:
            return self._sessions.get(session_id)


# One process-wide store - see module docstring's MVP limitation note.
SESSIONS = SessionStore()
