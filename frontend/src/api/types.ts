// Mirrors the exact shapes documented in README.md's "Phase 15, Sub-phase 3"
// section and confirmed directly against src/api/app.py - not invented
// independently of the backend. If the backend's response shape ever
// changes, this file (and nothing else) should need updating.

/** GET /api/models item, and POST /api/train's response - both are
 * literally ModelRegistry.get()/.list() records (see
 * src/pipeline/registry.py). `held_out_mrr` is null when Sub-phase 2's
 * graceful-fallback rule couldn't compute one (empty test split, or
 * evaluation failed) - a real, expected value, not missing data. */
export interface ModelRecord {
  model_id: string;
  checkpoint_dir: string;
  source_repo: string;
  embedder: 'hash' | 'real';
  epochs: number;
  seed: number;
  lr: number;
  mined_pair_count: number;
  held_out_mrr: number | null;
  trained_at: number;
  extra?: Record<string, unknown>;
}

/** One node from nodes.json, as returned verbatim inside
 * POST /api/analyze's `graph` field (src/real_repo/cartography_pipeline.py
 * _graph_data()) - untouched by the backend, so this must match
 * src/parsing/ast_parser.py's node shape, not a frontend-invented one. */
export interface GraphNode {
  id: string;
  type: 'module' | 'function' | 'class' | 'external';
  name: string;
  file: string | null;
  lineno: number;
}

/** One edge from edges.json, same "returned verbatim" rule as GraphNode. */
export interface GraphEdge {
  source: string;
  target: string;
  relation: 'imports' | 'calls' | 'contains' | 'inherits';
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/** POST /api/analyze's response. */
export interface AnalyzeResponse {
  session_id: string;
  embedder: 'hash' | 'real';
  graph: GraphData;
}

/** One entry in POST /api/analyze/{session_id}/intent's `predictions`
 * list - one per node in the analyzed graph. Already sorted descending
 * by score by the backend (`predict_with_trained_trainer()` in
 * `src/real_repo/cartography_pipeline.py` returns `sorted(..., reverse=
 * True)`); `AnalyzePage.tsx` still re-sorts before slicing its own
 * top-15 display list - harmless (sorting an already-sorted list is a
 * cheap no-op) and kept defensively rather than relying on this being
 * true forever, but worth knowing it's not compensating for anything
 * actually unsorted. */
export interface Prediction {
  node_id: string;
  score: number;
}

/** POST /api/analyze/{session_id}/intent's response. */
export interface IntentResponse {
  session_id: string;
  model_id: string;
  intent_text: string;
  predictions: Prediction[];
}

/** POST /api/train's response, Sub-phase 5 onward - see src/api/jobs.py.
 * The old synchronous ModelRecord response is gone; poll GET
 * /api/jobs/{job_id} (JobStatus below) for progress and the eventual
 * result. */
export interface TrainJobHandle {
  job_id: string;
}

/** GET /api/jobs/{job_id}'s response. `log` is a growing, append-only
 * list of plain progress lines (see src/pipeline/nodes.py's `log_fn`
 * calls) - rendered as-is, not parsed into anything more structured;
 * `result` is only non-null once `status === 'done'`. */
export interface JobStatus {
  job_id: string;
  status: 'queued' | 'running' | 'done' | 'failed';
  log: string[];
  result: ModelRecord | null;
  error: string | null;
}

/** GET /api/settings/hf-token's response - deliberately just a boolean.
 * The token itself is an httpOnly cookie (see client.ts's module
 * docstring) and is never readable by JS, by design - this endpoint
 * exists purely so the UI can show "token set" without ever seeing the
 * value. */
export interface HfTokenStatus {
  has_token: boolean;
}

/** Alternative to a zip upload for both Train and Analyze - a
 * github.com URL, full-cloned server-side (see README's Phase 15
 * Sub-phase 5 Part B write-up for why full, not shallow). */
export interface GithubSource {
  github_url: string;
}

/** Every non-2xx response from this backend is FastAPI's standard
 * HTTPException shape: {"detail": "..."} - a single string, not a
 * structured error object. See client.ts's apiFetch() for where this
 * gets read and surfaced verbatim (400/404/409/500 all use this same
 * shape - see README's Sub-phase 3 section and app.py directly). */
export interface ApiErrorBody {
  detail: string;
}
