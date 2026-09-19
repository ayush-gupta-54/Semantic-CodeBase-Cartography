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

/** Every non-2xx response from this backend is FastAPI's standard
 * HTTPException shape: {"detail": "..."} - a single string, not a
 * structured error object. See client.ts's apiFetch() for where this
 * gets read and surfaced verbatim (400/404/409/500 all use this same
 * shape - see README's Sub-phase 3 section and app.py directly). */
export interface ApiErrorBody {
  detail: string;
}