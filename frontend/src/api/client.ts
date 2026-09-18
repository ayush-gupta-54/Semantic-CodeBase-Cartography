import type {
  AnalyzeResponse,
  ApiErrorBody,
  IntentResponse,
  ModelRecord,
} from './types';

// Vite's own convention (not invented here): VITE_-prefixed env vars are
// the only ones exposed to client code, read via import.meta.env. See
// frontend/.env.example for the expected variable and its default.
const API_BASE_URL: string =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:8000';

/** Thrown by apiFetch() for any non-2xx response, carrying the backend's
 * actual `detail` message (see types.ts's ApiErrorBody) - callers should
 * show `error.message` directly rather than a generic "request failed",
 * since 400/404/409 here are real, meaningful, expected responses a user
 * will hit (bad zip, unknown session, embedder mismatch - see README's
 * Sub-phase 3 section), not just failure noise. */
export class ApiError extends Error {
  status: number;
  constructor(status: number, detail: string) {
    super(detail);
    this.name = 'ApiError';
    this.status = status;
  }
}

/** One shared fetch wrapper so every call site gets the same error
 * handling for free, instead of each page re-implementing "read
 * response.json().detail on failure". Not used for the multipart
 * (FormData) uploads below - those need their own fetch call since they
 * must NOT set a Content-Type header themselves (see uploadFormData()'s
 * own comment for why), but they still route their error handling
 * through the same readErrorDetail() helper. */
async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, init);
  if (!response.ok) {
    throw new ApiError(response.status, await readErrorDetail(response));
  }
  return (await response.json()) as T;
}

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as ApiErrorBody;
    return body.detail ?? `Request failed with status ${response.status}`;
  } catch {
    // The response wasn't JSON at all (e.g. a raw 502 from a proxy, or
    // the server crashed before FastAPI could format an HTTPException) -
    // fall back to something at least as informative as the status code.
    return `Request failed with status ${response.status}`;
  }
}

/** Multipart form-data upload helper. Deliberately does NOT set a
 * Content-Type header - the browser must compute it itself (including
 * the multipart boundary) from the FormData body; setting it manually is
 * a common mistake that silently breaks the upload (the server then
 * can't find the boundary and fails to parse the multipart body). */
async function uploadFormData<T>(path: string, formData: FormData): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, { method: 'POST', body: formData });
  if (!response.ok) {
    throw new ApiError(response.status, await readErrorDetail(response));
  }
  return (await response.json()) as T;
}

export interface TrainParams {
  repo: File;
  embedder: 'hash' | 'real';
  epochs: number;
  seed: number;
  lr: number;
  maxNodes: number;
  testFraction: number;
}

/** POST /api/train - see src/api/app.py's `train()` handler for the exact
 * form-field names this must match (they're snake_case there, matching
 * FastAPI's Form(...) parameter names, not the camelCase TrainParams
 * above - the mapping happens here, once, rather than asking every
 * caller to know the backend's exact field-naming convention). Can take
 * minutes to resolve - see README's Sub-phase 3 "synchronous by design"
 * note; callers are responsible for their own loading-state UI while
 * this promise is pending. */
export async function trainModel(params: TrainParams): Promise<ModelRecord> {
  const formData = new FormData();
  formData.append('repo', params.repo);
  formData.append('embedder', params.embedder);
  formData.append('epochs', String(params.epochs));
  formData.append('seed', String(params.seed));
  formData.append('lr', String(params.lr));
  formData.append('max_nodes', String(params.maxNodes));
  formData.append('test_fraction', String(params.testFraction));
  return uploadFormData<ModelRecord>('/api/train', formData);
}

/** GET /api/models */
export async function listModels(): Promise<ModelRecord[]> {
  return apiFetch<ModelRecord[]>('/api/models');
}

/** POST /api/analyze - ingest+embed only, no training. `embedder` here
 * only affects how THIS repo's nodes get embedded; it has nothing to do
 * with which model you'll later score against (that comes from whichever
 * model's own recorded embedder the registry has - see
 * queryIntent()'s allowEmbedderMismatch note). */
export async function analyzeRepo(repo: File, embedder: 'hash' | 'real'): Promise<AnalyzeResponse> {
  const formData = new FormData();
  formData.append('repo', repo);
  formData.append('embedder', embedder);
  return uploadFormData<AnalyzeResponse>('/api/analyze', formData);
}

/** POST /api/analyze/{session_id}/intent. `allowEmbedderMismatch` maps
 * directly to the request body field of the same name (see
 * src/api/app.py's IntentRequest) - default false, matching the
 * backend's own default and Sub-phase 2's "refuse by default" design;
 * exposing this as a checkbox the analyze page's caller can flip is a
 * deliberate, visible escape hatch, not a hidden default override. */
export async function queryIntent(
  sessionId: string,
  modelId: string,
  intentText: string,
  allowEmbedderMismatch = false,
): Promise<IntentResponse> {
  return apiFetch<IntentResponse>(`/api/analyze/${sessionId}/intent`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model_id: modelId,
      intent_text: intentText,
      allow_embedder_mismatch: allowEmbedderMismatch,
    }),
  });
}
