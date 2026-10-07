import type {
  ApiErrorBody,
  HfTokenStatus,
  IntentResponse,
  JobHandle,
  JobStatus,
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

/** Phase 15, Sub-phase 5, Part C: every request below passes
 * `credentials: 'include'` - without it, the browser will neither send
 * the httpOnly `hf_token` cookie on subsequent requests nor accept the
 * `Set-Cookie` header from `setHfToken()` in the first place, even
 * though both frontend and backend are technically "localhost" (cookies
 * are scoped by domain, not port - but the browser still requires the
 * request to explicitly opt in to sending/receiving credentials
 * cross-origin). This is why `src/api/app.py`'s CORS middleware is
 * configured with `allow_credentials=True` and a specific origin list
 * rather than `"*"` - the two settings only work together. */
const FETCH_CREDENTIALS: RequestCredentials = 'include';

/** One shared fetch wrapper so every call site gets the same error
 * handling for free, instead of each page re-implementing "read
 * response.json().detail on failure". Not used for the multipart
 * (FormData) uploads below - those need their own fetch call since they
 * must NOT set a Content-Type header themselves (see uploadFormData()'s
 * own comment for why), but they still route their error handling
 * through the same readErrorDetail() helper. */
async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, { credentials: FETCH_CREDENTIALS, ...init });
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
  const response = await fetch(`${API_BASE_URL}${path}`, {
    method: 'POST',
    body: formData,
    credentials: FETCH_CREDENTIALS,
  });
  if (!response.ok) {
    throw new ApiError(response.status, await readErrorDetail(response));
  }
  return (await response.json()) as T;
}

export interface TrainParams {
  repo: File | null;
  githubUrl: string | null;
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
 * caller to know the backend's exact field-naming convention).
 *
 * Exactly one of `repo` / `githubUrl` must be set (Part B: a GitHub URL
 * as an alternative to a zip upload) - enforced here with a thrown Error
 * before any network call, not left for the backend to reject, since
 * it's a pure client-side input-shape mistake.
 *
 * Sub-phase 5: returns a job_id immediately (202) - training itself runs
 * in the background; poll pollJob()/getJob() below for progress and the
 * eventual ModelRecord. This function itself resolves fast regardless of
 * how long training takes. */
export async function trainModel(params: TrainParams): Promise<JobHandle> {
  if (!params.repo === !params.githubUrl) {
    throw new Error('trainModel: exactly one of repo or githubUrl must be provided.');
  }
  const formData = new FormData();
  if (params.repo) formData.append('repo', params.repo);
  if (params.githubUrl) formData.append('github_url', params.githubUrl);
  formData.append('embedder', params.embedder);
  formData.append('epochs', String(params.epochs));
  formData.append('seed', String(params.seed));
  formData.append('lr', String(params.lr));
  formData.append('max_nodes', String(params.maxNodes));
  formData.append('test_fraction', String(params.testFraction));
  return uploadFormData<JobHandle>('/api/train', formData);
}

/** GET /api/jobs/{job_id} - one poll. See pollJob() for the repeated-
 * polling convenience most callers actually want. `T` is the job's
 * `result` type - ModelRecord for a train job, AnalyzeResponse for an
 * analyze job (see types.ts's JobStatus). */
export async function getJob<T>(jobId: string): Promise<JobStatus<T>> {
  return apiFetch<JobStatus<T>>(`/api/jobs/${jobId}`);
}

/** Polls GET /api/jobs/{job_id} every `intervalMs` until status is
 * 'done' or 'failed', calling `onUpdate` with every intermediate poll
 * (including the final one) so a caller can render the growing log live
 * rather than only seeing the end state. Returns the final JobStatus.
 * `intervalMs` defaults to 1500ms - frequent enough to feel live for a
 * training run that takes minutes, without hammering the backend. */
export async function pollJob<T>(
  jobId: string,
  onUpdate: (job: JobStatus<T>) => void,
  intervalMs = 1500,
): Promise<JobStatus<T>> {
  // eslint-disable-next-line no-constant-condition
  while (true) {
    const job = await getJob<T>(jobId);
    onUpdate(job);
    if (job.status === 'done' || job.status === 'failed') return job;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

/** A failed job's `error` is `"<message>\n\n<python traceback>"` (see
 * src/api/jobs.py's JobStore._run_worker) - right for a developer reading
 * the raw GET /api/jobs/{job_id} JSON, wrong for a `<p className="error">`
 * a user reads. This returns just the message part. It splits on the
 * traceback's own header line rather than on the first blank line, so a
 * message that itself contains a blank line (e.g. multi-paragraph `git
 * clone` stderr) isn't cut short. The full text is still available from
 * the job endpoint. Matters most for GitHub failures ("not found (404)",
 * "exceeds the size limit"), which became job failures - not one-line
 * 400s - when the clone moved into the job. */
export function jobErrorSummary(error: string): string {
  const tracebackStart = error.indexOf('\n\nTraceback (most recent call last):');
  return (tracebackStart === -1 ? error : error.slice(0, tracebackStart)).trim();
}

/** GET /api/models */
export async function listModels(): Promise<ModelRecord[]> {
  return apiFetch<ModelRecord[]>('/api/models');
}

export interface AnalyzeParams {
  repo: File | null;
  githubUrl: string | null;
  embedder: 'hash' | 'real';
}

/** POST /api/analyze - ingest+embed only, no training. `embedder` here
 * only affects how THIS repo's nodes get embedded; it has nothing to do
 * with which model you'll later score against (that comes from whichever
 * model's own recorded embedder the registry has - see
 * queryIntent()'s allowEmbedderMismatch note).
 *
 * Same repo-vs-githubUrl exclusivity as trainModel() above, and the same
 * job pattern: returns a job_id immediately (202); poll
 * pollJob<AnalyzeResponse>() for progress and, once 'done', the
 * AnalyzeResponse (session_id + graph) as the job's `result`. It used to
 * be synchronous, but a GitHub-URL analyze with the real embedder (clone
 * + full CodeBERT load) gave no feedback for long enough to look hung.
 * It shares the backend's single job queue with /api/train, so it can
 * sit in 'queued' behind a training run. */
export async function analyzeRepo(params: AnalyzeParams): Promise<JobHandle> {
  if (!params.repo === !params.githubUrl) {
    throw new Error('analyzeRepo: exactly one of repo or githubUrl must be provided.');
  }
  const formData = new FormData();
  if (params.repo) formData.append('repo', params.repo);
  if (params.githubUrl) formData.append('github_url', params.githubUrl);
  formData.append('embedder', params.embedder);
  return uploadFormData<JobHandle>('/api/analyze', formData);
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

/** Phase 15, Sub-phase 5, Part C: sets (or, with an empty token, clears)
 * this session's HF token, as a server-set httpOnly/Secure cookie - see
 * src/api/app.py's `POST /api/settings/hf-token` handler. The token
 * value is never stored anywhere JS can read it back; see
 * getHfTokenStatus() for the only feedback the UI gets about it. */
export async function setHfToken(token: string): Promise<HfTokenStatus> {
  return apiFetch<HfTokenStatus>('/api/settings/hf-token', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token }),
  });
}

/** GET /api/settings/hf-token - {"has_token": true|false} only, computed
 * server-side from whether the request carried the cookie. Deliberately
 * cannot return the token's value - see types.ts's HfTokenStatus. */
export async function getHfTokenStatus(): Promise<HfTokenStatus> {
  return apiFetch<HfTokenStatus>('/api/settings/hf-token');
}
