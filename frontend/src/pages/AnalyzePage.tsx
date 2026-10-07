import { useEffect, useMemo, useState } from 'react';
import { ApiError, analyzeRepo, jobErrorSummary, listModels, pollJob, queryIntent } from '../api/client';
import type { AnalyzeResponse, JobStatus, ModelRecord, Prediction } from '../api/types';
import { GraphView } from '../components/GraphView';

/**
 * Repo upload (zip OR github.com URL) -> POST /api/analyze, which returns
 * a job_id immediately (same job-queue pattern as TrainPage) - the clone
 * (for a URL), ingest and embed run on the backend's background worker,
 * and this page polls GET /api/jobs/{job_id} to show the live progress
 * log until the job's `result` (a session_id + graph JSON) arrives ->
 * model dropdown (GET /api/models) -> intent text box ->
 * POST /api/analyze/{session_id}/intent, re-scoring the SAME session
 * repeatedly without re-uploading (see src/api/sessions.py's whole
 * reason for existing). The graph is rendered client-side from JSON via
 * GraphView (react-force-graph-2d) - see README's Phase 15 Sub-phase 4
 * "(a) vs (b)" write-up for why, instead of embedding Phase 12's static
 * pyvis HTML.
 */
export function AnalyzePage() {
  const [sourceType, setSourceType] = useState<'zip' | 'github'>('zip');
  const [repo, setRepo] = useState<File | null>(null);
  const [githubUrl, setGithubUrl] = useState('');
  const [embedder, setEmbedder] = useState<'hash' | 'real'>('real');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [session, setSession] = useState<AnalyzeResponse | null>(null);
  const [job, setJob] = useState<JobStatus<AnalyzeResponse> | null>(null);

  const [models, setModels] = useState<ModelRecord[]>([]);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>('');
  const [intentText, setIntentText] = useState('');
  const [allowEmbedderMismatch, setAllowEmbedderMismatch] = useState(false);
  const [isScoring, setIsScoring] = useState(false);
  const [scoreError, setScoreError] = useState<string | null>(null);
  const [predictions, setPredictions] = useState<Prediction[] | null>(null);

  useEffect(() => {
    listModels()
      .then((records) => {
        setModels(records);
        if (records.length > 0) setSelectedModelId(records[0].model_id);
      })
      .catch((err) => setModelsError(err instanceof ApiError ? err.message : String(err)));
  }, []);

  async function handleAnalyze(event: React.FormEvent) {
    event.preventDefault();
    if (sourceType === 'zip' && !repo) {
      setAnalyzeError('Choose a .zip file of the repo to analyze first.');
      return;
    }
    if (sourceType === 'github' && !githubUrl.trim()) {
      setAnalyzeError('Enter a github.com repo URL first.');
      return;
    }
    setIsAnalyzing(true);
    setAnalyzeError(null);
    setSession(null);
    setPredictions(null);
    setJob(null);
    try {
      const handle = await analyzeRepo({
        repo: sourceType === 'zip' ? repo : null,
        githubUrl: sourceType === 'github' ? githubUrl.trim() : null,
        embedder,
      });
      // Same poll-then-read pattern as TrainPage: pollJob() resolves only
      // once the job is 'done'/'failed' but calls onUpdate on every poll,
      // which is what drives the live log below. The session + graph come
      // from the finished job's `result` - NOT from the POST response,
      // which is now just {job_id}.
      const finalJob = await pollJob<AnalyzeResponse>(handle.job_id, (update) => setJob(update));
      if (finalJob.status === 'done' && finalJob.result) {
        setSession(finalJob.result);
      } else {
        setAnalyzeError(finalJob.error ? jobErrorSummary(finalJob.error) : 'Analysis failed with no error message.');
      }
    } catch (err) {
      // Request-level failures only - a malformed github.com URL or an
      // unsafe/invalid zip (400, before any job exists), or a network
      // error. A job that was created and then FAILED (e.g. a well-formed
      // URL whose repo doesn't exist, or whose clone/embed errored) is
      // not an ApiError - it's the normal 'failed' status handled in the
      // try block above.
      setAnalyzeError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setIsAnalyzing(false);
    }
  }

  async function handleScoreIntent(event: React.FormEvent) {
    event.preventDefault();
    if (!session || !selectedModelId || !intentText.trim()) return;
    setIsScoring(true);
    setScoreError(null);
    try {
      const response = await queryIntent(session.session_id, selectedModelId, intentText, allowEmbedderMismatch);
      setPredictions(response.predictions);
    } catch (err) {
      // A 409 embedder mismatch is a real, expected outcome here (see
      // Sub-phase 2's hard-refusal design) - surfaced verbatim via
      // ApiError.message, with the allow-mismatch checkbox right there
      // as the documented escape hatch, not buried in a console error.
      setScoreError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setIsScoring(false);
    }
  }

  const topPredictions = useMemo(() => {
    if (!predictions) return [];
    return [...predictions].sort((a, b) => b.score - a.score).slice(0, 15);
  }, [predictions]);

  return (
    <div className="page">
      <h2>Analyze a repo</h2>
      <p className="page-hint">
        Any repo works here - no <code>.git</code> history or release notes needed (unlike Train). Upload once, then
        try as many intents as you like against the same loaded graph.
      </p>

      <form onSubmit={handleAnalyze} className="form">
        <div className="source-toggle">
          <label>
            <input
              type="radio"
              name="analyze-source"
              checked={sourceType === 'zip'}
              onChange={() => setSourceType('zip')}
              disabled={isAnalyzing}
            />
            Zip upload
          </label>
          <label>
            <input
              type="radio"
              name="analyze-source"
              checked={sourceType === 'github'}
              onChange={() => setSourceType('github')}
              disabled={isAnalyzing}
            />
            GitHub URL
          </label>
        </div>

        {sourceType === 'zip' ? (
          <label>
            Repo (.zip)
            <input type="file" accept=".zip" onChange={(e) => setRepo(e.target.files?.[0] ?? null)} disabled={isAnalyzing} />
          </label>
        ) : (
          <label>
            GitHub URL
            <input
              type="text"
              placeholder="https://github.com/owner/repo"
              value={githubUrl}
              onChange={(e) => setGithubUrl(e.target.value)}
              disabled={isAnalyzing}
            />
          </label>
        )}
        <label>
          Embedder (must match whichever embedder trained the model you'll score with)
          <select value={embedder} onChange={(e) => setEmbedder(e.target.value as 'hash' | 'real')} disabled={isAnalyzing}>
            <option value="real">real (CodeBERT - needs huggingface.co access)</option>
            <option value="hash">hash (offline, HashEmbedder)</option>
          </select>
        </label>
        <button type="submit" disabled={isAnalyzing}>
          {isAnalyzing ? 'Analyzing…' : 'Analyze'}
        </button>
      </form>

      {job && (
        <div className="job-log">
          <h3>
            Job status: <code>{job.status}</code>
          </h3>
          <pre>
            {job.log.join('\n') || '(waiting for the job to start - it may be queued behind another training or analysis job)'}
          </pre>
        </div>
      )}

      {analyzeError && <p className="error">{analyzeError}</p>}

      {session && (
        <>
          <p className="session-info">
            Session <code>{session.session_id}</code> - {session.graph.nodes.length} nodes,{' '}
            {session.graph.edges.length} edges (embedder: {session.embedder})
          </p>

          <form onSubmit={handleScoreIntent} className="form">
            <label>
              Model
              {models.length === 0 ? (
                <span> No registered models yet - train one first.</span>
              ) : (
                <select value={selectedModelId} onChange={(e) => setSelectedModelId(e.target.value)} disabled={isScoring}>
                  {models.map((m) => (
                    <option key={m.model_id} value={m.model_id}>
                      {m.model_id} ({m.source_repo}, {m.embedder}
                      {m.held_out_mrr !== null ? `, MRR ${m.held_out_mrr.toFixed(3)}` : ''})
                    </option>
                  ))}
                </select>
              )}
            </label>
            {modelsError && <p className="error">Could not load models: {modelsError}</p>}

            <label>
              Intent
              <input
                type="text"
                placeholder="e.g. add retry timeout support"
                value={intentText}
                onChange={(e) => setIntentText(e.target.value)}
                disabled={isScoring}
              />
            </label>

            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={allowEmbedderMismatch}
                onChange={(e) => setAllowEmbedderMismatch(e.target.checked)}
              />
              Allow embedder mismatch (only for deliberate testing - see Sub-phase 2's refusal design)
            </label>

            <button type="submit" disabled={isScoring || !selectedModelId || !intentText.trim()}>
              {isScoring ? 'Scoring…' : 'Score intent'}
            </button>
          </form>

          {scoreError && <p className="error">{scoreError}</p>}

          <GraphView graph={session.graph} predictions={predictions} />

          {predictions && (
            <div className="result">
              <h3>Top 15 nodes by predicted relevance</h3>
              <ol>
                {topPredictions.map((p) => (
                  <li key={p.node_id}>
                    <code>{p.node_id}</code> — {p.score.toFixed(4)}
                  </li>
                ))}
              </ol>
            </div>
          )}
        </>
      )}
    </div>
  );
}
