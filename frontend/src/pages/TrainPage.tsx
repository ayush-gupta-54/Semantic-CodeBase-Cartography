import { useState } from 'react';
import { ApiError, jobErrorSummary, pollJob, trainModel } from '../api/client';
import type { JobStatus, ModelRecord } from '../api/types';

const DEFAULTS = { embedder: 'hash' as const, epochs: 30, seed: 42, lr: 0.001, maxNodes: 10, testFraction: 0.3 };

/**
 * Repo upload (zip OR github.com URL - see the source-type toggle below,
 * Sub-phase 5 Part B) + hyperparameter form -> POST /api/train, which
 * now (Sub-phase 5, Part A) returns a job_id immediately instead of
 * blocking - the actual ingest/embed/mine/train work runs on the
 * backend's single background worker thread (src/api/jobs.py), and this
 * page polls GET /api/jobs/{job_id} to render the live progress log and,
 * eventually, the registered model or an error.
 */
export function TrainPage() {
  const [sourceType, setSourceType] = useState<'zip' | 'github'>('zip');
  const [repo, setRepo] = useState<File | null>(null);
  const [githubUrl, setGithubUrl] = useState('');
  const [embedder, setEmbedder] = useState<'hash' | 'real'>(DEFAULTS.embedder);
  const [epochs, setEpochs] = useState(DEFAULTS.epochs);
  const [seed, setSeed] = useState(DEFAULTS.seed);
  const [lr, setLr] = useState(DEFAULTS.lr);
  const [maxNodes, setMaxNodes] = useState(DEFAULTS.maxNodes);
  const [testFraction, setTestFraction] = useState(DEFAULTS.testFraction);

  const [isTraining, setIsTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [job, setJob] = useState<JobStatus<ModelRecord> | null>(null);
  const [result, setResult] = useState<ModelRecord | null>(null);

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (sourceType === 'zip' && !repo) {
      setError('Choose a .zip file of the repo to train on first.');
      return;
    }
    if (sourceType === 'github' && !githubUrl.trim()) {
      setError('Enter a github.com repo URL first.');
      return;
    }
    setIsTraining(true);
    setError(null);
    setResult(null);
    setJob(null);
    try {
      const handle = await trainModel({
        repo: sourceType === 'zip' ? repo : null,
        githubUrl: sourceType === 'github' ? githubUrl.trim() : null,
        embedder,
        epochs,
        seed,
        lr,
        maxNodes,
        testFraction,
      });
      // pollJob() resolves only once the job reaches 'done'/'failed', but
      // calls onUpdate on every intermediate poll too - that's what
      // drives the live-growing log below, not the final return value.
      const finalJob = await pollJob<ModelRecord>(handle.job_id, (update) => setJob(update));
      if (finalJob.status === 'done' && finalJob.result) {
        setResult(finalJob.result);
      } else {
        setError(finalJob.error ? jobErrorSummary(finalJob.error) : 'Training failed with no error message.');
      }
    } catch (err) {
      // ApiError carries the backend's actual HTTPException detail - see
      // client.ts's ApiError - which is what makes "no mineable history"
      // (400, e.g. an invalid github_url) legible here instead of a
      // generic "something went wrong". A job's own failure (bad
      // upload's mining came back empty, etc.) is NOT an ApiError - it's
      // a normal 'failed' job status handled in the try block above;
      // this catch is for request-level failures (bad zip upload itself,
      // network error) that happen before a job could even be created.
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setIsTraining(false);
    }
  }

  return (
    <div className="page">
      <h2>Train a model</h2>
      <p className="page-hint">
        Needs <code>.git</code> history or <code>releasenotes/notes/*.yaml</code> files somewhere in the repo -
        mining needs one of those to produce training pairs (see the README's Phase 12/13 sections). A GitHub URL
        clones the full history (unlocking real commit-log mining); a zip upload never includes <code>.git</code>,
        so release notes are the only mining source available that way.
      </p>

      <form onSubmit={handleSubmit} className="form">
        <div className="source-toggle">
          <label>
            <input
              type="radio"
              name="train-source"
              checked={sourceType === 'zip'}
              onChange={() => setSourceType('zip')}
              disabled={isTraining}
            />
            Zip upload
          </label>
          <label>
            <input
              type="radio"
              name="train-source"
              checked={sourceType === 'github'}
              onChange={() => setSourceType('github')}
              disabled={isTraining}
            />
            GitHub URL
          </label>
        </div>

        {sourceType === 'zip' ? (
          <label>
            Repo (.zip)
            <input
              type="file"
              accept=".zip"
              onChange={(e) => setRepo(e.target.files?.[0] ?? null)}
              disabled={isTraining}
            />
          </label>
        ) : (
          <label>
            GitHub URL
            <input
              type="text"
              placeholder="https://github.com/owner/repo"
              value={githubUrl}
              onChange={(e) => setGithubUrl(e.target.value)}
              disabled={isTraining}
            />
          </label>
        )}

        <label>
          Embedder
          <select value={embedder} onChange={(e) => setEmbedder(e.target.value as 'hash' | 'real')} disabled={isTraining}>
            <option value="hash">hash (offline, HashEmbedder)</option>
            <option value="real">real (CodeBERT - needs huggingface.co access)</option>
          </select>
        </label>

        <label>
          Epochs
          <input type="number" min={1} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} disabled={isTraining} />
        </label>
        <label>
          Seed
          <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} disabled={isTraining} />
        </label>
        <label>
          Learning rate
          <input type="number" step="0.0001" value={lr} onChange={(e) => setLr(Number(e.target.value))} disabled={isTraining} />
        </label>
        <label>
          Max nodes per mined pair
          <input type="number" min={1} value={maxNodes} onChange={(e) => setMaxNodes(Number(e.target.value))} disabled={isTraining} />
        </label>
        <label>
          Test fraction
          <input
            type="number"
            min={0.05}
            max={0.95}
            step="0.05"
            value={testFraction}
            onChange={(e) => setTestFraction(Number(e.target.value))}
            disabled={isTraining}
          />
        </label>

        <button type="submit" disabled={isTraining}>
          {isTraining ? 'Training…' : 'Train'}
        </button>
      </form>

      {job && (
        <div className="job-log">
          <h3>
            Job status: <code>{job.status}</code>
          </h3>
          <pre>{job.log.join('\n') || '(waiting for the job to start - it may be queued behind another training or analysis job)'}</pre>
        </div>
      )}

      {error && <p className="error">{error}</p>}

      {result && (
        <div className="result">
          <h3>Registered model</h3>
          <dl>
            <dt>model_id</dt>
            <dd>
              <code>{result.model_id}</code>
            </dd>
            <dt>source_repo</dt>
            <dd>{result.source_repo}</dd>
            <dt>embedder</dt>
            <dd>{result.embedder}</dd>
            <dt>epochs / seed / lr</dt>
            <dd>
              {result.epochs} / {result.seed} / {result.lr}
            </dd>
            <dt>mined_pair_count</dt>
            <dd>{result.mined_pair_count}</dd>
            <dt>held_out_mrr</dt>
            <dd>{result.held_out_mrr === null ? "n/a (see Sub-phase 2's graceful-fallback note)" : result.held_out_mrr.toFixed(4)}</dd>
          </dl>
        </div>
      )}
    </div>
  );
}
