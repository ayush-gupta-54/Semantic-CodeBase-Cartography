import { useState } from 'react';
import { ApiError, trainModel } from '../api/client';
import type { ModelRecord } from '../api/types';

const DEFAULTS = { embedder: 'hash' as const, epochs: 30, seed: 42, lr: 0.001, maxNodes: 10, testFraction: 0.3 };

/**
 * Repo upload + hyperparameter form -> POST /api/train -> shows the
 * resulting registered model. This call is synchronous on the backend
 * (see src/api/app.py's module docstring, "synchronous by design") - a
 * real training run can take minutes, so the loading state below is not
 * decorative; it's the only feedback the user gets until the request
 * resolves. Background-job polling is explicitly Sub-phase 5's job, not
 * built here.
 */
export function TrainPage() {
  const [repo, setRepo] = useState<File | null>(null);
  const [embedder, setEmbedder] = useState<'hash' | 'real'>(DEFAULTS.embedder);
  const [epochs, setEpochs] = useState(DEFAULTS.epochs);
  const [seed, setSeed] = useState(DEFAULTS.seed);
  const [lr, setLr] = useState(DEFAULTS.lr);
  const [maxNodes, setMaxNodes] = useState(DEFAULTS.maxNodes);
  const [testFraction, setTestFraction] = useState(DEFAULTS.testFraction);

  const [isTraining, setIsTraining] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ModelRecord | null>(null);

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!repo) {
      setError('Choose a .zip file of the repo to train on first.');
      return;
    }
    setIsTraining(true);
    setError(null);
    setResult(null);
    try {
      const record = await trainModel({ repo, embedder, epochs, seed, lr, maxNodes, testFraction });
      setResult(record);
    } catch (err) {
      // ApiError carries the backend's actual HTTPException detail - see
      // client.ts's ApiError - which is what makes "no mineable history"
      // (400) and similar real, expected failures legible here instead
      // of a generic "something went wrong".
      setError(err instanceof ApiError ? err.message : String(err));
    } finally {
      setIsTraining(false);
    }
  }

  return (
    <div className="page">
      <h2>Train a model</h2>
      <p className="page-hint">
        Upload a zip of a repo with either <code>.git</code> history or <code>releasenotes/notes/*.yaml</code> files -
        mining needs one of those to produce training pairs (see the README's Phase 12/13 sections). Training can
        take several minutes depending on repo size and embedder choice.
      </p>

      <form onSubmit={handleSubmit} className="form">
        <label>
          Repo (.zip)
          <input
            type="file"
            accept=".zip"
            onChange={(e) => setRepo(e.target.files?.[0] ?? null)}
            disabled={isTraining}
          />
        </label>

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

        <button type="submit" disabled={isTraining || !repo}>
          {isTraining ? 'Training… this can take several minutes' : 'Train'}
        </button>
      </form>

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
