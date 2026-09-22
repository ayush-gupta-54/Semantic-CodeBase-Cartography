import { useEffect, useState } from 'react';
import './App.css';
import { getHfTokenStatus, setHfToken } from './api/client';
import { AnalyzePage } from './pages/AnalyzePage';
import { TrainPage } from './pages/TrainPage';

// Two pages, no deep-linking or nested-route need - a plain tab switch
// keeps this dependency-free rather than pulling in react-router for a
// choice this simple. Revisit if/when Sub-phase 6 ("real interactive
// graph frontend") grows this into something router-shaped.
type Tab = 'train' | 'analyze';

/**
 * Phase 15, Sub-phase 5, Part C: one HF token field, in the header,
 * shared across both pages - not duplicated per-page, since it's one
 * token for the whole session regardless of which page is active. The
 * token itself is never stored in this component's state (or anywhere
 * else in JS) - it's typed once, POSTed, and the browser then holds it
 * as an httpOnly cookie neither this component nor any other JS can
 * read back. `hasToken` is the ONLY thing this component remembers,
 * fetched from the server-computed GET /api/settings/hf-token.
 */
function HfTokenBar() {
  const [tokenInput, setTokenInput] = useState('');
  const [hasToken, setHasToken] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getHfTokenStatus()
      .then((status) => setHasToken(status.has_token))
      .catch(() => setHasToken(null)); // non-fatal - the settings bar just shows nothing rather than an error banner
  }, []);

  async function handleSave() {
    setError(null);
    try {
      const status = await setHfToken(tokenInput);
      setHasToken(status.has_token);
      setTokenInput(''); // never leave the raw token sitting in a form field longer than needed
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleClear() {
    setError(null);
    try {
      const status = await setHfToken('');
      setHasToken(status.has_token);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  return (
    <div className="hf-token-bar">
      <span>HF token:</span>
      <input
        type="password"
        placeholder={hasToken ? 'set - enter a new one to replace it' : 'hf_...'}
        value={tokenInput}
        onChange={(e) => setTokenInput(e.target.value)}
      />
      <button type="button" onClick={handleSave} disabled={!tokenInput.trim()}>
        Save
      </button>
      {hasToken && (
        <button type="button" onClick={handleClear}>
          Clear
        </button>
      )}
      {hasToken !== null && <span className="token-status">{hasToken ? 'token set ✓' : 'no token set'}</span>}
      {error && <span className="error">{error}</span>}
    </div>
  );
}

export function App() {
  const [tab, setTab] = useState<Tab>('analyze');

  return (
    <div className="app">
      <header className="app-header">
        <h1>Semantic Codebase Cartography</h1>
        <nav>
          <button className={tab === 'analyze' ? 'active' : ''} onClick={() => setTab('analyze')}>
            Analyze
          </button>
          <button className={tab === 'train' ? 'active' : ''} onClick={() => setTab('train')}>
            Train
          </button>
        </nav>
      </header>
      <HfTokenBar />
      <main>{tab === 'train' ? <TrainPage /> : <AnalyzePage />}</main>
    </div>
  );
}

export default App;
