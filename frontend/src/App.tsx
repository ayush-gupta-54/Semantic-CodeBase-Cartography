import { useState } from 'react';
import './App.css';
import { AnalyzePage } from './pages/AnalyzePage';
import { TrainPage } from './pages/TrainPage';

// Two pages, no deep-linking or nested-route need - a plain tab switch
// keeps this dependency-free rather than pulling in react-router for a
// choice this simple. Revisit if/when Sub-phase 6 ("real interactive
// graph frontend") grows this into something router-shaped.
type Tab = 'train' | 'analyze';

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
      <main>{tab === 'train' ? <TrainPage /> : <AnalyzePage />}</main>
    </div>
  );
}

export default App;
