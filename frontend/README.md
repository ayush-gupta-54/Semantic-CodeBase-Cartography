# Semantic Codebase Cartography - Frontend

Phase 15, Sub-phase 4: a minimal Vite + React + TypeScript UI for the
FastAPI backend in `../src/api/`. Two pages - Train and Analyze - see
the project root's `README.md` ("Phase 15") for the full design
writeup, including why this renders the graph client-side from JSON
(`react-force-graph-2d`) rather than embedding Phase 12's static pyvis
HTML.

## Setup

```bash
npm install
cp .env.example .env.local   # only if you need a non-default API URL - see below
npm run dev
```

The backend must be running separately:

```bash
# from the project root, not frontend/
uvicorn src.api.app:app --reload
```

Open `http://localhost:5173`.

## Configuration

`VITE_API_BASE_URL` (see `.env.example`) - the FastAPI backend's base
URL. Defaults to `http://127.0.0.1:8000` if unset. Only needed if you're
running the backend on a different host/port; `.env.local` is
gitignored (personal/local override), `.env.example` documents the
default and is committed.

If you change the backend's port or host, also update
`CORS_ALLOWED_ORIGINS` on the backend side (see `src/api/app.py`) to
match wherever this dev server is actually running - the backend
refuses cross-origin requests from any origin not explicitly allowed.

## Scripts

- `npm run dev` - Vite dev server with hot reload
- `npm run build` - type-checks (`tsc -b`) then produces a production
  bundle in `dist/` (gitignored - see the project root's `.gitignore`)
- `npm run preview` - serves the `dist/` build locally, for a quick
  sanity check that the production build actually works
- `npm run lint` - `oxlint`

## Project layout

```
src/
  api/
    types.ts      - TypeScript types mirroring the backend's documented
                     endpoint shapes (project root README.md, "Phase 15")
    client.ts      - fetch() wrapper; surfaces the backend's actual
                     {"detail": "..."} error message on any non-2xx
                     response, not a generic failure
  components/
    GraphView.tsx  - react-force-graph-2d wrapper; renders a GraphData
                     from the backend, optionally recolored by a
                     Prediction[] once an intent's been scored
  pages/
    TrainPage.tsx   - repo upload + hyperparameters -> POST /api/train
    AnalyzePage.tsx - repo upload -> POST /api/analyze, then a model
                     dropdown + intent text -> POST /api/analyze/
                     {session_id}/intent
```

## A note on the two forms' wait times

Both `/api/train` and `/api/analyze` are synchronous on the backend
(see project root README.md, "Phase 15", Sub-phase 3) - a training
request genuinely blocks until ingest->embed->mine->train all finish,
which can take minutes for a real repo. Both pages show a disabled
submit button + explanatory loading text for this; there's no progress
bar or background-job polling here on purpose - that's Sub-phase 5,
not this one.