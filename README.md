# Semantic Codebase Cartography

> **Final version of the major project.** Given a Python repository and a
> plain-English *intent* ("add retry backoff to the HTTP client"), this
> system predicts the intent's **blast radius**: the functions, classes and
> modules most likely to be involved, ranked by relevance - and shows them
> on an interactive graph.

## Overview

**How it works.** The repository is parsed into a code graph (modules,
classes, functions; `calls` / `imports` / `contains` / `inherits` edges).
Each node is embedded with CodeBERT, refined by a multi-relational GNN
(R-GCN), and scored against the intent with a dual-encoder projection head.
The model is trained contrastively on (intent, node) pairs - mined from a
repository's own git history or release notes where available, simulated
otherwise.

```
Repository -> Parser -> Nodes + Relations -> Graph -> CodeBERT embeddings -> R-GCN
                                                                                |
                                                                                v
                            Natural-language intent -> CodeBERT -> Projection -> Relevance scores
```

**Three ways to use it**

| Interface | Entry point | Use it for |
| --- | --- | --- |
| CLI | `python main.py <repo>`, `python main_pipeline.py --all` | Build a graph; run the whole DAG-orchestrated, cache-aware pipeline |
| REST API | `python run_api.py` (FastAPI, `:8000`) | Train, register and list models; analyze a repo; score intents |
| Web GUI | `cd frontend && npm run dev` (React + Vite + TS, `:5173`) | Train a model, analyze a repo (zip or GitHub URL), query intents, explore the graph |

**Run the whole thing** (after the environment setup in "Running it"):

```bash
python run_api.py                           # terminal 1: backend on http://localhost:8000
cd frontend && npm install && npm run dev   # terminal 2: GUI on http://localhost:5173
```

Training and analysis run as **background jobs** on one shared queue, polled
through `GET /api/jobs/{job_id}` with a live progress log (clone, ingest,
per-batch embedding, per-epoch training). Sources can be a zip upload or a
`github.com` URL.

**Headline findings** (each is documented with its method and caveats in the
phase it comes from):

- **Real mined supervision beats simulated supervision** - on `tenacity`,
  training on mined pairs reached MRR 0.351 vs. 0.052 for simulated
  per-file grouping, which landed *below* the untrained baseline (0.146).
  The clearest result in the project (Phase 13).
- **On `sample_repo` with real CodeBERT**, trained MRR was 0.707 vs. 0.517
  untrained (Phases 9-10).
- **Offline, "training beats no training" holds across three seeds**; the
  stronger claim that the R-GCN's relational architecture beats simpler
  ablations is *not* distinguishable from noise at this scale (Phase 13).

**Honest limits** (full list under "Project completion status"): Python
only, by design; the `tenacity` checkpoint trains on 51 mined pairs from one
narrow-domain repo, so generalization to unrelated codebases is unproven;
jobs and sessions live in memory and the app is built for localhost use.

## Contents

- [Project status](#project-status) - one-line status of all 15 phases
- [What's implemented](#whats-implemented) - modules and what each does
- [Running it](#running-it) - environment, quick start, embeddings, GNN, intent predictor, training
- [Phase 9](#phase-9-evaluation) - evaluation and ranking metrics
- [Phase 10](#experiments--ablations-phase-10) - experiments and ablations
- [Phase 11](#phase-11-real-codebase-validation) - validation on a real codebase (`tenacity`)
- [Phase 12](#phase-12-git-commit-mining--interactive-cartography) - commit mining and interactive cartography
- [Phase 13](#phase-13-mined-data-training--real-embedder-revalidation) - mined-data training and real-embedder revalidation
- [Phase 14](#phase-14-dag-orchestrated-pipeline) - DAG-orchestrated pipeline and unified CLI
- [Phase 15](#phase-15-web-gui-for-training--blast-radius-prediction-complete) - web GUI, model registry, background jobs
  - [Sub-phase 5 follow-up](#sub-phase-5-follow-up-apianalyze-onto-the-job-queue) - `/api/analyze` onto the job queue, implementation steps and commands
- [Project completion status](#project-completion-status) - final state, acceptance checklist, limitations, future work

## Project status

| Phase                             | Status                                                       |
| --------------------------------- | ------------------------------------------------------------ |
| 1. Repository ingestion           | ✅ Complete                                                  |
| 2. Code parsing                   | ✅ Complete                                                  |
| 3. Graph construction             | ✅ Complete                                                  |
| 4. CodeBERT embeddings            | ✅ Complete (includes Phase 5, graph+embeddings integration) |
| 5. Graph + embeddings             | ✅ Integrated into Phase 4                                   |
| 6. Multi-relational GNN           | ✅ Complete                                                  |
| 7. Intent encoding                | ✅ Complete                                                  |
| 8. Intent → dependency prediction | ✅ Complete                                                  |
| 9. Evaluation                     | ✅ Complete                                                  |
| 10. Experiments + ablations       | ✅ Complete                                                  |
| 11. Real codebase validation      | ✅ Complete                                                  |
| 12. Commit mining + visualization | ✅ Complete                                                  |
| 13. Mined-data training & real-embedder revalidation | ✅ Complete                                 |
| 14. DAG-orchestrated pipeline     | ✅ Complete - verified end-to-end on real hardware, 2 bugs found & patched, see "Phase 14" |
| 15. Web GUI for training & blast-radius prediction | ✅ Complete - FastAPI backend, model registry, background jobs, GitHub-URL source, React GUI; see "Phase 15" |

All 15 phases are complete. Phase 15's Sub-phases 6-8 are documented future
work, not part of this version - see "Phase 15" and "Project completion
status".

Pipeline:

```
Repository -> Parser -> Nodes + Relations -> Graph -> CodeBERT embeddings -> R-GCN
                                                                                 |
                                                                                 v
                              Natural-language intent -> CodeBERT -> Projection -> Relevance scores
```

Phase 4 _encodes_ each existing graph node into a fixed vector; Phase 6's
R-GCN and Phase 7's projection layer started out randomly initialized.
Phase 6 consumes the CodeBERT vectors as its input node features and
produces refined, relation-aware representations; Phase 7 reuses the same
CodeBERT model to encode a natural-language _intent_ into that same 768-dim
space, projects it into the GNN's 128-dim latent space, and scores it
against every node's GNN representation — a dual-encoder retrieval setup.
Phase 8 is what actually learns from data: a contrastive training loop that
jointly trains the R-GCN and the projection head against simulated
(intent, positive-node) pairs, since a real dataset of historical
commits/intents doesn't exist yet. See "Training the model (Phase 8)"
below.

## What's implemented

- `src/ingestion/repository_loader.py` — walks a folder and finds `.py`
  files, skipping `node_modules`, `.git`, `build`, etc.
- `src/parsing/ast_parser.py` — uses Python's built-in `ast` module to pull
  modules, classes, and functions out of each file, plus `calls`,
  `imports`, `contains`, and `inherits` relations.
- `src/graph/graph_builder.py` — merges every file's nodes/edges into one
  graph and resolves call/import targets to real nodes elsewhere in the
  project (anything it can't resolve becomes an `external` node).
- `src/graph/graph_exporter.py` — writes `nodes.json` / `edges.json`, and
  (if `networkx`/`matplotlib` are installed) a PNG diagram.

Only Python is supported right now, on purpose — the plan is to get this
working reliably on one language before adding others.

- `src/embeddings/codebert.py` — loads `microsoft/codebert-base`, runs
  masked mean pooling over the last hidden state, exposes `embed()` /
  `embed_batch()`. GPU is used automatically when available, otherwise CPU.
- `src/embeddings/text_builder.py` — builds the text CodeBERT sees for a
  node (file, type, name, class, signature, source snippet), re-reading the
  same source files the graph was built from since `nodes.json` doesn't
  store snippets itself.
- `src/embeddings/node_embedder.py` — the `nodes.json -> text -> CodeBERT ->
embedding` pipeline, in deterministic `nodes.json` order.
- `src/embeddings/embedding_store.py` — saves/loads `embeddings.npy` +
  `embedding_index.json`, with save/load validation (shape match, no
  duplicate IDs, contiguous row indices).

- `src/gnn/graph_dataset.py` — loads `nodes.json` / `edges.json` /
  `embeddings.npy` / `embedding_index.json`, maps string node IDs to
  contiguous tensor rows, and partitions edges into one edge-index tensor
  per relation type.
- `src/gnn/rgcn.py` — `RGCNLayer` / `RGCNModel`: a pure-PyTorch
  Relational GCN with a distinct learnable weight matrix per relation type
  plus a shared self-loop transform, stacked into a configurable
  multi-layer model.
- `src/gnn/node_encoder.py` — orchestrates `graph_dataset` + `rgcn` into
  one call: load the graph, run the (untrained) forward pass, return
  refined node representations.
- `src/gnn/gnn_store.py` — saves/loads `gnn_embeddings.npy` +
  `gnn_embedding_index.json`, mirroring `embedding_store.py`'s validation
  pattern exactly, but as a fully separate store from the Phase 4
  embeddings.

- `src/intent/intent_encoder.py` — wraps `CodeBERTEmbedder` to turn a
  natural-language intent string into a `(768,)` vector in the exact same
  embedding space as every code node's Phase 4 embedding.
- `src/intent/prediction_head.py` — `IntentProjectionHead`: a single
  `nn.Linear(768 → 128)` projecting the intent vector into the GNN's
  latent space, plus cosine/dot-product scoring against every node's GNN
  representation.
- `src/intent/intent_predictor.py` — orchestrates `intent_encoder` +
  `prediction_head` + the Phase 6 `GNNStore` into one call: encode the
  intent, project + score it against every stored node, return a ranked
  `(node_id, score)` list (the predicted "blast radius").

- `src/training/simulated_data.py` — generates reproducible
  `(intent_string, positive_node_ids)` training pairs from `nodes.json`,
  since no real commit/intent dataset exists yet.
- `src/training/loss.py` — negative sampling plus `BCEWithLogitsLoss` over
  raw dot-product similarity scores.
- `src/training/trainer.py` — `ModelTrainer`: the Adam-based contrastive
  training loop, running `RGCNModel` and `IntentProjectionHead` live each
  step (CodeBERT stays frozen).
- `src/training/checkpoint.py` — saves/loads `RGCNModel` /
  `IntentProjectionHead` weights to/from `data/checkpoints/`.

- `src/evaluation/metrics.py` — standalone `precision_at_k` / `recall_at_k`
  / `reciprocal_rank` / `mean_reciprocal_rank` / `evaluate_ranking`
  functions, no model or I/O involved.
- `src/evaluation/eval_dataset.py` — the Phase 9 held-out
  `(intent, ground_truth_ids)` set: synthetic pairs (same generator as
  Phase 8, different seed) plus hand-crafted cross-module pairs, verified
  disjoint from the training-seed intents.
- `src/evaluation/evaluator.py` — `ModelEvaluator` (rank one intent /
  evaluate a dataset) plus `build_untrained_evaluator` /
  `build_trained_evaluator` / `compare_trained_vs_untrained` for the
  benchmark comparison.
- `src/evaluation/hash_embedder.py` — `HashEmbedder`: a deterministic,
  content-sensitive (but non-semantic) stand-in for CodeBERT, used in place
  of the shape-only `FakeEmbedder` wherever an evaluation actually needs
  different intents to produce different rankings. See "Phase 9 design
  decisions" below for why this distinction matters.

- `src/experiments/intent_dataset.py` — 18 hand-written developer intents
  against `sample_repo`'s real nodes, plus a deterministic 70/30
  train/test `split_dataset()` for the ablation suite.
- `src/experiments/ablations.py` — four `AblationConfig` builders (Full
  Model, Homogeneous GCN, One-Hot Features, Untrained Baseline), each
  changing exactly one architectural factor from the Full Model.
- `src/experiments/run_ablations.py` — trains every trainable ablation,
  evaluates all four on the same held-out split via `ModelEvaluator`, and
  prints a comparative ASCII benchmark table with deltas.

- `src/parsing/ast_parser.py` — (Phase 11) node IDs are now qualified by
  full relative file path and enclosing scope chain, plus disambiguated
  for genuine same-scope name repeats (`@typing.overload` stubs); syntax
  errors are logged, not silently dropped.
- `src/real_repo/pipeline.py` — ingest → embed → GNN → train, all scoped
  to `data/real_repo/`, reusing Phases 1-8 unmodified against the vendored
  `tenacity` source.
- `src/real_repo/intent_dataset.py` — 32 hand-written held-out pairs
  against `tenacity`'s real node IDs, same split convention as Phase 10.
- `src/real_repo/report.py` — side-by-side benchmark: `sample_repo`
  (Phase 10) vs. `tenacity` (Phase 11), both under the same offline
  `HashEmbedder` for an apples-to-apples comparison. (Phase 13) extended
  with multi-seed revalidation and the mined-vs-simulated report.

- `src/mining/commit_miner.py` — (Phase 13) `RELEASE_NOTE_SECTIONS` now
  covers `fixes:`/`upgrade:`/`other:`, not just `features:`; fixed a bug
  where scanning stopped entirely after the first recognized section.
  16 → 51 usable mined pairs against `tenacity`.
- `src/real_repo/mined_training.py` — trains the Full Model on mined vs.
  simulated pairs, evaluated on the same held-out mined test split;
  checkpoints to `data/real_repo/checkpoints_mined/` (isolated from
  Phase 11's own checkpoint locations).

- `src/pipeline/orchestrator.py`, `src/pipeline/nodes.py`,
  `main_pipeline.py` - (Phase 14) a DAG orchestrator with config-fingerprint
  caching and a unified CLI (`--all`, `--stage`, `--embedder`, `--seed`).
- `src/pipeline/predict.py` - (Phase 15) `predict_pretrained()`: ingest +
  embed + load a checkpoint + score + render on ANY repo, zero training;
  hard refusal when the scoring embedder doesn't match the checkpoint's.
- `src/pipeline/registry.py` - (Phase 15) model registry: list / register /
  get trained checkpoints with their metadata and automatic held-out MRR.
- `src/api/app.py`, `src/api/jobs.py`, `src/api/sessions.py`,
  `src/api/zip_utils.py`, `src/api/github_clone.py`, `run_api.py` - (Phase
  15) the FastAPI backend: `/api/train`, `/api/analyze` (both background
  jobs on one shared queue, polled via `/api/jobs/{job_id}`),
  `/api/analyze/{session_id}/intent`, `/api/models`, a settable HF token via
  an httpOnly cookie, zip-slip-safe uploads, and a GitHub-URL clone as an
  alternative to zip upload.
- `frontend/` - (Phase 15) Vite + React + TypeScript GUI: `TrainPage`,
  `AnalyzePage` (live job log, model picker, intent box) and `GraphView`
  (client-side graph rendering with `react-force-graph-2d`).

## Running it

### Environment setup (virtual environment)

This project should be run inside a Python **virtual environment**
(`.venv`), not installed into your system Python. A virtual environment
is a self-contained copy of Python plus its own `site-packages`, so
`pip install -r requirements.txt` only affects this project.

Why bother, specifically:

- **Isolation.** `torch`/`transformers`/`networkx`/etc. and their exact
  versions stay scoped to this project instead of your system-wide
  Python.
- **No version conflicts.** A different project (or a system tool) that
  needs a different `torch`/`numpy` version can't clash with this one, or
  vice versa.
- **Consistent across platforms.** The same `venv` module and workflow
  work the same way on Linux, macOS, and Windows - only the activation
  command differs (see below).
- **Required on some Linux distros.** On Arch/CachyOS (and other
  distros that follow [PEP 668](https://peps.python.org/pep-0668/)), the
  system Python is "externally managed": a bare
  `pip install -r requirements.txt` against system Python fails with an
  `externally-managed-environment` error by design. A virtual environment
  sidesteps this entirely - it's the intended fix, not a workaround. (If
  you ever see instructions suggesting
  `pip install --break-system-packages` as the fix: that flag forces pip
  to install into the system Python anyway and is **not** recommended for
  normal project setup - it reintroduces the exact conflicts a venv
  exists to avoid. Use a virtual environment instead.)

**Create the environment.** This is a one-time step per clone/checkout -
you don't need to recreate it every time you come back to the project,
only activate it (next section):

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux/macOS (Bash/Zsh):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Linux (Fish shell):**

```fish
python -m venv .venv
source .venv/bin/activate.fish
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Re-activating later.** The environment persists on disk once created,
but activation is per-terminal-session - open a new terminal and you'll
need to activate it again before running anything in this project:

| Shell | Command |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Bash/Zsh | `source .venv/bin/activate` |
| Fish | `source .venv/bin/activate.fish` |

**Leaving the environment.** When you're done working on the project (or
want to switch to another one in the same terminal):

```bash
deactivate
```

You don't need to keep the environment active at all times - just
activate it when you're about to run/test this project, and deactivate
(or simply close the terminal) when you're done.

**Do not commit `.venv/` to the repository.** It's a local,
machine-specific build of Python packages - every contributor creates
their own by running the steps above, the same way `node_modules/` isn't
committed for a Node project. `.gitignore` already excludes it (see
below).

### Quick start

With the virtual environment created and activated (previous section):

```bash
# try it on the bundled example first
python main.py sample_repo

# then point it at a real repo
python main.py /path/to/some/python/project
```

Output goes to `data/graphs/`: `nodes.json`, `edges.json`, and `graph.png`.

### Generating CodeBERT embeddings (Phase 4)

Once a graph exists in `data/graphs/`, generate one embedding per node:

```bash
python -m src.embeddings.node_embedder
```

This prints something like:

```
Loading graph...
Nodes: 8
Edges: 11

Loading microsoft/codebert-base...
Device: cpu

Generating embeddings...
8/8

Embedding dimension: 768

Saving embeddings...
Saved: data/embeddings/embeddings.npy
Saved: data/embeddings/embedding_index.json

Phase 4 complete.
```

Note: the first run downloads `microsoft/codebert-base` from Hugging Face,
so it needs network access to `huggingface.co`.

#### Input representation

For each node, the text fed to CodeBERT looks like:

```
File: sample_repo/auth.py
Node type: function
Name: verify_password
Signature: def verify_password(user, password)

Source:
def verify_password(user, password):
    return user.password_hash == f"hashed-{password}"
```

Fields that don't exist for a node (e.g. `external` nodes have no file, and
`module` nodes have no signature/source) are simply omitted rather than
faked.

#### Pooling strategy

CodeBERT's `[CLS]` token isn't reliably a good whole-sequence summary on its
own (unlike BERT, it isn't trained with a sentence-pair objective), so we use
**masked mean pooling** instead: average every real token's last hidden
state, with padding tokens excluded via the attention mask. This gives a
stable 768-dimensional vector per node regardless of snippet length.

#### Storage format

```
data/embeddings/
├── embeddings.npy         # float32 matrix, shape (num_nodes, 768)
└── embedding_index.json   # {"function:auth.login": 3, ...} - node ID -> row
```

Embeddings are kept out of `nodes.json` on purpose — a large float matrix
doesn't belong in a small, human-readable graph file. A future GNN loads
`embeddings.npy` as its feature matrix `X` and uses `embedding_index.json`
to map a graph node ID to the right row, without needing to know anything
about how the embeddings were produced.

#### Determinism

Nodes are processed in `nodes.json`'s own order, the model runs in `eval()`
mode under `torch.no_grad()`, and no randomness is introduced during
inference — so the node ID → embedding row mapping is stable across runs.
Minor floating-point differences from GPU non-determinism (e.g. cuDNN
algorithm selection) can still occur when running on GPU; this does not
affect the ID → row mapping, only the least-significant digits of the
vectors themselves.

#### Testing

```bash
pytest                 # fast unit tests only (mocked embedder, no download)
pytest -m model         # + real CodeBERT integration tests (downloads the model)
```

### Running the multi-relational GNN (Phase 6)

Once `data/embeddings/` exists (Phase 4 has run), refine those vectors with
the R-GCN and persist the result:

```bash
python -m src.gnn.node_encoder
```

This prints something like:

```
Nodes: 8
Input dim: 768  Output dim: 128
Edges by relation: {'imports': 1, 'calls': 4, 'contains': 6, 'inherits': 0}
Saved: data/gnn_embeddings/gnn_embeddings.npy
Saved: data/gnn_embeddings/gnn_embedding_index.json
```

No network access is needed — Phase 6 only reads the CodeBERT vectors
Phase 4 already computed; it doesn't call out to Hugging Face itself.

#### Storage format

```
data/gnn_embeddings/
├── gnn_embeddings.npy         # float32 matrix, shape (num_nodes, output_dim)
└── gnn_embedding_index.json   # {"function:auth.login": 3, ...} - node ID -> row
```

Kept as a fully separate store from `data/embeddings/` — Phase 6 never reads
or writes `embeddings.npy` / `embedding_index.json` in place; it only reads
them to build its own, independent output.

#### Phase 6 design decisions

- **Pure PyTorch, no `torch-geometric` / `dgl`.** Neither was already in
  `requirements.txt`, and the sample graph (8 nodes / 11 edges) is small
  enough that hand-rolled per-relation message passing is simpler than
  adding, and version-pinning, a graph library against whatever `torch`
  build is installed. Trade-off: this doesn't get PyG's fused/sparse
  kernels, so it won't scale as gracefully to a much larger real repo graph
  — if that becomes the bottleneck later, swapping in
  `torch_geometric.nn.RGCNConv` behind the same `RGCNModel` interface is a
  contained change limited to `src/gnn/rgcn.py`.
- **Mean aggregation per relation (in-degree normalization).** Each target
  node's incoming messages, per relation, are averaged rather than summed,
  so nodes with a high in-degree for one relation type don't get an
  artificially inflated representation relative to sparsely-connected
  nodes. This is the same normalization RGCNConv uses by default.
- **A shared self-loop transform, separate from the per-relation
  transforms.** Without it, a node with zero incoming edges of every
  relation (which happens here — `inherits` has none in the sample graph)
  would receive no signal at all in that layer. The self-loop transform
  guarantees every node's own features always contribute to its next-layer
  representation.
- **Every relation in the vocabulary always gets a `W_r`, even with 0
  edges.** `inherits` has zero edges in `sample_repo`'s graph but still has
  its own learnable weight matrix in every `RGCNLayer` — the requirement was
  "a distinct matrix per relation type," not "per relation type observed in
  this graph," since a larger repo may well use `inherits`.
- **Untrained by design.** No loss function, optimizer, or training loop
  exists yet, per the Phase 6 scope boundary — the forward pass is there to
  prove the architecture and produce representations for Phase 7+ to
  eventually build on top of.

#### Testing

```bash
pytest                  # fast unit tests only (toy graphs, no real data)
pytest -m gnn            # + integration tests against the real sample_repo graph
```

### Running the intent predictor (Phase 7)

Once `data/gnn_embeddings/` exists (Phase 6 has run), score a
natural-language intent against every node:

```bash
python -m src.intent.intent_predictor "Refactor authentication flow"
```

This prints something like:

```
Intent: 'Refactor authentication flow'
Ranked 8 node(s):
  +0.0899  function:auth.login
  +0.0880  function:database.__init__
  -0.0125  function:auth.verify_password
  ...
```

Unlike Phase 6, this step **does** need network access to
`huggingface.co` the first time it runs (it loads `CodeBERTEmbedder`,
same as Phase 4) — `IntentEncoder` accepts an injected embedder, so tests
and offline experimentation can swap in a stand-in without that
dependency; see `tests/test_intent.py`.

#### Dual-encoder architecture

```
"Refactor authentication flow"                    data/gnn_embeddings/
        |                                          gnn_embeddings.npy (N, 128)
        v                                                    |
  CodeBERTEmbedder (same model as Phase 4)                   |
        |                                                    |
        v                                                    |
  intent vector (768,)                                       |
        |                                                    |
        v                                                    |
  IntentProjectionHead.project()                              |
  nn.Linear(768 -> 128)                                        |
        |                                                    |
        v                                                    v
  projected intent (128,)  ------ cosine / dot ------->  node matrix (N, 128)
                                       |
                                       v
                          relevance scores (N,)
                                       |
                                       v
                     ranked [(node_id, score), ...]  (blast radius)
```

#### Phase 7 design decisions

- **Reuse `CodeBERTEmbedder` as-is for intents — no second model.** An
  intent string ("Refactor authentication flow") and a code snippet are
  both just text to CodeBERT. Encoding both with the same model means the
  intent vector lands in the exact same 768-dim space as every Phase 4
  node embedding _before_ any projection happens, which is what makes a
  learned 768→128 projection (rather than, say, two independently-trained
  encoders) a coherent dual-encoder design.
- **A single `nn.Linear`, no hidden layers.** Same reasoning as Phase 6's
  R-GCN layers: Phase 7's job is to prove the projection is dimensionally
  and mechanically correct, not to pick a final architecture for the
  prediction head — that's a Phase 8 modeling decision once there's a loss
  to train against.
- **Cosine similarity as the default scoring method (dot product also
  available).** Cosine keeps scores in a fixed, interpretable `[-1, 1]`
  range regardless of the projection layer's (currently untrained, so
  arbitrary-scale) output magnitude. `IntentProjectionHead.score(...,
method="dot")` is available too, since a future trained model might
  prefer raw dot-product relevance.
- **`IntentEncoder` takes an injectable embedder, same pattern as Phase 4's
  `generate_embeddings(embedder=...)`.** This is what let Phase 7's tests
  and the end-to-end verification below run without `huggingface.co`
  network access in this sandbox — the ranking/projection logic is
  identical either way, only the source of the 768-dim vector changes.
- **Untrained by design.** No loss function, optimizer, or training loop
  exists yet — same scope boundary as Phase 6. The scores above are not
  yet meaningful relevance signals; they demonstrate the mechanism is
  wired correctly end-to-end for Phase 8 to train.

#### Testing

```bash
pytest                  # fast unit tests only (mocked CodeBERT, no download)
pytest -m intent         # + integration test against the real sample_repo GNN artifacts (fake encoder, no download)
pytest -m model          # + fully real CodeBERT integration test (downloads the model)
```

### Training the model (Phase 8)

Once `data/embeddings/` exists (Phase 4 has run), train the R-GCN and the
intent projection head jointly against simulated intent/positive-node pairs:

```bash
python -m src.training.trainer
```

There's no real dataset of historical commits mapping intents to the nodes
they touched yet, so `src/training/simulated_data.py` builds one: it groups
`nodes.json`'s nodes by the file they live in, and treats a random subset of
one file's nodes as the positive target set for a templated intent string
about that file (e.g. `"Update database schema"` → the nodes in
`database.py`). Every random choice goes through a seeded
`random.Random(seed)` instance, never the global `random` module, so the
same seed always reproduces the same pairs.

#### Contrastive learning loop

```
 for each epoch:
   for each (intent_text, positive_node_ids) pair:

     Frozen CodeBERT              Live forward pass (grad enabled)
     intent_text                  Phase 4 features (fixed) -> RGCNModel
         |                                    |
         v                                    v
     intent_vector (768,)          node_representations (N, 128)
         |                                    |
         v                                    |
     PredictionHead.project()                 |
     (128,), requires_grad                    |
         |                                    |
         +--------------- dot product --------+
         |
         v
     scores (N,)  -- raw logits, one per node
         |
         v
     Negative Sampling
     positives = this intent's target nodes (label 1)
     negatives = num_negatives random *other* nodes (label 0)
         |
         v
     BCEWithLogitsLoss(scores[pos+neg], labels)
         |
         v
     loss.backward()  -->  Adam.step()
     (updates RGCNModel + PredictionHead weights; CodeBERT never touched)
         |
         v
     [after all epochs] torch.save(...) -> data/checkpoints/
```

Every step re-runs `RGCNModel.forward(...)` fresh, on Phase 4's frozen
CodeBERT embeddings, with gradients enabled — **not**
`data/gnn_embeddings/gnn_embeddings.npy`. That file is a detached,
inference-time snapshot from Phase 6's untrained forward pass; it has no
gradient history back into `RGCNModel`'s weights, so training against it
would be a dead end. `graph_dataset.load_graph_dataset()` is what supplies
the live, frozen Phase 4 features used as `RGCNModel`'s input every step.

#### Loss formulation: BCEWithLogitsLoss over raw dot-product logits

Training scores every node against the projected intent with a **raw
dot product**, not `IntentProjectionHead`'s default cosine similarity, and
feeds that directly into `nn.BCEWithLogitsLoss` as the logit (implemented in
`src/training/loss.py`):

- **Why dot-product-as-logit, not cosine.** `BCEWithLogitsLoss` expects an
  unbounded logit — cosine similarity is already squashed into `[-1, 1]`,
  which saturates a sigmoid weakly and gives the optimizer a much smaller
  effective gradient than an unbounded dot product would. The raw dot
  product can grow or shrink freely as the R-GCN and projection head train,
  so its scale carries real signal the loss can use.
- **Why `BCEWithLogitsLoss` and not `sigmoid()` + `BCELoss`.** Computing
  sigmoid and BCE as two separate ops is numerically unstable at the
  extremes — a large-magnitude logit can saturate a standalone sigmoid to
  exactly `0.0`/`1.0` in floating point, which then feeds `log(0)` into
  `BCELoss`. `BCEWithLogitsLoss` fuses both using the log-sum-exp trick
  internally and never computes a saturating sigmoid on its own.
- **Should inference-time scoring switch to dot product too?** Not
  necessarily. `IntentProjectionHead.score()` still defaults to cosine for
  inference/ranking (`src/intent/intent_predictor.py`), and that's a
  reasonable choice to keep even though training now uses raw dot-product
  logits: cosine keeps _displayed_ relevance scores in a fixed,
  interpretable `[-1, 1]` range regardless of how the projection head's
  output magnitude evolves during training, which matters for a
  human-facing ranked list. The _relative ordering_ nodes get from cosine
  vs. dot product is usually similar once a model is trained (dot product
  additionally weights by each node's representation norm), so this is a
  judgment call, not a correctness issue — `method="dot"` is still available
  on `score()` for anyone who wants inference to match training exactly.

#### Negative sampling

For every positive node an intent targets, `sample_negatives()`
(`src/training/loss.py`) draws `num_negatives` random node ids that are
**not** in that intent's positive set. "Not a positive target for this
intent" is a _label-space_ notion, not a _graph-connectivity_ one: a sampled
negative may still sit right next to a positive in the graph (e.g. directly
`calls` or `contains` it) — that's fine, and expected. "Unconnected" here
never means "no graph edge exists between them"; it only means "this
intent's simulated pair doesn't list it as a target". Those are genuinely
different concepts, and conflating them would be a bug, not just an
imprecise comment.

#### Optimizer

A single `torch.optim.Adam` over `RGCNModel.parameters()` +
`IntentProjectionHead.parameters()` combined, `lr=1e-3` (Adam's standard
default — `0.01` is unusually high for Adam and risks unstable,
non-convergent loss on a tiny synthetic dataset). CodeBERT's parameters are
never added to the optimizer, so it stays frozen throughout, matching Phase
7's "reuse CodeBERT as-is" design decision.

#### Checkpoints

`ModelTrainer.save()` (`src/training/checkpoint.py`) writes:

```
data/checkpoints/
├── rgcn_state.pt              # RGCNModel.state_dict()
└── prediction_head_state.pt   # IntentProjectionHead.state_dict()
```

`load_checkpoint(rgcn_model, prediction_head, checkpoint_dir)` restores both
in place into already-constructed models of the same architecture, so Phase
9 can reload trained weights instead of a fresh, randomly-initialized model.

#### Testing

```bash
pytest                  # fast unit tests only (simulated_data, negative sampling, loss shape — no training loop)
pytest -m training       # + a short (5-epoch) training-loop integration test on a tiny synthetic graph
```

The integration test asserts the final epoch's loss is at least 20% below
the first epoch's, rather than requiring strict monotonic decrease every
single epoch — with a tiny synthetic dataset and fresh random negative
sampling each epoch, loss can legitimately fluctuate step to step even while
the model is learning overall (the end-to-end run below shows this too).

#### End-to-end verification (against sample_repo)

A 10-epoch micro-training run against the bundled `sample_repo` graph, using
the real Phase 4 embeddings as frozen R-GCN input and a deterministic
network-free stand-in for CodeBERT to encode the two simulated intents
(`"Update auth implementation"` and `"Add a new feature to database"` — no
`huggingface.co` access needed for this run, same as `test_intent.py`'s fast
integration tier):

```
Epoch 1/10  loss=384.8973
Epoch 2/10  loss=333.9171
Epoch 3/10  loss=426.3685
Epoch 4/10  loss=360.0545
Epoch 5/10  loss=218.5301
Epoch 6/10  loss=140.5436
Epoch 7/10  loss=166.8629
Epoch 8/10  loss=125.9869
Epoch 9/10  loss=89.0528
Epoch 10/10 loss=63.1093
```

Epoch 1 → Epoch 10 is an 83.6% loss decrease. Loss isn't strictly
monotonic (epoch 3 ticks up from epoch 2) — expected, per the negative
sampling note above — but the overall trend is clearly downward, and both
`data/checkpoints/rgcn_state.pt` and
`data/checkpoints/prediction_head_state.pt` are written at the end of the
run. The loss magnitude itself (hundreds, not the small numbers a real,
semantically meaningful intent encoder would likely produce) is an artifact
of the deterministic stand-in embedder's output scale, not a training bug —
it's the same trade-off `test_intent.py`'s fake-embedder tier makes to stay
network-free.

## Phase 9: Evaluation

### Metrics (`src/evaluation/metrics.py`)

Standard information-retrieval metrics, computed on plain Python
lists/sets — no model dependency, so they're unit-testable against
known-answer cases independent of anything else in the project:

- **Precision@K** — of the top-K predicted nodes, what fraction are
  actually relevant (in the ground-truth set)? If the ranking has fewer
  than K items, precision divides by however many items actually exist,
  not by K itself — otherwise a short ranked list would be penalized for
  a reason that has nothing to do with prediction quality.
- **Recall@K** — of all the relevant nodes, what fraction did the top-K
  predictions actually surface? Returns `0.0` if the ground-truth set is
  empty (there's nothing to recall).
- **Reciprocal Rank / MRR** — `1 / rank` of the _first_ relevant node in
  the ranking (`0.0` if none appear at all); MRR macro-averages this
  across multiple queries. Rewards getting _any_ relevant result near the
  top, unlike precision/recall which count _how many_.

### Held-out dataset (`src/evaluation/eval_dataset.py`)

Two sources, combined by default into 6 held-out pairs for `sample_repo`:

1. **Synthetic pairs** (2 pairs) — the _same_ `generate_simulated_pairs()`
   generator Phase 8 trains on, but seeded differently
   (`DEFAULT_HOLDOUT_SEED=1` vs. training's `seed=42`). This tests _novel
   phrasing_ of an intent about a file the model saw positives for during
   training. `assert_disjoint_from_training()` verifies (by exact intent
   text) that these never literally repeat a training-seed intent.
2. **Hand-crafted pairs** (4 pairs) — written specifically for
   `sample_repo`'s 8 nodes, covering ground the synthetic generator
   structurally cannot: a function never used as training's _sole_
   positive (`verify_password`), and two genuinely **cross-module**
   intents whose ground truth spans both `auth.py` and `database.py` —
   `generate_simulated_pairs()` only ever samples positives from a single
   file, so no training pair looks like this.

**Important caveat on "held-out."** Axis 1 above (novel phrasing) does
_not_ guarantee disjoint _ground truth_ — a differently-worded intent
about the same file will legitimately still target overlapping nodes.
That's expected, not a bug, and it's why axis 2 (cross-module,
never-sole-positive) matters: it's the part of the held-out set that
tests something training genuinely never saw, not just training's own
signal restated in different words.

### `ModelEvaluator` and the trained-vs-untrained benchmark (`src/evaluation/evaluator.py`)

`ModelEvaluator.rank(intent_text)` runs the full inference pipeline —
R-GCN forward pass → intent encode → project → score — and
`evaluate_dataset(pairs)` macro-averages Precision@{1,3,5}, Recall@{1,3,5},
and MRR across every held-out pair. `build_untrained_evaluator()` /
`build_trained_evaluator()` construct the same architecture either fresh
(random weights) or loaded from `data/checkpoints/`;
`compare_trained_vs_untrained(pairs)` runs both and returns
`{"untrained": {...}, "trained": {...}, "delta": {...}}` with absolute and
percentage deltas per metric.

### Phase 9 design decisions

- **Scoring method: `"dot"`, not Phase 7's `"cosine"` default.**
  `src.training.loss.contrastive_loss` trains the model against raw
  dot-product logits (see "Loss formulation" above) — evaluating with
  cosine similarity, a _different, untrained-for_ objective, would measure
  something the model was never optimized against. `ModelEvaluator`
  defaults to `method="dot"` for exactly this reason; `"cosine"` is still
  available via the same argument `IntentProjectionHead.score()` always
  exposed.
- **`precision_at_k` divides by the actual top-K slice length, not K
  itself.** With only 8 nodes total, `K=10` is a real edge case here, not
  a hypothetical one — dividing by a K the ranking couldn't possibly fill
  would make precision artificially punishing rather than informative.
- **`FakeEmbedder` (used in `test_intent.py` / `test_training.py`) is
  unsuitable for ranking evaluation — `HashEmbedder` exists because of
  it.** `FakeEmbedder` maps every text to `[float(len(text))] * dim`: a
  fixed direction scaled by a positive scalar. Scaling a fixed direction
  never changes which nodes score highest against it, so **every distinct
  intent produces the exact same ranking** — verified directly by
  `test_fake_embedder_is_unsuitable_for_ranking_evaluation`. That's
  completely fine for what `FakeEmbedder` was built for (shape/gradient/
  save-load tests that never compare two different intents), but it would
  silently make a "held-out generalization" benchmark meaningless.
  `HashEmbedder` seeds a per-text pseudo-random vector from a hash of the
  text itself, so distinct intents get distinct (still non-semantic, but
  at least distinguishable) directions — used everywhere Phase 9 actually
  needs a ranking to depend on intent content.

### End-to-end verification (against `sample_repo`)

Running `compare_trained_vs_untrained()` on the real 6-pair held-out set,
the real Phase 8 checkpoint, and `HashEmbedder` (no network access needed):

| Metric      | Untrained  | Trained    | Δ           | Δ%         |
| ----------- | ---------- | ---------- | ----------- | ---------- |
| Precision@1 | 0.5000     | 0.1667     | −0.3333     | −66.7%     |
| Recall@1    | 0.1806     | 0.1667     | −0.0139     | −7.7%      |
| Precision@3 | 0.2778     | 0.2222     | −0.0556     | −20.0%     |
| Recall@3    | 0.3889     | 0.3056     | −0.0833     | −21.4%     |
| Precision@5 | 0.2333     | 0.2333     | 0.0000      | 0.0%       |
| Recall@5    | 0.6111     | 0.6111     | 0.0000      | 0.0%       |
| **MRR**     | **0.6250** | **0.4014** | **−0.2236** | **−35.8%** |

Full test suite: **105 passed, 5 deselected** (the deselected tests are
`@pytest.mark.model` — real CodeBERT, gated on `huggingface.co` access,
same convention as Phases 4/7/8).

### Generalization vs. memorization analysis

**The trained checkpoint performs _worse_ than an untrained, randomly
initialized model on the held-out set — across every metric except a tie
at K=5.** This is a real, measured result, not a bug in the evaluation
code, and it's worth understanding _why_ rather than just reporting the
number:

1. **The training signal itself was almost certainly intent-blind.** The
   two Phase 8 training pairs are `"Update auth implementation"` and
   `"Add a new feature to database"`. Under the same length-based
   `FakeEmbedder` Phase 8's own end-to-end verification run used to produce
   this repo's checkpoint (see "End-to-end verification (Phase 8)" above —
   it explicitly saved checkpoints from that run, and this environment has
   no `huggingface.co` access at all, so a length-based stand-in is the
   only thing that _could_ have produced these checkpoint files here), the
   cosine similarity between those two training intents' vectors is
   **exactly 1.0** — verified directly: two positive scalar multiples of
   the same direction are always perfectly collinear, regardless of the
   text's actual content. If that's what trained this checkpoint, the
   model never received two distinguishable intents during training at
   all — only "there exist ~3 specific nodes that should score high for
   _the_ one input direction." (We can't inspect the checkpoint's own
   training run directly to confirm this with certainty, but the
   circumstantial evidence — matching seeds, matching pairs, no
   alternative network-accessible encoder — is strong.)
2. **This predicts exactly the failure mode we measured.** Mean pairwise
   cosine similarity among the 8 nodes' representations is **0.65** for
   the untrained baseline and **0.80** for the trained checkpoint — training
   made the node representations _more_ collinear, not less. A BCE loss
   trained against one fixed input direction doesn't need to learn
   per-intent structure to minimize itself; it only needs to find _a_
   direction that ranks a handful of "generically positive" nodes above
   everything else. That's memorization of "which nodes were positive
   during training," not intent-conditioned relevance — and it actively
   _hurts_ performance on held-out intents that target different nodes,
   which is exactly the −66.7% Precision@1 / −35.8% MRR drop above.
3. **Two training examples cannot support generalization claims regardless
   of encoder quality.** Even with a perfect, real CodeBERT encoder, 2
   (intent, positive_ids) pairs is far too little data for a
   randomly-initialized R-GCN + linear projection to learn anything beyond
   those 2 examples' specifics. The held-out set's cross-module pairs
   (never structurally possible in training) and never-sole-positive nodes
   are, by construction, exactly the kind of query 2 examples cannot
   prepare a model for.
4. **What would actually answer the generalization-vs-memorization
   question:** (a) re-run Phase 8 training with the _real_ `CodeBERTEmbedder`
   (this needs `huggingface.co` access this sandbox doesn't have) so
   training intents are genuinely distinguishable; (b) train on
   meaningfully more than 2 pairs, ideally covering cross-module and
   multi-node-combination cases directly rather than only per-file
   groupings; (c) re-run this exact benchmark afterward. Until then, the
   honest reading of Phase 9's numbers is: **the pipeline and metrics are
   correct and verified end-to-end, but the specific checkpoint bundled in
   this repo shows no evidence of learned intent-conditioned
   generalization** — its held-out performance is explained by training-set
   memorization under a likely intent-blind training signal, not by
   anything resembling real dependency prediction.

### Testing

```bash
pytest                   # fast unit tests only (metrics, toy-graph ModelEvaluator)
pytest -m evaluation      # + integration tests against the real sample_repo checkpoint (HashEmbedder, no download)
pytest -m model           # + fully real CodeBERT path (downloads the model)
```

## Experiments & Ablations (Phase 10)

`src/experiments/` isolates, one factor at a time, _why_ the full
architecture (CodeBERT + heterogeneous R-GCN + contrastive training) does
what it does, versus three deliberate deviations from it.

### Expanded benchmark dataset (`src/experiments/intent_dataset.py`)

18 hand-written, semantically varied developer intents against
`sample_repo`'s real 8 nodes (`EXPANDED_INTENTS`) - covering every node at
least once, several single-node targets, several cross-module targets
(e.g. "Follow how a user's login credentials reach the database lookup" →
both `auth.login` and `database.get_user`). This is a distinct dataset
from Phase 8's templated training pairs and Phase 9's 4 held-out pairs -
Phase 10 needs enough intents to _train_ several ablation variants from
scratch, then compare them on a common held-out split, which is a
different job from either of those.

`split_dataset()` deterministically shuffles (seed=7) and splits 70/30 →
13 train / 5 test pairs. Same seed always produces the same split, so
repeated `run_ablations.py` runs are comparable.

### The four ablation configurations (`src/experiments/ablations.py`)

Each config changes exactly **one** factor relative to the Full Model, so
a metric difference can be attributed to that one factor and nothing else:

| Config                             | Relations                          | Features                 | Trained? |
| ---------------------------------- | ---------------------------------- | ------------------------ | -------- |
| **Full Model**                     | heterogeneous (`W_r` per relation) | CodeBERT (768-d)         | yes      |
| **Ablation 1: Homogeneous GCN**    | single shared `W`                  | CodeBERT (768-d)         | yes      |
| **Ablation 2: One-Hot Features**   | heterogeneous (`W_r`)              | one-hot identity (`N`-d) | yes      |
| **Ablation 3: Untrained Baseline** | heterogeneous (`W_r`)              | CodeBERT (768-d)         | **no**   |

- **Ablation 1** merges `contains`/`calls`/`imports`/`inherits` into a
  single relation before constructing `RGCNModel` - no new model class is
  needed, since `RGCNLayer` with one relation _is_ architecturally a
  homogeneous GCN (one shared weight, one shared self-loop transform,
  mean-aggregated). This isolates the value of relation-specific message
  passing.
- **Ablation 2** replaces CodeBERT's 768-d vectors with a static `(N, N)`
  one-hot identity matrix - each node gets a unique but entirely
  non-semantic feature. The R-GCN can still propagate _structural_
  information (which nodes are connected to which), it just has no
  information about what any node's code actually does. Isolates the
  value of transformer-based semantics versus pure graph topology.
- **Ablation 3** is the Full Model's own architecture, left at its random
  initialization - `ModelTrainer` is never called on it. Isolates what
  training itself contributes, independent of any architecture choice.
  (This is the same untrained-baseline idea Phase 9's
  `evaluator.build_untrained_evaluator()` uses, folded into the same
  comparison table as the other two architecture ablations.)

Ablation runs are **never** saved to `data/checkpoints/` - that directory
holds Phase 8's canonical trained checkpoint, and overwriting it with a
throwaway ablation run's weights would break Phase 9's
`build_trained_evaluator()`. `run_ablations.py` never calls
`ModelTrainer.save()`.

### Running it

```bash
python -m src.experiments.run_ablations                    # offline, HashEmbedder, 50 epochs/config
python -m src.experiments.run_ablations --real-embedder     # live CodeBERT (needs huggingface.co access)
python -m src.experiments.run_ablations --epochs 100 --seed 3
```

Offline by default (`HashEmbedder`, not the real `CodeBERTEmbedder`), per
the same network-aware-modularity principle Phase 9 established - pass
`--real-embedder` when network/HuggingFace access is available.

### Benchmark results (real CodeBERT, 100 epochs, seed=42) - the one that matters

```
========================================================================================
Phase 10 Ablation Benchmark  (test set: 5 queries, dot-product scoring)
========================================================================================
Model                                P@1     P@3     P@5     R@1     R@3     R@5     MRR
----------------------------------------------------------------------------------------
Full Model (CodeBERT + R-GCN)      0.600   0.467   0.320   0.267   0.700   0.900   0.707
Ablation 1: Homogeneous GCN        0.200   0.267   0.280   0.067   0.333   0.833   0.440
Ablation 2: One-Hot Features       0.400   0.333   0.280   0.167   0.433   0.700   0.569
Ablation 3: Untrained Baseline     0.200   0.267   0.320   0.067   0.567   0.900   0.517
----------------------------------------------------------------------------------------
Delta: 'Full Model (CodeBERT + R-GCN)' vs 'Ablation 3: Untrained Baseline':
  P@1  +0.400  (+200.0%)
  P@3  +0.200  (+75.0%)
  P@5  +0.000  (+0.0%)
  R@1  +0.200  (+300.0%)
  R@3  +0.133  (+23.5%)
  R@5  +0.000  (+0.0%)
  MRR  +0.190  (+36.8%)
========================================================================================
```

Reproduce with: `python -m src.experiments.run_ablations --real-embedder --epochs 100` (needs `huggingface.co` access).

### Ablation insights

**The Full Model now clearly wins, and the win is concentrated exactly
where it should be.** P@1 = 0.600 means the single top-ranked prediction
was correct on 3 of the 5 held-out queries - the untrained baseline only
got 1 of 5 right at rank 1 (P@1 = 0.200). MRR (0.707 vs. 0.517, +36.8%) is
the cleanest single summary of this: on average, the correct node shows up
noticeably earlier in the Full Model's ranking than in any ablated variant.
This is the qualitative difference from the earlier offline (`HashEmbedder`)
run, where training made things _worse_ than random init - see "Why the
offline run looked broken" below for why that happened and why it's not a
contradiction of this result.

**Ablation 1 (Homogeneous GCN) is the biggest loser - worse than doing no
training at all** (MRR 0.440 vs. the untrained baseline's 0.517). Collapsing
`contains`/`calls`/`imports`/`inherits` into one shared weight doesn't just
underperform the Full Model, it makes training actively counterproductive.
A plausible read: relation-specific weights give the R-GCN useful capacity
to keep different edge semantics separate; without that structure, training
on a tiny dataset likely overfits in a way that doesn't transfer, leaving it
worse off than never training at all. This is exactly the kind of finding a
one-factor-at-a-time ablation is supposed to surface.

**Ablation 2 (One-Hot Features) lands in the middle** (MRR 0.569) - better
than untrained, better than the homogeneous variant, but well behind the
Full Model. The heterogeneous R-GCN structure alone, even with zero code
semantics, captures _some_ transferable signal; CodeBERT's actual content
understanding is what pushes P@1 from 0.400 to 0.600.

**Caveat: P@5 and R@5 barely move across all four models** (0.28-0.32 and
0.70-0.90) - a ceiling effect from `sample_repo`'s tiny size: with only 8
nodes total, "top 5" is more than half the graph, so almost any model finds
the right node somewhere in there. **MRR and P@1/R@1 are the metrics
actually discriminating between these models**; P@5/R@5 should not be read
as "all models are basically equivalent."

**Caveat: this is one run on 5 test queries** - each query flipping right/
wrong moves P@1 by a full 0.2 increment, so treat the exact numbers as
illustrative of a real pattern rather than a statistically tight result.
The pattern itself (Full Model clearly best, Homogeneous GCN clearly worst,
One-Hot in between) is sensible and consistent with what each ablation is
designed to isolate, but running additional seeds would be needed to claim
it's not run-to-run noise.

#### Why the offline (HashEmbedder) run looked broken

An earlier offline run using `HashEmbedder` (no network access) showed the
**opposite** pattern - the Full Model _lost_ to the untrained baseline. That
run is kept below because the reason it looked broken is itself
instructive, not because its numbers say anything about architecture
quality:

```
Model                                P@1     P@3     P@5     R@1     R@3     R@5     MRR
----------------------------------------------------------------------------------------
Full Model (CodeBERT + R-GCN)      0.200   0.133   0.200   0.100   0.167   0.633   0.433
Ablation 1: Homogeneous GCN        0.200   0.133   0.280   0.067   0.167   0.833   0.440
Ablation 2: One-Hot Features       0.000   0.200   0.160   0.000   0.233   0.300   0.295
Ablation 3: Untrained Baseline     0.600   0.200   0.240   0.267   0.267   0.633   0.679
```

A loss check during that run confirmed training itself worked exactly as
intended - every trainable config's loss dropped sharply over 50 epochs
(Full Model 4.66 → 0.25; Ablation 1 5.43 → 0.73; Ablation 2 6.13 → **0.00**,
i.e. complete memorization). The mechanism was never broken. The problem is
that `HashEmbedder` maps each text to an _independent_ pseudo-random
direction seeded from its hash - it has zero notion that "Fix the password
verification bug" (a training intent) and "Add password strength
validation" (a test intent) are about the same code. Driving training loss
to near-zero on the 13 train pairs was literally fitting 13 unrelated
random directions, which had no reason to transfer to 5 _other_ unrelated
random directions at test time, and every reason to actively hurt it
(classic overfitting-to-noise). The untrained baseline "won" only because
it never overfit to noise it never saw. In short: the offline run measured
"does the training loop converge and can it be made to overfit" (yes,
clearly) - only the real-CodeBERT run above measures "does the architecture
actually generalize," because only real CodeBERT gives semantically similar
intents nearby vectors _before_ training even starts.

### Testing

```bash
pytest                    # fast unit tests only (dataset split, ablation config construction, table formatting)
pytest -m experiments      # + full ablation suite end-to-end against the real sample_repo graph (HashEmbedder, no download)
pytest -m model            # + live CodeBERT path
```

## Phase 11: Real Codebase Validation

Everything through Phase 10 was proven on `sample_repo` - 8 hand-written
nodes across 2 flat files, with zero `inherits` edges and no nested
classes. Phase 11 asks: does any of it still hold, mechanically or in
terms of measured generalization, on a real, larger, real-world Python
codebase? Short answer: mechanically, yes, after two real parser bugs
sample_repo could never have surfaced; on generalization, the results are
genuinely inconclusive at this scale, and the honest reasons why are
below.

### Repo chosen: `jd/tenacity`

[`jd/tenacity`](https://github.com/jd/tenacity), pinned to commit
`3e58094d3bc414975aad9eadf343a32bdb3b89b3` (`main`, 2026-09-01), vendored
under `real_repo/source/tenacity/` (Apache-2.0 licensed). A small,
actively-maintained, single-purpose retry library - readable, idiomatic,
no C extensions, minimal dependencies. Only the library package itself
(`tenacity/tenacity/`, 12 files, 2445 LOC) is ingested - not
`tenacity/tests/` (deliberately excluded: `tests/test_tenacity.py` alone is
2410 lines, and including it would make the graph mostly one giant test
module rather than the balanced, multi-file relational structure this
phase exists to stress-test). It was picked specifically because it has
real class inheritance (`sample_repo` has none), an `asyncio/` subpackage
with its own `__init__.py` (a real test of the module-ID collision fix
below), and `@typing.overload`-stubbed functions (an unplanned second
parser gap, found only once real code was actually run through it).

### Parser surgery: two real bugs, both found by actually running this

**Bug 1 (anticipated in the Phase 11 inspection): node IDs weren't unique
across a real project.** `module_id` was `f"module:{basename}"` - two
files both named `__init__.py` (tenacity has exactly this: the top-level
package and its `asyncio/` subpackage) collided outright. `function_id`/
`class_id` were qualified by module only, not by enclosing class - two
classes in the same file both defining `__init__` (extremely common)
collided too. Confirmed directly: `node_embedder.py`'s duplicate-ID check
would have hard-crashed the first time Phase 4 ran against this repo.
**Fix:** module IDs are now the file's full path relative to the repo
root; class/function IDs are qualified by their entire enclosing scope
chain, not just the module. `sample_repo`'s existing IDs are provably
unaffected - `parse_file()` without `repo_root` reproduces the exact old
basename-only behavior (see `test_without_repo_root_matches_old_basename_only_behavior`),
and `sample_repo`'s committed `data/graphs/*.json` is never regenerated by
the new parser, only read.

**Bug 2 (found only by running the fixed parser against real code):**
`@typing.overload`-stubbed functions - multiple `def f(...): ...` type
signatures for the same function name, in the exact same scope, followed
by the real implementation - are a second, genuine same-scope name
collision that path+scope qualification alone cannot resolve, because they
really are the same name in the same scope. Found directly in
`tenacity/__init__.py`'s `retry`, `_AsyncRetryDecorator.__call__`, and
`_RetryDecorated.__get__`. **Fix:** a per-file `seen_ids` counter appends
`#2`, `#3`, ... to every occurrence after the first, logged at INFO level
(not a warning - this is legal, common code, not an error). The first
occurrence's ID is untouched, so this never affects a file with no
repeated names.

Both fixes have focused regression tests in `tests/test_ast_parser.py`
using small inline snippets (duplicate basenames across directories, same
method name in different classes, nested classes/functions,
`@typing.overload` stubs) - not the full vendored repo, so they run
instantly and pin down the exact bug independent of tenacity's specific
code.

A third, minor fix: a file with a `SyntaxError` used to return
`{"nodes": [], "edges": []}` silently - now it's logged at WARNING level
with the filename, so a skipped file is visible rather than a silent
node-count discrepancy.

### Pipeline adjustments

- `run_ablation_suite()` now forwards `graph_dir`/`embedding_dir` to
  `build_all_ablation_configs()` - previously hardcoded to sample_repo's
  defaults internally.
- `generate_simulated_pairs()` gained an optional `max_positives` cap.
  sample_repo's files have at most 4 nodes; tenacity's `__init__.py` alone
  has 77. Without a cap, a training pair's positive set could be a random
  subset of dozens of nodes - not a plausible "one task touches a handful
  of things" shape. `max_positives=None` (the default) preserves
  sample_repo's exact existing behavior; Phase 11 training uses
  `max_positives=6`.

### Ingestion results

```
Nodes: 354   (12 module, 182 function, 56 class, 104 external)
Edges: 838   (imports: 143, contains: 238, calls: 407, inherits: 50)
```

354 nodes is toward the upper end of the planned 50-400 range but well
within it. Notably: **50 `inherits` edges**, vs. sample_repo's **zero** -
this is the first real test of whether modeling relation types separately
(the R-GCN's whole premise vs. a homogeneous GCN) has anything to bite on
structurally.

### Held-out intent dataset

`src/real_repo/intent_dataset.py`: **32 hand-written pairs** against
tenacity's real node IDs (within the 25-40 target), covering all 12 source
files, with **4 deliberately cross-module pairs** (e.g. "Implement
exponential backoff that gives up after a fixed number of attempts" →
`wait.wait_exponential` + `stop.stop_after_attempt` - a combination
`generate_simulated_pairs()` can never produce, since it only ever groups
positives from one file). Same deterministic 70/30 split as Phase 10's
`intent_dataset.split_dataset()` (reused unchanged - it's dataset-agnostic):
**22 train / 10 test**.

### Why two sample_repo rows in the comparison below

Phase 10's headline number (Full Model MRR 0.707 vs. 0.517 untrained, real
CodeBERT) was produced in an environment with `huggingface.co` access.
**This sandbox does not have that access** - confirmed directly:
`curl -I https://huggingface.co` returns HTTP 403 `host_not_allowed` here.
That means this report cannot regenerate that number, and it would be
actively misleading to compare an offline-HashEmbedder tenacity run
against an online-CodeBERT sample_repo number - the difference could come
from "different repo" or "different embedder," with no way to tell which.
So the table below shows Phase 10's real-CodeBERT number as a **quoted
reference only**, and runs _both_ repos through the exact same offline
`HashEmbedder` path for the actual apples-to-apples comparison.

### Comparative benchmark

```
Reference only (NOT reproduced in this sandbox - no huggingface.co access):
  sample_repo, real CodeBERT: Full Model MRR=0.707 vs. Untrained MRR=0.517  (P@1 0.600 vs. 0.200)
```

**sample_repo (8 nodes), offline HashEmbedder, 5 test queries:**

| Model                          | P@1   | P@3   | P@5   | R@1   | R@3   | R@5   | MRR       |
| ------------------------------ | ----- | ----- | ----- | ----- | ----- | ----- | --------- |
| Full Model                     | 0.200 | 0.133 | 0.200 | 0.100 | 0.167 | 0.633 | 0.433     |
| Ablation 1: Homogeneous GCN    | 0.200 | 0.133 | 0.280 | 0.067 | 0.167 | 0.833 | 0.440     |
| Ablation 2: One-Hot Features   | 0.000 | 0.200 | 0.160 | 0.000 | 0.233 | 0.300 | 0.295     |
| Ablation 3: Untrained Baseline | 0.600 | 0.200 | 0.240 | 0.267 | 0.267 | 0.633 | **0.679** |

**tenacity (354 nodes), offline HashEmbedder, 10 test queries:**

| Model                          | P@1   | P@3   | P@5   | R@1   | R@3   | R@5   | MRR       |
| ------------------------------ | ----- | ----- | ----- | ----- | ----- | ----- | --------- |
| Full Model                     | 0.000 | 0.033 | 0.020 | 0.000 | 0.050 | 0.050 | **0.079** |
| Ablation 1: Homogeneous GCN    | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.040     |
| Ablation 2: One-Hot Features   | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.041     |
| Ablation 3: Untrained Baseline | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.011     |

Full test suite (`pytest -m "not model"`): **142 collected, 136 passed, 6
deselected** (real-CodeBERT tests, network-gated). `sample_repo`'s
`data/graphs/`, `data/embeddings/`, `data/gnn_embeddings/`,
`data/checkpoints/` are byte-identical (checksum-verified) to their
pre-Phase-11 state.

### Generalization assessment

**Directionally opposite results, offline, on the two repos - and the
honest reading is "inconclusive," not "tenacity confirms Phase 10."**

1. **On sample_repo with the offline embedder, training _hurts_** (MRR
   0.433 vs. 0.679 untrained, matching the Phase 9 finding exactly) - this
   is the same intent-blind-training collapse documented in Phase 9's
   analysis, not a new result. It only turns into a _win_ with real
   CodeBERT (the quoted 0.707 vs. 0.517), which this sandbox can't verify.
2. **On tenacity with the same offline embedder, training _helps_** (MRR
   0.079 vs. 0.011 untrained, +593.8%). This is the opposite direction
   from sample_repo's offline result - if the offline embedder is equally
   content-blind on both repos, why would training help on one and hurt on
   the other? The most likely explanation isn't "tenacity's relational
   structure lets the R-GCN generalize better" - it's **sample size and
   scale of the absolute numbers**. With 10 test queries and an untrained
   baseline MRR of 0.011 (effectively "almost never ranks anything right"),
   a single query flipping from a rank-far hit to a rank-3 hit moves MRR by
   0.03-0.1 - the entire "+593.8%" could be 1-2 queries' worth of noise,
   not a systematic effect. The percentage figure is also computed against
   a near-zero denominator, which mechanically inflates any real
   difference into a large-looking percentage.
3. **Ceiling/floor effects from scale, not architecture, likely dominate
   both tables.** sample_repo's absolute metrics (up to 0.679 MRR) and
   tenacity's (capped at 0.079) aren't comparable on their face: hitting
   the _exact_ correct node(s) among 8 candidates is vastly easier than
   among 354, independent of anything the model learned. Precision@1
   is 0.000 for every tenacity configuration, including the "trained" Full
   Model - at this node count, getting the single top-ranked node exactly
   right, from a content-blind signal, essentially never happens; only the
   coarser Recall@3/MRR show any separation at all.
4. **Does the Homogeneous-GCN ablation's sample_repo underperformance hold
   up now that there's real relational diversity (50 real `inherits`
   edges) for it to matter?** No signal either way at this sample size -
   Homogeneous GCN (0.040 MRR) and One-Hot Features (0.041 MRR) are
   statistically indistinguishable from each other and from the untrained
   baseline (0.011) given only 10 test queries; the real Full Model's 0.079
   is the only value that stands out at all, and per point 2 above, that
   itself isn't safely distinguishable from noise without more queries or
   multiple seeds.
5. **What Phase 11 does settle, unambiguously:** the _mechanical_ pipeline
   - parsing, graph construction, CodeBERT-shaped embedding generation,
     the R-GCN forward pass, the contrastive training loop, and the
     evaluation harness - all run correctly end-to-end on a real, 354-node,
     real-world codebase with genuine relational diversity, after fixing two
     real parser bugs sample_repo could never have exposed. What it does
     **not** settle is whether the architecture's Phase 10 generalization
     win holds at real-repo scale - that needs the real CodeBERT embedder
     (unavailable in this sandbox) and, per point 2, meaningfully more than
     10 held-out queries before a trained-vs-untrained delta here means
     anything beyond noise.

### What Phase 12 would need

- **Re-run this exact pipeline with real CodeBERT** (`use_real_embedder=True`
  in `run_full_pipeline()` / `report.py` - the code path already exists,
  it just needs `huggingface.co` access this sandbox doesn't have) - this
  is the single highest-value next step; everything above is gated on it.
- **More held-out queries, and multiple training/eval seeds** - 10 test
  queries is nowhere near enough to distinguish a real effect from noise
  at tenacity's near-zero absolute metric scale; 3-5x more queries and
  reporting a mean ± spread across seeds would let point 2 above actually
  be answered instead of flagged as inconclusive.
- **Real training data from commit history** (mentioned in the original
  Phase 11 brief) would also address the deeper issue underlying point 1
  above: `generate_simulated_pairs()`'s per-file grouping is a proxy, not
  a real record of what changes together.
- A visual highlighting layer (also mentioned in the brief) is unblocked
  by any of the above and could be built independently once there's a
  model worth visualizing predictions from.

## Phase 12: Git Commit Mining & Interactive Cartography

Phase 12 adds repository-evolution supervision and interactive blast-radius visualization.

### Commit / release-note mining

The miner first checks whether the target repository contains `.git`. When Git metadata is available, it parses commit messages and zero-context diffs, maps changed file/line ranges to current graph nodes using `nodes.json`, and filters trivial (0-node) and oversized (>10-node) changes. When the vendored Tenacity source has no `.git` metadata, the miner deterministically falls back to `releasenotes/notes/*.yaml` and maps release-note intent text to relevant current function/class nodes using lexical identifier/module matching.

The resulting dataset uses the same `(intent_text, positive_node_ids)` contract already consumed by `ModelTrainer`. Pairs are sorted deterministically and split into train/test subsets without global random state.

### Interactive blast-radius cartography

The Phase 12 cartographer renders the existing multi-relational graph as standalone interactive HTML using PyVis. Nodes are grouped visually by module and prediction scores are rendered as a white/yellow/orange/red relevance heatmap. Hovering a node exposes its type, file, line, rank and score. The generated HTML is stored under `data/real_repo/` and does not overwrite Phase 1-11 graph/embedding artifacts.

### End-to-end flow

Repository history/release notes -> mined intent/node pairs -> existing R-GCN + intent projection trainer -> natural-language intent -> ranked node scores -> interactive blast-radius HTML map.

## Phase 13: Mined-Data Training & Real-Embedder Revalidation

Phase 13 closes the two gaps Phase 11 and Phase 12 left open: the 16
mined pairs Phase 12's miner produced sat unused, and Phase 11's
single-seed, 10-query tenacity result couldn't distinguish a real training
effect from noise.

### Miner expansion: two real bugs found, not one anticipated change

The brief asked to loosen `max_nodes` to get more pairs. That wasn't the
actual bottleneck - testing it directly (both `max_nodes=10` and `=25`
against the vendored release notes) produced the exact same 16 pairs
either way. The real cause: `_extract_release_note_text()` only ever read
a note's `features:` YAML section. Of tenacity's 57 release notes, **41**
have no `features:` key at all - they're `fixes:`, `upgrade:`, or `other:`
sections, silently treated as empty text and dropped before node-matching
ever ran.

A second, independent bug in the same function: it `break`-ed out of the
whole file the moment it saw any top-level key it didn't recognize -
meaning even a file with *both* `features:` and a later `fixes:` section
could only ever have the first one read. Fixed by toggling collection
on/off per section instead of aborting the scan.

**Fix:** `RELEASE_NOTE_SECTIONS = ("features:", "fixes:", "upgrade:",
"other:")` - `prelude:`, `deprecations:`, and `issues:` are deliberately
excluded (prelude is often marketing copy with no code-identifier content;
deprecations/issues describe removed or known-broken behavior, a worse
match to "an intent that touches these nodes" than a fix or a feature).
**Result: 16 -> 51 pairs**, comfortably past the 25-pair target. Split
70/30 (`deterministic_split(test_fraction=0.3)`): **36 train / 15 test**,
persisted to `data/real_repo/mined_pairs.json`.

Both bugs have direct regression tests in `tests/test_commit_miner.py`
(`test_extract_release_note_text_reads_fixes_section`,
`test_extract_release_note_text_recognized_section_after_unrecognized_one`,
and siblings) using small inline YAML snippets, not the full release-note
corpus.

### Mined-data training (`src/real_repo/mined_training.py`)

Trains the Full Model architecture fresh on the 36 mined training pairs,
saving to **`data/real_repo/checkpoints_mined/`** - never
`data/real_repo/checkpoints/` or `data/checkpoints/` (verified by a direct
test, not just documented: `test_mined_checkpoint_dir_is_isolated_...`).
Separately trains an identically-configured fresh model on
`generate_simulated_pairs()`'s per-file pairs, and evaluates **both** on
the *same* 15 held-out mined-test pairs - isolating the training-data
variable from the evaluation-set variable, which is what actually lets
"does mined data outperform simulated grouping" be answered rather than
just gestured at.

### Multi-seed revalidation (`src/real_repo/report.run_multi_seed_tenacity`)

Re-runs Phase 11's ablation suite across 3 seeds (42, 123, 999),
aggregating mean ± stdev per metric per config - directly answering Phase
11's own open question about whether its single-run tenacity result
(Full Model MRR 0.079 vs. 0.011 untrained, "+593.8%") was noise.

### Real-embedder support

`report._make_intent_encoder(use_real_embedder)` and
`mined_training.run_mined_vs_simulated_comparison(intent_encoder=...)`
both accept a real, CodeBERT-backed `IntentEncoder()` - the code path is
identical to the offline one, just without injecting `HashEmbedder()`.
This sandbox still has no `huggingface.co` access (`curl -I
https://huggingface.co` -> `403 host_not_allowed`, unchanged since
Phase 9), so every number below is offline. Exact commands to produce the
real-CodeBERT numbers elsewhere:

```bash
python3 -c "
from src.real_repo.report import run_multi_seed_tenacity, format_multi_seed_table
aggregated, n = run_multi_seed_tenacity(seeds=(42,123,999), epochs=50, use_real_embedder=True)
print(format_multi_seed_table(aggregated, n))
"

python3 -c "
from src.real_repo.report import print_mined_vs_simulated_report
print_mined_vs_simulated_report(epochs=30, seed=42, use_real_embedder=True)
"
```

### Comparative benchmark (4 configurations)

| Configuration | Embedder | Full Model MRR | Untrained MRR |
|---|---|---|---|
| 1. sample_repo (Phase 10, quoted) | real CodeBERT | 0.707 | 0.517 |
| 2. tenacity offline (Phase 11, single seed) | HashEmbedder | 0.079 | 0.011 |
| 3. tenacity, multi-seed (Phase 13, mean±stdev, n=3) | HashEmbedder | 0.071±0.011 | 0.007±0.004 |
| 4. tenacity, mined vs. simulated training data (Phase 13) | HashEmbedder | mined: 0.351 / simulated: 0.052 | 0.146 |

Full multi-seed detail (row 3), all 4 configs from `src.experiments.ablations`:

```
(seeds=[42, 123, 999], 10 test queries per run)
Config                                 P@1     P@3     P@5     R@1     R@3     R@5     MRR
Full Model (CodeBERT + R-GCN)        0.000±0  0.022±.019 0.013±.012 0.000±0 0.033±.029 0.033±.029 0.071±.011
Ablation 1: Homogeneous GCN          0.000±0  0.000±0    0.013±.012 0.000±0 0.000±0    0.050±.050 0.050±.011
Ablation 2: One-Hot Features         0.000±0  0.011±.019 0.007±.012 0.000±0 0.017±.029 0.017±.029 0.050±.016
Ablation 3: Untrained Baseline       0.000±0  0.000±0    0.000±0    0.000±0 0.000±0    0.000±0    0.007±.004
```

Row 4 detail (mined vs. simulated, evaluated on the same 15 mined-test pairs):

```
Training data            P@1     P@3     P@5     R@1     R@3     R@5     MRR
Mined                   0.267   0.178   0.147   0.027   0.053   0.073   0.351
Simulated               0.000   0.022   0.040   0.000   0.007   0.021   0.052
Untrained               0.067   0.067   0.040   0.007   0.020   0.020   0.146
```

Full test suite: **164 collected, 158 passed, 1 skipped** (`pyvis` not
installed in this sandbox - Phase 12's own visualization tests, unrelated
to Phase 13), **6 deselected** (real-CodeBERT, network-gated).
`sample_repo`'s and Phase 11's `tenacity` artifacts are checksum-identical
to their pre-Phase-13 state (`data/graphs/`, `data/checkpoints/`,
`data/real_repo/{graphs,embeddings,gnn_embeddings}/` all unchanged).

### Generalization analysis: does mined data outperform simulated grouping? Yes, decisively.

**This is the clearest positive result in the project so far, and it holds
even offline.** Training on 36 real, mined (intent, positive_ids) pairs
and evaluating on 15 held-out mined pairs gives MRR 0.351 - not just
better than simulated-trained (0.052), but **better than not training at
all** (untrained baseline: 0.146). Meanwhile training on simulated
per-file pairs makes the model *worse* than untrained on this same test
set. Row 4's ranking - mined > untrained > simulated - is a clean,
unambiguous ordering, not a noisy one.

The likely mechanism, worth stating plainly rather than just celebrating
the number: a mined pair's positive set reflects nodes that *actually
changed together* in a real release - a genuine (if noisy) co-change
signal a model can learn structure from, independent of whether the
*intent text itself* carries real semantic content (it doesn't, here -
HashEmbedder is content-sensitive but non-semantic). A simulated pair's
positive set is an arbitrary random subset of one file's nodes - there is
no real relationship being taught, so training against it can only ever
learn noise, and given enough gradient steps, noise that actively
conflicts with what the untrained initialization happened to get right by
chance. This reframes Phase 11's finding ("training hurts on sample_repo,
offline") less as "training doesn't work at real-repo scale" and more
specifically as **"training on simulated per-file grouping doesn't work"**
- a claim about the training *data*, confirmed directly, not about the
architecture.

### Does real CodeBERT resolve Phase 11's inconclusive result? Not settled - still gated on network access.

Row 3's multi-seed result **does** resolve part of Phase 11's open
question: the single-seed "+593.8%" was indeed mostly noise. Full Model
(0.071±0.011) is no longer dramatically separated from Ablation 1/2
(0.050±0.011 / 0.050±0.016) - all three sit within roughly one stdev of
each other, while only the untrained baseline (0.007±0.004) is clearly
separated from all three trained configs. Read plainly: **at this
sample size, offline, there's a real "training beats no training" signal,
but no reliable signal that the Full Model's relational architecture
specifically beats the simpler ablations** - three seeds is enough to
show the single-seed comparison was overconfident, but not enough to
confidently rank Full Model against Homogeneous GCN / One-Hot Features.

Whether real CodeBERT changes this - as it did for sample_repo (Phase 10's
0.707 vs. 0.517, a much larger and more separated gap than anything
offline here) - remains exactly as open as it was at the end of Phase 11.
The repro commands above are the way to find out.

### What Phase 14 would need

- **Run the two repro commands above with real `huggingface.co` access** -
  this is still the single highest-value next step, now for two
  experiments (multi-seed ablations, mined-vs-simulated) instead of one.
- **More mined pairs, if real CodeBERT reveals the 15-query mined-test
  set is still a limiting factor** - 51 total pairs (36/15 split) is far
  better than 16, but `git log`-based mining (available if a future target
  repo is cloned with `.git` intact, rather than vendored via tarball as
  tenacity was here) would likely yield substantially more than
  release-note mining alone.
- **A combined mined+simulated training run** - untested here - to see
  whether simulated pairs add anything once real mined supervision is
  already present, rather than only comparing them head-to-head.

## Phase 14: DAG-Orchestrated Pipeline

Phases 1-13 required composing several separate entry points by hand
across `main.py`, `src/embeddings/`, `src/gnn/`, `src/real_repo/`,
`src/experiments/`, and `src/visualization/`. Phase 14 formalizes that
into a single dependency-tracked, cacheable pipeline - **pure
orchestration**: every node below is a thin wrapper around an existing,
unmodified Phase 1-13 function; no parsing/embedding/GNN/training/mining/
visualization logic was rewritten.

**A note on how this phase was verified, stated plainly:** the sandbox
this phase was built in has no network access and doesn't have `torch`,
`transformers`, `pyvis`, or `pytest` installed, so the orchestrator's own
logic (below) was exercised directly with small stdlib-only smoke tests,
but the actual end-to-end pipeline run against `tenacity` and the full
`pytest tests/` regression guard (Section 5.3's requirement) have **not**
been executed here. Both need to be run locally - see "Verification
commands" at the end of this section for exactly what to run and what to
check.

### Inspection findings: the real dependency graph isn't the linear chain it looks like

Every stage turned out to be a plain, importable Python function - nothing
needed a `subprocess` call:

| Stage | Real entry point | Callable form |
|---|---|---|
| Ingest | `src.real_repo.pipeline.ingest(source_dir, data_root)` | function, no CLI |
| Embed | `src.real_repo.pipeline.embed(data_root, repo_root, embedder)` | function, no CLI |
| GNN | `src.real_repo.pipeline.run_gnn(data_root)` → `src.gnn.node_encoder.run(...)` | function; `node_encoder.py` also has a `__main__`, hardcoded to `sample_repo` defaults |
| Mine | `src.real_repo.mined_training.build_mined_dataset(source_dir, data_root, max_nodes, test_fraction, persist)` | function, **no CLI anywhere** |
| Train | composed directly from `RGCNModel` / `IntentProjectionHead` / `ModelTrainer` (see "One deliberate deviation" below) | function, no CLI |
| Evaluate | `src.real_repo.mined_training.run_mined_vs_simulated_comparison(...)` | function, no CLI |
| Visualize | `src.real_repo.cartography_pipeline.run_cartography(...)` | function, has a `__main__` |
| Ablate | `src.experiments.run_ablations.run_ablation_suite(...)` | function, has a `__main__` (`run_ablations.py`) |

The important finding from actually reading the code rather than assuming
the "Ingest → Embed → GNN → Mine → Train → Evaluate → Visualize" prose
order: **`gnn_embeddings.npy` (Phase 6's output) is a dead end.**
`ModelTrainer` - used by Train, Evaluate, and Ablate - runs a **live**
R-GCN forward pass over Phase 4's raw `embeddings.npy` every training
step; it never reads `gnn_embeddings.npy` (this is already documented
under "Training the model (Phase 8)" above: "That file is a detached,
inference-time snapshot... training against it would be a dead end").
The only thing that ever reads `data/*/gnn_embeddings/` is the standalone
`src.intent.intent_predictor` CLI. So the real graph is:

```
ingest ──> embed ──┬──> gnn         (LEAF - only intent_predictor.py reads it;
                    │                 NOT an input to mine/train/evaluate/visualize)
                    │
                    └──> mine ──> train ──┬──> evaluate   (opaque)
                                          └──> visualize  (opaque)

ablate: opaque, depends only on embed - builds its own fresh models,
never touches mine/train's outputs.
```

Two non-determinism facts worth stating rather than quietly working
around: (1) model **weight initialization is unseeded everywhere** in
this codebase except inside `src.experiments.ablations`'s config
builders - every other `seed=` you'll see (`ModelTrainer`,
`real_repo.pipeline.train()`, `mined_training.train_on_pairs()`) only
seeds negative sampling. A config-fingerprint match on `seed` means "the
same negative-sampling schedule was requested," not "the same checkpoint
will come out." (2) the GNN stage exposes **no seed parameter at any
level** of its call chain - it's fundamentally non-reproducible, so its
node is cached by file freshness alone, with no fingerprint dimension at
all.

**Parameterization uniformity:** `real_repo.pipeline`'s four functions
already thread `source_dir`/`data_root` consistently enough to point them
at `sample_repo`/`data` just as well as tenacity/`data/real_repo` - no
hardcoding to work around there. Mine/Train/Evaluate/Visualize are
tenacity-specific only by *convention* (git history / release notes only
exist there); pointed at `sample_repo` they simply mine zero pairs and
raise a clear `ValueError` if actually run, rather than silently doing
the wrong thing.

### DAG Orchestrator (`src/pipeline/orchestrator.py`)

A generic, ~250-line engine with zero project-specific logic and zero
third-party dependencies (pure stdlib - `graphlib.TopologicalSorter` for
ordering/cycle detection, `hashlib`/`json` for fingerprinting):

- **`Node`** - name, `depends_on`, `inputs`/`outputs` (real file paths),
  a `run_fn(config)` that does the actual work, a `config_fn()` that
  returns this run's fingerprint-relevant parameters, an `opaque` flag,
  and a `reproducible` flag.
- **Config fingerprinting** - `outputs[0]` (the "primary" output) gets a
  `<path>.meta.json` sidecar recording its config dict and a SHA-256
  fingerprint of it.
- **Caching (`should_skip()`)** - a node is skipped only if its outputs
  all exist, are at least as new as its inputs, **and** its recorded
  fingerprint matches the config being requested this run. A fingerprint
  mismatch forces a re-run even when the file itself is technically
  fresh. `reproducible=False` (GNN only) skips the fingerprint half of
  this check entirely, since there's nothing meaningful to fingerprint.
- **Execution (`run_pipeline()`)** - topologically sorts the node set,
  optionally truncates to one target stage's dependency prefix, and runs
  whatever wasn't skipped, writing each run node's `.meta.json` sidecar
  afterward.
- **Ablate/Evaluate/Visualize are "opaque"** - each internally performs
  its own complete sweep (mine+train+predict+render, or
  mine+train+evaluate×3, or train×4-configs) in one call into unmodified
  Phase 10/12/13 code. Decomposing them into independently-cacheable
  sub-nodes would mean rewriting that code, which Phase 14's scope
  forbids. Each opaque node is still cached as a single unit exactly like
  any other node - "opaque" only describes what happens *inside* it once
  it actually runs: nothing sub-cached, always the full sweep.

### Node wiring (`src/pipeline/nodes.py`)

`PipelineConfig` + `resolve_target()` turn a `--target` string into
concrete `source_dir`/`mining_source_dir`/`data_root` paths (presets for
`sample_repo` and `real_repo/source/tenacity`; anything else requires an
explicit `--data-root`). `build_nodes(cfg)` wires the 8 stages above
against real Phase 1-13 functions.

**One deliberate deviation, called out explicitly per your instructions:**
the Train node does **not** call `mined_training.train_on_pairs()` as-is
- that wrapper doesn't forward a learning rate to `ModelTrainer`, and
your CLI spec asks for `seed`/`epochs`/`lr` to all participate in the
fingerprint. Rather than editing `mined_training.py`, `TrainNode`
constructs `RGCNModel` / `IntentProjectionHead` / `ModelTrainer` directly
- the same three **public** classes `mined_training.py`'s own
`_fresh_model()` builds - so `lr` can be threaded through without
touching any Phase 13 file.

### Unified CLI (`main_pipeline.py`)

```bash
# entire pipeline, end-to-end, against the vendored tenacity repo
python main_pipeline.py --target real_repo/source/tenacity --all

# run up to (and including) one stage
python main_pipeline.py --target real_repo/source/tenacity --stage visualize

# bypass caching entirely
python main_pipeline.py --target real_repo/source/tenacity --all --force

# sample_repo has no git history or release notes to mine - ingest/embed/gnn/ablate only
python main_pipeline.py --target sample_repo --stage gnn

# hyperparameters that participate in the config fingerprint
python main_pipeline.py --target real_repo/source/tenacity --stage train --seed 7 --epochs 50 --lr 5e-4
```

Stages (`--stage {ingest,embed,gnn,mine,train,evaluate,visualize,ablate}`)
each pull in only their *real* dependency prefix - `--stage gnn` runs
`ingest → embed → gnn`, not the mine/train branch; `--stage ablate` runs
`ingest → embed → ablate`.

### Files created

- `src/pipeline/__init__.py`, `src/pipeline/orchestrator.py`,
  `src/pipeline/nodes.py`
- `main_pipeline.py`
- `tests/test_pipeline.py`

No existing Phase 1-13 file was modified.

### Verification results (real runs, not the sandbox)

Two real verification passes have now been run against the vendored
tenacity repo - one that caught Bugs 1 and 2 below, and a second
(post-patch) run that confirmed both fixes AND surfaced a third bug of
the same family that the first patch missed:

```
# Pass 1 (pre-patch): 30 pipeline tests passed; 185/196 full suite passed,
# 11 deselected, 0 skipped; cold --all run completed end to end; the
# delete-and-rerun and --stage train --seed 123 scenarios are what
# surfaced Bugs 1 and 2.

# Pass 2 (post-patch): 33 pipeline tests passed (30 + 3 new regression
# tests); 188/199 full suite passed, 11 deselected, 0 skipped; confirmed
# Bug 2 fixed (`--stage train --seed 123` no longer runs `ablate` at
# all); surfaced Bug 3 below.
```

**Bug 1 - `evaluate`'s internal side effect made `train` look stale.**
`mined_training.run_mined_vs_simulated_comparison()` (called by
`evaluate`) mines its own copy of the data internally via
`build_mined_dataset(..., persist=True)` - Phase 13's own default - which
rewrites `mined_pairs.json` to disk on every call, even though its
content never changes. That bumped the file's mtime to *after* `train`'s
already-current checkpoint, so the next `--all` run saw `train`'s input
as newer than its output and re-ran it "unnecessarily" - which then
correctly cascaded into re-running `evaluate` too, since `train`'s
checkpoint really had just changed. **Fix:** `nodes.py`'s `evaluate`
wrapper now snapshots `mined_pairs.json`'s mtime before calling
`run_mined_vs_simulated_comparison()` and restores it afterward
(`_preserve_mtime()`), neutralizing the side effect without touching
`mined_training.py` itself.

**Bug 2 - `--stage train` also ran `ablate`, a sibling that doesn't
depend on it.** `run_pipeline()`'s stage cutoff took a flat prefix of the
whole flattened topological order (`order[:cutoff+1]`) instead of the
target stage's actual transitive dependency closure. That's correct for
a linear chain, but `ablate` depends only on `embed` (not on `mine`/
`train`) and happened to sort earlier than `train` in the flattened list
- so the flat-prefix cutoff over-included it. **Fix:**
`orchestrator.py`'s `run_pipeline()` now computes `target_stage`'s real
dependency closure via a small graph walk (`_dependency_closure()`) and
filters the topological order down to that set, instead of slicing by
position. **Confirmed fixed** by the Pass 2 run: `--stage train --seed
123` no longer runs (or even lists) `ablate`.

**Bug 3 - `visualize` has the exact same side effect as Bug 1, missed in
the first patch.** `cartography_pipeline.run_cartography()` (called by
`visualize`) calls its OWN, separate mining wrapper -
`mine_training_data()`, Phase 12's version, distinct from Phase 13's
`mined_training.build_mined_dataset()` that `mine`/`train` use - which
has **no `persist` flag at all**: it unconditionally calls
`save_dataset()` and rewrites `mined_pairs.json` every time `visualize`
runs. Pass 2's own log is the evidence: in the first `--all` of that
session, `visualize` ran last (after `train`), silently rewriting
`mined_pairs.json`'s mtime past `train`'s freshly-written checkpoint;
on the very next run (`rm cartography_map.html; --all` again), `train`
saw its input as newer than its output and re-ran for no real reason,
cascading into `evaluate`/`visualize` again. **Fix:** the same
`_preserve_mtime()` wrapper Bug 1 introduced is now also applied to
`visualize`'s call.

All three fixes ship with regression tests in `tests/test_pipeline.py`:
`test_run_pipeline_stage_cutoff_excludes_sibling_branches` (Bug 2),
`test_preserve_mtime_restores_original_mtime_despite_a_rewrite` /
`test_preserve_mtime_is_a_noop_when_file_does_not_exist_yet` (the
`_preserve_mtime()` primitive itself), and
`test_build_nodes_wraps_both_evaluate_and_visualize_run_fns_with_preserve_mtime`
(Bug 3 specifically - asserts BOTH nodes' side effects are neutralized,
so a future node with the same pattern doesn't slip through unnoticed
again). **Bug 3's fix has not yet been confirmed against a real run** -
only against this sandbox's syntax/logic checks, for the same reason as
before: no `torch`/network access here. Re-running the Pass 2 sequence
below should now show `train`/`evaluate`/`visualize` staying `[skip]`d
indefinitely across repeated `--all` runs once nothing has actually
changed.

### Verification commands (for re-running after any future change)

```bash
pytest tests/test_pipeline.py -v
pytest tests/
python main_pipeline.py --target real_repo/source/tenacity --all
rm data/real_repo/cartography_map.html
python main_pipeline.py --target real_repo/source/tenacity --all
# run --all a THIRD time with nothing deleted and no flags changed -
# everything should now [skip], confirming Bug 3 is actually fixed
python main_pipeline.py --target real_repo/source/tenacity --all
python main_pipeline.py --target real_repo/source/tenacity --stage train --seed 123
```

## Phase 15: Web GUI for Training & Blast-Radius Prediction (complete)

Two goals drove this phase's scoping, both against real constraints found
while designing it:

1. **Training and inference are genuinely separate operations**, and the
   GUI should reflect that split rather than hide it. `RGCNModel`'s
   weight matrices are per-relation-type and fixed-shape (`768 -> hidden
   -> 128`), independent of how many nodes a graph has - so a checkpoint
   trained on one repo's graph can, architecturally, score a completely
   different repo's graph via `src.training.checkpoint.load_checkpoint()`
   (already exists, Phase 8). Training needs mined pairs, which needs
   `.git` history or release notes; scoring a new repo against an
   already-trained model needs neither. A "send a repo to train" screen
   and a "send a repo to analyze" screen are two different backend
   operations, not one screen with a training checkbox.
2. **Whatever embedder trained a checkpoint must be the same embedder
   used to score new repos with it** - `IntentProjectionHead`'s learned
   weights live in that specific encoder's vector space. Real CodeBERT,
   not `HashEmbedder`, for anything meant to generalize to unseen repos.

Phases, in dependency order:

| Sub-phase | Goal | Depends on | Status |
|---|---|---|---|
| 0 | Apply the Phase 14 patches above (now 3 bugs/fixes) | - | ✅ Complete, verified on real hardware |
| 1 | `predict_pretrained()`: ingest+embed+load_checkpoint+score+render on ANY repo, zero training | 0 | ✅ Complete, verified on real hardware |
| 2 | Model registry: list/register/get trained checkpoints + their metadata | 1 | ✅ Complete, verified on real hardware |
| 3 | FastAPI backend: `/api/train`, `/api/models`, `/api/analyze`, `/api/analyze/{id}/intent` (synchronous MVP) | 1, 2 | ✅ Complete, verified on real hardware |
| 4 | Minimal GUI: full Node.js frontend project (Vite+React+TS), train page + analyze page, client-side graph rendering from JSON (not Phase 12's pyvis HTML - see write-up) | 3 | ✅ Complete - verified end to end on real hardware, browser included (see write-up) |
| 5 | Background jobs + progress polling for `/api/train`; GitHub-URL clone as a zip-upload alternative; settable HF token | 3, 4 | ✅ Complete - see write-up for exactly what's verified vs. still needs a browser |
| 5, follow-up | `/api/analyze` onto the same job queue; clone moved into the job for both endpoints; per-batch embed progress | 5 | ✅ Complete - see "Sub-phase 5 follow-up" below |
| 6 | Real interactive graph frontend; re-submit an intent against an already-loaded graph without re-uploading | 4 ➡️ Future work - the underlying capabilities shipped early (client-side graph via `react-force-graph-2d`; re-scoring a loaded graph via `session_id` + `/intent`); not built: click-through node details, relation-type filtering, saved views |
| 7 (optional) | Multi-repo pretraining - current `ModelTrainer` only trains against one fixed graph per instance; broader generalization needs a real training-loop extension, not just wiring | 1 ➡️ Future work - not built; the known generalization limit it would address is listed under "Project completion status" |
| 8 (only if exposed beyond localhost) | Auth, upload limits, scratch-dir cleanup, checkpoint storage limits (zip-slip-safe extraction landed early, in Sub-phase 3 - every upload needed it, not just a future public deployment) | 3+ ➡️ Future work - not needed for the localhost use this version targets |

**Scope of the final version:** Sub-phases 0-5 plus the Sub-phase 5 follow-up
are implemented. Sub-phases 6-8 are deliberately left as documented future
work rather than half-built: 6 is incremental polish on a graph view that
already works, 7 needs a real training-loop extension (not just wiring), and
8 only matters if the app is exposed beyond localhost.

### Sub-phase 1 results (`src/pipeline/predict.py`)

`predict_pretrained(source_dir, data_root, checkpoint_dir, intent_text,
embedder)` composes entirely existing pieces - `real_repo.pipeline.
ingest()`/`embed()` (generic, no `.git` needed), a freshly-constructed
`RGCNModel`/`IntentProjectionHead` shell, `training.checkpoint.
load_checkpoint()` (Phase 8), and `cartography_pipeline.
predict_with_trained_trainer()` + `visualization.cartographer_ui.
render_cartography_map()` (both Phase 12) - via a small `InferenceBundle`
dataclass that duck-types the 4 attributes those functions need, without
constructing an unused `ModelTrainer`/optimizer. No Phase 1-13 file was
modified. `main_pipeline.py` gained a `--predict` mode (mutually
exclusive with `--all`/`--stage`) that does **not** participate in the
DAG/orchestrator - no caching, ad hoc by design, since scoring an
arbitrary uploaded repo isn't a cacheable pipeline stage the way
ingest/embed/train are.

**Verified on real hardware, not just in test:** `tests/test_predict.py`
builds a checkpoint shaped for tenacity's ~354-node graph, then scores
`sample_repo`'s 8-node graph with it, asserting the prediction count and
exact node-ID set match the *smaller* graph - proving the
inductive/shape-independence claim end to end rather than only in a
docstring (2/2 passed). A live CLI run went further: `--predict
--source-dir sample_repo --checkpoint-dir data/real_repo/checkpoints_mined
--embedder hash` loaded the real tenacity-trained checkpoint into a fresh
shell and correctly scored all 8 of `sample_repo`'s real nodes
(`function:auth.login`, `module:database`, etc. - the same node set
Phase 9's evaluation table uses) with no shape errors, no missing/
duplicated nodes.

**Known gap this surfaced, scoped into Sub-phase 2:** `predict_pretrained`
has no way to verify `--embedder` actually matches whatever embedder
trained `--checkpoint-dir` - nothing currently records that. The CLI logs
an unconditional reminder rather than a real mismatch check; Sub-phase 2's
per-checkpoint metadata sidecar is what turns that into an actual
detection.

### Sub-phase 2 results (`src/pipeline/registry.py`)

**Design, and why:** one JSON sidecar per checkpoint
(`<checkpoint_dir>/model.json`), not a central index file - the same
"metadata lives next to the artifact it describes" pattern
`orchestrator.write_meta()` already uses for `<primary_output>.meta.json`,
not a new one. `model_id` IS the checkpoint_dir path, not a generated ID -
`checkpoint_dir` is already the sole identity a trained model has
everywhere else in this codebase (`save_checkpoint`/`load_checkpoint`/
`predict_pretrained` all key off it directly); a second, parallel ID
scheme would just be a second identity that can drift from the first.
`list()` globs the filesystem rather than reading a central index -
deliberately O(directories) instead of O(1), which is free at this
project's actual scale (dozens of checkpoints, not millions) and buys
real correctness a central index can't: delete a checkpoint directory by
hand, and its registry entry disappears with it automatically, instead of
a stale index still listing a model that no longer exists.

**Closing constraint #1 (the embedder/checkpoint mismatch):**
`predict_pretrained()` now looks up `checkpoint_dir` in the registry
before doing anything else, and **refuses outright**
(`EmbedderMismatchError`, non-zero CLI exit) if `--embedder` disagrees
with what's recorded - not a warning, because the actual failure mode is
silent: `IntentProjectionHead.score()` runs and returns numbers regardless
of whether the embedder matches, it just returns numbers computed in the
wrong vector space. An unregistered `checkpoint_dir` (no `model.json`, e.g.
one saved directly via `save_checkpoint()` from before the registry
existed) is never blocked - there's nothing recorded to compare against.
`--allow-embedder-mismatch` is the documented, explicit escape hatch.

**Held-out MRR: computed automatically, with a graceful fallback to
`null`.** `_build_train_node`'s `run_fn` already has the just-trained
model and `mine`'s own test split in memory right after
`save_checkpoint()` - one more `ModelEvaluator.evaluate_dataset()` call
against that split is nearly free (no re-ingest, no re-mine), and gives
every registered model a real, comparable MRR by default rather than
requiring a separate manual step. `nodes._compute_held_out_mrr()` catches
every failure mode (empty test split, evaluation error) and returns
`None` rather than crashing the training run over a metric that's
informative but not load-bearing.

**Verified on real hardware, not just in test:** a live `--stage train`
run against `real_repo/source/tenacity` (`--embedder hash`, 5 epochs)
produced a real `data/real_repo/checkpoints_mined/model.json` with
`held_out_mrr: 0.1736` computed automatically, discoverable via
`--list-models`. A live `--predict --model-id
data/real_repo/checkpoints_mined --embedder real` correctly refused with
a clear `EmbedderMismatchError` (exit code 1) since that checkpoint was
registered as `embedder=hash`; the same command with `--embedder hash`
proceeded and scored `sample_repo` correctly; `--allow-embedder-mismatch`
correctly bypassed the refusal. `tests/test_registry.py` (13 tests) and
6 new tests in `tests/test_predict.py` cover this - full suite: **208
passed, 11 deselected** (real-CodeBERT, network-gated - unchanged from
before this sub-phase).

**A concrete, known limitation to plan around, not paper over:** the
tenacity checkpoint currently trains on only 51 mined pairs from one
narrow-domain (retry/resilience) repo. It will pick up
retry/timeout/backoff-flavored associations reasonably; broad
generalization to unrelated codebases is unproven without Sub-phase 7.

### Sub-phase 3 results (`src/api/`, `run_api.py`)

Four endpoints, all thin composition over Sub-phases 1-2's existing
code - no ingestion/embedding/training/scoring logic was reimplemented:

- `POST /api/train` calls `build_nodes()`/`run_pipeline(target_stage=
  "train")` on an uploaded repo - the exact same DAG machinery
  `main_pipeline.py --stage train` uses, registration included, since
  that already happens inside `train`'s own `run_fn` (Sub-phase 2). This
  endpoint doesn't duplicate that logic; it triggers it and reports back
  the registered model's record.
- `GET /api/models` wraps `ModelRegistry().list()` directly.
- `POST /api/analyze` runs ingest+embed only (no mining/training) on any
  uploaded repo, exactly `predict_pretrained()`'s first half - then
  stashes the resulting `GraphDataset` in a new in-memory
  `src.api.sessions.SessionStore`, keyed by a `session_id`, instead of
  discarding it.
- `POST /api/analyze/{session_id}/intent` scores that SAME cached graph
  against a chosen model - no re-ingest, no re-embed. This only works
  because `src.pipeline.predict.py` was split in this sub-phase: a new
  `score_against_checkpoint(graph, checkpoint_dir, intent_text,
  embedder)` does just the model-construction/checkpoint-load/scoring
  part, and `predict_pretrained()` is now a thin composition of
  ingest+embed+`score_against_checkpoint()`+render rather than a
  separate implementation - the CLI path and the API path share one
  scoring implementation, they can't drift apart. The embedder-mismatch
  check (`_check_embedder_mismatch()`, also pulled out of
  `predict_pretrained()`) is checked against `session.embedder` - whatever
  embedder actually built that session's graph at `/api/analyze` time,
  never a value the intent request itself can override, since the
  graph's embeddings are already fixed by then.

**New, genuine security surface this sub-phase introduces: zip uploads
from an untrusted source.** Every prior phase's `source_dir` was a path
the person running the CLI already controlled; an uploaded zip's
contents are attacker-controlled strings. `src/api/zip_utils.py`'s
`safe_extract_zip()` validates every archive member's resolved
destination stays inside the target directory before writing anything
(rejecting the whole archive on the first violation - no partial
extraction of "the safe half"), plus caps total entry count and
decompressed size as a basic zip-bomb guard. **Verified directly against
real crafted attack payloads in this sandbox** (not just read/reasoned
about): a relative `../../../../tmp/PWNED.txt` traversal, an absolute
`/tmp/PWNED.txt` path, and an oversized entry count were each
constructed as real zip files and confirmed rejected with `UnsafeZipError`
and zero bytes written anywhere outside the destination directory; a
normal, legitimate zip was confirmed to extract correctly. `SessionStore`
(pure Python, no torch dependency either) was verified the same way -
create/get round-trip, unknown ID returns `None`.

**Explicitly synchronous, not silently made async:** every handler is
defined with `def`, not `async def` - FastAPI/Starlette dispatches a
sync handler to its own thread-pool worker thread, so a `/api/train`
request genuinely blocks for the full ingest-embed-mine-train duration
(which can be minutes) from the caller's perspective, exactly as the
Sub-phase 3 brief specified. Turning this into a background-job-plus-
polling pattern is explicitly Sub-phase 5's job, not something smuggled
in early.

**Verified on real hardware — updating what was initially an honest "not
yet run" status above.** All of the following passed on the actual
target machine, not just in this sandbox: `pytest tests/test_predict.py`
(6/6, confirming the `predict.py` split didn't break anything),
`pytest tests/test_registry.py` (13/13, unaffected as expected),
`pytest tests/test_api.py` (8/8 - health check, model listing, the
zip-slip-rejection test against a real crafted malicious upload through
the actual HTTP layer, the full analyze→intent session flow, 404 for an
unknown session, 409 for a real embedder mismatch, the bypass flag, and
an unregistered checkpoint passing through unblocked), and the one
`real_repo`-marked heavy test (`test_train_end_to_end_against_uploaded_
tenacity`, 1/1) - a genuine zip upload of the vendored tenacity repo,
extracted, mined via its release notes, and trained through the actual
`/api/train` endpoint end to end. Full suite: **216 passed, 12
deselected** (up from 208/11 - exactly the 8 new default-run API tests
plus 1 newly-deselected `real_repo` test, arithmetic checks out). A live
`python run_api.py` + `curl http://127.0.0.1:8000/api/health` round-trip
confirmed the server actually starts and serves requests, not just that
tests pass in isolation.

### Files created/changed

- `src/api/__init__.py`, `src/api/app.py`, `src/api/sessions.py`,
  `src/api/zip_utils.py` (new)
- `run_api.py` (new) - `python run_api.py` or
  `uvicorn src.api.app:app --reload`
- `tests/test_api.py` (new)
- `src/pipeline/predict.py` - split into `_check_embedder_mismatch()` +
  `score_against_checkpoint()` + `predict_pretrained()` (the last now a
  thin composition of the first two plus ingest/embed/render); public
  behavior and all existing tests unchanged
- `requirements.txt` - added `fastapi`, `uvicorn`, `python-multipart`
- `.gitignore` - added `data/api_uploads/`, `data/api_train_*/`,
  `data/api_analyze_*/` (same reasoning as `data/predict_*/` from
  Sub-phase 1 - regenerable, per-request, never meant to persist)

### Sub-phase 4 results (`frontend/`)

**Interpretation confirmed before building anything**: frontend-only.
`src/api/app.py` stays the backend exactly as Sub-phase 3 built and
verified it, with one small, necessary addition (CORS, below) - nothing
about this sub-phase touches ingestion/embedding/training/registry logic.

**Node stack: Vite + React + TypeScript**, decided against Next.js -
two form-driven pages talking to an already-separate HTTP API have no
use for server rendering or file-based routing, which is Next's entire
value proposition; adding it here would be pure overhead. Vite over
CRA (unmaintained) or hand-rolled bundling for near-zero-config fast
HMR. React over Vue was a weak preference, resolved by the
graph-library ecosystem being React-first (see below) - Vue would have
worked fine otherwise. TypeScript because the API contract (four
endpoints, specific shapes) is already fully documented above; mirroring
it once into `frontend/src/api/types.ts` buys compile-time errors
everywhere those shapes get used instead of runtime surprises.

**The pyvis-HTML question, decided: render from JSON client-side (option
b), not reuse Phase 12's static HTML (option a).** The deciding argument
wasn't just the UX case (in-place recoloring on a new intent vs. a full
reload) - it's that Sub-phase 6 above is explicitly scoped as "real
interactive graph frontend." Building an iframe-embedded pyvis page now
would mean throwing it away and rebuilding properly two sub-phases later;
building the JSON-driven version once here means Sub-phase 6 extends
existing work (click-through node details, relation-type filtering,
saved views) instead of replacing it.
`frontend/src/components/GraphView.tsx` uses `react-force-graph-2d`,
reads `/api/analyze`'s `graph` field and `/intent`'s `predictions` list
directly (both already shaped for this - no backend reshaping needed,
confirmed by reading `_graph_data()` directly), and recolors nodes
white->yellow->orange->red by relevance score - the same heatmap
language Phase 12's pyvis map already established, not a new color
convention.

**Verified before committing to the library, not assumed**: `d3-force`
(the actual physics engine `react-force-graph-2d` wraps, no DOM
required) was run directly against tenacity's real 354-node/838-edge
graph in plain Node - 300 simulation ticks completed in 402ms, all node
positions finite (no NaN/blowup). This is the computational core, not
the React wrapper or canvas rendering itself - that still needs a real
browser to confirm, see "What's verified vs. not" below.

**CORS**: `CORSMiddleware` added to `src/api/app.py`, allowed origins
from `CORS_ALLOWED_ORIGINS` (comma-separated env var, defaulting to
Vite's own default dev port, `http://localhost:5173`) rather than
hardcoded - survives a different dev port or a future non-Vite frontend
without a code change. Verified for real against a live `uvicorn`
process: an `OPTIONS` preflight from `http://localhost:5173` returns
`200` with `access-control-allow-origin: http://localhost:5173`; the
same preflight from an arbitrary unlisted origin returns `400` with no
`access-control-allow-origin` header.

**Upload UX**: `frontend/src/api/client.ts`'s `trainModel()`/
`analyzeRepo()` build a `FormData` with the exact snake_case field names
`src/api/app.py`'s `Form(...)` parameters expect (`repo`, `embedder`,
`epochs`, etc.) - deliberately never setting a `Content-Type` header
themselves, since the browser must compute the multipart boundary itself
from the `FormData` body; doing it manually is a common mistake that
silently breaks the upload.

**Error surfacing**: one shared `apiFetch()`/`uploadFormData()` path in
`client.ts` reads every non-2xx response's FastAPI-standard
`{"detail": "..."}` body and throws it as `ApiError.message` - both
pages catch `ApiError` and render `.message` verbatim, so a 409
embedder-mismatch or 400 bad-upload/unmineable-repo response shows the
backend's actual explanation, not a generic failure string. Sub-phase
2's `allow_embedder_mismatch` escape hatch is a visible checkbox on the
analyze page, not a hidden default.

**Synchronous wait UX**: a disabled submit button plus explicit
loading text per page (train's: "this can take several minutes") - no
polling, per Sub-phase 5 above still owning that.

**Location and ignore files**: `frontend/` as a new top-level directory,
sibling to `src/`/`tests/`/`real_repo/`. `.gitignore` gained
`frontend/node_modules/`, `frontend/dist/` (Vite's build output), and
`frontend/.env.local` (Vite's own local-override convention) -
`frontend/package-lock.json` is deliberately NOT ignored (commit it):
small, human-diffable text that only changes when a dependency actually
changes, unlike the binary checkpoints that caused this project's
earlier merge-conflict problem. No new `.gitattributes` rule was
needed - the existing repo-wide `* text=auto eol=lf` already normalizes
any new frontend source file automatically.

**What's actually verified here vs. what needed a real browser** -
stated plainly, and updated below now that it's actually happened:
- Verified in sandbox: `npm run build` compiles TypeScript and bundles
  cleanly (zero errors); the Vite dev server starts on `:5173` and
  serves `index.html` + `/src/main.tsx` (curled directly, HTTP 200 on
  both); the CORS preflight *simulation*; the `d3-force` layout-engine
  timing/stability test above; the full existing Python suite still
  passes unmodified.
- **Subsequently confirmed on real hardware, in a real browser** (not
  this sandbox): both pages render and are usable; a genuine browser
  CORS preflight (`OPTIONS` → `200`, then the real request succeeding)
  matches what `curl`'s simulation predicted; `react-force-graph-2d`
  renders and stays responsive against a real uploaded repo; nodes
  visibly recolor in place on re-scoring without a reload; the
  embedder-mismatch 409 refusal and its bypass checkbox both fire
  correctly end to end. That same real session also surfaced one
  genuine bug neither this sandbox nor the automated test suite had
  caught - see "Bug found via real browser testing" below - which is
  exactly the value of this step existing at all, not a mark against
  the sandbox verification above it.

### Files created/modified (Sub-phase 4)

- `frontend/` (new) - `package.json`, `package-lock.json`,
  `vite.config.ts`, `tsconfig*.json`, `index.html`, `.env.example`
  (committed) / `.env.local` (gitignored)
- `frontend/src/api/types.ts`, `client.ts` - typed API client mirroring
  this README's documented endpoint shapes
- `frontend/src/components/GraphView.tsx` - `react-force-graph-2d`
  wrapper, JSON-driven rendering (option b above)
- `frontend/src/pages/TrainPage.tsx`, `AnalyzePage.tsx`
- `frontend/src/App.tsx`, `App.css`, `main.tsx`, `index.html`
- `src/api/app.py` - added `CORSMiddleware` (the only backend change)
- `.gitignore` - added the three frontend-related entries above

### Bug found via real browser testing, not caught by any automated test - `/api/train` on a zip with a wrapper folder

Real-world verification of the Train page (see "Same working agreement"
above - this is exactly the kind of thing only a real browser session
surfaces) turned up a genuine bug: uploading a zip of `real_repo/source/
tenacity/` created the normal way (right-click → compress) returned a
400 "no mineable training pairs" error - even though tenacity
unambiguously has `releasenotes/` for mining to find, and the exact same
repo trained successfully via the CLI and via `test_api.py`'s own
automated test moments earlier.

**Root cause, confirmed directly against the actual zip file that
failed, not guessed:** `_save_and_extract_upload()` (added in Sub-phase
3) returned the raw extraction directory as the repo root. But zipping a
folder the way people naturally do - right-click/compress, or GitHub's
own "Download ZIP" button - wraps everything in a single top-level
folder first: `tenacity/releasenotes/...`, not `releasenotes/...` at the
archive root. `/api/train` was searching for `releasenotes/` one
directory level too shallow. Verified with the actual file: extracting
it showed `releasenotes/` sitting at `<extracted>/tenacity/releasenotes/`,
not `<extracted>/releasenotes/`.

**Why no automated test caught this:** `test_api.py`'s own
`_zip_directory()` helper zips a directory's *contents* with no wrapper
- its docstring even claimed (incorrectly, now fixed) that this matched
"how a person zipping their own project folder would produce it." It's
actually the less common shape; the tests were testing an easier case
than real uploads actually present.

**Fix:** a new `_resolve_repo_root()` in `src/api/app.py` - if the
extraction directory contains exactly one entry and it's a directory,
descend into it once. Deliberately conservative: only descends when
unambiguous (exactly one top-level entry), never guesses further, so a
genuinely flat repo root with multiple top-level files/folders is left
untouched. Wired into `_save_and_extract_upload()`, so both `/api/train`
and `/api/analyze` get it automatically - no per-caller handling needed
(the previous version's docstring had punted this to callers, and
neither caller ever actually did it, which is exactly how this bug
survived Sub-phase 3's own review).

**Regression tests added** (`tests/test_api.py`): two fast, no-HTTP unit
tests for `_resolve_repo_root()` directly (descends through a single
wrapper; leaves a flat/multi-entry extraction alone), plus a new
`real_repo`-marked end-to-end test,
`test_train_handles_a_zip_with_a_single_wrapper_folder`, using a new
`_zip_directory_with_wrapper()` helper that actually reproduces the
wrapped shape - the same real HTTP path as the bug report, not a
simplified reproduction. **Verified directly against the actual failing
upload** before writing the fix (confirmed the bug), and the fix's logic
was re-run standalone against that same real file afterward (confirmed
resolved) - not just reasoned about.

### Sub-phase 5 results (`src/api/jobs.py`, `src/api/github_clone.py`, HF token cookie)

**Part A - background jobs for `/api/train`.** A stdlib `queue.Queue` +
one daemon worker thread (`src/api/jobs.py`), not Celery/Redis - this is
a local single-user tool; a real job broker would solve a distributed-
systems problem that doesn't exist here, and a single consumer thread
IS the "one job at a time, others wait" requirement, for free.
`ModelTrainer.train()` gained an additive `progress_callback` parameter
(`None` default, every existing caller unaffected);
`build_nodes()`/`_build_ingest_node`/`_build_embed_node`/
`_build_mine_node`/`_build_train_node` gained an additive `log_fn`
parameter, same shape. `/api/train` now returns `{"job_id": ...}` (202)
immediately - a genuine breaking change from Sub-phase 3-4's synchronous
`ModelRecord` response, made deliberately. `GET /api/jobs/{job_id}`
returns `{status, log, result, error}`.

One consequence worth being explicit about: collapsing training into an
async job necessarily collapses the old 400-vs-500 HTTP status
distinction ("bad upload, mining yielded zero pairs" vs. "a real server
bug") into a single "failed" job status - there's no HTTP response to
carry that distinction once the actual work has moved off the request
thread. The `error` field's message still says which one it was; a
poller just can't branch on a status code for it anymore.

**Part B - GitHub URL as a source alternative.** `subprocess.run(["git",
"clone", ...])` directly, matching `src.mining.commit_miner`'s own
existing choice (already using subprocess for `git log`, no GitPython
dependency anywhere) - see `src/api/github_clone.py`'s module docstring
for the full reasoning on why this doesn't contradict Phase 14's
in-process preference (that was about repeated per-stage overhead;
cloning is a one-time external operation with no in-process
alternative at all). Full clone, not shallow - the entire point is
unlocking real git-log mining a zip upload can never provide (GitHub's
own "Download ZIP" never includes `.git`). Restricted to `github.com`
URLs; a pre-clone size check via GitHub's REST API (heuristic - GitHub's
reported size can lag reality) plus a hard 120s `subprocess` timeout as
the actual backstop; clones land under a new `data/api_clones/` (sibling
to `data/api_uploads/`, same non-cleanup symmetry). Both `/api/train`
and `/api/analyze` now accept `github_url` as an alternative to `repo`
(exactly one of the two, enforced with a 400 otherwise); a clone's
contents land directly at its destination with no wrapper folder
(unlike a zip), so `_resolve_repo_root()` is correctly never applied to
a clone's output.

**Two real bugs found by actually running this against the live GitHub
API, not assumed away:**
1. `urllib.request` sends no `User-Agent` header by default, and
   GitHub's API returns a bare `403 Forbidden` for requests without
   one (confirmed directly - `curl`/browsers work because they set one
   automatically; nothing else about the request was wrong). Fixed by
   setting an explicit `User-Agent` on the size-check request.
2. GitHub's unauthenticated REST API is rate-limited to 60
   requests/hour/IP, and an exhausted quota **also** returns `403`, the
   same status code as an ambiguous access-denial - confirmed directly
   against the live API (this sandbox's own quota was already exhausted
   from earlier development in this same session:
   `X-RateLimit-Remaining: 0`). Conflating this with a generic failure,
   or worse a 404 "not found," would mislead a user into thinking a
   real, accessible repo doesn't exist. Fixed by checking the
   `X-RateLimit-Remaining` response header and giving rate-limiting its
   own distinct, honest error message. This only affects the size
   PRE-check (a heuristic to begin with); it has no effect on the clone
   itself, which talks to git's own protocol, not this REST API.

Both are covered by tests in `tests/test_github_clone.py` (mocked for
the unit tests pinning down the exact response-handling logic; a real,
live clone against `github.com/octocat/Hello-World` gated behind
`@pytest.mark.real_repo`).

**Part C - settable HF token.** `CodeBERTEmbedder.__init__` gained an
additive `hf_token` parameter, threaded through
`generate_embeddings()`/`real_repo_pipeline.embed()`/`IntentEncoder`/
`PipelineConfig` down to wherever the real embedder actually gets
constructed - `None` (every existing call site) preserves the exact
previous implicit-env-var-only behavior. `POST /api/settings/hf-token`
sets (or, given an empty token, clears) a server-set `httponly`,
`secure`, `samesite="lax"` cookie - never `document.cookie` from JS, per
the hard requirement. `GET /api/settings/hf-token` returns only
`{"has_token": bool}`, computed server-side from whether the cookie
arrived - the token's value is never echoed back anywhere (confirmed by
a test that greps every response body for the raw token value). Both
`/api/train` and `/api/analyze` read the cookie via FastAPI's
`Cookie(default=None, alias="hf_token")` and pass it through only when
`embedder="real"`. `hf_token` deliberately never appears in any node's
`config_fn()` fingerprint dict - those get written verbatim to
`<output>.meta.json` on disk by `orchestrator.write_meta()`, and a
secret has no business ending up in a cache-fingerprint file.

`credentials: 'include'` was added to every `fetch()` call in
`frontend/src/api/client.ts` - without it, the browser sends/accepts
neither the cookie-setting response nor the cookie on later requests,
even though CORS already had `allow_credentials=True` with a specific
origin list (required for this to work at all, and already correctly
configured from Sub-phase 4). The HF token field lives in `App.tsx`'s
header, shared across both pages, not duplicated per-page - one token
per session, one place to set it.

**A genuinely interesting test failure, caught and explained, not
hidden:** `TestClient`'s default `base_url` is plain `http://testserver`
- httpx's cookie jar correctly refuses to re-send a `Secure`-flagged
cookie over that non-HTTPS connection, exactly per spec, which made the
first version of the roundtrip test fail. This isn't a bug - it's the
`Secure` flag genuinely working, demonstrated by a real HTTP client
library, not asserted. Fixed by constructing `TestClient(app,
base_url="https://testserver")` for the two tests that need a cookie to
persist across requests, which verifies the backend's own read/write
logic under a proper secure context. What this does **NOT** verify, and
what remains genuinely unconfirmed: whether a real browser's special-case
treatment of `localhost` as a "potentially trustworthy origin" (allowing
`Secure` cookies over plain `http://localhost`) actually holds in
practice for this dev setup - I believe it does, based on the spec, but
that belief is exactly as unverified as it was when first proposed, and
is not being upgraded here.

#### What I tested for real in this sandbox, with actual commands and output

- Full test suite: `pytest tests/` → **243 passed, 14 deselected**
  (network-gated `model`/`real_repo` tests not run by default).
- `pytest tests/test_api.py -m real_repo` → both rewritten job-polling
  tests pass, including asserting the actual per-epoch log lines
  (`epoch 1/3`, `epoch 3/3`) appeared - not just that the job finished.
  **A real bug I introduced and caught myself**: my first edit
  accidentally left `@pytest.mark.real_repo` on a helper function
  instead of the test that needed it, silently dropping a test from
  every `-m real_repo` run; caught because only 1 of the expected 2
  tests ran, fixed, and both re-verified passing before moving on.
- `pytest tests/test_github_clone.py -m "not real_repo"` → 15/15 mocked
  tests pass.
- `git clone https://github.com/octocat/Hello-World.git` via raw
  `subprocess.run()`, directly: succeeded in 0.3s, real `.git` present,
  contents land directly at the destination with no wrapper folder.
- The live, non-mocked `test_clone_github_repo_against_a_real_tiny_public_repo`
  test **fails right now** in this sandbox - confirmed as genuine GitHub
  API rate-limiting from this session's own earlier development traffic
  (`X-RateLimit-Remaining: 0`), not a bug in the clone logic itself
  (independently verified working via the raw subprocess test above,
  and the rate-limit-detection logic independently verified via the
  mocked tests). This will very likely pass again after the hourly quota
  resets, or immediately if you run it from a different IP.
- `npm run build` in `frontend/` → compiles cleanly, zero TypeScript
  errors, after every client/page/App change in this sub-phase.
- Checksums of `sample_repo`'s and `tenacity`'s `data/` artifacts
  confirmed byte-identical before and after all of the above.

#### What still needs your browser - not claimed as working here

- Whether `Secure` cookies actually persist across requests in a real
  browser on `http://localhost` (see above - my best understanding, not
  yet confirmed).
- The live polling UI in `TrainPage.tsx` actually rendering the growing
  log smoothly, the GitHub-URL radio-button toggle on both pages, and
  the HF token bar's UX in `App.tsx`.
- A real end-to-end `POST /api/train` with `github_url` set, through the
  actual browser UI (the backend wiring for this is tested via the
  mocked `test_analyze_uses_the_cloned_directory_when_github_url_given`
  and the real, live clone test above, but not driven through the
  frontend end to end here).

### Bug found in review, not caught by the sandbox that built this sub-phase - `hf_token` never reached `/intent`

A careful line-by-line re-read of this sub-phase's `hf_token` threading
(different reviewing session from the one that built it - genuinely a
second pair of eyes, not the same sandbox re-checking its own work)
found a real, previously-uncaught gap: `POST /api/analyze` and
`POST /api/train` both correctly read the `hf_token` cookie and thread
it through to CodeBERT construction, but `POST /api/analyze/{session_id}
/intent`'s handler never declared an `hf_token` parameter at all -
`score_against_checkpoint()` (the function it calls) had no way to
receive one, full stop.

**Why this matters specifically for `/intent`, not just "one more
endpoint missed":** `score_against_checkpoint()` builds a fresh
`IntentEncoder` on every single call (it has to - the intent text
differs per call), and `/intent` is explicitly the "call this
repeatedly against one already-analyzed session" endpoint - the entire
reason `/api/analyze` and `/intent` are split in the first place (see
Sub-phase 3's design). That makes it exactly the request pattern most
likely to accumulate toward `huggingface.co`'s unauthenticated rate
limit over a session, and exactly the one that silently wasn't
benefiting from a token a person had specifically gone to the UI to
set.

**Fix:** `score_against_checkpoint()` and `predict_pretrained()` (the
CLI-facing entry point, for consistency - it had the same gap) both
gained an additive `hf_token: Optional[str] = None` parameter,
defaulting to `None` and fully backward-compatible with every existing
caller. `score_intent()` in `app.py` now reads the same httpOnly cookie
`/api/analyze`/`/api/train` already read and passes it through.
Regression test added:
`test_intent_threads_hf_token_cookie_through_to_scoring()` in
`tests/test_settings_and_github_source.py` - mocks both the GitHub
clone and the scoring call (same technique the existing mocked tests in
that file already use) specifically so this verifies the wiring itself
without needing a real network clone or a real CodeBERT download.

**Not yet re-verified on real hardware** - this fix was written and
syntax-checked but not executed, for the same reason nothing else in
this sub-phase's Part A/B/C could be fully executed in every reviewing
environment: no `torch`/`fastapi` available in the sandbox that caught
this gap. Run `pytest tests/test_settings_and_github_source.py -v`
locally to confirm before trusting this closed.

### Sub-phase 5 follow-up: `/api/analyze` onto the job queue

**Status: ✅ Complete.** Implemented; see "Verification record" below and the
final acceptance checklist under "Project completion status" for the checks to
run on a machine with `torch`, `fastapi`, network access and a browser.

**Why:** a real user pain, not a hypothetical one - analyzing via GitHub
URL with `embedder=real` (clone + full CodeBERT load, all synchronous)
produced zero feedback for long enough to look hung. Sub-phase 5 had
deliberately left `/api/analyze` synchronous as "fast enough in practice";
that turned out to be false for exactly this combination.

**Supersedes:** Sub-phase 3's "Explicitly synchronous, not silently made
async" note (for `/api/analyze`), and Sub-phase 4's "Synchronous wait UX"
note (for the Analyze page). Those passages are left as the historical
record of that point in time.

#### Design (decided before any code)

- **Reused unchanged:** `JobStore`/`JOBS` logic, `log_fn`,
  `real_repo_pipeline.ingest()/embed()`, `load_graph_dataset()`, `SESSIONS`,
  `_graph_data()`, `pollJob()`, the `.job-log` CSS. `jobs.py` had
  docstring-only changes.
- **Single shared queue** for `/api/train` and `/api/analyze`: one job at a
  time, in submission order. An analyze submitted during a training run
  waits in `queued` behind it.
- **The clone moves into the job for BOTH endpoints** (train had the
  identical blocking-clone problem).
- **Source resolution splits in two.** A zip upload is still extracted on
  the request thread, because the `UploadFile` is closed once the handler
  returns. For a GitHub URL only the pure-regex shape check
  (`_parse_github_url()`, no network) stays synchronous; the size check and
  `git clone` run inside the job.
- **An analyze job's `result` is the old synchronous response shape**
  (`{session_id, embedder, graph}`), not a `ModelRecord`. The frontend's
  `JobStatus` is generic over the result type so the compiler enforces it.
- **Per-batch embed progress** via `log_fn` into `generate_embeddings()`,
  including a line *before* the CodeBERT load (that load happens before any
  batch and is the longest silent stretch).
- **Failed-job errors are shown without the Python traceback** on both
  pages. This matters because moving the clone into the job turned clean
  one-line GitHub errors into `"<message>\n\n<traceback>"` job errors.

#### Implementation steps (in the order they were done)

1. **`src/embeddings/node_embedder.py`** - added `log_fn=None` (last
   parameter, default no-op) to `generate_embeddings()`: a "loading CodeBERT"
   line before the model constructor (only when no embedder was injected), an
   "embedding N nodes in batches of B" line, then `[embed] done/total nodes`
   after each batch. The stdout `progress` flag is unchanged. Re-checked
   `__pycache__` immediately after this edit.
2. **`src/real_repo/pipeline.py`** - `embed(..., log_fn=None)` forwards
   `log_fn` to `generate_embeddings()`.
3. **`src/pipeline/nodes.py`** - the train DAG's embed node passes its
   existing `log_fn` through to `real_repo_pipeline.embed()`.
4. **`src/api/jobs.py`** - docstrings only: the queue now serves both
   endpoints; documents the shared-queue consequence.
5. **`src/api/app.py`**
   - `_resolve_source()` -> `_prepare_source()`, returning a
     `resolve(log_fn)` callable (zip: already extracted; GitHub: logs
     `[clone]`, then calls `clone_github_repo()`).
   - `/api/train`: `PipelineConfig` and `build_nodes()` are built *inside*
     `run_training(log_fn)`, after `resolve_source(log_fn)`, because
     `source_dir` isn't known until the clone finishes.
   - `/api/analyze`: now `status_code=202`, returns `{"job_id"}`; the job
     body runs ingest -> embed -> session creation and returns
     `{session_id, embedder, graph}`, logging in the same `[ingest]` /
     `[embed]` format as the train DAG.
   - Module/handler docstrings updated.
6. **`frontend/src/api/types.ts`** - `TrainJobHandle` -> `JobHandle`;
   `JobStatus<TResult>` (deliberately no default type); `AnalyzeResponse`
   documented as an analyze job's `result`.
7. **`frontend/src/api/client.ts`** - `getJob<T>` / `pollJob<T>` generic;
   `analyzeRepo()` returns `JobHandle`; new `jobErrorSummary()` strips the
   traceback by splitting on the traceback's own header line (not the first
   blank line, so multi-paragraph `git` stderr isn't cut short).
8. **`frontend/src/pages/AnalyzePage.tsx`** - submit, then
   `pollJob<AnalyzeResponse>()` with live log; the session is read from the
   finished job's `result`, not from the POST response. Request-level
   failures (400 / network) go through `ApiError`; a failed job goes through
   `job.error`.
9. **`frontend/src/pages/TrainPage.tsx`** - minimal: generic type
   parameters, `jobErrorSummary()`, and queue wording. State initializers
   were deliberately not touched.
10. **Tests** (see "Tests changed" below).
11. **This README section.**

#### Tests changed

- **Why a mechanical rewrite was not enough:** `test_intent_threads_hf_token_cookie_through_to_scoring`
  and the clone-wiring test wrapped only the *POST* in
  `patch("src.api.app.clone_github_repo")`. The clone now runs on the worker
  thread after the 202, so the patch would already have exited. Those tests
  now poll the job *inside* the `with patch(...)` block.
- `tests/test_api.py`: `_poll_job_until_done` moved above its first use; new
  `_analyze_sample_repo_via_job()` helper (asserts 202 + `{"job_id"}`, polls,
  returns the job); the end-to-end, embedder-mismatch (409), allow-mismatch
  and unregistered-checkpoint tests use it. The end-to-end test also asserts
  the result shape (`{session_id, embedder, graph}`, no `model_id`), that the
  log has `[ingest]`/`[embed]` lines, and that `/intent` is a direct 200 with
  no `job_id`. New: `test_analyze_responds_202_before_the_work_finishes`
  (gates the real `ingest()` and checks the job is still queued/running with
  no result) and `test_analyze_failure_is_reported_on_the_job_and_the_worker_survives`.
- `tests/test_settings_and_github_source.py`: local `_poll_job_until_done`
  (takes the client explicitly; duplicated rather than shared to avoid
  cross-test-module imports); clone-wiring and HF-token tests poll inside the
  patch. New: `test_train_rejects_an_invalid_github_url_before_cloning`,
  `test_analyze_wellformed_url_whose_clone_fails_becomes_a_failed_job_not_a_400`,
  `test_train_wellformed_url_whose_clone_fails_becomes_a_failed_job_not_a_400`.
  The existing synchronous-400 tests (both given, malformed URL, zip-slip)
  are unchanged.
- `tests/test_embeddings.py`: new tests for per-batch `log_fn` lines, that
  `log_fn` does not change the result, and that the load line is logged
  *before* the real-embedder constructor (via a spy; no model download).

#### Commands

Apply the change (from the repo root; `analyze-job-queue.patch` was
generated against the uploaded snapshot and dry-run-applied with `patch`):

```bash
patch -p1 --dry-run < analyze-job-queue.patch   # check first
patch -p1 < analyze-job-queue.patch
git status                                       # expect 13 modified files, nothing untracked
```

Backend tests (`pytest.ini` already excludes `model` and `real_repo` by
default):

```bash
pytest tests/test_embeddings.py -v
pytest tests/test_api.py tests/test_settings_and_github_source.py -v
pytest tests/                                    # full default suite
pytest tests/test_api.py -m real_repo            # optional, slow: the existing train e2e job-polling tests
```

Run the app (two terminals):

```bash
python run_api.py                    # or: uvicorn src.api.app:app --reload   (serves :8000)
cd frontend && npm install && npm run dev
```

Frontend checks:

```bash
cd frontend
npm run build                        # tsc -b && vite build - the real type-check against real React types
npm run lint                         # oxlint
```

Exercise the job flow by hand, without the UI:

```bash
python -m zipfile -c sample_repo.zip sample_repo

# zip, hash embedder -> {"job_id": "..."} immediately (HTTP 202)
curl -i -F "repo=@sample_repo.zip" -F embedder=hash http://localhost:8000/api/analyze

# poll it; when status is "done", result is {session_id, embedder, graph}
curl http://localhost:8000/api/jobs/<job_id>

# well-formed GitHub URL: also 202 -> job (watch the [clone] lines)
curl -i -F "github_url=https://github.com/octocat/Hello-World" -F embedder=hash http://localhost:8000/api/analyze

# malformed URL: immediate 400, no job
curl -i -F "github_url=https://gitlab.com/not/github" http://localhost:8000/api/analyze

# well-formed but nonexistent repo: 202, then the job ends "failed" with a not-found message
curl -i -F "github_url=https://github.com/nobody/nothing" -F embedder=hash http://localhost:8000/api/analyze
```

Committed-bytecode check (this project hit it twice; the uploaded snapshot
contained 32 `.pyc` files under `src/*/` and `tests/`, very likely tracked
despite the `.gitignore` entry - the zip had no `.git`, so this could not be
confirmed in the sandbox):

```bash
git ls-files | grep __pycache__                       # PowerShell: git ls-files | Select-String __pycache__
git rm -r --cached -- $(git ls-files | grep __pycache__)   # only if the above printed anything
git status                                             # re-check after any change to src/embeddings/ or src/intent/
```

#### Design consequences worth knowing

- **Two different invalid-GitHub-URL behaviors now.** A malformed or
  non-github.com URL is still an immediate synchronous 400. A well-formed
  URL that can't actually be cloned (repo not found, too large, rate-limited
  size check, clone timeout) can no longer be a 400, because the 202 has
  already been sent: it surfaces as a `failed` job whose `error` carries the
  same `GithubCloneError` message.
- **Clone progress is coarse.** `clone_github_repo()` captures `git clone`'s
  output rather than streaming it, so the log shows "cloning ..." then
  "done" with nothing in between - a visible `running` state, not a progress
  bar.
- **`/api/analyze/{session_id}/intent` is unchanged and still synchronous.**
  For `embedder=real`, `score_against_checkpoint()` builds a fresh
  `IntentEncoder` per call whose CodeBERT is loaded lazily on first
  `encode()`, so each real-embedder intent query likely pays a model load.
  This is read from the code, not measured.
- **Switching tabs unmounts the page** (`App.tsx`), dropping the polling and
  the result. Pre-existing for Train; now true for Analyze too.

#### Verification record

Built in a sandbox without `fastapi`/`torch`/`pytest`, so the pytest suite
has NOT been run against these changes.

- **Run for real in the sandbox:** the embedder `log_fn` chain (real
  `generate_embeddings`, only the `torch`/`transformers` imports stubbed);
  the three new embedding tests, executed from the real test file with
  `pytest` and the heavy imports shimmed; the real `app.py` + `jobs.py` +
  `sessions.py` + `zip_utils.py` + `github_clone.py` driven through the real
  handlers with `fastapi` and the ML modules stubbed (clone failure -> failed
  job, malformed URL -> 400, shared-queue ordering, result shapes); an AST
  check that `jobs.py` logic is unchanged; and a TypeScript type-check of the
  changed frontend files against hand-written `react` stubs (with deliberate
  type errors confirmed to be rejected).
- **Written but not executed:** the rewritten and new tests in
  `tests/test_api.py` and `tests/test_settings_and_github_source.py`.
- **Still to confirm (yours):** the `pytest` runs above; `npm run build`
  with real types; the Analyze page's polling UI in a real browser; both
  invalid-GitHub-URL paths on Train and Analyze (malformed -> inline error;
  well-formed-but-nonexistent -> failed-job message, no traceback); an
  analyze submitted during a training run showing `queued` and then
  proceeding; how long `Score intent` takes with `embedder=real`; and the
  `git ls-files | grep __pycache__` result.
- **Deferred, unchanged:** the React "uncontrolled input became controlled"
  console warning is not fixed. A static read found every `useState` in
  `TrainPage`/`AnalyzePage` already has a defined initial value, so the real
  component stack from the browser console is needed before patching.

## Project completion status

**All 15 phases are implemented.** The pipeline runs from repository
ingestion to a web GUI that trains models, analyzes any repository and
scores natural-language intents against its code graph.

| Phases | What was delivered |
| --- | --- |
| 1-3 | Ingestion, AST parsing, graph construction (globally unique node IDs at real-repo scale, Phase 11) |
| 4-5 | CodeBERT node embeddings, graph + embeddings integration |
| 6-8 | Multi-relational R-GCN, intent encoding and dual-encoder scoring, contrastive training loop |
| 9-10 | Evaluation and ranking metrics; experiments and ablations |
| 11 | Validation on a real codebase (`tenacity`) |
| 12-13 | Commit / release-note mining, interactive cartography, mined-data training, real-embedder revalidation |
| 14 | DAG-orchestrated, cache-aware pipeline with a unified CLI (30/30 orchestrator tests and a real cold-start run against `tenacity`; two bugs found by that run were patched, a third fixed afterwards) |
| 15 | Web GUI: `predict_pretrained()`, model registry (embedder-mismatch refusal, automatic held-out MRR), FastAPI backend, React + TypeScript frontend, background jobs with live logs for `/api/train` **and** `/api/analyze`, GitHub-URL source (live-API bugs found and fixed), settable HF token via httpOnly cookie, zip-slip-safe uploads |

### Final acceptance checklist

Each phase's write-up says exactly which of its checks were run in the
environment that built it and which were not (several sandboxes lacked
`torch`, `fastapi`, network access or a browser). This is the single
consolidated list of what to run to close those out in one pass. Tick each
box after running it.

**Backend (needs `torch`, `fastapi`, `httpx`, `pytest`):**

- [ ] `pytest tests/` - the full default suite (`model` and `real_repo` tests are excluded by `pytest.ini`), including the rewritten and new job-polling tests in `tests/test_api.py` and `tests/test_settings_and_github_source.py`, and the new `log_fn` tests in `tests/test_embeddings.py`
- [ ] `pytest tests/test_settings_and_github_source.py -v` - includes the regression test for the `hf_token`-reaches-`/intent` fix, which was written but never executed
- [ ] `pytest tests/test_api.py -m real_repo` - the slow train end-to-end job-polling tests
- [ ] The three-run caching check from "Phase 14 -> Verification commands" - confirms the Bug 3 fix (a third `--all` run with nothing changed should `[skip]` everything)

**Frontend (needs Node):**

- [ ] `cd frontend && npm install && npm run build` - the type-check against real React types
- [ ] `npm run lint`

**Browser (backend on `:8000`, frontend on `:5173`):**

- [ ] Analyze page: zip and GitHub URL, hash and real embedder - the job log grows and the session appears on completion
- [ ] Invalid GitHub URL, on **Train and Analyze**: a malformed URL (`https://gitlab.com/x/y`) shows an immediate inline error; a well-formed but nonexistent repo (`https://github.com/nobody/nothing`) shows a failed job with a one-line message and no traceback
- [ ] Queueing: start a train, then an analyze - the analyze shows `queued`, then proceeds
- [ ] Train page: live per-epoch log, the zip / GitHub-URL toggle on both pages, the HF token bar, and an end-to-end `POST /api/train` with `github_url` driven through the UI
- [ ] Whether the `Secure` HF-token cookie persists across requests on `http://localhost` in your browser
- [ ] `Score intent` timing with `embedder=real` (see "Known limitations")

**Repository hygiene:**

- [ ] `git ls-files | grep __pycache__` prints nothing (if it does: `git rm -r --cached -- $(git ls-files | grep __pycache__)`); re-run it after any change under `src/embeddings/` or `src/intent/`, where committed bytecode has appeared twice before

### Known limitations

- **Python only**, on purpose - the aim was one language working reliably
  before adding others.
- **Limited training data.** The `tenacity` checkpoint trains on 51 mined
  pairs from one narrow-domain (retry/resilience) repository. It picks up
  retry / timeout / backoff associations; generalization to unrelated
  codebases is unproven.
- **What the experiments do and don't show.** Offline, "training beats no
  training" is supported across three seeds, and "real mined data beats
  simulated per-file grouping" is the clearest result in the project. "The
  R-GCN's relational architecture beats simpler ablations" is *not*
  distinguishable from noise at this scale.
- **Real CodeBERT on `tenacity` is unconfirmed.** `sample_repo` showed a
  large, clean separation with real CodeBERT (MRR 0.707 vs. 0.517
  untrained), but the Phase 14 full-pipeline run used `--embedder hash`, so
  whether that holds at `tenacity` scale is still an open question. The
  check is a re-run with `--embedder real`:
  `python main_pipeline.py --target real_repo/source/tenacity --all --embedder real`.
- **Operational limits of the web app** (built for localhost):
  - jobs and sessions live in memory and are lost on a restart;
  - one shared worker runs one job at a time, so an analyze submitted during
    a training run waits in `queued`;
  - `git clone` output isn't streamed, so a clone shows "cloning..." then
    "done" with nothing in between;
  - GitHub sources are `github.com` only and subject to GitHub's API rate
    limits;
  - no auth, upload limits or scratch-directory cleanup;
  - switching tabs in the GUI unmounts the page and drops an in-flight
    result.
- **`Score intent` with `embedder=real` is probably slow.**
  `score_against_checkpoint()` builds a fresh `IntentEncoder` per call whose
  CodeBERT loads lazily on first use, so each query likely reloads the model.
  This is read from the code, not measured.
- **One known frontend console warning**: React's "component changing an
  uncontrolled input to be controlled". It is not fixed on purpose - a static
  read found every `useState` in `TrainPage`/`AnalyzePage` already has a
  defined initial value, so the real component stack from the browser console
  is needed to find the cause rather than patching a guess.

### Future work

- **Sub-phase 6 remainder:** click-through node details, relation-type
  filtering and saved views on the graph.
- **Sub-phase 7:** multi-repo pretraining - `ModelTrainer` trains against one
  fixed graph per instance, so broader generalization needs a real
  training-loop extension.
- **Sub-phase 8** (only if exposed beyond localhost): auth, upload limits,
  scratch-dir cleanup, checkpoint storage limits.
- **Cache the `IntentEncoder` per session**, so real-embedder intent queries
  stop reloading CodeBERT.
- **Stream `git clone` progress** into the job log, and persist jobs and
  sessions across restarts.
- **Real-embedder revalidation on `tenacity`** (command above), and more
  mined pairs from additional repositories.