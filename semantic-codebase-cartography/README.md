# Semantic Codebase Cartography — Milestone 1

This is the **first, deliberately small** milestone of the project. Per the
project plan, this proves the base pipeline works before any CodeBERT or GNN
code is added:

```
Repository -> Parser -> Nodes + Relations -> Graph -> Visualize
```

Nothing here trains a model yet — it only builds and visualizes the
multi-relational code graph, which every later phase (embeddings, GNN,
intent, prediction) will build on top of.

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

## Running it

```bash
pip install -r requirements.txt

# try it on the bundled example first
python main.py sample_repo

# then point it at a real repo
python main.py /path/to/some/python/project
```

Output goes to `data/graphs/`: `nodes.json`, `edges.json`, and `graph.png`.

## What's deliberately NOT here yet

Per the phased plan, everything below comes *after* this graph pipeline is
solid:

- CodeBERT embeddings (`src/embeddings/`)
- The multi-relational GNN (`src/gnn/`)
- Intent encoding (`src/intent/`)
- Dependency/relevance prediction (`src/prediction/`)
- Evaluation metrics (`src/evaluation/`)

Add those folders only once you're ready to build each phase — the
structure in the original architecture notes shows where each will go.
