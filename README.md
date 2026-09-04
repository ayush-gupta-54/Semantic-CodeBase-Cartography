# Semantic Codebase Cartography

## Project status

| Phase                              | Status         |
| ----------------------------------- | -------------- |
| 1. Repository ingestion             | ✅ Complete     |
| 2. Code parsing                     | ✅ Complete     |
| 3. Graph construction               | ✅ Complete     |
| 4. CodeBERT embeddings              | ✅ Complete (includes Phase 5, graph+embeddings integration) |
| 5. Graph + embeddings               | ✅ Integrated into Phase 4 |
| 6. Multi-relational GNN             | ✅ Complete     |
| 7. Intent encoding                  | ⬜ Not started  |
| 8. Intent → dependency prediction   | ⬜ Not started  |
| 9. Evaluation                       | ⬜ Not started  |
| 10. Experiments + ablations         | ⬜ Not started  |

Pipeline so far:

```
Repository -> Parser -> Nodes + Relations -> Graph -> CodeBERT embeddings -> R-GCN
```

Nothing here trains a model yet — Phase 4 only *encodes* each existing graph
node into a fixed vector, and Phase 6's R-GCN forward pass is untrained
(randomly initialized weights). Phase 6 consumes the CodeBERT vectors as its
input node features and produces refined, relation-aware representations;
a future training loop and prediction head (Phases 7+) are what will
actually learn from data.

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

## Running it

```bash
pip install -r requirements.txt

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

## What's deliberately NOT here yet

Per the phased plan, everything below comes *after* Phase 6:

- Intent encoding (`src/intent/`)
- Dependency/relevance prediction (`src/prediction/`)
- Evaluation metrics (`src/evaluation/`)
- Any training loop, loss function, or optimizer for the R-GCN itself

Add those folders only once you're ready to build each phase — the
structure in the original architecture notes shows where each will go.
