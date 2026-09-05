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
| 7. Intent encoding                  | ✅ Complete     |
| 8. Intent → dependency prediction   | ✅ Complete     |
| 9. Evaluation                       | ✅ Complete     |
| 10. Experiments + ablations         | ⬜ Not started  |

Pipeline so far:

```
Repository -> Parser -> Nodes + Relations -> Graph -> CodeBERT embeddings -> R-GCN
                                                                                 |
                                                                                 v
                              Natural-language intent -> CodeBERT -> Projection -> Relevance scores
```

Phase 4 *encodes* each existing graph node into a fixed vector; Phase 6's
R-GCN and Phase 7's projection layer started out randomly initialized.
Phase 6 consumes the CodeBERT vectors as its input node features and
produces refined, relation-aware representations; Phase 7 reuses the same
CodeBERT model to encode a natural-language *intent* into that same 768-dim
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
  node embedding *before* any projection happens, which is what makes a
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
  logits: cosine keeps *displayed* relevance scores in a fixed,
  interpretable `[-1, 1]` range regardless of how the projection head's
  output magnitude evolves during training, which matters for a
  human-facing ranked list. The *relative ordering* nodes get from cosine
  vs. dot product is usually similar once a model is trained (dot product
  additionally weights by each node's representation norm), so this is a
  judgment call, not a correctness issue — `method="dot"` is still available
  on `score()` for anyone who wants inference to match training exactly.

#### Negative sampling

For every positive node an intent targets, `sample_negatives()`
(`src/training/loss.py`) draws `num_negatives` random node ids that are
**not** in that intent's positive set. "Not a positive target for this
intent" is a *label-space* notion, not a *graph-connectivity* one: a sampled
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
- **Reciprocal Rank / MRR** — `1 / rank` of the *first* relevant node in
  the ranking (`0.0` if none appear at all); MRR macro-averages this
  across multiple queries. Rewards getting *any* relevant result near the
  top, unlike precision/recall which count *how many*.

### Held-out dataset (`src/evaluation/eval_dataset.py`)

Two sources, combined by default into 6 held-out pairs for `sample_repo`:

1. **Synthetic pairs** (2 pairs) — the *same* `generate_simulated_pairs()`
   generator Phase 8 trains on, but seeded differently
   (`DEFAULT_HOLDOUT_SEED=1` vs. training's `seed=42`). This tests *novel
   phrasing* of an intent about a file the model saw positives for during
   training. `assert_disjoint_from_training()` verifies (by exact intent
   text) that these never literally repeat a training-seed intent.
2. **Hand-crafted pairs** (4 pairs) — written specifically for
   `sample_repo`'s 8 nodes, covering ground the synthetic generator
   structurally cannot: a function never used as training's *sole*
   positive (`verify_password`), and two genuinely **cross-module**
   intents whose ground truth spans both `auth.py` and `database.py` —
   `generate_simulated_pairs()` only ever samples positives from a single
   file, so no training pair looks like this.

**Important caveat on "held-out."** Axis 1 above (novel phrasing) does
*not* guarantee disjoint *ground truth* — a differently-worded intent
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
  cosine similarity, a *different, untrained-for* objective, would measure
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

| Metric | Untrained | Trained | Δ | Δ% |
|---|---|---|---|---|
| Precision@1 | 0.5000 | 0.1667 | −0.3333 | −66.7% |
| Recall@1    | 0.1806 | 0.1667 | −0.0139 | −7.7% |
| Precision@3 | 0.2778 | 0.2222 | −0.0556 | −20.0% |
| Recall@3    | 0.3889 | 0.3056 | −0.0833 | −21.4% |
| Precision@5 | 0.2333 | 0.2333 | 0.0000 | 0.0% |
| Recall@5    | 0.6111 | 0.6111 | 0.0000 | 0.0% |
| **MRR**     | **0.6250** | **0.4014** | **−0.2236** | **−35.8%** |

Full test suite: **105 passed, 5 deselected** (the deselected tests are
`@pytest.mark.model` — real CodeBERT, gated on `huggingface.co` access,
same convention as Phases 4/7/8).

### Generalization vs. memorization analysis

**The trained checkpoint performs *worse* than an untrained, randomly
initialized model on the held-out set — across every metric except a tie
at K=5.** This is a real, measured result, not a bug in the evaluation
code, and it's worth understanding *why* rather than just reporting the
number:

1. **The training signal itself was almost certainly intent-blind.** The
   two Phase 8 training pairs are `"Update auth implementation"` and
   `"Add a new feature to database"`. Under the same length-based
   `FakeEmbedder` Phase 8's own end-to-end verification run used to produce
   this repo's checkpoint (see "End-to-end verification (Phase 8)" above —
   it explicitly saved checkpoints from that run, and this environment has
   no `huggingface.co` access at all, so a length-based stand-in is the
   only thing that *could* have produced these checkpoint files here), the
   cosine similarity between those two training intents' vectors is
   **exactly 1.0** — verified directly: two positive scalar multiples of
   the same direction are always perfectly collinear, regardless of the
   text's actual content. If that's what trained this checkpoint, the
   model never received two distinguishable intents during training at
   all — only "there exist ~3 specific nodes that should score high for
   *the* one input direction." (We can't inspect the checkpoint's own
   training run directly to confirm this with certainty, but the
   circumstantial evidence — matching seeds, matching pairs, no
   alternative network-accessible encoder — is strong.)
2. **This predicts exactly the failure mode we measured.** Mean pairwise
   cosine similarity among the 8 nodes' representations is **0.65** for
   the untrained baseline and **0.80** for the trained checkpoint — training
   made the node representations *more* collinear, not less. A BCE loss
   trained against one fixed input direction doesn't need to learn
   per-intent structure to minimize itself; it only needs to find *a*
   direction that ranks a handful of "generically positive" nodes above
   everything else. That's memorization of "which nodes were positive
   during training," not intent-conditioned relevance — and it actively
   *hurts* performance on held-out intents that target different nodes,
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
   question:** (a) re-run Phase 8 training with the *real* `CodeBERTEmbedder`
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

## What's deliberately NOT here yet

Per the phased plan, everything below comes *after* Phase 9:

- Experiments + ablations (Phase 10) — e.g. re-training with a real
  intent encoder and a larger training set, per the generalization
  analysis above.

Add those once you're ready to build each phase — the structure in the
original architecture notes shows where each will go.
