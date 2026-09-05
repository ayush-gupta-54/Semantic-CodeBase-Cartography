"""Phase 10 architectural ablations: four model configurations that isolate
one architectural factor at a time, all built by composing Phases 4-8's
existing, unmodified classes - no new model code, only new *arrangements*
of the existing GraphData / RGCNModel / IntentProjectionHead pieces.

Each config changes exactly one thing relative to the Full Model, so a
metric delta can be attributed to that one factor:

    Config                      | Relations         | Features         | Trained?
    ----------------------------|--------------------|------------------|----------
    Full Model                  | heterogeneous (Wr) | CodeBERT (768d)  | yes
    Ablation 1: Homogeneous GCN | single shared W    | CodeBERT (768d)  | yes
    Ablation 2: One-Hot Features| heterogeneous (Wr) | one-hot (Nd)     | yes
    Ablation 3: Untrained       | heterogeneous (Wr) | CodeBERT (768d)  | no

Ablation 1 changes relations only (features held fixed) to isolate the
value of relation-specific message passing. Ablation 2 changes features
only (relations held fixed) to isolate the value of transformer semantics.
Ablation 3 changes neither architecture - it's the Full Model's own
untrained starting point, to show what training itself contributes.
"""
from dataclasses import dataclass

import torch

from src.gnn.graph_dataset import DEFAULT_EMBEDDING_DIR, DEFAULT_GRAPH_DIR, GraphData, load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.intent.prediction_head import IntentProjectionHead

HOMOGENEOUS_RELATION_NAME = "all"
DEFAULT_GNN_DIM = 128


@dataclass
class AblationConfig:
    """One ablation's (name, graph, rgcn_model, prediction_head, trainable).

    `trainable=False` means run_ablations.py evaluates this config exactly
    as constructed (random initialization), never calling ModelTrainer on
    it - that's what makes it a meaningful "before training" baseline
    rather than just another trained variant.
    """

    name: str
    graph: GraphData
    rgcn_model: RGCNModel
    prediction_head: IntentProjectionHead
    trainable: bool
    description: str = ""


def _merge_relations_to_homogeneous(graph):
    """Build a new GraphData identical to `graph` except every relation's
    edges are merged into a single relation ("all"), so a homogeneous GCN
    ablation can reuse RGCNModel/RGCNLayer unchanged - a single relation is
    architecturally exactly a homogeneous GCN (one shared W, one shared
    self-loop transform, mean-aggregated), so no separate model class is
    needed to isolate this factor.
    """
    all_edges = [
        edge_index
        for edge_index in graph.edge_index_by_relation.values()
        if edge_index is not None and edge_index.numel() > 0
    ]
    merged = torch.cat(all_edges, dim=1) if all_edges else torch.empty((2, 0), dtype=torch.long)

    return GraphData(
        node_ids=graph.node_ids,
        node_id_to_index=graph.node_id_to_index,
        features=graph.features,
        edge_index_by_relation={HOMOGENEOUS_RELATION_NAME: merged},
        relations=[HOMOGENEOUS_RELATION_NAME],
    )


def _one_hot_features(graph):
    """Build a new GraphData identical to `graph` except `features` is
    replaced by an (N, N) identity matrix - each node gets a unique,
    orthogonal, but entirely non-semantic feature vector. This isolates
    "does the model need real code semantics" from "does it need *some*
    way to distinguish nodes at all" - a static one-hot still lets the
    R-GCN propagate structural (graph-topology) information, it just
    carries no information about what a node's code actually does.
    """
    one_hot = torch.eye(graph.num_nodes, dtype=torch.float32)
    return GraphData(
        node_ids=graph.node_ids,
        node_id_to_index=graph.node_id_to_index,
        features=one_hot,
        edge_index_by_relation=graph.edge_index_by_relation,
        relations=graph.relations,
    )


def _build_rgcn_and_head(graph, gnn_dim=DEFAULT_GNN_DIM):
    rgcn_model = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1], output_dim=gnn_dim)
    prediction_head = IntentProjectionHead(intent_dim=768, gnn_dim=gnn_dim)
    return rgcn_model, prediction_head


def build_full_model_config(graph_dir=DEFAULT_GRAPH_DIR, embedding_dir=DEFAULT_EMBEDDING_DIR, graph=None, seed=None):
    """The full proposed architecture: heterogeneous R-GCN over CodeBERT
    features, trained. Every other ablation is a one-factor deviation from
    this configuration."""
    if seed is not None:
        torch.manual_seed(seed)
    graph = graph if graph is not None else load_graph_dataset(graph_dir, embedding_dir)
    rgcn_model, prediction_head = _build_rgcn_and_head(graph)
    return AblationConfig(
        name="Full Model (CodeBERT + R-GCN)",
        graph=graph,
        rgcn_model=rgcn_model,
        prediction_head=prediction_head,
        trainable=True,
        description="Heterogeneous relation-specific message passing over CodeBERT features, contrastively trained.",
    )


def build_homogeneous_gcn_config(graph_dir=DEFAULT_GRAPH_DIR, embedding_dir=DEFAULT_EMBEDDING_DIR, graph=None, seed=None):
    """Ablation 1: replace relation-specific W_r with one shared weight
    matrix across all edge types - CodeBERT features unchanged. Isolates
    the value of heterogeneous edge-type modeling."""
    if seed is not None:
        torch.manual_seed(seed)
    base_graph = graph if graph is not None else load_graph_dataset(graph_dir, embedding_dir)
    homogeneous_graph = _merge_relations_to_homogeneous(base_graph)
    rgcn_model, prediction_head = _build_rgcn_and_head(homogeneous_graph)
    return AblationConfig(
        name="Ablation 1: Homogeneous GCN",
        graph=homogeneous_graph,
        rgcn_model=rgcn_model,
        prediction_head=prediction_head,
        trainable=True,
        description="Single shared weight matrix across all edge types (contains/calls/imports/inherits merged), CodeBERT features unchanged.",
    )


def build_one_hot_features_config(graph_dir=DEFAULT_GRAPH_DIR, embedding_dir=DEFAULT_EMBEDDING_DIR, graph=None, seed=None):
    """Ablation 2: replace CodeBERT features with a static one-hot identity
    matrix - relation structure unchanged. Isolates the value of
    transformer-based semantic features versus a purely structural,
    content-blind signal."""
    if seed is not None:
        torch.manual_seed(seed)
    base_graph = graph if graph is not None else load_graph_dataset(graph_dir, embedding_dir)
    one_hot_graph = _one_hot_features(base_graph)
    rgcn_model, prediction_head = _build_rgcn_and_head(one_hot_graph)
    return AblationConfig(
        name="Ablation 2: One-Hot Features",
        graph=one_hot_graph,
        rgcn_model=rgcn_model,
        prediction_head=prediction_head,
        trainable=True,
        description="Static one-hot node features (no code semantics) in place of CodeBERT, heterogeneous R-GCN unchanged.",
    )


def build_untrained_baseline_config(graph_dir=DEFAULT_GRAPH_DIR, embedding_dir=DEFAULT_EMBEDDING_DIR, graph=None, seed=None):
    """Ablation 3: the Full Model's own architecture, left at its random
    initialization - never passed to a trainer. Isolates what contrastive
    training itself contributes, independent of any architecture choice."""
    if seed is not None:
        torch.manual_seed(seed)
    graph = graph if graph is not None else load_graph_dataset(graph_dir, embedding_dir)
    rgcn_model, prediction_head = _build_rgcn_and_head(graph)
    return AblationConfig(
        name="Ablation 3: Untrained Baseline",
        graph=graph,
        rgcn_model=rgcn_model,
        prediction_head=prediction_head,
        trainable=False,
        description="Full Model's architecture at random initialization - never trained.",
    )


def build_all_ablation_configs(graph_dir=DEFAULT_GRAPH_DIR, embedding_dir=DEFAULT_EMBEDDING_DIR, seed=None):
    """Convenience: load the graph once and build all four configs against
    it, in report order (Full Model first, Untrained Baseline last).

    A shared base `graph` object is loaded once and passed into every
    builder - `load_graph_dataset()` is deterministic and read-only, so
    loading it once vs. four times changes nothing about the resulting
    configs, it just avoids redundant file I/O.
    """
    base_graph = load_graph_dataset(graph_dir, embedding_dir)
    return [
        build_full_model_config(graph=base_graph, seed=seed),
        build_homogeneous_gcn_config(graph=base_graph, seed=seed),
        build_one_hot_features_config(graph=base_graph, seed=seed),
        build_untrained_baseline_config(graph=base_graph, seed=seed),
    ]
