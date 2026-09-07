"""Optional Streamlit dashboard for Phase 12 cartography."""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from src.intent.intent_encoder import IntentEncoder
from src.intent.prediction_head import IntentProjectionHead
from src.gnn.graph_dataset import load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.visualization.cartographer_ui import render_cartography_map


st.set_page_config(page_title="Semantic Codebase Cartography", layout="wide")
st.title("Semantic Codebase Cartography")
st.caption("Enter a natural-language intent to inspect the predicted code blast radius.")

GRAPH_DIR = "data/real_repo/graphs"
EMBEDDING_DIR = "data/real_repo/embeddings"
OUTPUT = "data/visualization/cartography_map.html"

intent = st.text_input("Intent", "Add retry timeout support")

if st.button("Generate cartography map"):
    graph = load_graph_dataset(GRAPH_DIR, EMBEDDING_DIR)
    rgcn = RGCNModel(relations=graph.relations, input_dim=graph.features.shape[1])
    head = IntentProjectionHead(intent_dim=768, gnn_dim=rgcn.layers[-1].self_transform.out_features)
    encoder = IntentEncoder()

    with st.spinner("Computing semantic blast radius..."):
        node_repr = rgcn(graph.features, graph.edge_index_by_relation)
        intent_vector = encoder.encode(intent)
        scores = head.score(intent_vector, node_repr, method="cosine").detach().cpu().tolist()

    predictions = sorted(
        zip(graph.node_ids, scores),
        key=lambda p: p[1],
        reverse=True,
    )

    graph_path = Path(GRAPH_DIR) / "graph.json"
    if graph_path.exists():
        graph_data = json.loads(graph_path.read_text(encoding="utf-8"))
    else:
        graph_data = {
            "nodes": json.loads((Path(GRAPH_DIR) / "nodes.json").read_text(encoding="utf-8")),
            "edges": json.loads((Path(GRAPH_DIR) / "edges.json").read_text(encoding="utf-8")),
        }

    render_cartography_map(graph_data, predictions, OUTPUT, title=intent)
    st.success(f"Map written to {OUTPUT}")
    st.components.v1.html(Path(OUTPUT).read_text(encoding="utf-8"), height=820, scrolling=True)
