"""Phase 12 end-to-end real-repository cartography pipeline."""
from __future__ import annotations

import json
import os
from pathlib import Path

import torch

from src.gnn.graph_dataset import load_graph_dataset
from src.gnn.rgcn import RGCNModel
from src.intent.intent_encoder import IntentEncoder
from src.mining.commit_miner import build_dataset, deterministic_split, save_dataset
from src.real_repo.pipeline import DEFAULT_SOURCE_DIR, DEFAULT_DATA_ROOT
from src.training.trainer import build_default_trainer
from src.visualization.cartographer_ui import render_cartography_map


def _graph_data(graph_dir: str) -> dict:
    with open(os.path.join(graph_dir, "nodes.json"), "r", encoding="utf-8") as f:
        nodes = json.load(f)
    with open(os.path.join(graph_dir, "edges.json"), "r", encoding="utf-8") as f:
        edges = json.load(f)
    return {"nodes": nodes, "edges": edges}


def mine_training_data(
    source_repo: str = "real_repo/source/tenacity",
    data_root: str = DEFAULT_DATA_ROOT,
    max_nodes: int = 10,
):
    nodes_path = os.path.join(data_root, "graphs", "nodes.json")
    pairs = build_dataset(source_repo, nodes_path, max_nodes=max_nodes)
    save_dataset(pairs, os.path.join(data_root, "mined_pairs.json"))
    train_pairs, test_pairs = deterministic_split(pairs)
    return pairs, train_pairs, test_pairs


def train_on_mined_pairs(
    train_pairs,
    data_root: str = DEFAULT_DATA_ROOT,
    epochs: int = 5,
    seed: int = 42,
):
    trainer = build_default_trainer(
        graph_dir=os.path.join(data_root, "graphs"),
        embedding_dir=os.path.join(data_root, "embeddings"),
        checkpoint_dir=os.path.join(data_root, "checkpoints"),
        seed=seed,
    )
    losses = trainer.train(train_pairs, epochs=epochs, verbose=False)
    trainer.save()
    return trainer, losses


def predict_with_trained_trainer(trainer, intent_text: str):
    """Score an intent against live trained RGCN representations."""
    trainer.rgcn_model.eval()
    trainer.prediction_head.eval()
    intent_vector = trainer.intent_encoder.encode(intent_text)

    with torch.no_grad():
        node_repr = trainer.rgcn_model(
            trainer.graph.features,
            trainer.graph.edge_index_by_relation,
        )
        scores = trainer.prediction_head.score(
            intent_vector, node_repr, method="cosine"
        )

    return sorted(
        zip(trainer.graph.node_ids, scores.detach().cpu().tolist()),
        key=lambda p: p[1],
        reverse=True,
    )


def run_cartography(
    intent_text: str = "Add retry timeout support",
    source_repo: str = "real_repo/source/tenacity",
    data_root: str = DEFAULT_DATA_ROOT,
    epochs: int = 5,
    seed: int = 42,
    output_html: str | None = None,
):
    pairs, train_pairs, test_pairs = mine_training_data(source_repo, data_root)
    if not train_pairs:
        raise ValueError("No mined training pairs were available.")

    trainer, losses = train_on_mined_pairs(
        train_pairs, data_root=data_root, epochs=epochs, seed=seed
    )
    predictions = predict_with_trained_trainer(trainer, intent_text)

    graph = _graph_data(os.path.join(data_root, "graphs"))
    output_html = output_html or os.path.join(
        data_root, "cartography_map.html"
    )
    render_cartography_map(graph, predictions, output_html, title=intent_text)

    return {
        "num_pairs": len(pairs),
        "num_train_pairs": len(train_pairs),
        "num_test_pairs": len(test_pairs),
        "epoch_losses": losses,
        "predictions": predictions,
        "output_html": output_html,
    }


if __name__ == "__main__":
    result = run_cartography()
    print(
        f"Mined {result['num_pairs']} pairs; "
        f"trained on {result['num_train_pairs']}; "
        f"map: {result['output_html']}"
    )
