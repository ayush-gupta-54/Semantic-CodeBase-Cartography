"""Interactive standalone HTML cartography renderer using PyVis."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Mapping, Sequence


def _score_color(score: float, lo: float, hi: float) -> str:
    """Map a score to a white -> yellow -> orange -> red heat scale."""
    if hi <= lo:
        t = 0.0
    else:
        t = max(0.0, min(1.0, (score - lo) / (hi - lo)))
    if t < 0.5:
        u = t / 0.5
        r, g, b = 255, 255, int(255 * (1 - u))
    else:
        u = (t - 0.5) / 0.5
        r, g, b = 255, int(255 * (1 - u)), 0
    return f"#{r:02x}{g:02x}{b:02x}"


def _load_graph(graph_data):
    if isinstance(graph_data, (str, os.PathLike)):
        with open(graph_data, "r", encoding="utf-8") as f:
            return json.load(f)
    return graph_data


def render_cartography_map(
    graph_data,
    predictions,
    output_html_path,
    title: str = "Semantic Codebase Cartography",
):
    """Render graph nodes/edges and prediction scores into standalone HTML.

    graph_data may be a dict with ``nodes`` and ``edges`` or a path to a JSON
    graph file. predictions may be a dict {node_id: score} or a ranked
    sequence [(node_id, score), ...].
    """
    try:
        from pyvis.network import Network
    except ImportError as exc:
        raise ImportError("Phase 12 visualization requires 'pyvis'.") from exc

    graph = _load_graph(graph_data)
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    if isinstance(predictions, Mapping):
        score_map = {str(k): float(v) for k, v in predictions.items()}
    else:
        score_map = {str(k): float(v) for k, v in predictions}

    ordered_scores = sorted(score_map.items(), key=lambda x: (-x[1], x[0]))
    ranks = {node_id: i + 1 for i, (node_id, _) in enumerate(ordered_scores)}
    values = list(score_map.values())
    lo, hi = (min(values), max(values)) if values else (0.0, 1.0)

    net = Network(
        height="780px",
        width="100%",
        bgcolor="#111827",
        font_color="#f9fafb",
        directed=True,
        notebook=False,
    )
    net.set_options("""
    {
      "physics": {
        "enabled": true,
        "stabilization": {"enabled": true, "iterations": 300}
      },
      "interaction": {
        "hover": true,
        "navigationButtons": true,
        "keyboard": true
      },
      "edges": {
        "arrows": {"to": {"enabled": true, "scaleFactor": 0.5}},
        "smooth": {"type": "dynamic"}
      }
    }
    """)

    module_colors = {}
    palette = ["#60a5fa", "#34d399", "#c084fc",
               "#fbbf24", "#f472b6", "#22d3ee"]
    for node in nodes:
        node_id = str(node["id"])
        file_path = str(node.get("file", ""))
        module = file_path.split("/")[-2] if "/" in file_path else file_path
        if module not in module_colors:
            module_colors[module] = palette[len(module_colors) % len(palette)]

        score = score_map.get(node_id)
        if score is None:
            color = module_colors[module]
            size = 12
            label = str(node.get("name") or node_id)
            title_html = (
                f"{label}\n"
                f"Type: {node.get('type', '')}\n"
                f"File: {file_path}\n"
                f"Line: {node.get('lineno', '')}\n"
                f"Prediction score: not ranked"
            )
        else:
            color = _score_color(score, lo, hi)
            size = 12 + 22 * \
                (0.25 + 0.75 * max(0.0, min(1.0, (score - lo) / max(hi - lo, 1e-9))))
            label = f"{node.get('name', node_id)}  #{ranks[node_id]}"
            title_html = (
                f"{node.get('name', node_id)}\n"
                f"Type: {node.get('type', '')}\n"
                f"File: {file_path}\n"
                f"Line: {node.get('lineno', '')}\n"
                f"Rank: #{ranks[node_id]}\n"
                f"Score: {score:.4f}"
            )

        net.add_node(
            node_id,
            label=label,
            title=title_html,
            color=color,
            size=size,
            borderWidth=2 if score is not None else 1,
        )

    for edge in edges:
        source = str(edge.get("source"))
        target = str(edge.get("target"))
        if source in {str(n["id"]) for n in nodes} and target in {str(n["id"]) for n in nodes}:
            net.add_edge(
                source,
                target,
                label=str(edge.get("relation", "")),
                title=f"Relation: {edge.get('relation', '')}",
            )

    output = Path(output_html_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    net.write_html(str(output), notebook=False, open_browser=False)
    return str(output)
