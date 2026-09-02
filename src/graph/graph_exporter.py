"""Export a graph to JSON, and optionally to a PNG for visual inspection."""
import json
import os


def export_json(graph, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "nodes.json"), "w") as f:
        json.dump(graph["nodes"], f, indent=2)
    with open(os.path.join(output_dir, "edges.json"), "w") as f:
        json.dump(graph["edges"], f, indent=2)


def export_graph_image(graph, output_path):
    """Draw the graph with networkx + matplotlib. Skips quietly if they aren't installed."""
    try:
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError:
        print("networkx/matplotlib not installed - skipping image export (pip install -r requirements.txt)")
        return

    G = nx.DiGraph()
    for node in graph["nodes"]:
        G.add_node(node["id"], label=node["name"], type=node["type"])
    for edge in graph["edges"]:
        G.add_edge(edge["source"], edge["target"], relation=edge["relation"])

    colors = {"module": "#a6cee3", "class": "#b2df8a", "function": "#fb9a99", "external": "#d9d9d9"}
    node_colors = [colors.get(G.nodes[n]["type"], "#ffffff") for n in G.nodes]
    labels = {n: G.nodes[n]["label"] for n in G.nodes}

    plt.figure(figsize=(14, 10))
    pos = nx.spring_layout(G, k=0.6, seed=42)
    nx.draw(G, pos, node_color=node_colors, with_labels=True, labels=labels, node_size=800, font_size=7, arrows=True)
    edge_labels = {(u, v): d["relation"] for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=6)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Graph image saved to {output_path}")
