"""
Milestone 1: prove the base pipeline works before touching CodeBERT or the GNN.

    Repository -> Parser -> Nodes + Relations -> Graph -> Visualize

Usage:
    python main.py <path_to_python_repo>
    python main.py sample_repo        # try it on the bundled example first
"""
import sys

from src.graph.graph_builder import build_graph
from src.graph.graph_exporter import export_graph_image, export_json


def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_python_repo>")
        sys.exit(1)

    root_dir = sys.argv[1]
    print(f"Parsing repository: {root_dir}")

    graph = build_graph(root_dir)
    print(f"Found {len(graph['nodes'])} nodes and {len(graph['edges'])} edges")

    export_json(graph, "data/graphs")
    export_graph_image(graph, "data/graphs/graph.png")

    print("\nSample nodes:")
    for node in graph["nodes"][:10]:
        print(f"  [{node['type']}] {node['name']}")

    print("\nSample edges:")
    for edge in graph["edges"][:10]:
        print(f"  {edge['source']} --{edge['relation']}--> {edge['target']}")


if __name__ == "__main__":
    main()
