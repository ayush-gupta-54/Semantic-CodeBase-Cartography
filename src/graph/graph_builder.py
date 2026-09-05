"""Combine per-file parse results into a single project-wide multi-relational graph."""
from src.ingestion.repository_loader import load_python_files
from src.parsing.ast_parser import parse_file


def build_graph(root_dir):
    py_files = sorted(load_python_files(root_dir))

    all_nodes = []
    all_edges = []
    for filepath in py_files:
        result = parse_file(filepath, repo_root=root_dir)
        all_nodes.extend(result["nodes"])
        all_edges.extend(result["edges"])

    # index every known node by its short name so "unresolved:" call/import
    # targets can be matched against real nodes found anywhere in the project
    name_index = {}
    for node in all_nodes:
        name_index.setdefault(node["name"], []).append(node["id"])

    resolved_edges = []
    external_nodes = {}
    for edge in all_edges:
        target = edge["target"]
        if not target.startswith("unresolved:"):
            resolved_edges.append(edge)
            continue

        target_name = target.split(":", 1)[1].split(".")[-1]
        candidates = name_index.get(target_name)
        if candidates:
            # ambiguous name collisions just take the first match for this milestone
            resolved_edges.append({**edge, "target": candidates[0]})
        else:
            ext_id = f"external:{target_name}"
            external_nodes.setdefault(
                ext_id, {"id": ext_id, "type": "external", "name": target_name, "file": None, "lineno": None}
            )
            resolved_edges.append({**edge, "target": ext_id})

    all_nodes.extend(external_nodes.values())
    return {"nodes": all_nodes, "edges": resolved_edges}
