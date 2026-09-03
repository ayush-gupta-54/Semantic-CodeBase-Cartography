"""Build the text CodeBERT actually sees for a given graph node.

The existing node schema (from src/parsing/ast_parser.py) is:

    {"id": str, "type": "module"|"class"|"function"|"external",
     "name": str, "file": str|None, "lineno": int|None}

Nothing here duplicates ast_parser.py's job of building the graph. It only
re-reads the *same* source files the graph was built from (each file is
parsed once and cached) to recover the source snippet, signature, and
enclosing-class context for a node that nodes.json itself doesn't store.

If a node's file can't be read/parsed (e.g. "external" nodes, whose file is
None), we degrade gracefully to whatever metadata is available rather than
fabricating source that doesn't exist.
"""
import ast
import os


class _FileCache:
    """Parses each source file at most once and remembers its AST + text."""

    def __init__(self):
        self._cache = {}

    def get(self, filepath):
        if filepath not in self._cache:
            self._cache[filepath] = self._parse(filepath)
        return self._cache[filepath]

    @staticmethod
    def _parse(filepath):
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                source = f.read()
        except OSError as exc:
            return {"source": None, "tree": None, "error": str(exc)}

        try:
            tree = ast.parse(source, filename=filepath)
        except SyntaxError as exc:
            return {"source": source, "tree": None, "error": str(exc)}

        return {"source": source, "tree": tree, "error": None}


def _find_def_node(tree, name, lineno):
    """Find the ClassDef/FunctionDef/AsyncFunctionDef matching name + lineno.

    Matches on both name and line number (not name alone) since a project can
    reuse a function/class name in different scopes.
    """
    target_types = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, target_types) and node.name == name and node.lineno == lineno:
            return node
    return None


def _build_signature(def_node):
    if not isinstance(def_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    try:
        args = ast.unparse(def_node.args) if hasattr(ast, "unparse") else ""
    except Exception:
        args = ""
    prefix = "async def" if isinstance(def_node, ast.AsyncFunctionDef) else "def"
    return f"{prefix} {def_node.name}({args})"


def _find_parent_class_name(node, edges_by_target):
    """Look up whether a 'contains' edge from a class points at this node."""
    if not edges_by_target:
        return None
    for edge in edges_by_target.get(node["id"], []):
        if edge["relation"] == "contains" and edge["source"].startswith("class:"):
            # class node ids look like "class:module.ClassName"
            return edge["source"].split(".")[-1]
    return None


def index_edges_by_target(edges):
    """Group edges by target node id, for cheap parent-class lookups."""
    index = {}
    for edge in edges:
        index.setdefault(edge["target"], []).append(edge)
    return index


def build_node_text(node, edges_by_target=None, file_cache=None, repo_root="."):
    """Construct the CodeBERT input text for one node.

    Returns (text, had_source: bool) - had_source is False when no real
    source snippet could be recovered (e.g. external nodes, unreadable
    files, or a node whose definition couldn't be relocated in the file).
    """
    file_cache = file_cache if file_cache is not None else _FileCache()

    lines = [
        f"Node type: {node.get('type')}",
        f"Name: {node.get('name')}",
    ]

    node_file = node.get("file")
    lineno = node.get("lineno")

    if node_file:
        lines.insert(0, f"File: {node_file}")

    parent_class = _find_parent_class_name(node, edges_by_target)
    if parent_class:
        lines.append(f"Class: {parent_class}")

    source_snippet = None
    signature = None

    if node_file and lineno:
        # Nodes are stored with paths as written at graph-build time; also try
        # resolving relative to repo_root in case the working directory differs.
        candidate_paths = [node_file]
        if not os.path.isabs(node_file):
            candidate_paths.append(os.path.join(repo_root, node_file))

        parsed = None
        for path in candidate_paths:
            if os.path.exists(path):
                parsed = file_cache.get(path)
                break

        if parsed and parsed["tree"] is not None:
            def_node = _find_def_node(parsed["tree"], node["name"], lineno)
            if def_node is not None:
                signature = _build_signature(def_node)
                if hasattr(ast, "get_source_segment"):
                    source_snippet = ast.get_source_segment(parsed["source"], def_node)

    if signature:
        lines.append(f"Signature: {signature}")

    if source_snippet:
        lines.append("")
        lines.append("Source:")
        lines.append(source_snippet)

    return "\n".join(lines), source_snippet is not None
