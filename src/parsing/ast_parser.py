"""Extract code entities and relations from a single Python file using the ast module.

Phase 11 fix (see README.md, "Phase 11: Real Codebase Validation" -> "Parser
surgery"): node IDs are now qualified by the file's *full relative path*
(not just its basename) and by the *entire enclosing scope chain* (not just
the module), because sample_repo's flat, two-file, no-nested-classes layout
never exercised the case where this matters. A real multi-package repo
almost always has repeated basenames (every package's __init__.py) and
repeated method names across different classes (__init__ above all) - both
previously collapsed into colliding node IDs, which EmbeddingStore/
node_embedder's duplicate-ID checks would reject outright the first time
Phase 4 ran on such a repo.
"""
import ast
import logging
import os

logger = logging.getLogger(__name__)


def _module_path(filepath, repo_root):
    """Dotted module path relative to repo_root, e.g.
    ('tenacity/asyncio/__init__.py', 'tenacity') -> 'asyncio.__init__'.

    `__init__` is kept explicit (not collapsed to its package name) - doing
    that collapse would just trade one collision risk (repeated basenames)
    for a different one (a package's __init__ colliding with a
    same-named top-level module), so the literal relative path is the only
    representation that's unique by construction.

    Falls back to the plain basename (Phase 1-3's original behavior) when
    `repo_root` isn't given, so any caller that hasn't been updated to pass
    it keeps working exactly as before.
    """
    if repo_root is None:
        return os.path.splitext(os.path.basename(filepath))[0]

    rel = os.path.relpath(filepath, repo_root)
    rel = os.path.splitext(rel)[0]
    return rel.replace(os.sep, ".").replace("/", ".")


def parse_file(filepath, repo_root=None):
    """
    Parse one Python file and return:
      {
        "nodes": [ {id, type, name, file, lineno}, ... ],
        "edges": [ {source, target, relation}, ... ]
      }
    Call/import targets that can't be resolved yet are prefixed "unresolved:" -
    graph_builder.py resolves them once it sees the whole project.

    `repo_root`, if given, makes node IDs unique across an entire project:
    the module ID is the file's path relative to `repo_root` (not just its
    basename), and every class/function ID is qualified by its full
    enclosing scope chain (not just the module) - so
    `pkg/a.py`'s `class Foo: def bar(self): ...` and `pkg/b.py`'s
    `class Foo: def bar(self): ...` get distinct IDs, and so do a file's two
    different classes that both happen to define `__init__`. Omitting
    `repo_root` preserves Phase 1-3's original basename-only behavior.
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        source = f.read()

    try:
        tree = ast.parse(source, filename=filepath)
    except SyntaxError as exc:
        logger.warning("Skipping %s: syntax error (%s)", filepath, exc)
        return {"nodes": [], "edges": []}

    module_path = _module_path(filepath, repo_root)
    module_id = f"module:{module_path}"
    module_short_name = os.path.splitext(os.path.basename(filepath))[0]

    nodes = [{"id": module_id, "type": "module", "name": module_short_name, "file": filepath, "lineno": 0}]
    edges = []
    scope_stack = [module_id]  # tracks current enclosing node's full ID, for "contains" edges
    name_stack = []  # tracks current enclosing scope's plain name segments, for qualified IDs
    seen_ids = {}  # disambiguates genuine same-scope name collisions - see _unique_id below

    def _unique_id(candidate_id):
        """Path + scope qualification still collides for two real, legal
        Python constructs that share the exact same name in the exact same
        scope: `@typing.overload`-stubbed function signatures (multiple
        `def f(...): ...` before the real implementation) is the one this
        was discovered against directly (tenacity/__init__.py's `retry`,
        `_AsyncRetryDecorator.__call__`, `_RetryDecorated.__get__` are all
        overloaded this way). Appends `#2`, `#3`, ... to every occurrence
        after the first, so the common (non-overloaded) case's ID is
        unaffected and every node ID stays unique regardless."""
        count = seen_ids.get(candidate_id, 0) + 1
        seen_ids[candidate_id] = count
        if count == 1:
            return candidate_id
        unique = f"{candidate_id}#{count}"
        logger.info(
            "Disambiguating repeated name in the same scope (likely @typing.overload): "
            "%s -> %s (in %s)",
            candidate_id, unique, filepath,
        )
        return unique

    class Visitor(ast.NodeVisitor):
        def visit_ClassDef(self, node):
            qualified_name = ".".join(name_stack + [node.name])
            class_id = _unique_id(f"class:{module_path}.{qualified_name}")
            nodes.append({"id": class_id, "type": "class", "name": node.name, "file": filepath, "lineno": node.lineno})
            edges.append({"source": scope_stack[-1], "target": class_id, "relation": "contains"})

            for base in node.bases:
                base_name = ast.unparse(base) if hasattr(ast, "unparse") else getattr(base, "id", None)
                if base_name:
                    edges.append({"source": class_id, "target": f"unresolved:{base_name}", "relation": "inherits"})

            scope_stack.append(class_id)
            name_stack.append(node.name)
            self.generic_visit(node)
            name_stack.pop()
            scope_stack.pop()

        def visit_FunctionDef(self, node):
            self._handle_function(node)

        def visit_AsyncFunctionDef(self, node):
            self._handle_function(node)

        def _handle_function(self, node):
            parent = scope_stack[-1]
            qualified_name = ".".join(name_stack + [node.name])
            func_id = _unique_id(f"function:{module_path}.{qualified_name}")
            nodes.append({"id": func_id, "type": "function", "name": node.name, "file": filepath, "lineno": node.lineno})
            edges.append({"source": parent, "target": func_id, "relation": "contains"})

            scope_stack.append(func_id)
            name_stack.append(node.name)
            self.generic_visit(node)
            name_stack.pop()
            scope_stack.pop()

        def visit_Import(self, node):
            for alias in node.names:
                edges.append({"source": scope_stack[-1], "target": f"unresolved:{alias.name}", "relation": "imports"})

        def visit_ImportFrom(self, node):
            mod = node.module or ""
            for alias in node.names:
                target = f"{mod}.{alias.name}" if mod else alias.name
                edges.append({"source": scope_stack[-1], "target": f"unresolved:{target}", "relation": "imports"})

        def visit_Call(self, node):
            call_name = None
            if isinstance(node.func, ast.Name):
                call_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                call_name = node.func.attr
            if call_name:
                edges.append({"source": scope_stack[-1], "target": f"unresolved:{call_name}", "relation": "calls"})
            self.generic_visit(node)

    Visitor().visit(tree)
    return {"nodes": nodes, "edges": edges}
