"""Extract code entities and relations from a single Python file using the ast module."""
import ast
import os


def parse_file(filepath):
    """
    Parse one Python file and return:
      {
        "nodes": [ {id, type, name, file, lineno}, ... ],
        "edges": [ {source, target, relation}, ... ]
      }
    Call/import targets that can't be resolved yet are prefixed "unresolved:" -
    graph_builder.py resolves them once it sees the whole project.
    """
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        source = f.read()

    try:
        tree = ast.parse(source, filename=filepath)
    except SyntaxError:
        return {"nodes": [], "edges": []}

    module_name = os.path.splitext(os.path.basename(filepath))[0]
    module_id = f"module:{module_name}"

    nodes = [{"id": module_id, "type": "module", "name": module_name, "file": filepath, "lineno": 0}]
    edges = []
    scope_stack = [module_id]  # tracks current enclosing module/class/function

    class Visitor(ast.NodeVisitor):
        def visit_ClassDef(self, node):
            class_id = f"class:{module_name}.{node.name}"
            nodes.append({"id": class_id, "type": "class", "name": node.name, "file": filepath, "lineno": node.lineno})
            edges.append({"source": scope_stack[-1], "target": class_id, "relation": "contains"})

            for base in node.bases:
                base_name = ast.unparse(base) if hasattr(ast, "unparse") else getattr(base, "id", None)
                if base_name:
                    edges.append({"source": class_id, "target": f"unresolved:{base_name}", "relation": "inherits"})

            scope_stack.append(class_id)
            self.generic_visit(node)
            scope_stack.pop()

        def visit_FunctionDef(self, node):
            self._handle_function(node)

        def visit_AsyncFunctionDef(self, node):
            self._handle_function(node)

        def _handle_function(self, node):
            parent = scope_stack[-1]
            func_id = f"function:{module_name}.{node.name}"
            nodes.append({"id": func_id, "type": "function", "name": node.name, "file": filepath, "lineno": node.lineno})
            edges.append({"source": parent, "target": func_id, "relation": "contains"})

            scope_stack.append(func_id)
            self.generic_visit(node)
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
