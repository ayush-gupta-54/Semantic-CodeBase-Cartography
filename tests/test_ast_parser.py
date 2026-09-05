"""Regression tests for the Phase 11 parser fix in src/parsing/ast_parser.py.

sample_repo's flat, two-file, no-nested-class layout never exercised the
node-ID collisions a real multi-package repo hits constantly: repeated file
basenames (every package's __init__.py) and repeated method names across
different classes (__init__ above all). These tests reproduce each gap with
a small inline snippet, not the full real repo.
"""
import logging

from src.parsing.ast_parser import parse_file


def _write(tmp_path, relpath, content):
    path = tmp_path / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return str(path)


def test_without_repo_root_matches_old_basename_only_behavior(tmp_path):
    """Backward compatibility: omitting repo_root must reproduce Phase 1-3's
    original basename-only module ID - this is what keeps sample_repo's
    already-committed data/graphs/*.json (produced by the old parser)
    representative of what parse_file(filepath) alone still produces."""
    path = _write(tmp_path, "auth.py", "def login():\n    pass\n")
    result = parse_file(path)  # no repo_root
    module_node = next(n for n in result["nodes"] if n["type"] == "module")
    assert module_node["id"] == "module:auth"
    func_node = next(n for n in result["nodes"] if n["type"] == "function")
    assert func_node["id"] == "function:auth.login"


def test_duplicate_basenames_across_directories_get_unique_module_ids(tmp_path):
    """Two files named utils.py in different packages must not collide -
    the real bug: module IDs used to be basename-only ('module:utils' for
    both), which would trigger EmbeddingStore's duplicate-ID rejection the
    first time Phase 4 ran against a real multi-package repo."""
    path_a = _write(tmp_path, "pkg_a/utils.py", "def helper():\n    pass\n")
    path_b = _write(tmp_path, "pkg_b/utils.py", "def helper():\n    pass\n")

    result_a = parse_file(path_a, repo_root=str(tmp_path))
    result_b = parse_file(path_b, repo_root=str(tmp_path))

    module_id_a = next(n for n in result_a["nodes"] if n["type"] == "module")["id"]
    module_id_b = next(n for n in result_b["nodes"] if n["type"] == "module")["id"]
    assert module_id_a != module_id_b
    assert module_id_a == "module:pkg_a.utils"
    assert module_id_b == "module:pkg_b.utils"


def test_same_named_method_in_different_classes_get_unique_ids(tmp_path):
    """Two classes in the same file both defining __init__ - the real bug:
    function IDs used to be module-qualified only ('function:mod.__init__'
    for both), silently colliding."""
    source = (
        "class Foo:\n"
        "    def __init__(self):\n"
        "        pass\n"
        "\n"
        "class Bar:\n"
        "    def __init__(self):\n"
        "        pass\n"
    )
    path = _write(tmp_path, "models.py", source)
    result = parse_file(path, repo_root=str(tmp_path))

    func_ids = [n["id"] for n in result["nodes"] if n["type"] == "function"]
    assert len(func_ids) == len(set(func_ids)) == 2
    assert "function:models.Foo.__init__" in func_ids
    assert "function:models.Bar.__init__" in func_ids


def test_nested_class_gets_fully_qualified_id(tmp_path):
    """A class nested inside another class must be qualified by the full
    enclosing chain, not just the module."""
    source = "class Outer:\n    class Inner:\n        def method(self):\n            pass\n"
    path = _write(tmp_path, "nested.py", source)
    result = parse_file(path, repo_root=str(tmp_path))

    class_ids = {n["id"] for n in result["nodes"] if n["type"] == "class"}
    func_ids = {n["id"] for n in result["nodes"] if n["type"] == "function"}
    assert "class:nested.Outer" in class_ids
    assert "class:nested.Outer.Inner" in class_ids
    assert "function:nested.Outer.Inner.method" in func_ids


def test_nested_function_gets_fully_qualified_id(tmp_path):
    """A function defined inside another function must be qualified by the
    full enclosing chain."""
    source = "def outer():\n    def inner():\n        pass\n    return inner\n"
    path = _write(tmp_path, "closures.py", source)
    result = parse_file(path, repo_root=str(tmp_path))

    func_ids = {n["id"] for n in result["nodes"] if n["type"] == "function"}
    assert "function:closures.outer" in func_ids
    assert "function:closures.outer.inner" in func_ids


def test_module_name_field_stays_short_basename_for_import_resolution(tmp_path):
    """The 'name' field (not 'id') is what graph_builder.py's import-target
    name matching keys off of - it must stay the short basename even though
    the ID is now the full dotted path, or `import stop` would stop
    resolving to a real module whose name field became 'tenacity.stop'."""
    path = _write(tmp_path, "pkg/stop.py", "x = 1\n")
    result = parse_file(path, repo_root=str(tmp_path))
    module_node = next(n for n in result["nodes"] if n["type"] == "module")
    assert module_node["id"] == "module:pkg.stop"
    assert module_node["name"] == "stop"


def test_syntax_error_is_logged_and_file_is_skipped(tmp_path, caplog):
    """A file with a syntax error must not crash the pipeline - it's
    skipped, but now with a logged warning naming the file, rather than
    disappearing silently."""
    path = _write(tmp_path, "broken.py", "def f(:\n    pass\n")  # invalid syntax
    with caplog.at_level(logging.WARNING):
        result = parse_file(path, repo_root=str(tmp_path))

    assert result == {"nodes": [], "edges": []}
    assert any("broken.py" in record.message for record in caplog.records)
    assert any(record.levelno == logging.WARNING for record in caplog.records)


def test_typing_overload_stubs_get_disambiguated_ids(tmp_path):
    """@typing.overload-style repeated function definitions in the exact
    same scope (multiple `def f(...): ...` stubs before the real impl) are
    a genuine name collision path+scope qualification alone can't resolve -
    discovered directly against tenacity/__init__.py's overloaded `retry`.
    The first occurrence keeps the plain ID; later ones get a `#N` suffix."""
    source = (
        "from typing import overload\n"
        "@overload\n"
        "def retry(x: int) -> int: ...\n"
        "@overload\n"
        "def retry(x: str) -> str: ...\n"
        "def retry(x):\n"
        "    return x\n"
    )
    path = _write(tmp_path, "api.py", source)
    result = parse_file(path, repo_root=str(tmp_path))

    func_ids = [n["id"] for n in result["nodes"] if n["type"] == "function"]
    assert len(func_ids) == len(set(func_ids)) == 3  # all unique
    assert "function:api.retry" in func_ids
    assert "function:api.retry#2" in func_ids
    assert "function:api.retry#3" in func_ids


def test_ast_unparse_inheritance_edge_uses_dynamic_base_name(tmp_path):
    """Existing inherits-edge behavior is unaffected by the ID-qualification
    change - still a regression worth pinning down explicitly."""
    source = "class Base:\n    pass\nclass Child(Base):\n    pass\n"
    path = _write(tmp_path, "shapes.py", source)
    result = parse_file(path, repo_root=str(tmp_path))
    inherits_edges = [e for e in result["edges"] if e["relation"] == "inherits"]
    assert len(inherits_edges) == 1
    assert inherits_edges[0]["source"] == "class:shapes.Child"
    assert inherits_edges[0]["target"] == "unresolved:Base"
