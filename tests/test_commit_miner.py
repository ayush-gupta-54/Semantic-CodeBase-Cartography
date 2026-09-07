import json
from pathlib import Path

from src.mining.commit_miner import (
    clean_intent_text,
    deterministic_split,
    map_changed_lines_to_nodes,
    parse_unified_diff,
)


def test_clean_intent_text_removes_noise():
    text = "Merge pull request #10\n\nfeat: Add retry timeout support"
    assert clean_intent_text(text) == "Add retry timeout support"


def test_parse_unified_diff_extracts_new_ranges():
    diff = """diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -10,2 +10,4 @@
+one
+two
"""
    assert parse_unified_diff(diff) == {"pkg/a.py": [(10, 13)]}


def test_map_changed_lines_to_nodes():
    nodes = [
        {"id": "function:a", "type": "function", "name": "a", "file": "pkg/a.py", "lineno": 10},
        {"id": "function:b", "type": "function", "name": "b", "file": "pkg/a.py", "lineno": 30},
    ]
    assert map_changed_lines_to_nodes(nodes, {"pkg/a.py": [(30, 31)]}) == ["function:b"]


def test_line_range_falls_back_to_preceding_node():
    nodes = [
        {"id": "function:a", "type": "function", "name": "a", "file": "pkg/a.py", "lineno": 10},
        {"id": "function:b", "type": "function", "name": "b", "file": "pkg/a.py", "lineno": 30},
    ]
    assert map_changed_lines_to_nodes(nodes, {"pkg/a.py": [(35, 36)]}) == ["function:b"]


def test_deterministic_split():
    pairs = [("z", ["3"]), ("a", ["1"]), ("b", ["2"]), ("c", ["4"]), ("d", ["5"])]
    train1, test1 = deterministic_split(pairs)
    train2, test2 = deterministic_split(pairs)
    assert (train1, test1) == (train2, test2)
    assert len(train1) + len(test1) == len(pairs)
