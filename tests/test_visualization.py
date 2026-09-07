import json
from pathlib import Path

import pytest

pyvis = pytest.importorskip("pyvis")

from src.visualization.cartographer_ui import render_cartography_map


def test_render_cartography_map_creates_html(tmp_path):
    graph = {
        "nodes": [
            {"id": "function:a", "type": "function", "name": "a", "file": "pkg/a.py", "lineno": 1},
            {"id": "function:b", "type": "function", "name": "b", "file": "pkg/b.py", "lineno": 2},
        ],
        "edges": [
            {"source": "function:a", "target": "function:b", "relation": "calls"}
        ],
    }
    output = tmp_path / "cartography_map.html"
    result = render_cartography_map(
        graph,
        [("function:a", 0.95), ("function:b", 0.10)],
        output,
    )
    assert Path(result).exists()
    html = output.read_text(encoding="utf-8")
    assert "function:a" in html
    assert "function:b" in html
    assert "calls" in html


@pytest.mark.visualization
def test_render_cartography_map_json_input(tmp_path):
    graph = {
        "nodes": [
            {"id": "n1", "type": "function", "name": "foo", "file": "foo.py", "lineno": 1}
        ],
        "edges": [],
    }
    graph_path = tmp_path / "graph.json"
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    output = tmp_path / "map.html"
    render_cartography_map(graph_path, {"n1": 0.9}, output)
    assert output.exists()
    assert "<html" in output.read_text(encoding="utf-8").lower()
