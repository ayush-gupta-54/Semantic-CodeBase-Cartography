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


def test_deterministic_split_train_test_disjoint_and_covers_all_pairs():
    pairs = [(f"intent {i}", [f"n{i}"]) for i in range(20)]
    train, test = deterministic_split(pairs, test_fraction=0.3)
    train_intents = {intent for intent, _ in train}
    test_intents = {intent for intent, _ in test}
    assert train_intents.isdisjoint(test_intents)
    assert len(train) + len(test) == len(pairs)
    assert train_intents | test_intents == {intent for intent, _ in pairs}


# ---------------------------------------------------------------------------
# Phase 13: _extract_release_note_text now reads fixes:/upgrade:/other:
# sections too, not just features: - and must not stop scanning a file
# after the first section it doesn't recognize (Phase 12's original bug:
# it `break`-ed out of the whole file instead of continuing to look for a
# later, recognized section).
# ---------------------------------------------------------------------------


def _write_yaml(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(content)
    return path


def test_extract_release_note_text_reads_features_section(tmp_path):
    from src.mining.commit_miner import _extract_release_note_text

    path = _write_yaml(tmp_path, "note.yaml", "features:\n  - Add retry timeout support\n")
    assert _extract_release_note_text(path) == "Add retry timeout support"


def test_extract_release_note_text_reads_fixes_section(tmp_path):
    """Phase 12 only read features: - a fixes:-only file (very common in
    tenacity's actual release notes) used to produce empty text entirely."""
    from src.mining.commit_miner import _extract_release_note_text

    path = _write_yaml(tmp_path, "note.yaml", "fixes:\n  - Fixes test failures with typeguard 3.x\n")
    assert _extract_release_note_text(path) == "Fixes test failures with typeguard 3.x"


def test_extract_release_note_text_reads_upgrade_and_other_sections(tmp_path):
    from src.mining.commit_miner import _extract_release_note_text

    upgrade_path = _write_yaml(tmp_path, "upgrade.yaml", "upgrade:\n  - Drop support for Python 2.7\n")
    other_path = _write_yaml(tmp_path, "other.yaml", "other:\n  - Use black for code formatting\n")
    assert _extract_release_note_text(upgrade_path) == "Drop support for Python 2.7"
    assert _extract_release_note_text(other_path) == "Use black for code formatting"


def test_extract_release_note_text_reads_multiple_sections_in_one_file(tmp_path):
    """The Phase 12 bug, pinned down directly: a file with fixes: followed
    by another recognized section must not have the second section
    silently dropped just because a fixes: block came first."""
    from src.mining.commit_miner import _extract_release_note_text

    content = "fixes:\n  - Fix a retry bug\nother:\n  - Also reformat some code\n"
    path = _write_yaml(tmp_path, "note.yaml", content)
    text = _extract_release_note_text(path)
    assert "Fix a retry bug" in text
    assert "Also reformat some code" in text


def test_extract_release_note_text_ignores_unrecognized_sections(tmp_path):
    """prelude:/deprecations:/issues: are deliberately excluded (see
    RELEASE_NOTE_SECTIONS docstring) - a file with only those sections
    must still yield empty text, not garbage from an unrelated section."""
    from src.mining.commit_miner import _extract_release_note_text

    path = _write_yaml(tmp_path, "note.yaml", "prelude:\n  - Some marketing copy about this release.\n")
    assert _extract_release_note_text(path) == ""


def test_extract_release_note_text_recognized_section_after_unrecognized_one(tmp_path):
    """A recognized section appearing AFTER an unrecognized one must still
    be picked up - this is exactly the continue-scanning fix, the other
    direction from the fixes-then-other test above."""
    from src.mining.commit_miner import _extract_release_note_text

    content = "prelude:\n  - Marketing copy, should be ignored.\nfixes:\n  - A real fix worth training on\n"
    path = _write_yaml(tmp_path, "note.yaml", content)
    text = _extract_release_note_text(path)
    assert text == "A real fix worth training on"


def test_miner_expansion_yields_at_least_25_pairs_against_tenacity():
    """The actual Phase 13 acceptance criterion: >=25 usable mined pairs
    against the real vendored tenacity release notes."""
    from src.mining.commit_miner import build_dataset

    pairs = build_dataset("real_repo/source/tenacity", "data/real_repo/graphs/nodes.json", max_nodes=10)
    assert len(pairs) >= 25
