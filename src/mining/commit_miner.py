"""Phase 12: mine intent/positive-node supervision from repository history.

Supports two sources:
1. A real Git repository (when .git is present).
2. A vendored Tenacity-style release-notes fallback when Git metadata is absent.

The public dataset format intentionally matches ModelTrainer.train():
    list[tuple[str, list[str]]]
where each tuple is (intent_text, positive_node_ids).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


NOISE_PATTERNS = (
    re.compile(r"^\s*merge pull request\b.*$", re.I),
    re.compile(r"^\s*merge branch\b.*$", re.I),
    re.compile(r"^\s*bump(?:ing)?\s+(?:the\s+)?version\b.*$", re.I),
    re.compile(r"^\s*version bump\b.*$", re.I),
    re.compile(r"^\s*chore:\s*bump\b.*$", re.I),
)


@dataclass(frozen=True)
class ChangeRecord:
    intent_text: str
    positive_node_ids: tuple[str, ...]
    source: str = "git"
    identifier: str = ""


def clean_intent_text(message: str) -> str:
    """Normalize a commit/release-note message and remove common noise."""
    lines = []
    for raw in (message or "").replace("\r\n", "\n").splitlines():
        line = re.sub(r"^\s*[-*]\s*", "", raw).strip()
        if not line:
            continue
        if any(p.match(line) for p in NOISE_PATTERNS):
            continue
        line = re.sub(r"^\s*(?:feat|fix|refactor|perf|docs|test|chore)\s*:\s*", "", line, flags=re.I)
        lines.append(line)
    text = " ".join(lines)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _load_nodes(nodes_path: str | os.PathLike) -> list[dict]:
    with open(nodes_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _norm_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def _node_file_matches(node_file: str, changed_file: str) -> bool:
    a, b = _norm_path(node_file), _norm_path(changed_file)
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def _build_file_nodes(nodes: list[dict]) -> dict[str, list[dict]]:
    by_file: dict[str, list[dict]] = {}
    for node in nodes:
        if node.get("file") and node.get("lineno") is not None:
            by_file.setdefault(_norm_path(node["file"]), []).append(node)
    for values in by_file.values():
        values.sort(key=lambda n: (int(n.get("lineno", 0)), n.get("id", "")))
    return by_file


def map_changed_lines_to_nodes(
    nodes: list[dict],
    changed_ranges: dict[str, list[tuple[int, int]]],
) -> list[str]:
    """Map changed file/line ranges to nodes using current nodes.json line numbers.

    A node is selected when its starting line lies inside a changed range.
    If no node starts inside a range, the nearest preceding node in that file
    is selected, which is useful when a body line changed rather than a
    declaration line.
    """
    by_file = _build_file_nodes(nodes)
    selected: set[str] = set()

    for changed_file, ranges in changed_ranges.items():
        candidates = []
        for file_key, file_nodes in by_file.items():
            if _node_file_matches(file_key, changed_file):
                candidates.extend(file_nodes)
        if not candidates:
            continue

        for start, end in ranges:
            in_range = [
                n for n in candidates
                if start <= int(n.get("lineno", 0)) <= end
            ]
            if in_range:
                selected.update(n["id"] for n in in_range)
                continue

            preceding = [
                n for n in candidates if int(n.get("lineno", 0)) <= start
            ]
            if preceding:
                selected.add(preceding[-1]["id"])

    return sorted(selected)


_HUNK_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)


def parse_unified_diff(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Extract changed *new-file* line ranges from a unified diff."""
    result: dict[str, list[tuple[int, int]]] = {}
    current_file: Optional[str] = None

    for line in diff_text.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:].strip()
            result.setdefault(current_file, [])
            continue
        if line.startswith("+++ ") and not line.startswith("+++ /dev/null"):
            current_file = line[4:].strip()
            result.setdefault(current_file, [])
            continue

        match = _HUNK_RE.match(line)
        if match and current_file:
            start = int(match.group("new_start"))
            count = int(match.group("new_count") or "1")
            end = start + max(count, 1) - 1
            result[current_file].append((start, end))

    return result


def _git(repo_root: str, args: list[str]) -> str:
    completed = subprocess.run(
        ["git", "-C", repo_root, *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return completed.stdout


def has_git_metadata(repo_root: str) -> bool:
    return (Path(repo_root) / ".git").exists()


def mine_git_history(
    repo_root: str,
    nodes_path: str,
    max_nodes: int = 10,
    max_commits: Optional[int] = None,
) -> list[ChangeRecord]:
    """Mine commits from repo_root and map their changed lines to current nodes."""
    nodes = _load_nodes(nodes_path)
    raw = _git(
        repo_root,
        ["log", "--no-merges", "--format=%H%x1f%B%x1e"] +
        (["-n", str(max_commits)] if max_commits else []),
    )

    records: list[ChangeRecord] = []
    for block in raw.split("\x1e"):
        if "\x1f" not in block:
            continue
        commit, message = block.strip().split("\x1f", 1)
        intent = clean_intent_text(message)
        if not intent:
            continue

        try:
            diff = _git(
                repo_root,
                ["diff-tree", "--root", "--unified=0", "--no-commit-id", "-r", commit],
            )
        except subprocess.CalledProcessError:
            continue

        ranges = parse_unified_diff(diff)
        node_ids = map_changed_lines_to_nodes(nodes, ranges)
        if 0 < len(node_ids) <= max_nodes:
            records.append(ChangeRecord(intent, tuple(node_ids), "git", commit))

    return records


# Phase 13: which top-level release-note sections to mine as training
# intents. `features:` alone (Phase 12's original scope) only covers 16 of
# tenacity's 57 release notes - the other 41 are `fixes:`, `upgrade:`, or
# `other:` sections, which is most of what a real "what changed and why"
# training signal should include, not just net-new features. `prelude:`,
# `deprecations:`, and `issues:` are deliberately excluded: prelude is
# often marketing copy with no code-identifier content, and deprecations/
# issues notes tend to describe *removed* or *known-broken* behavior rather
# than a concrete positive-node target, so they're a worse match to
# "an intent that touches these nodes" than fixes/upgrade/other.
RELEASE_NOTE_SECTIONS = ("features:", "fixes:", "upgrade:", "other:")


def _extract_release_note_text(path: Path) -> str:
    """Extract human-readable text from the simple YAML release notes.

    Reads every section named in RELEASE_NOTE_SECTIONS (not just
    `features:`) and concatenates all of their bullets into one intent
    string per file - a file with both `fixes:` and `other:` sections
    contributes one combined ChangeRecord, same "one file -> one record"
    shape as Phase 12's original features-only behavior.

    Phase 12 bug fixed here: the original implementation `break`-ed out of
    the whole file as soon as it saw any top-level key other than
    `features:`, so a file listing `fixes:` after `features:` (or a
    `fixes:`-only file, scanned before ever reaching `features:`) could
    never be read. This version simply toggles collection on/off per
    top-level section instead of aborting the scan.
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    out: list[str] = []
    in_target_section = False
    block_indent: Optional[int] = None

    for raw in lines:
        stripped = raw.strip()
        is_top_level_key = bool(stripped) and not raw.startswith((" ", "\t"))

        if is_top_level_key:
            in_target_section = stripped in RELEASE_NOTE_SECTIONS
            block_indent = None
            continue
        if not in_target_section:
            continue
        if stripped.startswith("-"):
            text = stripped[1:].strip().strip("'\"")
            if text == "|":
                # YAML block scalar: collect the following indented lines.
                block_indent = len(raw) - len(raw.lstrip()) + 2
            elif text:
                out.append(text)
                block_indent = None
            continue
        if block_indent is not None and stripped:
            # Keep collecting the block until a new list item/section begins.
            current_indent = len(raw) - len(raw.lstrip())
            if current_indent >= block_indent:
                out.append(stripped)
                continue
            block_indent = None

    return clean_intent_text(" ".join(out))


def _tokens(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text.lower())
        if t not in {"the", "and", "for", "with", "from", "that", "this", "into"}
    }


def _fallback_release_note_nodes(intent: str, nodes: list[dict], max_nodes: int) -> list[str]:
    """Deterministically map release-note intent to current code nodes.

    Release notes do not carry historical line ranges, so this fallback scores
    node name/module/file tokens against the note text. Exact identifier
    matches receive the strongest weight; lexical overlap breaks ties.
    """
    intent_tokens = _tokens(intent)
    scored = []

    for node in nodes:
        if node.get("type") not in {"function", "class", "method"}:
            continue
        identifier = str(node.get("name") or "")
        file_path = str(node.get("file") or "")
        field_tokens = _tokens(identifier.replace(".", " ") + " " + file_path.replace("/", " "))
        exact = sum(1 for t in intent_tokens if t in identifier.lower().split("_"))
        overlap = len(intent_tokens & field_tokens)
        phrase = 2 if identifier.lower() in intent.lower() else 0
        score = exact * 5 + overlap + phrase
        if score > 0:
            scored.append((score, identifier.lower(), node["id"]))

    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    return [node_id for _, _, node_id in scored[:max_nodes]]


def mine_release_notes(
    repo_root: str,
    nodes_path: str,
    max_nodes: int = 10,
) -> list[ChangeRecord]:
    """Mine Tenacity-style releasenotes/notes/*.yaml files."""
    nodes = _load_nodes(nodes_path)
    notes_dir = Path(repo_root) / "releasenotes" / "notes"
    if not notes_dir.exists():
        return []

    records: list[ChangeRecord] = []
    for path in sorted(notes_dir.glob("*.yaml")):
        intent = _extract_release_note_text(path)
        if not intent:
            continue
        node_ids = _fallback_release_note_nodes(intent, nodes, max_nodes)
        if 0 < len(node_ids) <= max_nodes:
            records.append(ChangeRecord(intent, tuple(node_ids), "release_note", path.name))
    return records


def build_dataset(
    repo_root: str,
    nodes_path: str,
    max_nodes: int = 10,
    max_commits: Optional[int] = None,
) -> list[tuple[str, list[str]]]:
    """Choose Git history when available, otherwise use release-note history."""
    if has_git_metadata(repo_root):
        records = mine_git_history(repo_root, nodes_path, max_nodes, max_commits)
    else:
        records = mine_release_notes(repo_root, nodes_path, max_nodes)

    # Deduplicate by intent while preserving deterministic order.
    seen = set()
    pairs = []
    for record in records:
        key = (record.intent_text, record.positive_node_ids)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((record.intent_text, list(record.positive_node_ids)))
    pairs.sort(key=lambda p: (p[0].lower(), p[1]))
    return pairs


def deterministic_split(
    pairs: list[tuple[str, list[str]]],
    test_fraction: float = 0.2,
) -> tuple[list[tuple[str, list[str]]], list[tuple[str, list[str]]]]:
    """Deterministically split pairs without relying on global RNG state."""
    ordered = sorted(pairs, key=lambda p: (p[0].lower(), p[1]))
    if not ordered:
        return [], []
    test_size = max(1, int(round(len(ordered) * test_fraction))) if len(ordered) > 1 else 0
    if test_size >= len(ordered):
        test_size = len(ordered) - 1
    return ordered[:-test_size] if test_size else ordered, ordered[-test_size:] if test_size else []


def save_dataset(
    pairs: list[tuple[str, list[str]]],
    output_path: str = "data/real_repo/mined_pairs.json",
) -> str:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            [{"intent_text": intent, "positive_node_ids": ids} for intent, ids in pairs],
            f,
            indent=2,
            ensure_ascii=False,
        )
    return output_path
