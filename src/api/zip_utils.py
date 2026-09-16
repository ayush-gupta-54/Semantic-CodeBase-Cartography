"""Phase 15, Sub-phase 3: safe zip extraction for uploaded repos.

A naive `zipfile.ZipFile(...).extractall(dest_dir)` trusts every member's
path verbatim. A crafted archive can include an entry like
`"../../../../etc/passwd"` or an absolute path like `"/etc/passwd"` -
member names are attacker-controlled strings, not validated by the
`zipfile` module itself. This is the "zip slip" vulnerability class, and
it's a genuinely new concern for this codebase - no earlier phase ever
extracted an archive from an untrusted source; `main.py`/`main_pipeline.py`
always pointed at a path the person running them already controlled.

This module does two things a bare `extractall()` doesn't:

  1. Resolves every member's destination path and verifies it's still
     inside `dest_dir` BEFORE writing anything - rejects the whole
     archive on the first violation, rather than extracting the "safe"
     entries and silently dropping the unsafe ones (which would leave a
     caller thinking extraction fully succeeded when it didn't).
  2. Caps total entry count and total decompressed size - a basic zip-
     bomb guard. Not exhaustive (nested-archive tricks, symlink entries,
     etc. exist), but a reasonable MVP-scope limit for a tool meant to
     ingest source repos, not accept arbitrary uploads at scale - see
     MAX_ENTRIES / MAX_TOTAL_UNCOMPRESSED_BYTES if these need tuning.
"""
from __future__ import annotations

import os
import zipfile

MAX_ENTRIES = 20_000
MAX_TOTAL_UNCOMPRESSED_BYTES = 500 * 1024 * 1024  # 500 MB


class UnsafeZipError(Exception):
    """Raised when an archive fails a safety check - a member path that
    would resolve outside the destination directory, or a size/entry-
    count guard exceeded. The archive is rejected as a whole; nothing is
    written to disk before this is raised (every member is validated in
    one pass before extraction starts)."""


def _is_within_directory(directory: str, target: str) -> bool:
    """True iff `target`'s real path is `directory` itself or somewhere
    under it. Deliberately NOT a string prefix check (`target.startswith
    (directory)`) - that has a classic false-positive bug: "/data/foo"
    would incorrectly count as "inside" "/data/fo". `os.path.commonpath`
    compares actual path components, not raw string prefixes."""
    directory = os.path.realpath(directory)
    target = os.path.realpath(target)
    return os.path.commonpath([directory]) == os.path.commonpath([directory, target])


def safe_extract_zip(zip_path: str, dest_dir: str) -> str:
    """Extract `zip_path` into `dest_dir` (created if needed), refusing
    any member whose resolved destination would land outside `dest_dir`.

    Note on absolute-path members (e.g. `"/etc/passwd"`): `os.path.join`
    discards `dest_dir` entirely when the second argument is absolute -
    `member_path` becomes the raw malicious path itself, not something
    silently nested under `dest_dir`. That's actually what makes the
    containment check below still catch it correctly: the resolved path
    plainly isn't under `dest_dir`, so it's rejected the same as a
    relative `../` escape.

    Returns `dest_dir`, for convenient chaining.

    Raises:
        UnsafeZipError: on a path-escape attempt, or if the archive
            exceeds MAX_ENTRIES / MAX_TOTAL_UNCOMPRESSED_BYTES.
        zipfile.BadZipFile: if `zip_path` isn't a valid zip at all -
            surfaced directly, not caught/reworded here.
    """
    os.makedirs(dest_dir, exist_ok=True)

    with zipfile.ZipFile(zip_path) as archive:
        infos = archive.infolist()

        if len(infos) > MAX_ENTRIES:
            raise UnsafeZipError(f"Archive has {len(infos)} entries, exceeding the {MAX_ENTRIES}-entry limit.")

        total_size = sum(info.file_size for info in infos)
        if total_size > MAX_TOTAL_UNCOMPRESSED_BYTES:
            raise UnsafeZipError(
                f"Archive's total uncompressed size ({total_size} bytes) exceeds "
                f"the {MAX_TOTAL_UNCOMPRESSED_BYTES}-byte limit."
            )

        for info in infos:
            member_path = os.path.join(dest_dir, info.filename)
            if not _is_within_directory(dest_dir, member_path):
                raise UnsafeZipError(
                    f"Refusing to extract archive: member {info.filename!r} resolves "
                    "outside the destination directory (zip slip)."
                )

        # Every member validated - only now does anything touch disk.
        archive.extractall(dest_dir)

    return dest_dir
