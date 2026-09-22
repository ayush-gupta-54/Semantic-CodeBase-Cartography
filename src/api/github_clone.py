"""Phase 15, Sub-phase 5, Part B: clone a github.com repo as an
alternative to a zip upload, for both `/api/train` and `/api/analyze`.

**subprocess `git clone`, not GitPython** - deliberately consistent with
`src.mining.commit_miner`, which already calls `subprocess.run(["git",
"log", ...])` directly rather than depending on GitPython (not in
`requirements.txt` at all). GitPython itself is a wrapper AROUND the
`git` CLI via subprocess anyway (not a from-scratch protocol
implementation - that's `dulwich`, a different, heavier library), so
"GitPython vs. subprocess" here isn't really "in-process vs. subprocess"
- it's "subprocess wrapped in a friendlier API vs. subprocess called
directly." Two different ways to talk to git in one codebase would be
the actual inconsistency.

**This does NOT contradict Phase 14's "prefer in-process calls over
subprocess" guidance** - that preference was specifically about avoiding
REPEATED per-stage subprocess overhead (reloading CodeBERT/R-GCN many
times across many small process spawns). A `git clone` is fundamentally
different: a one-time external operation talking to a remote server over
a network protocol `git` itself implements - there is no in-process
Python alternative that avoids this overhead, because cloning a repo
isn't a Python computation to begin with.

**Full clone, not shallow (`--depth 1`)** - the whole point of Part B is
unlocking real git-log-based commit mining (`src.mining.commit_miner`),
which a shallow clone's truncated history can barely support and a zip
upload (which never includes `.git` at all - confirmed: GitHub's own
"Download ZIP" button omits it) can't support at all.

**Resource guards, mirroring `zip_utils.py`'s existing shape**: restrict
to `github.com` URLs only, check the repo's reported size via GitHub's
API before cloning (a heuristic - GitHub's `size` field can lag reality,
which is exactly why the hard timeout below is the real backstop, not
this check alone), and a hard wall-clock `subprocess` timeout regardless
of what the size check said.
"""
from __future__ import annotations

import os
import re
import subprocess
import urllib.request
import json as json_module
from urllib.error import HTTPError, URLError

MAX_REPO_SIZE_KB = 500 * 1024  # 500 MB, same threshold as zip_utils.MAX_TOTAL_UNCOMPRESSED_BYTES
CLONE_TIMEOUT_SECONDS = 120

_GITHUB_URL_RE = re.compile(
    r"^https?://(www\.)?github\.com/(?P<owner>[\w.-]+)/(?P<repo>[\w.-]+?)(\.git)?/?$"
)


class GithubCloneError(Exception):
    """Raised for a malformed/non-github.com URL, an oversized repo, a
    clone that exceeded CLONE_TIMEOUT_SECONDS, or `git clone` itself
    failing (private repo, doesn't exist, network error, etc.)."""


def _parse_github_url(url: str) -> tuple:
    """Returns (owner, repo). Raises GithubCloneError for anything that
    isn't unambiguously a github.com repo URL - deliberately strict
    (github.com only, not "any git-cloneable URL") per Part B's explicit
    scope."""
    match = _GITHUB_URL_RE.match(url.strip())
    if not match:
        raise GithubCloneError(
            f"{url!r} doesn't look like a github.com repo URL. "
            "Expected something like https://github.com/owner/repo (github.com only, for now)."
        )
    return match.group("owner"), match.group("repo")


def _check_repo_size(owner: str, repo: str) -> None:
    """Best-effort pre-clone size guard via GitHub's public REST API -
    GET https://api.github.com/repos/{owner}/{repo}, which returns a
    `size` field in KB. No auth needed for a public repo (rate-limited
    more aggressively without it, but this is a single lookup per clone
    request, not a hot path). Raises GithubCloneError if the repo is
    reported as too large, doesn't exist, or the API call itself fails
    (network error) - the caller decides whether that last case should
    block the clone or just proceed to the hard-timeout backstop; this
    function always raises rather than silently letting an unchecked
    clone through, since "the size check itself broke" and "the repo is
    fine" are not the same thing and shouldn't be treated as equivalent.
    """
    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    # GitHub's API rejects requests with no User-Agent header (403) -
    # confirmed directly while building this: urllib.request sends none
    # by default, unlike curl/browsers which set one automatically.
    request = urllib.request.Request(api_url, headers={"User-Agent": "semantic-codebase-cartography"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json_module.loads(response.read())
    except HTTPError as exc:
        if exc.code == 404:
            raise GithubCloneError(f"github.com/{owner}/{repo} not found (404) - check the URL and that it's public.") from exc
        if exc.code == 403 and exc.headers.get("X-RateLimit-Remaining") == "0":
            # A real, disclosed limitation, not a hypothetical: GitHub caps
            # unauthenticated REST API calls at 60/hour per source IP.
            # This only affects the size PRE-check (a heuristic to begin
            # with, per this module's docstring) - it does not affect the
            # clone itself, which talks to git's own protocol, not this
            # REST API. See README's Phase 15 Sub-phase 5 Part B write-up.
            raise GithubCloneError(
                "GitHub's API rate limit (60 unauthenticated requests/hour/IP) was hit while checking "
                f"{owner}/{repo}'s size - try again later, or clone a smaller/known-safe repo. "
                "This is a real, disclosed limitation of the size pre-check, not a bug."
            ) from exc
        raise GithubCloneError(f"GitHub API request for {owner}/{repo} failed: HTTP {exc.code}.") from exc
    except URLError as exc:
        raise GithubCloneError(f"Could not reach api.github.com to check {owner}/{repo}'s size: {exc.reason}") from exc

    size_kb = data.get("size")
    if isinstance(size_kb, int) and size_kb > MAX_REPO_SIZE_KB:
        raise GithubCloneError(
            f"github.com/{owner}/{repo} is reported as {size_kb / 1024:.0f} MB, "
            f"exceeding the {MAX_REPO_SIZE_KB / 1024:.0f} MB limit."
        )


def clone_github_repo(url: str, dest_dir: str) -> str:
    """Validates `url`, checks the repo's reported size, then does a full
    `git clone` into `dest_dir` (must not already exist - `git clone`
    itself refuses to clone into an existing non-empty directory, which
    is the correct behavior here too). Returns `dest_dir`.

    Unlike a zip upload, a clone's contents land directly at `dest_dir` -
    there's no possible "wrapper folder" the way a zip can have (see
    `src.api.zip_utils._resolve_repo_root()`'s docstring for that
    zip-specific problem) - `git clone <url> <dest_dir>` always puts the
    repo's own root directly at `dest_dir`, so callers should NOT run
    `_resolve_repo_root()` on a clone's output.

    Raises GithubCloneError for a bad URL, an oversized repo, a clone
    that exceeded CLONE_TIMEOUT_SECONDS, or `git clone` itself failing.
    """
    owner, repo = _parse_github_url(url)
    _check_repo_size(owner, repo)

    clone_url = f"https://github.com/{owner}/{repo}.git"
    try:
        subprocess.run(
            ["git", "clone", clone_url, dest_dir],
            check=True,
            timeout=CLONE_TIMEOUT_SECONDS,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise GithubCloneError(
            f"Cloning {owner}/{repo} did not finish within {CLONE_TIMEOUT_SECONDS}s - "
            "the size check above is a heuristic (GitHub's reported size can lag reality); "
            "this timeout is the actual backstop."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise GithubCloneError(f"git clone failed for {owner}/{repo}: {exc.stderr.strip()}") from exc

    return dest_dir
