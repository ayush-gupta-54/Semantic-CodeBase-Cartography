"""Tests for Phase 15, Sub-phase 5, Part B (src/api/github_clone.py).

Two tiers: fast unit tests (URL parsing, size-check response handling -
mocked network) run always; a real, live clone against a tiny public
repo is gated behind @pytest.mark.real_repo (genuine network access,
slower, not run by default - same convention as every other real-network
test in this project).
"""
import io
import json
import os
import urllib.error
from unittest.mock import patch

import pytest

from src.api.github_clone import (
    GithubCloneError,
    MAX_REPO_SIZE_KB,
    _check_repo_size,
    _parse_github_url,
    clone_github_repo,
)


# ---------------------------------------------------------------------------
# URL parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://github.com/octocat/Hello-World", ("octocat", "Hello-World")),
        ("https://github.com/octocat/Hello-World.git", ("octocat", "Hello-World")),
        ("https://github.com/octocat/Hello-World/", ("octocat", "Hello-World")),
        ("http://github.com/octocat/Hello-World", ("octocat", "Hello-World")),
        ("https://www.github.com/octocat/Hello-World", ("octocat", "Hello-World")),
    ],
)
def test_parse_github_url_accepts_real_shapes(url, expected):
    assert _parse_github_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://gitlab.com/octocat/Hello-World",
        "https://not-github.com/octocat/Hello-World",
        "not a url at all",
        "https://github.com/just-an-owner-no-repo",
        "git@github.com:octocat/Hello-World.git",  # SSH form - github.com-only means https, per Part B's scope
    ],
)
def test_parse_github_url_rejects_non_github_or_malformed(url):
    with pytest.raises(GithubCloneError):
        _parse_github_url(url)


# ---------------------------------------------------------------------------
# _check_repo_size - mocked network, covering the real response shapes
# found while building this (a plain 404, and the rate-limit 403 that's
# a distinct case worth its own message - see github_clone.py's comment
# on why these shouldn't be conflated).
# ---------------------------------------------------------------------------


def _fake_response(payload: dict):
    return io.BytesIO(json.dumps(payload).encode())


def test_check_repo_size_passes_for_a_small_repo():
    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_response({"size": 100})
        _check_repo_size("octocat", "Hello-World")  # must not raise


def test_check_repo_size_rejects_an_oversized_repo():
    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_response({"size": MAX_REPO_SIZE_KB + 1})
        with pytest.raises(GithubCloneError, match="exceeding"):
            _check_repo_size("some", "huge-repo")


def test_check_repo_size_raises_clear_error_on_404():
    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.side_effect = urllib.error.HTTPError("url", 404, "Not Found", {}, None)
        with pytest.raises(GithubCloneError, match="not found"):
            _check_repo_size("nobody", "nothing")


def test_check_repo_size_distinguishes_rate_limit_from_generic_403():
    """Real bug found while building this: an unauthenticated GitHub API
    rate limit also returns 403 - conflating it with a generic failure
    (or worse, a 404) would mislead a user into thinking a real repo
    doesn't exist. Confirmed directly against the live API during
    development (X-RateLimit-Remaining: 0 after this sandbox's own
    earlier testing) - this test pins the fix down with a mock so it
    doesn't depend on the real rate limit's current state."""
    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.side_effect = urllib.error.HTTPError(
            "url", 403, "Forbidden", {"X-RateLimit-Remaining": "0"}, None
        )
        with pytest.raises(GithubCloneError, match="rate limit"):
            _check_repo_size("octocat", "Hello-World")


def test_check_repo_size_generic_403_without_rate_limit_header_is_not_mislabeled():
    """The rate-limit-specific message must only fire when the response
    actually says the quota is exhausted - a different 403 (e.g. genuine
    access denial) shouldn't be misreported as rate-limiting either."""
    with patch("urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.side_effect = urllib.error.HTTPError("url", 403, "Forbidden", {}, None)
        with pytest.raises(GithubCloneError) as exc_info:
            _check_repo_size("octocat", "Hello-World")
        assert "rate limit" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Real, live clone - gated, genuine network access, no mocks.
# ---------------------------------------------------------------------------


@pytest.mark.real_repo
def test_clone_github_repo_against_a_real_tiny_public_repo(tmp_path):
    """A real `git clone` against GitHub's own canonical tiny test repo.
    Confirms directly (not assumed): the clone lands with a real .git
    directory (full history, not shallow), and its contents sit DIRECTLY
    at dest_dir with no wrapper folder (unlike a zip upload - see this
    module's docstring on why _resolve_repo_root() doesn't apply here).
    """
    dest = str(tmp_path / "cloned")
    result = clone_github_repo("https://github.com/octocat/Hello-World", dest)
    assert result == dest
    assert os.path.isdir(os.path.join(dest, ".git"))
    assert "README" in os.listdir(dest)
