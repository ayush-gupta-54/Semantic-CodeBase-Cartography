"""Tests for Phase 15, Sub-phase 5, Part B (github_url as a source
alternative) and Part C (HF token cookie settings), both against
`src.api.app`. Same TestClient-based, real-HTTP-cycle style as
`tests/test_api.py` - `TestClient` is httpx-based and handles cookies
exactly like a browser would (set on one request, sent automatically on
the next), which is what makes it possible to test Part C's cookie flow
at all without a real browser.
"""
import time
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch", reason="the underlying pipeline builds RGCNModel/IntentProjectionHead")
fastapi = pytest.importorskip("fastapi", reason="src.api.app requires fastapi + python-multipart")

from fastapi.testclient import TestClient  # noqa: E402

from src.api.app import app  # noqa: E402
from src.api.github_clone import GithubCloneError  # noqa: E402

client = TestClient(app)


def _poll_job_until_done(http_client, job_id: str, timeout_seconds: float = 120.0) -> dict:
    """Polls GET /api/jobs/{job_id} until 'done'/'failed' (or raises on
    timeout). Same logic as `tests/test_api.py`'s helper of the same name,
    but takes the client explicitly - one test below uses its own
    cookie-carrying `fresh_client`. Duplicated rather than shared: a
    shared helper would mean importing across test modules, whose
    behavior depends on pytest's import mode, for ~10 lines.

    IMPORTANT for any test that mocks `src.api.app.clone_github_repo`:
    call this INSIDE the `with patch(...)` block. The clone now runs on
    the background worker thread, AFTER the POST has already returned
    202 - so a patch that exits with the POST would silently stop
    mocking before the clone ever runs, and the test would attempt a real
    network clone instead."""
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        response = http_client.get(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        job = response.json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} did not finish within {timeout_seconds}s")


# ---------------------------------------------------------------------------
# Part C: HF token settings
# ---------------------------------------------------------------------------


def test_hf_token_status_is_false_with_no_cookie():
    # A fresh client with no prior cookie-setting request.
    fresh_client = TestClient(app)
    response = fresh_client.get("/api/settings/hf-token")
    assert response.status_code == 200
    assert response.json() == {"has_token": False}


def test_set_then_get_hf_token_status_roundtrip():
    """The actual cookie flow, end to end through real HTTP requests:
    POST sets it, a later GET on the SAME client (same cookie jar) sees
    it - this is TestClient behaving like a browser, not a mock.

    Uses an https:// base_url deliberately: TestClient's default
    (http://testserver) is plain HTTP, and httpx's cookie jar correctly
    refuses to re-send a Secure-flagged cookie over a non-HTTPS
    connection - unlike a real browser, TestClient does NOT special-case
    "localhost" as an exception to this (see this file's module
    docstring and README's Sub-phase 5 section for the "not yet
    confirmed in a real browser" note this carries). Forcing HTTPS here
    verifies the cookie's VALUE and the backend's own read/write logic
    round-trip correctly under a proper secure context - it does not,
    and cannot, verify the real-browser-on-plain-http-localhost special
    case, which is exactly the piece still on the "needs your browser"
    list.
    """
    fresh_client = TestClient(app, base_url="https://testserver")
    post_response = fresh_client.post("/api/settings/hf-token", json={"token": "hf_fake_token_for_testing"})
    assert post_response.status_code == 200
    assert post_response.json() == {"has_token": True}

    get_response = fresh_client.get("/api/settings/hf-token")
    assert get_response.json() == {"has_token": True}


def test_hf_token_value_is_never_echoed_back():
    """The actual security property under test: neither response body
    anywhere contains the raw token value - only a boolean."""
    fresh_client = TestClient(app)
    post_response = fresh_client.post("/api/settings/hf-token", json={"token": "hf_super_secret_value"})
    assert "hf_super_secret_value" not in post_response.text

    get_response = fresh_client.get("/api/settings/hf-token")
    assert "hf_super_secret_value" not in get_response.text


def test_hf_token_cookie_is_httponly_and_secure():
    """Confirms the actual cookie attributes on the wire - not just that
    a cookie was set, but that it carries the two non-negotiable
    attributes the brief required. TestClient exposes the raw Set-Cookie
    header for this; `response.cookies` (the parsed jar) does NOT expose
    HttpOnly/Secure flags, so this reads the header directly."""
    fresh_client = TestClient(app)
    response = fresh_client.post("/api/settings/hf-token", json={"token": "hf_fake"})
    set_cookie_header = response.headers.get("set-cookie", "")
    assert "httponly" in set_cookie_header.lower()
    assert "secure" in set_cookie_header.lower()


def test_clearing_hf_token_with_empty_string():
    """Same https:// base_url requirement as the roundtrip test above -
    see that test's docstring."""
    fresh_client = TestClient(app, base_url="https://testserver")
    fresh_client.post("/api/settings/hf-token", json={"token": "hf_fake"})
    assert fresh_client.get("/api/settings/hf-token").json() == {"has_token": True}

    clear_response = fresh_client.post("/api/settings/hf-token", json={"token": ""})
    assert clear_response.json() == {"has_token": False}
    assert fresh_client.get("/api/settings/hf-token").json() == {"has_token": False}


# ---------------------------------------------------------------------------
# Part B: github_url as a source alternative - exclusivity validation.
# The actual live-clone path is covered by tests/test_github_clone.py's
# @pytest.mark.real_repo test; these confirm /api/train and /api/analyze
# wire the choice correctly WITHOUT needing real network, by mocking
# clone_github_repo at the point app.py imports it. Since the clone now
# runs inside a background job, these tests poll the job - inside the
# patch block - instead of reading the POST response directly.
# ---------------------------------------------------------------------------


def test_train_rejects_when_both_repo_and_github_url_given():
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    buf.seek(0)

    response = client.post(
        "/api/train",
        files={"repo": ("x.zip", buf, "application/zip")},
        data={"github_url": "https://github.com/octocat/Hello-World", "embedder": "hash"},
    )
    assert response.status_code == 400
    assert "exactly one" in response.json()["detail"].lower()


def test_train_rejects_when_neither_repo_nor_github_url_given():
    response = client.post("/api/train", data={"embedder": "hash"})
    assert response.status_code == 400
    assert "exactly one" in response.json()["detail"].lower()


def test_analyze_rejects_when_both_repo_and_github_url_given():
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w"):
        pass
    buf.seek(0)

    response = client.post(
        "/api/analyze",
        files={"repo": ("x.zip", buf, "application/zip")},
        data={"github_url": "https://github.com/octocat/Hello-World"},
    )
    assert response.status_code == 400


def test_analyze_rejects_an_invalid_github_url_before_cloning():
    """A malformed URL is rejected by _parse_github_url() before any
    clone attempt - no network call happens, so this needs no mock."""
    response = client.post("/api/analyze", data={"github_url": "https://gitlab.com/not/github"})
    assert response.status_code == 400
    assert "github.com" in response.json()["detail"]


def test_analyze_uses_the_cloned_directory_when_github_url_given():
    """Confirms the wiring end to end - the analyze job really does call
    clone_github_repo() (as its first step, on the worker thread) and
    feed ITS return value into ingest(), not a stale/ignored path - by
    mocking the clone to point at sample_repo instead of doing a real
    network clone. Polls INSIDE the patch block - see
    `_poll_job_until_done()`'s note for why that's required."""
    with patch("src.api.app.clone_github_repo", return_value="sample_repo") as mock_clone:
        response = client.post(
            "/api/analyze", data={"github_url": "https://github.com/fake/repo", "embedder": "hash"}
        )
        assert response.status_code == 202, response.text
        job = _poll_job_until_done(client, response.json()["job_id"])
        assert job["status"] == "done", job["error"]
        assert mock_clone.call_count == 1
        assert mock_clone.call_args.args[0] == "https://github.com/fake/repo"
        assert len(job["result"]["graph"]["nodes"]) == 8  # sample_repo's known node count
        assert any(line.startswith("[clone]") for line in job["log"])  # the clone is visible in the progress log


def test_train_rejects_an_invalid_github_url_before_cloning():
    """Same as the analyze version above: a malformed / non-github.com URL
    is still an immediate, synchronous 400 - only the network-dependent
    part of cloning moved into the job - and no clone is ever attempted."""
    with patch("src.api.app.clone_github_repo") as mock_clone:
        response = client.post("/api/train", data={"github_url": "https://gitlab.com/not/github", "embedder": "hash"})
    assert response.status_code == 400
    assert "github.com" in response.json()["detail"]
    assert mock_clone.call_count == 0


def test_analyze_wellformed_url_whose_clone_fails_becomes_a_failed_job_not_a_400():
    """The other half of the invalid-URL split: a URL that PASSES the
    synchronous shape check but can't actually be cloned (repo doesn't
    exist, too big, clone timeout...) can't be a 400 any more - the clone
    now happens after the 202 has been sent - so it must surface as a
    failed JOB carrying the GithubCloneError's message."""
    message = "github.com/nobody/nothing not found (404) - check the URL and that it's public."
    with patch("src.api.app.clone_github_repo", side_effect=GithubCloneError(message)):
        response = client.post(
            "/api/analyze", data={"github_url": "https://github.com/nobody/nothing", "embedder": "hash"}
        )
        assert response.status_code == 202, response.text
        job = _poll_job_until_done(client, response.json()["job_id"])
    assert job["status"] == "failed"
    assert message in job["error"]
    assert job["result"] is None
    assert any(line.startswith("[clone]") for line in job["log"])


def test_train_wellformed_url_whose_clone_fails_becomes_a_failed_job_not_a_400():
    """Same as above for /api/train - the clone moved into the job for
    BOTH endpoints, and a failing clone must stop the job before any
    ingest/embed/mine/train work starts."""
    message = "github.com/nobody/nothing not found (404) - check the URL and that it's public."
    with patch("src.api.app.clone_github_repo", side_effect=GithubCloneError(message)):
        response = client.post(
            "/api/train", data={"github_url": "https://github.com/nobody/nothing", "embedder": "hash"}
        )
        assert response.status_code == 202, response.text
        job = _poll_job_until_done(client, response.json()["job_id"])
    assert job["status"] == "failed"
    assert message in job["error"]
    assert job["result"] is None


# ---------------------------------------------------------------------------
# Regression: hf_token must reach /intent, not just /analyze and /train
# ---------------------------------------------------------------------------


def test_intent_threads_hf_token_cookie_through_to_scoring():
    """Regression test for a real gap found in review: `score_intent()`
    originally had no way to receive the `hf_token` cookie at all, so
    every `/intent` call for a real-embedder session silently ignored a
    token set via `POST /api/settings/hf-token` - undermining the UI
    token specifically for the request pattern (repeated intent queries
    against one already-analyzed session) most likely to accumulate
    toward huggingface.co's unauthenticated rate limit, since
    `score_against_checkpoint()` builds a FRESH `IntentEncoder` on every
    single call.

    Mocks both `clone_github_repo` (same trick as the test above - avoids
    a real network clone; /api/analyze is now a job, so the session_id
    comes from the finished job's result) and `score_against_checkpoint` (avoids a real
    CodeBERT download) at the points `app.py` imports them, so this
    verifies the WIRING - the cookie set here really does reach
    `score_against_checkpoint()`'s `hf_token` argument - without needing
    either real network resource.
    """
    fresh_client = TestClient(app, base_url="https://testserver")
    fresh_client.post("/api/settings/hf-token", json={"token": "hf_the_test_token"})

    with patch("src.api.app.clone_github_repo", return_value="sample_repo"):
        analyze_response = fresh_client.post(
            "/api/analyze", data={"github_url": "https://github.com/fake/repo", "embedder": "hash"}
        )
        assert analyze_response.status_code == 202, analyze_response.text
        # Poll INSIDE the patch - the clone runs on the worker thread after the 202 (see _poll_job_until_done).
        job = _poll_job_until_done(fresh_client, analyze_response.json()["job_id"])
    assert job["status"] == "done", job["error"]
    session_id = job["result"]["session_id"]

    with patch("src.api.app.score_against_checkpoint", return_value=[("n1", 0.5)]) as mock_score:
        response = fresh_client.post(
            f"/api/analyze/{session_id}/intent",
            json={"model_id": "some/checkpoint/dir", "intent_text": "anything", "allow_embedder_mismatch": True},
        )
    assert response.status_code == 200, response.json()
    assert mock_score.call_args.kwargs.get("hf_token") == "hf_the_test_token"