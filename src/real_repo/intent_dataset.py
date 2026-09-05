"""Phase 11 held-out intent benchmark dataset: hand-written developer
intents against the real, vendored `tenacity` library's actual node IDs,
with the same deterministic train/test split structure as Phase 10's
`src.experiments.intent_dataset`.

30 pairs, covering all 12 source files (module-level docs/observations
about a whole file; individual class/method-level intents for its most
distinctive behaviors), with 6 deliberately cross-module pairs - real
intents in a retry library very often *do* span, e.g., a wait strategy and
a stop condition together ("exponential backoff up to 5 attempts").

Node IDs below were read directly from data/real_repo/graphs/nodes.json
(produced by `src.real_repo.pipeline.ingest()`) - see
README.md, "Phase 11: Real Codebase Validation", for how this dataset was
built and why it isn't Phase 10's EXPANDED_INTENTS reused (different repo,
entirely different node ID space).
"""
from src.experiments.intent_dataset import DEFAULT_SPLIT_SEED, DEFAULT_TRAIN_RATIO, split_dataset

# (intent_text, ground_truth_ids) - ground_truth_ids as list here (converted
# to set by callers, matching Phase 10's EXPANDED_INTENTS convention).
TENACITY_INTENTS = [
    # --- stop.py: single-strategy intents ---
    ("Add a stop condition based on number of attempts", ["class:stop.stop_after_attempt"]),
    ("Stop retrying after a maximum total delay has elapsed", ["class:stop.stop_after_delay"]),
    ("Stop retrying if we're about to exceed a delay budget before sleeping", ["class:stop.stop_before_delay"]),
    ("Let an external event cancel all further retry attempts", ["class:stop.stop_when_event_set"]),
    ("Combine two stop conditions so either one can end the retry loop", ["class:stop.stop_any"]),
    ("Combine stop conditions so retrying only ends once all conditions agree", ["class:stop.stop_all"]),

    # --- wait.py: single-strategy intents ---
    ("Add a fixed-delay wait strategy between retries", ["class:wait.wait_fixed"]),
    ("Add jitter to retry delays with a random wait strategy", ["class:wait.wait_random"]),
    ("Implement exponential backoff for retry waits", ["class:wait.wait_exponential"]),
    ("Add exponential backoff that also adds random jitter", ["class:wait.wait_exponential_jitter"]),
    ("Increase the wait time by a fixed step on every retry attempt", ["class:wait.wait_incrementing"]),
    ("Chain multiple wait strategies so each retry uses the next one", ["class:wait.wait_chain"]),
    ("Pick the wait strategy based on which exception was raised", ["class:wait.wait_exception"]),

    # --- retry.py: retry-condition intents ---
    ("Only retry when a specific exception type is raised", ["class:retry.retry_if_exception_type"]),
    ("Retry unless a specific exception type was raised", ["class:retry.retry_if_not_exception_type"]),
    ("Retry based on inspecting the function's return value instead of an exception", ["class:retry.retry_if_result"]),
    ("Retry only when the exception's message matches a pattern", ["class:retry.retry_if_exception_message"]),
    ("Combine several retry conditions with OR semantics", ["class:retry.retry_any"]),
    ("Combine several retry conditions so all of them must agree to retry", ["class:retry.retry_all"]),

    # --- nap.py / before.py / after.py / before_sleep.py: small single-file utilities ---
    ("Support cancellable sleeping between retries instead of a plain time.sleep", ["class:nap.sleep_using_event"]),
    ("Log a message before each retry attempt starts", ["function:before.before_log"]),
    ("Log a message after each retry attempt finishes", ["function:after.after_log"]),
    ("Log a warning right before the process sleeps ahead of the next retry", ["function:before_sleep.before_sleep_log"]),

    # --- tornadoweb.py / _utils.py ---
    ("Add Tornado-framework-specific async retry support", ["class:tornadoweb.TornadoRetrying"]),
    ("Add a shared helper for converting a wait/stop value into seconds", ["function:_utils.to_seconds"]),
    ("Detect whether a given callback is a coroutine function", ["function:_utils.is_coroutine_callable"]),

    # --- asyncio/ package ---
    ("Add an async-compatible version of the main retrying loop", ["class:asyncio.__init__.AsyncRetrying"]),
    ("Support retry conditions for coroutine-returning functions specifically", ["class:asyncio.retry.retry_if_exception"]),

    # --- cross-module: a real intent spanning wait + stop together ---
    (
        "Implement exponential backoff that gives up after a fixed number of attempts",
        ["class:wait.wait_exponential", "class:stop.stop_after_attempt"],
    ),
    (
        "Add jittered exponential backoff combined with a total time budget to stop retrying",
        ["class:wait.wait_exponential_jitter", "class:stop.stop_after_delay"],
    ),
    (
        "Make sure the async retry loop supports the same stop-after-attempts behavior as the sync one",
        ["class:asyncio.__init__.AsyncRetrying", "class:stop.stop_after_attempt"],
    ),
    (
        "Log before every attempt and again right before the pre-retry sleep",
        ["function:before.before_log", "function:before_sleep.before_sleep_log"],
    ),
]


def split_tenacity_dataset(pairs=None, train_ratio=DEFAULT_TRAIN_RATIO, seed=DEFAULT_SPLIT_SEED):
    """Deterministic 70/30 split of TENACITY_INTENTS - reuses Phase 10's
    own `split_dataset()` unchanged (it's dataset-agnostic; it just shuffles
    and slices whatever `pairs` it's given), so the exact same split logic
    and seed convention applies to both repos."""
    pairs = pairs if pairs is not None else TENACITY_INTENTS
    return split_dataset(pairs, train_ratio=train_ratio, seed=seed)
