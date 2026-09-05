"""A deterministic, content-sensitive stand-in for CodeBERTEmbedder, for use
where a held-out evaluation needs *different* intents to actually produce
*different* vectors, without needing network access.

Why this exists alongside the simpler FakeEmbedder already used in
test_intent.py / test_training.py: that embedder maps every text to
`[float(len(text))] * embedding_dim` - a vector that always points in the
same direction (all-ones), only scaled by a positive scalar (text length).
For shape/gradient/save-load tests that's completely fine - the tests never
depend on distinguishing two different intents. But for a *ranking*
evaluation, it's a serious problem: scaling a fixed direction by a positive
number never changes which nodes score highest, so every intent in a
held-out set gets the exact same predicted ranking regardless of its
content. A trained-vs-untrained comparison built on that would only be
comparing two fixed, intent-blind rankings against different ground-truth
sets - not measuring anything about generalization at all.

HashEmbedder instead seeds a per-text pseudo-random vector from a hash of
the text itself, so distinct intents get distinct (though still
non-semantic - this is NOT a claim of real language understanding)
directions. It is still not a substitute for real CodeBERT semantics; see
README.md, "Phase 9 design decisions", for what conclusions this
does and does not support.
"""
import hashlib

import numpy as np


class HashEmbedder:
    """Deterministic text -> pseudo-random (embedding_dim,) vector.

    Same `.embed(text)` / `.embed_batch(texts)` / `.embedding_dim` contract
    as CodeBERTEmbedder and FakeEmbedder, so it drops into IntentEncoder
    unchanged.
    """

    def __init__(self, embedding_dim=768):
        self.embedding_dim = embedding_dim
        self.model_name = "hash-embedder (deterministic, non-semantic stand-in for microsoft/codebert-base)"

    def embed(self, text):
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)
        rng = np.random.RandomState(seed)
        return rng.rand(self.embedding_dim).astype(np.float32)

    def embed_batch(self, texts):
        return np.array([self.embed(text) for text in texts], dtype=np.float32)
