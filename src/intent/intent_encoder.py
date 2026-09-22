"""Phase 7 intent encoder: natural-language intent -> 768-dim CodeBERT vector.

Reuses src.embeddings.codebert.CodeBERTEmbedder unchanged - an "intent" is
just another piece of text as far as CodeBERT is concerned, so Phase 7 does
not introduce a second model or a new embedding space. The intent vector
lands in the exact same 768-dim space as every code node's Phase 4
embedding, which is what makes the projection + similarity comparison in
prediction_head.py meaningful in the first place.
"""
from src.embeddings.codebert import CodeBERTEmbedder


class IntentEncoderError(Exception):
    """Raised for invalid intent-encoding input."""


class IntentEncoder:
    """Encodes natural-language intent strings into CodeBERT vectors.

    A custom `embedder` can be injected (e.g. a deterministic fake for
    tests) - this class never constructs a real CodeBERTEmbedder itself
    unless none is given, so unit tests don't pay for a ~500MB model
    download just to exercise the encoding/shape logic here.
    """

    def __init__(self, embedder=None, hf_token=None):
        self._embedder = embedder  # lazy: only build the real one if actually used
        self._hf_token = hf_token  # Sub-phase 5, Part C - only used if/when the lazy real CodeBERTEmbedder is built
        self.embedding_dim = embedder.embedding_dim if embedder is not None else None

    def _get_embedder(self):
        if self._embedder is None:
            self._embedder = CodeBERTEmbedder(hf_token=self._hf_token)
            self.embedding_dim = self._embedder.embedding_dim
        return self._embedder

    def encode(self, intent_text: str):
        """Encode one natural-language intent string.

        Returns a 1D numpy array of shape (embedding_dim,) - (768,) for the
        default CodeBERT checkpoint.
        """
        if not intent_text or not intent_text.strip():
            raise IntentEncoderError("Intent text must be a non-empty string.")
        embedder = self._get_embedder()
        return embedder.embed(intent_text)

    def encode_batch(self, intent_texts):
        """Encode a list of intent strings. Returns shape (len(intent_texts), embedding_dim)."""
        if not intent_texts:
            raise IntentEncoderError("intent_texts must be non-empty.")
        embedder = self._get_embedder()
        return embedder.embed_batch(intent_texts)
