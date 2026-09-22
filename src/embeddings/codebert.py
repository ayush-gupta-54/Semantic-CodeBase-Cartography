"""Thin, reusable wrapper around microsoft/codebert-base.

Responsible for exactly one thing: turning a piece of text into a single
fixed-size vector. Nothing here knows about graph nodes, JSON files, or the
rest of the project - see text_builder.py and node_embedder.py for that.
"""
import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL_NAME = "microsoft/codebert-base"
MAX_SEQUENCE_LENGTH = 512  # CodeBERT (RoBERTa-based) hard limit on position embeddings


class CodeBERTEmbedder:
    """Loads CodeBERT once and encodes text into pooled embeddings.

    Usage:
        embedder = CodeBERTEmbedder()
        vec = embedder.embed("def add(a, b):\\n    return a + b")
        vecs = embedder.embed_batch(["...", "..."])
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str = None, hf_token: str = None):
        """
        Args:
            model_name: a huggingface.co model id.
            device: "cuda"/"cpu"/etc - autodetected if not given.
            hf_token: Phase 15, Sub-phase 5, Part C - an explicit
                Hugging Face access token, threaded from
                `src.api.app`'s httpOnly-cookie-backed
                `POST /api/settings/hf-token` down to here. `None` (the
                default) preserves the exact previous behavior: `token`
                is not passed to `from_pretrained()` at all, so
                `huggingface_hub` falls back to its own implicit
                auto-detection (the `HF_TOKEN` env var, or a cached
                `huggingface-cli login`) exactly as before this
                parameter existed. This is purely additive - no existing
                caller (CLI, tests) needs to change.
        """
        self.model_name = model_name

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
            self.model = AutoModel.from_pretrained(model_name, token=hf_token)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load CodeBERT model '{model_name}'. "
                f"Check the model name and your network/cache. Original error: {exc}"
            ) from exc

        self.model.to(self.device)
        self.model.eval()  # deterministic inference: disables dropout etc.

        # Don't hardcode 768 - read it from the model's own config so this
        # wrapper keeps working if someone swaps in a different checkpoint.
        self.embedding_dim = self.model.config.hidden_size

    def embed(self, text: str):
        """Embed a single string. Returns a 1D numpy array of shape (embedding_dim,)."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts):
        """Embed a list of strings. Returns a numpy array of shape (len(texts), embedding_dim).

        Uses masked mean pooling over CodeBERT's last hidden state:

            hidden_states -> attention_mask -> masked mean -> one vector per input

        Mean pooling (rather than e.g. taking the [CLS] token) is used because
        CodeBERT/RoBERTa's [CLS] representation is not trained with a
        next-sentence/sentence-pair objective the way BERT's is, so it is not
        reliably a good summary vector on its own. Averaging every real
        (non-padding) token's hidden state gives a stable, whole-snippet
        representation that empirically works well for code embedding /
        retrieval use cases. Padding tokens are masked out of the average via
        the attention mask so they cannot dilute the pooled vector.
        """
        if not texts:
            return torch.empty((0, self.embedding_dim)).numpy()

        # Replace empty strings with a single space - the tokenizer/model can't
        # usefully embed a truly empty sequence, and this keeps batching simple.
        safe_texts = [t if t and t.strip() else " " for t in texts]

        encoded = self.tokenizer(
            safe_texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            output = self.model(**encoded)

        hidden_states = output.last_hidden_state  # (batch, seq_len, hidden_dim)
        attention_mask = encoded["attention_mask"].unsqueeze(-1).float()  # (batch, seq_len, 1)

        masked_hidden = hidden_states * attention_mask
        summed = masked_hidden.sum(dim=1)
        counts = attention_mask.sum(dim=1).clamp(min=1e-9)  # avoid div-by-zero
        pooled = summed / counts

        return pooled.cpu().numpy()
