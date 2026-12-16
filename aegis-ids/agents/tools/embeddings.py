"""Text embedders for the knowledge base."""
from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_STOP = frozenset(
    "a an and are as at be by for from has have in into is it its no not of on or per than "
    "that the their this to was were which with within the same".split()
)


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """sentence-transformers wrapper (default model: all-MiniLM-L6-v2), loaded lazily."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.name = "minilm"
        self._model: Any = None

    def load(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.load()
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [[float(x) for x in v] for v in vectors]


class HashEmbedder:
    """Offline fallback: hashed bag of words + bigrams, L2-normalised.

    Deterministic and dependency-free, so the system and its tests run without
    downloading a model. It matches on shared vocabulary only, so retrieval quality is
    below MiniLM's; similarity scores from the two are not comparable.
    """

    name = "hash"

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            counts: dict[str, int] = {}
            for tok in self._tokens(text):
                counts[tok] = counts.get(tok, 0) + 1
            for tok, c in counts.items():
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 + math.log(c)
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


def make_embedder(backend: str = "auto", model_name: str = "all-MiniLM-L6-v2") -> Embedder:
    """auto -> MiniLM when it can be loaded, otherwise the hashing embedder."""
    if backend == "hash":
        return HashEmbedder()
    st = SentenceTransformerEmbedder(model_name)
    if backend == "minilm":
        return st
    try:
        st.load()
        return st
    except Exception as exc:  # not installed, or the model cannot be downloaded
        logger.warning("MiniLM unavailable (%s); using the offline hashing embedder.", type(exc).__name__)
        return HashEmbedder()
