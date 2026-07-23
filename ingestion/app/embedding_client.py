"""Embedding client used by the offline ingestion pipeline."""

from typing import Protocol

from fastembed import TextEmbedding


class EmbeddingClientProtocol(Protocol):
    """Minimal interface for batch text embedding."""

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed each supplied text in input order."""


class FastEmbedClient:
    """Generate embeddings locally with fastembed."""

    def __init__(self, model_name: str) -> None:
        self._model = TextEmbedding(model_name=model_name)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return vectors produced by the configured embedding model."""
        return [list(map(float, vector)) for vector in self._model.embed(texts)]
