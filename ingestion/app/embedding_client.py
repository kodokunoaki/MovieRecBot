"""Embedding client used by the offline ingestion pipeline."""

from typing import Protocol

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

MULTILINGUAL_E5_SMALL_MODEL = "intfloat/multilingual-e5-small"


class EmbeddingClientProtocol(Protocol):
    """Minimal interface for batch text embedding."""

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed each supplied text in input order."""


class FastEmbedClient:
    """Generate embeddings locally with fastembed."""

    def __init__(self, model_name: str) -> None:
        _register_multilingual_e5_small(model_name)
        self._model = TextEmbedding(model_name=model_name)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return vectors produced by the configured embedding model."""
        return [list(map(float, vector)) for vector in self._model.embed(texts)]


def _register_multilingual_e5_small(model_name: str) -> None:
    """Register the chosen 384-dimensional E5 model with FastEmbed."""
    if model_name != MULTILINGUAL_E5_SMALL_MODEL:
        return
    TextEmbedding.add_custom_model(
        model=MULTILINGUAL_E5_SMALL_MODEL,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf=MULTILINGUAL_E5_SMALL_MODEL),
        dim=384,
    )
