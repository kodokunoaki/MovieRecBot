"""Local query embedding client for the orchestrator service."""

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

from shared.app.protocols import EmbeddingClientProtocol

MULTILINGUAL_E5_SMALL_MODEL = "intfloat/multilingual-e5-small"


class FastEmbedClient(EmbeddingClientProtocol):
    """Generate one query embedding at a time with FastEmbed."""

    def __init__(self, model_name: str) -> None:
        _register_multilingual_e5_small(model_name)
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, text: str) -> list[float]:
        """Return the local embedding for a raw user message."""
        return list(map(float, next(self._model.embed([text]))))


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
