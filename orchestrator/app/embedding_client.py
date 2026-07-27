"""Local query embedding client for the orchestrator service."""

from fastembed import TextEmbedding

from shared.app.protocols import EmbeddingClientProtocol


class FastEmbedClient(EmbeddingClientProtocol):
    """Generate one query embedding at a time with FastEmbed."""

    def __init__(self, model_name: str) -> None:
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, text: str) -> list[float]:
        """Return the local embedding for a raw user message."""
        return list(map(float, next(self._model.embed([text]))))
