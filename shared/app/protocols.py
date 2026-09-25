"""Narrow shared interfaces for injectable embedding and vector-store clients."""

from typing import Any, Protocol

from qdrant_client.http import models

from shared.app.schemas import Intent, MovieCandidate


class EmbeddingClientProtocol(Protocol):
    """Embed one query into the vector space used by the movie collection."""

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a single text value."""


class VectorSearchProtocol(Protocol):
    """Search an already embedded movie collection."""

    def search(
        self,
        vector: list[float],
        limit: int,
        payload_fields: list[str],
        query_filter: models.Filter | None = None,
    ) -> list[dict[str, Any]]:
        """Return projected payloads for one query vector and optional filter."""


class VectorUpsertProtocol(Protocol):
    """Initialize and write an embedded movie collection."""

    def ensure_collection(self) -> None:
        """Ensure the target collection has the expected vector shape."""

    def upsert_batch(self, points: list[models.PointStruct]) -> None:
        """Persist one batch of already embedded points."""


class MovieRetrieverProtocol(Protocol):
    """Retrieve compact movie candidates for a structured search intent."""

    def retrieve(self, intent: Intent) -> list[MovieCandidate]:
        """Return movie candidates for the supplied validated intent."""
