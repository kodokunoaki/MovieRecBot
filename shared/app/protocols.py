"""Narrow shared interfaces for injectable retrieval dependencies."""

from typing import Protocol

from shared.app.schemas import MovieCard


class EmbeddingClientProtocol(Protocol):
    """Embed one query into the vector space used by the movie collection."""

    def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a single text value."""


class VectorStoreProtocol(Protocol):
    """Search an already embedded movie collection."""

    def search(self, vector: list[float], limit: int) -> list[MovieCard]:
        """Return the highest-ranked movies for one query vector."""


class MovieRetrieverProtocol(Protocol):
    """Retrieve movie cards from a user's raw message."""

    def retrieve(self, query_text: str) -> list[MovieCard]:
        """Return movie candidates for the supplied text."""
