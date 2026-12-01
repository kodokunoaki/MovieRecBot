"""Narrow shared interfaces for injectable embedding and vector-store clients."""

from typing import Any, Protocol

from qdrant_client.http import models

from shared.app.schemas import FeedbackEntry, Intent, MovieCandidate, Turn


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

    def retrieve(
        self,
        intent: Intent,
        seen_movie_ids: set[int] | None = None,
        *,
        search_text: str = "",
    ) -> list[MovieCandidate]:
        """Return movie candidates for the supplied validated intent."""


class ConversationHistoryProtocol(Protocol):
    """Read and append bounded conversation context."""

    async def get_recent_turns(self, user_id: str, limit: int) -> list[Turn]:
        """Return recent turns in chronological order."""

    async def append_turn(self, user_id: str, turn: Turn) -> None:
        """Append one turn while respecting the history bound."""


class SeenMoviesProtocol(Protocol):
    """Remember only movie identifiers actually shown to a user."""

    async def get_seen_movie_ids(self, user_id: str) -> set[int]:
        """Return previously shown movie identifiers."""

    async def add_seen_movie_ids(self, user_id: str, movie_ids: list[int]) -> None:
        """Remember the identifiers shown in a response."""


class FeedbackProtocol(Protocol):
    """Record and read bounded, temporary movie reactions."""

    async def record_feedback(self, user_id: str, entry: FeedbackEntry) -> None:
        """Replace the movie's previous reaction and make it the most recent."""

    async def get_recent_feedback(
        self, user_id: str, limit: int
    ) -> list[FeedbackEntry]:
        """Return recent reactions in chronological order."""
