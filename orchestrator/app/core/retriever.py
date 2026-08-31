"""Raw-message vector retrieval from the Qdrant movie collection."""

from typing import Any

from shared.app.protocols import EmbeddingClientProtocol, VectorSearchProtocol
from shared.app.schemas import MovieCard

MOVIE_CARD_PAYLOAD_FIELDS = ["tmdb_id", "title", "release_year"]


class QdrantRetriever:
    """Embed a raw message and retrieve its nearest movie cards."""

    def __init__(
        self,
        embedding_client: EmbeddingClientProtocol,
        vector_store: VectorSearchProtocol,
        retrieval_top_k: int,
    ) -> None:
        self._embedding_client = embedding_client
        self._vector_store = vector_store
        self._retrieval_top_k = retrieval_top_k

    def retrieve(self, query_text: str) -> list[MovieCard]:
        """Return the configured number of unfiltered vector-search results."""
        vector = self._embedding_client.embed(f"query: {query_text}")
        payloads = self._vector_store.search(
            vector,
            self._retrieval_top_k,
            MOVIE_CARD_PAYLOAD_FIELDS,
        )
        return [_movie_card_from_payload(payload) for payload in payloads]


def _movie_card_from_payload(payload: dict[str, Any]) -> MovieCard:
    """Convert the small Qdrant payload projection into a response card."""
    tmdb_id = payload.get("tmdb_id")
    title = payload.get("title")
    year = payload.get("release_year")
    if not isinstance(tmdb_id, int) or isinstance(tmdb_id, bool):
        raise ValueError("Qdrant result did not include an integer tmdb_id")
    if not isinstance(title, str):
        raise ValueError("Qdrant result did not include a title")
    if year is not None and (not isinstance(year, int) or isinstance(year, bool)):
        raise ValueError("Qdrant result included an invalid release_year")
    return MovieCard(tmdb_id=tmdb_id, title=title, year=year)
