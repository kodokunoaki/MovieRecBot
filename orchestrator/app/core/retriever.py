"""Raw-message vector retrieval from the Qdrant movie collection."""

from typing import Any

from qdrant_client import QdrantClient

from shared.app.protocols import EmbeddingClientProtocol, VectorStoreProtocol
from shared.app.schemas import MovieCard

COLLECTION_NAME = "movies"
MOVIE_CARD_PAYLOAD_FIELDS = ["tmdb_id", "title", "release_year"]


class QdrantVectorStore(VectorStoreProtocol):
    """Concrete Qdrant search adapter for the movie collection."""

    def __init__(
        self,
        qdrant_url: str,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self._client = QdrantClient(url=qdrant_url)
        self._collection_name = collection_name

    def search(self, vector: list[float], limit: int) -> list[MovieCard]:
        """Run an unfiltered nearest-neighbour search in Qdrant."""
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=vector,
            limit=limit,
            with_payload=MOVIE_CARD_PAYLOAD_FIELDS,
            with_vectors=False,
        )
        return [_movie_card_from_payload(point.payload) for point in response.points]


class QdrantRetriever:
    """Embed a raw message and retrieve its nearest movie cards."""

    def __init__(
        self,
        embedding_client: EmbeddingClientProtocol,
        vector_store: VectorStoreProtocol,
        retrieval_top_k: int,
    ) -> None:
        self._embedding_client = embedding_client
        self._vector_store = vector_store
        self._retrieval_top_k = retrieval_top_k

    def retrieve(self, query_text: str) -> list[MovieCard]:
        """Return the configured number of unfiltered vector-search results."""
        vector = self._embedding_client.embed(query_text)
        return self._vector_store.search(vector, self._retrieval_top_k)


def _movie_card_from_payload(payload: dict[str, Any] | None) -> MovieCard:
    """Convert the small Qdrant payload projection into a response card."""
    if payload is None:
        raise ValueError("Qdrant result did not include a payload")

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
