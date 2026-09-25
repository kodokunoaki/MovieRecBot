"""Shared concrete Qdrant adapter for the movie collection."""

from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models

COLLECTION_NAME = "movies"
VECTOR_SIZE = 384


class QdrantStore:
    """Own the Qdrant client used to write and search movie vectors."""

    def __init__(
        self,
        qdrant_url: str,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self._client = QdrantClient(url=qdrant_url)
        self._collection_name = collection_name

    def ensure_collection(self) -> None:
        """Create the collection once and reject incompatible schemas."""
        if not self._client.collection_exists(self._collection_name):
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )
            return

        collection = self._client.get_collection(self._collection_name)
        vectors = collection.config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise ValueError("The movie collection must use a single dense vector")
        if vectors.size != VECTOR_SIZE or vectors.distance != models.Distance.COSINE:
            raise ValueError(
                "The movie collection vector configuration is incompatible"
            )

    def upsert_batch(self, points: list[models.PointStruct]) -> None:
        """Upsert one batch synchronously so the next batch is safe to send."""
        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )

    def search(
        self,
        vector: list[float],
        limit: int,
        payload_fields: list[str],
        query_filter: models.Filter | None = None,
    ) -> list[dict[str, Any]]:
        """Return projected payloads from a nearest-neighbour query."""
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=payload_fields,
            with_vectors=False,
        )
        return [dict(point.payload or {}) for point in response.points]
