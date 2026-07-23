"""Qdrant persistence for movie embeddings."""

from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.http import models

COLLECTION_NAME = "movies"
VECTOR_SIZE = 384


class VectorStoreProtocol(Protocol):
    """Minimal persistence interface for the ingestion pipeline."""

    def ensure_collection(self) -> None:
        """Ensure the target collection exists with the expected vector shape."""

    def upsert_batch(self, points: list[models.PointStruct]) -> None:
        """Persist one batch of already embedded points."""


class QdrantStore:
    """Store movie vectors in an idempotently initialized Qdrant collection."""

    def __init__(
        self,
        qdrant_url: str,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self._client = QdrantClient(url=qdrant_url)
        self._collection_name = collection_name

    def ensure_collection(self) -> None:
        """Create the collection once and reject incompatible existing schemas."""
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
        """Upsert a batch synchronously so the next batch is safe to send."""
        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )
