"""Unit coverage for dependency-injected ingestion orchestration."""

import sys
from pathlib import Path

from qdrant_client.http import models

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "ingestion"))

from app.build_documents import MovieDocument  # noqa: E402
from app.embed_and_upsert import IngestionPipeline  # noqa: E402

for module_name in tuple(sys.modules):
    if module_name == "app" or module_name.startswith("app."):
        del sys.modules[module_name]


class FakeEmbeddingClient:
    """Deterministic embedding double with no model dependency."""

    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Record input texts and return one small vector per text."""
        self.requests.append(texts)
        return [[float(index), 1.0] for index, _ in enumerate(texts)]


class FakeVectorStore:
    """In-memory vector-store double with no Qdrant dependency."""

    def __init__(self) -> None:
        self.collection_ensured = False
        self.batches: list[list[models.PointStruct]] = []

    def ensure_collection(self) -> None:
        """Record collection initialization."""
        self.collection_ensured = True

    def upsert_batch(self, points: list[models.PointStruct]) -> None:
        """Record points that would be persisted."""
        self.batches.append(points)


def _document(movie_id: int) -> MovieDocument:
    """Build a compact document for batching tests."""
    return MovieDocument(
        tmdb_id=movie_id,
        text=f"Movie {movie_id}",
        payload={"tmdb_id": movie_id, "title": f"Movie {movie_id}"},
        popularity=1.0,
    )


def test_pipeline_embeds_and_upserts_in_configured_batches() -> None:
    """The pipeline preserves document IDs and batches both dependencies."""
    embedding_client = FakeEmbeddingClient()
    vector_store = FakeVectorStore()
    pipeline = IngestionPipeline(embedding_client, vector_store, batch_size=2)

    ingested_count = pipeline.ingest([_document(1), _document(2), _document(3)])

    assert ingested_count == 3
    assert vector_store.collection_ensured is True
    assert embedding_client.requests == [["Movie 1", "Movie 2"], ["Movie 3"]]
    assert [[point.id for point in batch] for batch in vector_store.batches] == [
        [1, 2],
        [3],
    ]
