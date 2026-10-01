"""Integration coverage for the offline ingestion pipeline and Qdrant."""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from tests.service_imports import activate_service_app

PROJECT_ROOT = Path(__file__).parents[2]
activate_service_app("ingestion")

from app.embedding_client import FastEmbedClient  # noqa: E402
from app.embed_and_upsert import IngestionPipeline, run_ingestion  # noqa: E402
from shared.app.qdrant_store import QdrantStore  # noqa: E402

FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "sample_movies.csv"
COLLECTION_NAME = "movies_integration_test"
QDRANT_URL = "http://127.0.0.1:6333"


@pytest.mark.integration
def test_ingestion_pipeline_populates_and_searches_qdrant() -> None:
    """A small real CSV becomes searchable points in a real Qdrant collection."""
    embedding_client = FastEmbedClient("intfloat/multilingual-e5-small")
    vector_store = QdrantStore(QDRANT_URL, collection_name=COLLECTION_NAME)
    pipeline = IngestionPipeline(embedding_client, vector_store, batch_size=4)

    ingested_count = run_ingestion(FIXTURE_PATH, ingestion_limit=20, pipeline=pipeline)

    assert ingested_count == 18
    client = QdrantClient(url=QDRANT_URL)
    assert client.get_collection(COLLECTION_NAME).points_count == 18
    query_vector = embedding_client.embed_batch(["science fiction space travel"])[0]
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=3,
        with_payload=True,
    ).points
    assert results
    assert any(
        "Science Fiction" in result.payload.get("genres", []) for result in results
    )
