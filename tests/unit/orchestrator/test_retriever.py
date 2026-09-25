"""Unit tests for intent-based Qdrant retrieval orchestration."""

import sys
from pathlib import Path

from qdrant_client.http import models

PROJECT_ROOT = Path(__file__).parents[3]
ORCHESTRATOR_DIR = PROJECT_ROOT / "orchestrator"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_DIR))

from app.core.retriever import QdrantRetriever  # noqa: E402
from shared.app.schemas import Intent, MovieCandidate  # noqa: E402


class FakeEmbeddingClient:
    """Fake embedding dependency that records the generated search prose."""

    def __init__(self) -> None:
        self.received_text: str | None = None

    def embed(self, text: str) -> list[float]:
        """Record the text and return a stable test vector."""
        self.received_text = text
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    """Fake vector store that forces the retriever's filter fallback."""

    def __init__(self) -> None:
        self.calls: list[models.Filter | None] = []

    def search(
        self,
        vector: list[float],
        limit: int,
        payload_fields: list[str],
        query_filter: models.Filter | None = None,
    ) -> list[dict[str, object]]:
        """Return one filtered result and three unfiltered results."""
        assert vector == [0.1, 0.2, 0.3]
        assert limit == 5
        assert payload_fields == ["tmdb_id", "title", "release_year", "overview"]
        self.calls.append(query_filter)
        if query_filter is not None:
            return [_payload(62, "2001: A Space Odyssey", 1968)]
        return [
            _payload(62, "2001: A Space Odyssey", 1968),
            _payload(157336, "Interstellar", 2014),
            _payload(157336, "Interstellar", 2014),
        ]


def _payload(tmdb_id: int, title: str, year: int) -> dict[str, object]:
    """Build the payload projection used by the fake vector store."""
    return {
        "tmdb_id": tmdb_id,
        "title": title,
        "release_year": year,
        "overview": "A compact overview.",
    }


def test_retriever_filters_by_genre_and_runtime_then_broadens_results() -> None:
    """A too-narrow filtered query is retried once without payload filters."""
    embedding_client = FakeEmbeddingClient()
    vector_store = FakeVectorStore()
    retriever = QdrantRetriever(embedding_client, vector_store, retrieval_top_k=5)

    movies = retriever.retrieve(
        Intent(
            genres=["Science Fiction"],
            mood="atmospheric",
            similar_to=["Dune"],
            max_runtime=120,
        )
    )

    assert embedding_client.received_text == (
        "query: A film with a atmospheric mood and similar in spirit to Dune "
        "and in the Science Fiction genres"
    )
    assert len(vector_store.calls) == 2
    query_filter = vector_store.calls[0]
    assert query_filter is not None
    assert query_filter.must == [
        models.FieldCondition(
            key="genres",
            match=models.MatchAny(any=["Science Fiction"]),
        ),
        models.FieldCondition(
            key="runtime_minutes",
            range=models.Range(lte=120.0),
        ),
    ]
    assert vector_store.calls[1] is None
    assert movies == [
        MovieCandidate(
            tmdb_id=62,
            title="2001: A Space Odyssey",
            year=1968,
            overview="A compact overview.",
        ),
        MovieCandidate(
            tmdb_id=157336,
            title="Interstellar",
            year=2014,
            overview="A compact overview.",
        ),
        MovieCandidate(
            tmdb_id=157336,
            title="Interstellar",
            year=2014,
            overview="A compact overview.",
        ),
    ]
