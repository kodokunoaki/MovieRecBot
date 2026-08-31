"""Unit tests for raw-message Qdrant retrieval orchestration."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
ORCHESTRATOR_DIR = PROJECT_ROOT / "orchestrator"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_DIR))

from app.core.retriever import QdrantRetriever  # noqa: E402
from shared.app.schemas import MovieCard  # noqa: E402


class FakeEmbeddingClient:
    """Fake embedding dependency that records the raw query."""

    def __init__(self) -> None:
        self.received_text: str | None = None

    def embed(self, text: str) -> list[float]:
        """Record the text and return a stable test vector."""
        self.received_text = text
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    """Fake vector-store dependency that records the search arguments."""

    def __init__(self) -> None:
        self.received_vector: list[float] | None = None
        self.received_limit: int | None = None

    def search(
        self,
        vector: list[float],
        limit: int,
        payload_fields: list[str],
    ) -> list[dict[str, object]]:
        """Record the query and return a deterministic payload."""
        self.received_vector = vector
        self.received_limit = limit
        assert payload_fields == ["tmdb_id", "title", "release_year"]
        return [
            {
                "tmdb_id": 62,
                "title": "2001: A Space Odyssey",
                "release_year": 1968,
            }
        ]


def test_retriever_embeds_the_raw_query_and_returns_vector_results() -> None:
    """The retriever delegates embedding and top-k vector search to its clients."""
    embedding_client = FakeEmbeddingClient()
    vector_store = FakeVectorStore()
    retriever = QdrantRetriever(embedding_client, vector_store, retrieval_top_k=5)

    movies = retriever.retrieve("покажи что-нибудь фантастическое")

    assert embedding_client.received_text == "query: покажи что-нибудь фантастическое"
    assert vector_store.received_vector == [0.1, 0.2, 0.3]
    assert vector_store.received_limit == 5
    assert movies == [MovieCard(tmdb_id=62, title="2001: A Space Odyssey", year=1968)]
