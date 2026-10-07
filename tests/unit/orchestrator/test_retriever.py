"""Unit tests for intent-based Qdrant retrieval orchestration."""

from qdrant_client.http import models
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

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
        if query_filter is not None and query_filter.must:
            payloads = [_payload(62, "2001: A Space Odyssey", 1968)]
        else:
            payloads = [
                _payload(62, "2001: A Space Odyssey", 1968),
                _payload(157336, "Interstellar", 2014),
                _payload(157336, "Interstellar", 2014),
            ]
        excluded = set()
        if query_filter is not None and query_filter.must_not:
            for condition in query_filter.must_not:
                if isinstance(condition, models.FieldCondition):
                    excluded.update(condition.match.any)
        return [payload for payload in payloads if payload["tmdb_id"] not in excluded]


def _payload(tmdb_id: int, title: str, year: int) -> dict[str, object]:
    """Build the payload projection used by the fake vector store."""
    return {
        "tmdb_id": tmdb_id,
        "title": title,
        "release_year": year,
        "overview": "A compact overview.",
    }


def test_retriever_filters_by_genre_runtime_rating_then_broadens_results() -> None:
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
            min_vote_average=7,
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
        models.FieldCondition(
            key="vote_average",
            range=models.Range(gte=7.0),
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


def test_retriever_skips_rating_filter_when_unset() -> None:
    """A missing rating preference does not create a Qdrant condition."""
    vector_store = FakeVectorStore()
    retriever = QdrantRetriever(FakeEmbeddingClient(), vector_store, 5)

    retriever.retrieve(Intent(genres=["Science Fiction"]))

    assert vector_store.calls[0] == models.Filter(
        must=[
            models.FieldCondition(
                key="genres", match=models.MatchAny(any=["Science Fiction"])
            )
        ]
    )


def test_retriever_skips_all_filters_when_no_constraints_are_set() -> None:
    """A preference-free intent sends no payload filter to Qdrant."""
    vector_store = FakeVectorStore()
    retriever = QdrantRetriever(FakeEmbeddingClient(), vector_store, 5)

    retriever.retrieve(Intent())

    assert vector_store.calls == [None]


def test_seen_exclusions_survive_preference_filter_fallback() -> None:
    """Both searches exclude IDs loaded through the narrow seen interface."""
    import asyncio
    from tests.unit.orchestrator.test_session_store import FakeSessionStore

    seen_source = FakeSessionStore()
    seen_source.seen = {62, 999}
    vector_store = FakeVectorStore()
    retriever = QdrantRetriever(FakeEmbeddingClient(), vector_store, 5)
    seen_ids = asyncio.run(seen_source.get_seen_movie_ids("alice"))
    movies = retriever.retrieve(
        Intent(genres=["Science Fiction"], min_vote_average=7), seen_ids
    )

    exclusion = [
        models.FieldCondition(key="tmdb_id", match=models.MatchAny(any=[62, 999]))
    ]
    assert len(vector_store.calls) == 2
    assert vector_store.calls[0].must
    assert vector_store.calls[0].must_not == exclusion
    assert vector_store.calls[1] == models.Filter(must_not=exclusion)
    assert seen_ids == {62, 999}
    assert movies
    assert seen_ids.isdisjoint(movie.tmdb_id for movie in movies)


def test_exclusion_only_search_is_not_retried_without_exclusions() -> None:
    """A sparse exclusion-only search has no preferences to relax."""
    vector_store = FakeVectorStore()
    QdrantRetriever(FakeEmbeddingClient(), vector_store, 5).retrieve(Intent(), {62})
    assert vector_store.calls == [
        models.Filter(
            must_not=[
                models.FieldCondition(key="tmdb_id", match=models.MatchAny(any=[62]))
            ]
        )
    ]
