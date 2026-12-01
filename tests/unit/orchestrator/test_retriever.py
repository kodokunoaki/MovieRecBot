"""Unit tests for intent-based Qdrant retrieval orchestration."""

from unittest.mock import Mock

import pytest
from qdrant_client.http import models
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.retriever import QdrantRetriever  # noqa: E402
from shared.app.protocols import VectorSearchProtocol  # noqa: E402
from shared.app.schemas import Intent, MovieCandidate  # noqa: E402


class FakeEmbeddingClient:
    """Fake embedding dependency that records the generated search prose."""

    def __init__(self) -> None:
        self.received_text: str | None = None

    def embed(self, text: str) -> list[float]:
        """Record the text and return a stable test vector."""
        self.received_text = text
        return [0.1, 0.2, 0.3]


def _payload(tmdb_id: int, title: str, year: int) -> dict[str, object]:
    """Build the payload projection used by the fake vector store."""
    return {
        "tmdb_id": tmdb_id,
        "title": title,
        "release_year": year,
        "overview": "A compact overview.",
    }


@pytest.mark.parametrize("count", [0, 1, 2, 5])
def test_retriever_preserves_all_constraints_on_sparse_results(count: int) -> None:
    embedding = FakeEmbeddingClient()
    store = Mock(spec=VectorSearchProtocol)
    store.search.return_value = [_payload(i, "Film", 2000) for i in range(count)]
    retriever = QdrantRetriever(embedding, store, retrieval_top_k=5)
    intent = Intent(
        genres=["Science Fiction"],
        mood="atmospheric",
        similar_to=["Dune"],
        exclude=["ужасов", " Horror ", "spoilers", "комедии"],
        max_runtime=120,
        min_vote_average=7,
    )

    movies = retriever.retrieve(intent, {99, 77})

    assert embedding.received_text == (
        "query: A film with a atmospheric mood and similar in spirit to Dune "
        "and in the Science Fiction genres"
    )
    store.search.assert_called_once_with(
        [0.1, 0.2, 0.3],
        5,
        [
            "tmdb_id",
            "title",
            "release_year",
            "overview",
            "runtime_minutes",
            "vote_average",
            "keywords",
        ],
        models.Filter(
            must=[
                models.FieldCondition(
                    key="genres", match=models.MatchAny(any=["Science Fiction"])
                ),
                models.FieldCondition(
                    key="runtime_minutes", range=models.Range(gt=0, lte=120)
                ),
                models.FieldCondition(key="vote_average", range=models.Range(gte=7)),
            ],
            must_not=[
                models.FieldCondition(
                    key="genres", match=models.MatchAny(any=["Comedy", "Horror"])
                ),
                models.FieldCondition(key="title", match=models.MatchAny(any=["Dune"])),
                models.FieldCondition(
                    key="tmdb_id", match=models.MatchAny(any=[77, 99])
                ),
            ],
        ),
    )
    assert movies == [
        MovieCandidate(
            tmdb_id=i, title="Film", year=2000, overview="A compact overview."
        )
        for i in range(count)
    ]


@pytest.mark.parametrize(
    "intent,seen,expected",
    [
        (Intent(exclude=["spoilers"]), set(), None),
        (
            Intent(genres=["Drama"]),
            set(),
            models.Filter(
                must=[
                    models.FieldCondition(
                        key="genres", match=models.MatchAny(any=["Drama"])
                    )
                ]
            ),
        ),
        (
            Intent(exclude=["Horror"]),
            set(),
            models.Filter(
                must_not=[
                    models.FieldCondition(
                        key="genres", match=models.MatchAny(any=["Horror"])
                    )
                ]
            ),
        ),
        (
            Intent(),
            {42},
            models.Filter(
                must_not=[
                    models.FieldCondition(
                        key="tmdb_id", match=models.MatchAny(any=[42])
                    )
                ]
            ),
        ),
    ],
)
def test_only_active_conditions_are_sent(
    intent: Intent, seen: set[int], expected: models.Filter | None
) -> None:
    store = Mock(spec=VectorSearchProtocol)
    store.search.return_value = []
    QdrantRetriever(FakeEmbeddingClient(), store, 5).retrieve(intent, seen)
    assert store.search.call_args.args[-1] == expected
    store.search.assert_called_once()


def test_original_plot_search_excludes_all_versions_of_the_reference() -> None:
    store = Mock(spec=VectorSearchProtocol)
    store.search.return_value = [
        _payload(1, "DUNE", 1984),
        _payload(2, "Dune", 2021),
        {
            **_payload(3, "Another planet", 1995),
            "runtime_minutes": 0,
            "vote_average": 6.953,
        },
    ]
    embedding = FakeEmbeddingClient()
    message = "В духе Дюны, про борьбу за власть на другой планете."
    candidates = QdrantRetriever(embedding, store, 5).retrieve(
        Intent(similar_to=["Dune"]), search_text=message
    )
    assert embedding.received_text == f"query: {message}"
    assert [c.title for c in candidates] == ["Another planet"]
    assert candidates[0].runtime_minutes is None and candidates[0].vote_average == 6.953


def test_translated_and_original_rankings_share_filters_and_candidate_budget() -> None:
    embedding = Mock()
    embedding.embed.side_effect = [[0.1], [0.2]]
    store = Mock(spec=VectorSearchProtocol)
    store.search.side_effect = [
        [_payload(i, str(i), 2000) for i in (10, 20, 30)],
        [_payload(i, str(i), 2000) for i in (20, 40, 10)],
    ]
    intent = Intent(plot_query="two brothers on an icebreaker", max_runtime=90)
    hits = QdrantRetriever(embedding, store, 3).retrieve(
        intent, {100}, search_text="Братья на ледоколе"
    )
    assert [c.args[0] for c in embedding.embed.call_args_list] == [
        "query: two brothers on an icebreaker",
        "query: Братья на ледоколе",
    ]
    first, second = store.search.call_args_list
    assert first.args[1:] == second.args[1:] and first.args[-1].must_not
    assert [movie.tmdb_id for movie in hits] == [10, 20, 40]


def test_multiple_plot_terms_separate_a_match_from_a_single_word_distractor() -> None:
    store = Mock(spec=VectorSearchProtocol)
    pool = [
        {
            **_payload(1, "Recital", 2003),
            "overview": "A violinist prepares for an audition.",
        },
        {
            **_payload(2, "At sea", 2004),
            "overview": "A violinist sails home.",
            "keywords": ["ship", "storm"],
        },
    ]
    store.search.return_value = pool
    hits = QdrantRetriever(FakeEmbeddingClient(), store, 5).retrieve(
        Intent(plot_query="a violinist on a ship in a storm"),
        search_text="Скрипач в море",
    )
    assert [movie.tmdb_id for movie in hits] == [2]


def test_catalog_requests_embed_positive_genre_and_keep_the_exclusions() -> None:
    store = Mock(spec=VectorSearchProtocol)
    store.search.return_value = [
        {**_payload(1, "Less liked", 2010), "vote_average": 4.1},
        {**_payload(2, "Well liked", 2012), "vote_average": 7.8},
    ]
    embedding = FakeEmbeddingClient()
    hits = QdrantRetriever(embedding, store, 5).retrieve(
        Intent(genres=["Family"], exclude=["Animation"]),
        search_text="Посоветуй семейный фильм, только без анимации.",
    )
    assert (
        "Family" in embedding.received_text
        and "Animation" not in embedding.received_text
    )
    assert store.search.call_count == 1
    assert "Animation" in store.search.call_args.args[-1].must_not[0].match.any
    assert [c.tmdb_id for c in hits] == [2, 1]


def test_viewing_occasion_does_not_turn_into_weather_in_the_plot() -> None:
    store = Mock(spec=VectorSearchProtocol)
    store.search.return_value = []
    embedding = FakeEmbeddingClient()
    retriever = QdrantRetriever(embedding, store, 5)
    intent = Intent(plot_query="a rainy evening", mood="calm")
    retriever.retrieve(intent, search_text="Посоветуй доброе кино на вечер")
    assert embedding.received_text == "query: Посоветуй доброе кино"
    assert store.search.call_count == 2
    retriever.retrieve(intent, search_text="Доброе кино на вечер про дождь")
    assert embedding.received_text.endswith("про дождь")
    retriever.retrieve(intent, search_text="Не хочу уютное кино на вечер")
    assert embedding.received_text == "query: Не хочу уютное кино на вечер"
