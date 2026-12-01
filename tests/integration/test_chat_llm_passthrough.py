"""Integration coverage for the live two-stage recommendation flow."""

import asyncio
from uuid import uuid4
import httpx
import pytest
from qdrant_client import QdrantClient
from tests.service_imports import activate_service_app

from shared.app.schemas import ChatResponse, MovieCandidate

activate_service_app("orchestrator")

from app.core.config import settings  # noqa: E402
from app.core.intent_extractor import IntentExtractor  # noqa: E402
from app.core.retriever import QdrantRetriever  # noqa: E402
from app.core.recommender import Recommender  # noqa: E402
from app.llm_client import LlamaCppClient  # noqa: E402
from app.synopsis_translator import CatalogTranslator  # noqa: E402
from shared.app.qdrant_store import QdrantStore  # noqa: E402


class FixedEmbeddingClient:
    """Supply one real collection vector without registering another model."""

    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed(self, text: str) -> list[float]:
        """Return the existing movie vector for a retrieval query."""
        assert text.startswith("query: ")
        return self._vector


@pytest.mark.integration
def test_chat_returns_reasoned_cards_for_a_specific_request() -> None:
    """The running stack returns real candidates with per-movie reasoning."""
    response = httpx.post(
        "http://localhost:8000/chat",
        json={
            "user_id": f"integration-test-{uuid4().hex}",
            "message": "хочу атмосферное фантастическое кино, не длиннее 2 часов",
        },
        timeout=120.0,
    )

    assert response.status_code == 200
    chat_response = ChatResponse.model_validate(response.json())
    assert chat_response.reply_text.strip()
    assert chat_response.movie_cards
    assert all(card.title.strip() for card in chat_response.movie_cards)
    assert all(card.tmdb_id > 0 for card in chat_response.movie_cards)
    assert all(card.reason.strip() for card in chat_response.movie_cards)
    assert chat_response.clarification_needed is False


@pytest.mark.integration
def test_chat_returns_a_clarification_for_a_vague_request() -> None:
    """The running stack skips retrieval for a request with no useful signal."""
    response = httpx.post(
        "http://localhost:8000/chat",
        json={
            "user_id": f"integration-test-{uuid4().hex}",
            "message": "посоветуй что-нибудь",
        },
        timeout=120.0,
    )

    assert response.status_code == 200
    chat_response = ChatResponse.model_validate(response.json())
    assert chat_response.reply_text.strip()
    assert chat_response.movie_cards == []
    assert chat_response.clarification_needed is True


@pytest.mark.integration
def test_rating_constrained_chat_returns_only_movies_above_threshold() -> None:
    """Live returned card IDs have qualifying ratings in Qdrant payloads."""
    message = "хочу фантастический фильм с рейтингом выше 7"
    extractor = IntentExtractor(
        LlamaCppClient("http://localhost:8081", "not-needed", 120.0)
    )
    intent = asyncio.run(extractor.extract(message))
    assert intent.min_vote_average == 7
    qdrant = QdrantClient(url="http://localhost:6333")
    seed_points, _ = qdrant.scroll(
        collection_name="movies", limit=1, with_payload=False, with_vectors=True
    )
    assert seed_points
    vector = seed_points[0].vector
    assert isinstance(vector, list)
    candidates = QdrantRetriever(
        FixedEmbeddingClient(vector),
        QdrantStore("http://localhost:6333"),
        retrieval_top_k=5,
    ).retrieve(intent)
    assert len(candidates) >= 3
    candidate_ids = [candidate.tmdb_id for candidate in candidates]
    candidate_points = qdrant.retrieve(
        collection_name="movies",
        ids=candidate_ids,
        with_payload=["tmdb_id", "vote_average"],
        with_vectors=False,
    )
    candidate_ratings = {
        point.payload["tmdb_id"]: point.payload["vote_average"]
        for point in candidate_points
        if point.payload is not None
    }
    assert set(candidate_ratings) == set(candidate_ids)
    assert all(rating >= 7 for rating in candidate_ratings.values())

    response = httpx.post(
        "http://localhost:8000/chat",
        json={
            "user_id": f"integration-rating-test-{uuid4().hex}",
            "message": message,
        },
        timeout=120.0,
    )

    assert response.status_code == 200
    cards = ChatResponse.model_validate(response.json()).movie_cards
    assert cards
    tmdb_ids = [card.tmdb_id for card in cards]
    points = qdrant.retrieve(
        collection_name="movies",
        ids=tmdb_ids,
        with_payload=["tmdb_id", "vote_average"],
        with_vectors=False,
    )
    ratings = {
        point.payload["tmdb_id"]: point.payload["vote_average"]
        for point in points
        if point.payload is not None
    }
    assert set(ratings) == set(tmdb_ids)
    assert all(ratings[tmdb_id] >= 7 for tmdb_id in tmdb_ids)
    assert all(card.vote_average == ratings[card.tmdb_id] for card in cards)


@pytest.mark.integration
def test_live_selector_can_decline_an_entirely_unrelated_pool() -> None:
    pool = [
        MovieCandidate(
            tmdb_id=1,
            title="A Sunday Table",
            year=2001,
            overview="A family reunites over dinner to plan a surprise birthday party.",
        ),
        MovieCandidate(
            tmdb_id=2,
            title="The Garden",
            year=2011,
            overview="Two neighbors grow vegetables and prepare for a village fair.",
        ),
    ]
    selector = Recommender(LlamaCppClient("http://localhost:8081", "not-needed", 120))
    reply = asyncio.run(
        selector.recommend(
            "Хочу кино про подлёдную экспедицию на спутнике Юпитера.", pool
        )
    )
    assert not reply.recommendations and reply.reply_text.count("?") == 1


@pytest.mark.integration
def test_like_a_movie_returns_an_alternative_to_the_reference_title() -> None:
    response = httpx.post(
        "http://localhost:8000/chat",
        json={
            "user_id": f"reference-{uuid4().hex}",
            "message": "Хочу что-нибудь в духе Дюны, с борьбой за власть на другой планете.",
        },
        timeout=120,
    )
    response.raise_for_status()
    reply = ChatResponse.model_validate(response.json())
    assert reply.movie_cards and not reply.clarification_needed
    assert all(card.title.casefold() != "dune" for card in reply.movie_cards)


@pytest.mark.integration
def test_live_vague_quality_request_has_no_rating_threshold() -> None:
    """The live LLM leaves the rating field unset for a quality adjective."""
    extractor = IntentExtractor(
        LlamaCppClient("http://localhost:8081", "not-needed", 120.0)
    )

    intent = asyncio.run(extractor.extract("хочу хороший фантастический фильм"))

    assert intent.clarification_needed is False
    assert intent.min_vote_average is None


@pytest.mark.integration
def test_viewing_mood_prefers_a_gentle_story_over_literal_weather() -> None:
    pool = [
        MovieCandidate(
            tmdb_id=1,
            title="Night Road",
            year=2015,
            overview="In pouring rain a murderer traps a driver and hunts her through the night.",
        ),
        MovieCandidate(
            tmdb_id=2,
            title="The Neighbours",
            year=2012,
            overview="A lonely gardener befriends his neighbours. Together they turn a neglected park into a community garden.",
        ),
    ]
    selector = Recommender(
        LlamaCppClient("http://localhost:8081", "not-needed", 120),
        CatalogTranslator(settings.synopsis_cache_dir),
    )
    result = asyncio.run(
        selector.recommend(
            "Хочется уютного и доброго кино после тяжёлого дня, за окном дождь.", pool
        )
    )
    assert [r.tmdb_id for r in result.recommendations] == [2]
    assert result.recommendations[0].reason.strip()
