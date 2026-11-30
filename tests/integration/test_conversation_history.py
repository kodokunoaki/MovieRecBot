"""Real Redis, LLM, embedding, and orchestrator conversation coverage."""

import asyncio
import json
from collections.abc import Iterator
from uuid import uuid4

import httpx
import pytest
from qdrant_client import QdrantClient
from redis import Redis
from fastembed.text.custom_text_embedding import CustomTextEmbedding

from tests.service_imports import activate_service_app
from shared.app.schemas import ChatResponse, Intent, Turn

activate_service_app("orchestrator")

from app.core.retriever import QdrantRetriever  # noqa: E402
from app.core.session_store import RedisSessionStore  # noqa: E402
from app.embedding_client import FastEmbedClient  # noqa: E402
from shared.app.qdrant_store import QdrantStore  # noqa: E402


@pytest.fixture(scope="module")
def embedding_client() -> Iterator[FastEmbedClient]:
    """Isolate model registration as in the independently deployed services."""
    model_name = "intfloat/multilingual-e5-small"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            CustomTextEmbedding,
            "SUPPORTED_MODELS",
            [
                model
                for model in CustomTextEmbedding.SUPPORTED_MODELS
                if model.model != model_name
            ],
        )
        monkeypatch.setattr(
            CustomTextEmbedding,
            "POSTPROCESSING_MAPPING",
            dict(CustomTextEmbedding.POSTPROCESSING_MAPPING),
        )
        yield FastEmbedClient(model_name)


def _chat(user_id: str, message: str) -> ChatResponse:
    """Send one real message to the running orchestrator."""
    response = httpx.post(
        "http://127.0.0.1:8000/chat",
        json={"user_id": user_id, "message": message},
        timeout=120,
    )
    response.raise_for_status()
    result = ChatResponse.model_validate(response.json())
    assert not result.clarification_needed
    assert result.movie_cards
    return result


async def _turns(user_id: str) -> list[Turn]:
    """Read exactly the lean history stored by the running orchestrator."""
    store = RedisSessionStore("redis://127.0.0.1:6379", 86400, 5, 10)
    try:
        return await store.get_recent_turns(user_id, 5)
    finally:
        await store.close()


def _candidate_payloads(
    intent: Intent, seen: set[int], embedding_client: FastEmbedClient, search_text: str
) -> list[dict[str, object]]:
    """Repeat the real search to inspect every candidate, including unselected ones."""
    candidates = QdrantRetriever(
        embedding_client, QdrantStore("http://127.0.0.1:6333"), 5
    ).retrieve(intent, seen, search_text=search_text)
    assert len(candidates) == 5
    ids = [candidate.tmdb_id for candidate in candidates]
    assert seen.isdisjoint(ids)
    qdrant = QdrantClient(url="http://127.0.0.1:6333")
    try:
        points = qdrant.retrieve("movies", ids=ids, with_payload=True)
    finally:
        qdrant.close()
    assert len(points) == len(ids)
    return [point.payload for point in points if point.payload is not None]


@pytest.mark.integration
def test_conversation_refines_genre_and_rating(
    embedding_client: FastEmbedClient,
) -> None:
    """A genre-free refinement keeps sci-fi, applies rating, and excludes shown IDs."""
    user_id = f"phase7a-refinement-{uuid4().hex}"
    first = _chat(user_id, "хочу фантастический фильм")
    shown = {card.tmdb_id for card in first.movie_cards}
    redis = Redis.from_url("redis://127.0.0.1:6379", decode_responses=True)
    try:
        assert {
            int(value) for value in redis.smembers(f"session:{user_id}:seen")
        } == shown
        second = _chat(user_id, "а что-то с рейтингом повыше 7?")
        turns = asyncio.run(_turns(user_id))
        assert len(turns) == 2
        assert turns[0].intent.genres == ["Science Fiction"]
        assert turns[1].intent.genres == ["Science Fiction"]
        assert turns[1].intent.min_vote_average == 7
        assert shown.isdisjoint(card.tmdb_id for card in second.movie_cards)
        first_candidates = _candidate_payloads(
            turns[0].intent, set(), embedding_client, turns[0].user_message
        )
        payloads = _candidate_payloads(
            turns[1].intent,
            shown,
            embedding_client,
            "\n".join(t.user_message for t in turns),
        )
        assert all("Science Fiction" in payload["genres"] for payload in payloads)
        assert all(payload["vote_average"] >= 7 for payload in payloads)
        assert {card.tmdb_id for card in second.movie_cards}.issubset(
            {payload["tmdb_id"] for payload in payloads}
        )
        assert 0 < redis.ttl(f"session:{user_id}:history") <= 86400
        assert 0 < redis.ttl(f"session:{user_id}:seen") <= 86400
        print(
            json.dumps(
                {
                    "user_id": user_id,
                    "first": first.model_dump(),
                    "second": second.model_dump(),
                    "intents": [turn.intent.model_dump() for turn in turns],
                    "first_candidates": [
                        {"tmdb_id": p["tmdb_id"], "title": p["title"]}
                        for p in first_candidates
                    ],
                    "second_candidates": [
                        {
                            "tmdb_id": p["tmdb_id"],
                            "title": p["title"],
                            "genres": p["genres"],
                            "rating": p["vote_average"],
                        }
                        for p in payloads
                    ],
                    "history_ttl": redis.ttl(f"session:{user_id}:history"),
                    "seen_ttl": redis.ttl(f"session:{user_id}:seen"),
                },
                ensure_ascii=False,
            )
        )
    finally:
        redis.close()


@pytest.mark.integration
def test_repeated_request_does_not_retrieve_previously_shown_movies(
    embedding_client: FastEmbedClient,
) -> None:
    """Seen movies leave the candidate pool even when the same query is repeated."""
    user_id = f"phase7a-repeated-{uuid4().hex}"
    message = "хочу фантастический фильм"
    first = _chat(user_id, message)
    shown = {card.tmdb_id for card in first.movie_cards}
    second = _chat(user_id, message)
    assert shown.isdisjoint(card.tmdb_id for card in second.movie_cards)
    turns = asyncio.run(_turns(user_id))
    assert len(turns) == 2
    _candidate_payloads(turns[1].intent, shown, embedding_client, message)
