"""Live HTTP and Redis feedback plumbing, bounded updates, and session expiry."""

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from redis import Redis

from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.session_store import RedisSessionStore  # noqa: E402
from shared.app.schemas import (  # noqa: E402
    ChatResponse,
    FeedbackEntry,
    FeedbackRequest,
    FeedbackResponse,
)


@pytest.mark.integration
def test_feedback_is_retrievable_after_a_real_followup() -> None:
    """React to a real recommendation and keep that reaction through another chat."""
    user_id = f"phase7b-feedback-{uuid4().hex}"
    with httpx.Client(base_url="http://127.0.0.1:8000", timeout=120) as client:
        response = client.post(
            "/chat",
            json={
                "user_id": user_id,
                "message": "хочу атмосферный фантастический фильм",
            },
        )
        response.raise_for_status()
        first = ChatResponse.model_validate(response.json())
        assert first.movie_cards
        card = first.movie_cards[0]
        request = FeedbackRequest(
            user_id=user_id,
            tmdb_id=card.tmdb_id,
            title=card.title,
            feedback="like",
        )
        response = client.post("/feedback", json=request.model_dump(mode="json"))
        response.raise_for_status()
        assert FeedbackResponse.model_validate(response.json()).status == "ok"
        response = client.post(
            "/chat",
            json={
                "user_id": user_id,
                "message": "ещё что-нибудь похожее",
            },
        )
        response.raise_for_status()
        ChatResponse.model_validate(response.json())

    async def read() -> list[FeedbackEntry]:
        store = RedisSessionStore("redis://127.0.0.1:6379", 86400, 5, 10)
        try:
            return await store.get_recent_feedback(user_id, 10)
        finally:
            await store.close()

    entries = asyncio.run(read())
    assert entries == [
        FeedbackEntry(
            tmdb_id=card.tmdb_id,
            title=card.title,
            feedback="like",
        )
    ]
    with Redis.from_url("redis://127.0.0.1:6379", decode_responses=True) as redis:
        assert 0 < redis.ttl(f"session:{user_id}:feedback") <= 86400
        print(
            json.dumps(
                {
                    "user_id": user_id,
                    "stored_feedback": [e.model_dump(mode="json") for e in entries],
                    "feedback_ttl": redis.ttl(f"session:{user_id}:feedback"),
                },
                ensure_ascii=False,
            )
        )


@pytest.mark.integration
def test_redis_feedback_overwrites_trims_isolates_and_expires() -> None:
    """The real adapter enforces newest-wins updates and inactivity expiry."""
    user_id = f"phase7b-store-{uuid4().hex}"

    async def exercise() -> None:
        store = RedisSessionStore("redis://127.0.0.1:6379", 2, 5, 2)
        try:
            for movie_id in (1, 2, 3):
                await store.record_feedback(
                    user_id,
                    FeedbackEntry(
                        tmdb_id=movie_id,
                        title=f"Fixture {movie_id}",
                        feedback="like",
                    ),
                )
            replacement = FeedbackEntry(
                tmdb_id=2, title="Fixture 2", feedback="dislike"
            )
            await store.record_feedback(user_id, replacement)
            entries = await store.get_recent_feedback(user_id, 10)
            assert [e.tmdb_id for e in entries] == [3, 2]
            assert entries[-1] == replacement
            assert await store.get_recent_feedback(user_id, 1) == [replacement]
            assert await store.get_recent_feedback(f"{user_id}-other", 10) == []
            await asyncio.sleep(2.1)
            assert await store.get_recent_feedback(user_id, 10) == []
        finally:
            await store.close()

    asyncio.run(exercise())
