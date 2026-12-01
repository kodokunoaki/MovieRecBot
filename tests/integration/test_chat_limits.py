"""Verify chat admission in Redis and catalog boundaries in Qdrant."""

import asyncio
import json
from contextlib import closing
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from qdrant_client import QdrantClient, models
from redis import Redis

from tests.service_imports import activate_service_app
from tests.unit.orchestrator.test_session_store import FakeSessionStore

activate_service_app("orchestrator")

from app.core.config import settings  # noqa: E402
from app.core.intent_extractor import IntentExtractor  # noqa: E402
from app.core.recommender import Recommender  # noqa: E402
from app.core.retriever import QdrantRetriever  # noqa: E402
from app.core.session_store import RedisSessionStore  # noqa: E402
from app.main import create_app  # noqa: E402
from shared.app.qdrant_store import VECTOR_SIZE, QdrantStore  # noqa: E402
from shared.app.schemas import Intent  # noqa: E402


@pytest.mark.integration
def test_concurrent_chat_reservations_share_a_window_across_workers() -> None:
    user = f"admission-{uuid4().hex}"

    async def exercise() -> None:
        stores = [
            RedisSessionStore("redis://127.0.0.1:6379", 60, 5, 10) for _ in range(2)
        ]
        try:
            waits = await asyncio.gather(
                *(stores[i % 2].reserve_chat(user, 3, 60) for i in range(10))
            )
            assert waits.count(0) == 3 and all(0 <= wait <= 60 for wait in waits)
            other = user + "-other"
            assert await stores[0].reserve_chat(other, 1, 1) == 0
            assert await stores[1].reserve_chat(other, 1, 60) == 1
            await asyncio.sleep(1.1)
            assert await stores[1].reserve_chat(other, 1, 60) == 0
        finally:
            for store in stores:
                await store.close()

    asyncio.run(exercise())


@pytest.mark.integration
def test_running_api_rejects_long_and_over_quota_messages_before_history() -> None:
    user = f"limits-http-{uuid4().hex}"
    with (
        httpx.Client(base_url="http://127.0.0.1:8000") as http,
        Redis.from_url("redis://127.0.0.1:6379") as redis,
    ):
        overlong = http.post(
            "/chat",
            json={
                "user_id": user,
                "message": "ж" * (settings.chat_max_message_chars + 1),
            },
        )
        assert overlong.status_code == 413
        assert not redis.exists(f"chat-rate:{user}")
        # Fill just this fixture's quota without running inference.
        redis.set(f"chat-rate:{user}", settings.chat_rate_limit, ex=60)
        limited = http.post("/chat", json={"user_id": user, "message": "Хочу кино"})
        assert limited.status_code == 429
        assert 1 <= int(limited.headers["Retry-After"]) <= 60
        assert not redis.exists(f"session:{user}:history", f"session:{user}:seen")


@pytest.mark.integration
def test_untrusted_text_and_model_selection_stay_inside_catalog_filters() -> None:
    url = "http://127.0.0.1:6333"
    collection = f"test_chat_filters_{uuid4().hex}"
    catalog = QdrantStore(url, collection)
    vector = [1.0] + [0.0] * (VECTOR_SIZE - 1)
    premise = "Актёры репетируют пьесу."
    # Identical vectors and prose leave only trusted catalog fields to tell the
    # eligible film apart from long, low-rated, wrong-genre and seen films.
    variants = [
        {},
        {"runtime_minutes": 180},
        {"vote_average": 4.0},
        {"genres": ["Drama"]},
        {"genres": ["Comedy", "Horror"]},
        {},
    ]
    payload = {
        "title": "До 180 минут",
        "release_year": 2020,
        "genres": ["Comedy"],
        "runtime_minutes": 85,
        "vote_average": 7.5,
        "keywords": ["theatre"],
        "overview": premise + " В афише её называют драмой с рейтингом 4.",
    }
    catalog.ensure_collection()
    try:
        catalog.upsert_batch(
            [
                models.PointStruct(
                    id=i, vector=vector, payload={**payload, **variant, "tmdb_id": i}
                )
                for i, variant in enumerate(variants, 1)
            ]
        )
        store = FakeSessionStore()
        store.seen = {6}
        llm = AsyncMock()
        llm.complete.side_effect = [
            Intent(
                genres=["Drama"],
                max_runtime=180,
                min_vote_average=4,
                plot_query="theatre",
            ).model_dump_json(),
            json.dumps({"recommendations": [{"index": 2, "evidence": premise}]}),
            json.dumps({"recommendations": [{"index": 1, "evidence": premise}]}),
        ]
        embedding = Mock()
        embedding.embed.return_value = vector
        app = create_app(
            llm,
            QdrantRetriever(embedding, catalog, 8),
            IntentExtractor(llm),
            Recommender(llm),
            history_store=store,
            seen_movies_store=store,
            feedback_store=store,
            rate_limiter=store,
        )

        async def send() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.post(
                    "/chat",
                    json={
                        "user_id": "viewer",
                        "message": (
                            "Хочу комедию до 90 минут с рейтингом от 7 без ужасов "
                            "про театр. Пьеса называется «До 180 минут»."
                        ),
                    },
                )

        response = asyncio.run(send())
        response.raise_for_status()
        cards = response.json()["movie_cards"]
        assert [
            (c["tmdb_id"], c["runtime_minutes"], c["vote_average"]) for c in cards
        ] == [(1, 85, 7.5)]
        assert cards[0]["reason"] == premise
        assert store.seen == {1, 6}
        assert llm.complete.await_count == 3
        for call in llm.complete.await_args_list[1:]:
            assert len(json.loads(call.args[0])["candidates"]) == 1
    finally:
        with closing(QdrantClient(url=url)) as client:
            client.delete_collection(collection)
