"""Offline session doubles and Redis adapter checks."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from redis.asyncio import Redis

from tests.service_imports import activate_service_app
from shared.app.schemas import Turn

activate_service_app("orchestrator")

from app.core.session_store import RedisSessionStore  # noqa: E402
from shared.app.schemas import Intent  # noqa: E402


class FakeSessionStore:
    """Implement both narrow interfaces without Redis or network access."""

    def __init__(self, turns: list[Turn] | None = None) -> None:
        self.turns = turns or []
        self.seen: set[int] = set()
        self.events: list[str] = []
        self.shown_batches: list[list[int]] = []

    async def get_recent_turns(self, user_id: str, limit: int) -> list[Turn]:
        """Return the bounded history and record the load."""
        assert user_id
        self.events.append("load_history")
        return self.turns[-limit:]

    async def append_turn(self, user_id: str, turn: Turn) -> None:
        """Save only the lean turn."""
        assert user_id
        self.events.append("append_turn")
        self.turns.append(turn)

    async def get_seen_movie_ids(self, user_id: str) -> set[int]:
        """Return a copy of previously shown identifiers."""
        assert user_id
        self.events.append("load_seen")
        return set(self.seen)

    async def add_seen_movie_ids(self, user_id: str, movie_ids: list[int]) -> None:
        """Remember exactly the cards displayed in the response."""
        assert user_id
        self.events.append("add_seen")
        self.shown_batches.append(movie_ids)
        self.seen.update(movie_ids)


def test_redis_append_trims_and_renews_both_keys_atomically() -> None:
    """Append uses a transaction with bounded history and per-key expiry."""
    client = MagicMock()
    pipeline = MagicMock()
    pipeline.execute = AsyncMock()
    client.pipeline.return_value.__aenter__ = AsyncMock(return_value=pipeline)
    client.pipeline.return_value.__aexit__ = AsyncMock(return_value=None)
    turn = Turn(
        user_message="science fiction", intent=Intent(genres=["Science Fiction"])
    )
    with patch.object(Redis, "from_url", return_value=client):
        store = RedisSessionStore("redis://test", 60, 2)
    asyncio.run(store.append_turn("alice", turn))

    client.pipeline.assert_called_once_with(transaction=True)
    pipeline.rpush.assert_called_once_with(
        "session:alice:history", turn.model_dump_json()
    )
    pipeline.ltrim.assert_called_once_with("session:alice:history", -2, -1)
    assert pipeline.expire.call_args_list == [
        (("session:alice:history", 60),),
        (("session:alice:seen", 60),),
    ]
    pipeline.execute.assert_awaited_once()


def test_redis_reads_bound_history_and_validate_turns() -> None:
    """Reads deserialize shared Turns and deduplicate integer IDs."""
    turn = Turn(user_message="shorter", intent=Intent(max_runtime=90))
    client = MagicMock()
    client.lrange = AsyncMock(return_value=[turn.model_dump_json()])
    client.smembers = AsyncMock(return_value={"10", "20"})
    client.aclose = AsyncMock()
    with patch.object(Redis, "from_url", return_value=client):
        store = RedisSessionStore("redis://test", 60, 2)

    async def read() -> None:
        assert await store.get_recent_turns("alice", 5) == [turn]
        assert await store.get_recent_turns("alice", 0) == []
        assert await store.get_seen_movie_ids("alice") == {10, 20}
        await store.close()

    asyncio.run(read())
    client.lrange.assert_awaited_once_with("session:alice:history", -2, -1)
    client.aclose.assert_awaited_once()


def test_empty_seen_batch_renews_expiry_without_creating_an_empty_set() -> None:
    """Empty recommendations still extend the existing conversation's TTL."""
    client = MagicMock()
    pipeline = MagicMock()
    pipeline.execute = AsyncMock()
    client.pipeline.return_value.__aenter__ = AsyncMock(return_value=pipeline)
    client.pipeline.return_value.__aexit__ = AsyncMock(return_value=None)
    with patch.object(Redis, "from_url", return_value=client):
        store = RedisSessionStore("redis://test", 60, 2)
    asyncio.run(store.add_seen_movie_ids("alice", []))
    pipeline.sadd.assert_not_called()
    assert pipeline.expire.call_count == 2
    pipeline.execute.assert_awaited_once()
