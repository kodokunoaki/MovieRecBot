"""Offline session doubles and Redis adapter checks."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from redis.asyncio import Redis

from tests.service_imports import activate_service_app
from shared.app.schemas import FeedbackEntry, Turn

activate_service_app("orchestrator")

from app.core.session_store import RedisSessionStore  # noqa: E402
from shared.app.schemas import Intent  # noqa: E402


class FakeSessionStore:
    """Implement both narrow interfaces without Redis or network access."""

    def __init__(self, turns: list[Turn] | None = None) -> None:
        self.turns = turns or []
        self.feedback: list[FeedbackEntry] = []
        self.feedback_users: list[str] = []
        self.seen: set[int] = set()
        self.events: list[str] = []
        self.shown_batches: list[list[int]] = []

    async def reserve_chat(self, user_id: str, limit: int, window_seconds: int) -> int:
        """Admit requests used by tests that focus on session behaviour."""
        return 0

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

    async def record_feedback(self, user_id: str, entry: FeedbackEntry) -> None:
        """Replace a reaction without storing anything outside this fake."""
        assert user_id
        self.feedback_users.append(user_id)
        self.feedback = [e for e in self.feedback if e.tmdb_id != entry.tmdb_id]
        self.feedback.append(entry)

    async def get_recent_feedback(
        self, user_id: str, limit: int
    ) -> list[FeedbackEntry]:
        """Return recent reactions and record the route's load."""
        assert user_id
        self.events.append("load_feedback")
        return self.feedback[-limit:] if limit > 0 else []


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
        store = RedisSessionStore("redis://test", 60, 2, 2)
    asyncio.run(store.append_turn("alice", turn))

    client.pipeline.assert_called_once_with(transaction=True)
    pipeline.rpush.assert_called_once_with(
        "session:alice:history", turn.model_dump_json()
    )
    pipeline.ltrim.assert_called_once_with("session:alice:history", -2, -1)
    assert pipeline.expire.call_args_list == [
        (("session:alice:history", 60),),
        (("session:alice:seen", 60),),
        (("session:alice:feedback", 60),),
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
        store = RedisSessionStore("redis://test", 60, 2, 2)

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
        store = RedisSessionStore("redis://test", 60, 2, 2)
    asyncio.run(store.add_seen_movie_ids("alice", []))
    pipeline.sadd.assert_not_called()
    assert pipeline.expire.call_count == 3
    pipeline.execute.assert_awaited_once()


def test_feedback_replaces_same_movie_and_keeps_newest_entries_on_conflict() -> None:
    """Concurrent modification is reread; newest reaction replaces rather than adds."""
    from redis.exceptions import WatchError

    entries = [
        FeedbackEntry(tmdb_id=1, title="Dune", feedback="like"),
        FeedbackEntry(tmdb_id=2, title="Alien", feedback="like"),
        FeedbackEntry(tmdb_id=3, title="Moon", feedback="like"),
    ]
    replacement = FeedbackEntry(tmdb_id=1, title="Dune", feedback="dislike")
    client = MagicMock()
    pipeline = MagicMock()
    pipeline.watch = AsyncMock()
    pipeline.lrange = AsyncMock(return_value=[e.model_dump_json() for e in entries])
    pipeline.execute = AsyncMock(side_effect=[WatchError(), []])
    client.pipeline.return_value.__aenter__ = AsyncMock(return_value=pipeline)
    client.pipeline.return_value.__aexit__ = AsyncMock(return_value=None)
    with patch.object(Redis, "from_url", return_value=client):
        store = RedisSessionStore("redis://test", 60, 2, 2)
    asyncio.run(store.record_feedback("alice", replacement))
    assert pipeline.watch.await_count == 2
    assert pipeline.rpush.call_args.args == (
        "session:alice:feedback",
        entries[2].model_dump_json(),
        replacement.model_dump_json(),
    )
    assert pipeline.expire.call_args_list[-3:] == [
        (("session:alice:history", 60),),
        (("session:alice:seen", 60),),
        (("session:alice:feedback", 60),),
    ]


def test_feedback_read_is_bounded_and_validated() -> None:
    """Reading honors both requested and configured limits, including zero."""
    entry = FeedbackEntry(tmdb_id=1, title="Dune", feedback="like")
    client = MagicMock(lrange=AsyncMock(return_value=[entry.model_dump_json()]))
    with patch.object(Redis, "from_url", return_value=client):
        store = RedisSessionStore("redis://test", 60, 2, 2)

    async def read() -> None:
        assert await store.get_recent_feedback("alice", 100) == [entry]
        assert await store.get_recent_feedback("alice", 0) == []

    asyncio.run(read())
    client.lrange.assert_awaited_once_with("session:alice:feedback", -2, -1)
