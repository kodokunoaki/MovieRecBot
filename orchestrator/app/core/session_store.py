"""Redis-backed bounded conversation history and shown-movie identifiers."""

from typing import Protocol

from redis.asyncio import Redis
from redis.exceptions import WatchError

from shared.app.schemas import FeedbackEntry, Turn


class ChatRateLimiterProtocol(Protocol):
    """Reserve one chat request per call, across orchestrator workers."""

    async def reserve_chat(self, user_id: str, limit: int, window_seconds: int) -> int:
        """Return zero on admission or the seconds until this user may retry."""


class RedisSessionStore:
    """Implement separate history, seen-movie, and feedback interfaces."""

    def __init__(
        self,
        redis_url: str,
        session_ttl_seconds: int,
        history_turn_limit: int,
        feedback_limit: int,
    ) -> None:
        self._client = Redis.from_url(redis_url, decode_responses=True)
        self._ttl = session_ttl_seconds
        self._turn_limit = history_turn_limit
        self._feedback_limit = feedback_limit

    async def reserve_chat(self, user_id: str, limit: int, window_seconds: int) -> int:
        """Count attempts atomically without extending an existing window."""
        key = f"chat-rate:{user_id}"
        async with self._client.pipeline(transaction=True) as pipeline:
            pipeline.incr(key)
            pipeline.expire(key, window_seconds, nx=True)
            pipeline.pttl(key)
            count, _, ttl_ms = await pipeline.execute()
        return max(1, (ttl_ms + 999) // 1000) if count > limit else 0

    async def get_recent_turns(self, user_id: str, limit: int) -> list[Turn]:
        """Read up to the requested number of turns, oldest first."""
        if limit <= 0:
            return []
        history_key, _ = _session_keys(user_id)
        values = await self._client.lrange(
            history_key, -min(limit, self._turn_limit), -1
        )
        return [Turn.model_validate_json(value) for value in values]

    async def append_turn(self, user_id: str, turn: Turn) -> None:
        """Atomically append, trim history, and renew both session keys."""
        history_key, seen_key = _session_keys(user_id)
        async with self._client.pipeline(transaction=True) as pipeline:
            pipeline.rpush(history_key, turn.model_dump_json())
            pipeline.ltrim(history_key, -self._turn_limit, -1)
            pipeline.expire(history_key, self._ttl)
            pipeline.expire(seen_key, self._ttl)
            pipeline.expire(_feedback_key(user_id), self._ttl)
            await pipeline.execute()

    async def get_seen_movie_ids(self, user_id: str) -> set[int]:
        """Read the deduplicated identifiers for this conversation."""
        _, seen_key = _session_keys(user_id)
        return {int(value) for value in await self._client.smembers(seen_key)}

    async def add_seen_movie_ids(self, user_id: str, movie_ids: list[int]) -> None:
        """Remember shown IDs and renew the session even for an empty response."""
        history_key, seen_key = _session_keys(user_id)
        async with self._client.pipeline(transaction=True) as pipeline:
            if movie_ids:
                pipeline.sadd(seen_key, *movie_ids)
            pipeline.expire(history_key, self._ttl)
            pipeline.expire(seen_key, self._ttl)
            pipeline.expire(_feedback_key(user_id), self._ttl)
            await pipeline.execute()

    async def record_feedback(self, user_id: str, entry: FeedbackEntry) -> None:
        """Atomically replace a reaction, trim the list, and renew session expiry."""
        feedback_key = _feedback_key(user_id)
        while True:
            async with self._client.pipeline(transaction=True) as pipeline:
                try:
                    await pipeline.watch(feedback_key)
                    values = await pipeline.lrange(feedback_key, 0, -1)
                    entries = [FeedbackEntry.model_validate_json(v) for v in values]
                    entries = [e for e in entries if e.tmdb_id != entry.tmdb_id]
                    entries.append(entry)
                    pipeline.multi()
                    pipeline.delete(feedback_key)
                    pipeline.rpush(
                        feedback_key,
                        *[
                            e.model_dump_json()
                            for e in entries[-self._feedback_limit :]
                        ],
                    )
                    for key in (*_session_keys(user_id), feedback_key):
                        pipeline.expire(key, self._ttl)
                    await pipeline.execute()
                    return
                except WatchError:
                    # Another tap changed this user's list; reread before replacing.
                    continue

    async def get_recent_feedback(
        self, user_id: str, limit: int
    ) -> list[FeedbackEntry]:
        """Read bounded feedback, oldest first, using the shared schema."""
        if limit <= 0:
            return []
        values = await self._client.lrange(
            _feedback_key(user_id), -min(limit, self._feedback_limit), -1
        )
        return [FeedbackEntry.model_validate_json(value) for value in values]

    async def close(self) -> None:
        """Release the Redis connection pool on application shutdown."""
        await self._client.aclose()


def _session_keys(user_id: str) -> tuple[str, str]:
    """Use distinct per-user list and set keys with one shared inactivity TTL."""
    return f"session:{user_id}:history", f"session:{user_id}:seen"


def _feedback_key(user_id: str) -> str:
    """Keep temporary reactions alongside the other session keys."""
    return f"session:{user_id}:feedback"
