"""Redis-backed bounded conversation history and shown-movie identifiers."""

from redis.asyncio import Redis

from shared.app.schemas import Turn


class RedisSessionStore:
    """Implement the separate history and seen-movie interfaces in one store."""

    def __init__(
        self, redis_url: str, session_ttl_seconds: int, history_turn_limit: int
    ) -> None:
        self._client = Redis.from_url(redis_url, decode_responses=True)
        self._ttl = session_ttl_seconds
        self._turn_limit = history_turn_limit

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
            await pipeline.execute()

    async def close(self) -> None:
        """Release the Redis connection pool on application shutdown."""
        await self._client.aclose()


def _session_keys(user_id: str) -> tuple[str, str]:
    """Use distinct per-user list and set keys with one shared inactivity TTL."""
    return f"session:{user_id}:history", f"session:{user_id}:seen"
