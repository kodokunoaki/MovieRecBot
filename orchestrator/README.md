# Orchestrator

FastAPI `/chat` extracts a validated Intent, retrieves Qdrant movie candidates,
and generates a short intro and per-card reasons using the local llama.cpp LLM.

Phase 7a loads recent turns and seen movie IDs before intent extraction. A
follow-up such as `а что-то с рейтингом повыше 7?` can refine a prior
`хочу фантастический фильм` request without restating the genre. Each saved
Turn contains only `user_message` and `intent`; replies and card details are
not stored in the LLM history.

Redis uses per-user `session:<user_id>:history` lists and
`session:<user_id>:seen` sets. Appends trim the history and refresh the expiry
of both existing keys. Successful card responses remember only IDs actually
shown, rather than all retrieved candidates. Clarification turns are retained
without adding seen IDs. The intent prompt skips clarification-only turns when
finding the prior useful intent.

The route depends on separate injected `ConversationHistoryProtocol` and
`SeenMoviesProtocol` interfaces; one `RedisSessionStore` implements both.
The extractor receives lean Turns and the retriever receives only the seen-ID
set. The Redis connection pool is closed at application shutdown.

Qdrant combines existing genre/runtime/rating filters with `must_not` on
seen `tmdb_id` payloads. If fewer than three candidates match, the existing
fallback drops preference filters but retains seen exclusions. This means a
relaxed search can return movies outside the requested preferences, but cannot
return movies already shown in the session.

Configuration is listed in root `.env.example` and `compose.yml`:

| Variable | Default |
| --- | --- |
| `REDIS_URL` | `redis://redis:6379` |
| `SESSION_TTL_SECONDS` | `86400` |
| `HISTORY_TURN_LIMIT` | `5` |

Run locally from `orchestrator/` with local dependency URL overrides:

```bash
LLM_BASE_URL=http://127.0.0.1:8081 QDRANT_URL=http://127.0.0.1:6333 \
  REDIS_URL=redis://127.0.0.1:6379 \
  uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Unit tests are offline. Integration tests require the running Compose stack
and the previously ingested catalog. Like/dislike feedback and rate limiting
remain separate follow-up work.
