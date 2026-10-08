# Orchestrator

FastAPI `/chat` extracts a validated Intent, retrieves Qdrant movie candidates,
and generates a short intro and per-card reasons using the local llama.cpp LLM.

Phase 7a loads recent turns and seen movie IDs before intent extraction. A
follow-up such as `а что-то с рейтингом повыше 7?` can refine a prior
`хочу фантастический фильм` request without restating the genre. Each saved
Turn contains only `user_message` and `intent`; replies and card details are
not stored in the LLM history.

Intent extraction uses a small deterministic Russian/English context gate.
Backward references (`ещё похожее`, `something similar`) and constraint
fragments (`а что-то с рейтингом повыше 7?`, `покороче, до 90 минут`)
and comparative follow-ups (`а есть что-нибудь пострашнее?`,
`давай что-то поновее`, `а что-нибудь менее известное?`)
receive the current request's history and soft feedback on both extraction
attempts. History starts at the latest successful fresh request, so a refinement
after a topic switch cannot revive an older topic. Clarification-only turns do
not establish a new topic. Independent requests such as
`Хочу посмотреть ужастик` or `хочу комедию до полутора часов`
receive neither, so the model cannot copy the old genre, runtime, references,
or rating from those blocks. The rating guard also uses only admitted history.
Unknown phrasing starts fresh; this is a small cue-based rule, not a general
language classifier. The LLM still extracts and merges the actual preferences.
Redis history, feedback and seen IDs are retained; changing topics continues to
exclude movies already shown.

Colloquial Russian genre requests are mapped to TMDB names in the intent prompt:
`ужастик`/`страшилка` → Horror, `боевик` → Action, `мультик` → Animation,
and `комедийка` → Comedy. After schema validation, if `genres` is empty,
exact canonical genre labels accidentally returned in `similar_to` are moved
to `genres` (case-insensitive, with duplicates removed). Other references,
such as Dune, remain intact. Nonempty genre lists are not expanded by this
repair. Complete short positive slang requests (such as `хочу боевик` or
`что-нибудь из мультиков`) also receive a deterministic canonical genre,
cleared movie references, and no clarification, even if the valid model reply
misclassified them. This narrow rule skips negations, quoted titles, and
complex requests. Newer/less-known requests can retain the previous topic, but
release year and popularity are not supported filters.

Redis uses per-user `session:<user_id>:history` lists and
`session:<user_id>:seen` sets. Appends trim the history and refresh the expiry
of all existing session keys. Successful card responses remember only IDs actually
shown, rather than all retrieved candidates. Clarification turns are retained
without adding seen IDs. The intent prompt skips clarification-only turns when
finding the prior useful intent.

The route depends on separate injected `ConversationHistoryProtocol` and
`SeenMoviesProtocol` interfaces; one `RedisSessionStore` also implements the
separate `FeedbackProtocol`.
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
| `FEEDBACK_LIMIT` | `10` |

Run locally from `orchestrator/` with local dependency URL overrides:

```bash
LLM_BASE_URL=http://127.0.0.1:8081 QDRANT_URL=http://127.0.0.1:6333 \
  REDIS_URL=redis://127.0.0.1:6379 \
  uv run uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Unit tests are offline. Integration tests require the running Compose stack
and the previously ingested catalog. Rate limiting remains separate follow-up
work.


`POST /feedback` accepts the shared `FeedbackRequest` contract:

```json
{"user_id":"42","tmdb_id":438631,"title":"Dune","feedback":"like"}
```

It returns `{"status":"ok"}` after recording a lean `FeedbackEntry` in the
`session:<user_id>:feedback` Redis list. Reactions are ordered oldest first,
bounded by `FEEDBACK_LIMIT`, and expire with `SESSION_TTL_SECONDS`. Updating a
movie removes its old reaction and moves the new entry to the newest position.
Redis WATCH/MULTI retries conflicting taps so updates cannot silently lose
another reaction. Chat activity and feedback taps renew all existing session
keys; no permanent profile is created.

Before intent extraction, `/chat` loads recent feedback through the injected
`FeedbackProtocol`. The optional JSON `recent_feedback` block accompanies the
recent turns on contextual refinements, on both the first LLM attempt and the
corrective retry. Independent new requests omit both blocks. The prompt
uses reactions only as relevant stylistic context, gives explicit preferences
priority, and ignores reactions on unrelated requests. Retrieval filters are
unchanged. The extractor logs just this feedback block at DEBUG for local
plumbing checks; titles remain untrusted data in the prompt.
