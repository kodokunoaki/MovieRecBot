# Orchestrator API

With the [backend and catalog running](../README.md), send a movie request
from the host. Reuse the same `user_id` for follow-ups.

```bash
curl -fsS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","message":"Хочу комедию до полутора часов"}'
```

`POST /chat` returns `reply_text`, `movie_cards` and `clarification_needed`.
Each card carries a catalog ID, title, year, optional `runtime_minutes` and
`vote_average`, and a plot reason when available. Display the numeric fields
directly. Russian requests, including genre, runtime or rating alone, receive
a short Russian plot sentence for each card with a usable synopsis.
Requests for similar films exclude the reference title from the results.
If the retrieved stories do not fit, display the question in `reply_text`.
If all unseen candidates fail the active filters, the API returns no cards,
sets `clarification_needed` and asks which constraint to change. Reuse the
session to provide a new limit, for example `До 120 минут`.

By default, `POST /chat` accepts up to 1000 Unicode characters per message
and five requests per `user_id` per 60-second window. The window starts with
the first accepted request. HTTP 413 asks the viewer to shorten the message
and consumes no quota. HTTP 429 includes the remaining seconds in
`Retry-After`. Both return before conversation history or model inference.
If Redis cannot check the quota, the API returns HTTP 503.
Set `CHAT_MAX_MESSAGE_CHARS`, `CHAT_RATE_LIMIT` and `CHAT_RATE_WINDOW_SECONDS`
in the root `.env` to adjust the limits.

`LLM_MAX_TOKENS` limits each structured completion to 384 output tokens by default.
`LLM_TEMPERATURE` defaults to 0.25. For Russian cards the selector chooses a
source passage, and a local CPU translator renders it as one sentence.
`SYNOPSIS_CACHE_DIR` defaults to `/tmp/fastembed_cache`, on the persistent
embedding cache volume. First startup downloads the pinned int8 weights
(about 235 MiB). Later starts can use the cached files offline.
[OPUS-MT by Helsinki-NLP](https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-zle)
· [CTranslate2 conversion and license](https://huggingface.co/NothingSoftware/opus-mt-tc-big-en-zle-ct2-int8).

`POST /feedback` records a `like` or `dislike` and returns `{"status":"ok"}`.
Send the ID and title from the displayed card.

```json
{"user_id":"demo","tmdb_id":438631,"title":"Dune","feedback":"like"}
```

`GET /health` reports that the HTTP service is up. The running service exposes
interactive [OpenAPI docs](http://127.0.0.1:8000/docs).

## Local development

With Qdrant, Redis and llama.cpp in Docker and port 8000 free, start the HTTP
service from the repository root.

```bash
PYTHONPATH=orchestrator:. LLM_BASE_URL=http://127.0.0.1:8081 \
  QDRANT_URL=http://127.0.0.1:6333 REDIS_URL=redis://127.0.0.1:6379 \
  uv run --env-file .env uvicorn app.main:app --host 127.0.0.1 --port 8000
```
