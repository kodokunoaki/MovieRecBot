# Architecture

## Services and boundaries

| Component | Owns |
| --- | --- |
| `bot` | Telegram long polling, message formatting and reaction buttons. Calls the orchestrator over HTTP. |
| `orchestrator` | FastAPI routes, intent extraction, query embedding, retrieval and recommendation selection. |
| `llm_server` | Local OpenAI-compatible chat completions. Compose runs the llama.cpp CUDA image and caches the GGUF model in `model-cache`. |
| `qdrant` | Movie vectors and metadata in the `movies` collection, persisted in `qdrant_storage`. |
| `redis` | Per-user recent turns, shown movie IDs and feedback with an inactivity TTL. |
| `ingestion` | One-time local command that reads a frozen CSV, embeds documents in batches and upserts points into Qdrant. |

The bot and orchestrator exchange Pydantic models from
[shared schemas](shared/app/schemas.py). The orchestrator calls llama.cpp
through its [LLM client](orchestrator/app/llm_client.py). Both the retriever
and ingestion use the [Qdrant adapter](shared/app/qdrant_store.py).
Host ports and model cache mounts are defined in [Compose](compose.yml).

## Catalog

The catalog uses the 2026-07-15 snapshot of the
[TMDB movies dataset](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies).
Keep the CSV, derived exports and embeddings local to this personal,
non-commercial project. Review the data terms before any public deployment,
redistribution or commercial use.

Ingestion selects up to 50,000 unique IDs by popularity from released movies
with a title and an overview of at least 20 characters. Each point uses its
TMDB ID and one 384-dimensional cosine vector. Ingestion and the orchestrator
embed with the same in-process FastEmbed model, `intfloat/multilingual-e5-small`.
Documents start with `passage: ` and include the title, genres, overview and
keywords. Queries start with `query: `. A change of embedding space requires
re-embedding the catalog.

| Payload fields | Types |
| --- | --- |
| `tmdb_id`, `title`, `overview` | Integer ID and two strings |
| `genres`, `keywords` | Lists of strings. Genre filters use canonical TMDB names. |
| `release_year`, `runtime_minutes`, `vote_average` | Two integers and a float, each nullable |
| `original_language` | Language code, possibly empty |

## Recommendation flow

1. On `POST /chat`, the orchestrator checks message length, then atomically
   reserves a request in a per-user Redis window before reading the session.
   Rejected attempts leave the conversation and the window expiry untouched.
   Recognized follow-ups receive turns from the current topic and recent
   reactions as soft preferences.
   The LLM returns a validated `Intent`. Invalid output gets one corrective
   retry. If clarification is needed, the response contains a question and no cards.
2. The retriever embeds the viewer's wording and, when available, the English
   plot phrase or mood from intent extraction. It interleaves the two rankings
   inside one candidate limit. Matches on multiple plot terms in the overview
   or catalog keywords take precedence over single-word matches. Both searches
   apply the same genre, runtime, rating, exclusion and seen-ID filters.
   Reference titles are excluded. For requests covered entirely by catalog
   filters, retrieval embeds the requested genre and ranks its neighbours by
   rating and semantic position. Exclusions remain in the database filter.
   An empty pool prompts the viewer to change a constraint.
3. For Russian plot or mood requests the selector cites a passage from a
   numbered candidate and can ask a question if none fits. Requests covered
   by catalog filters skip that call. The orchestrator recovers one complete
   catalog sentence per film. Qwen can shorten long English passages. An int8
   OPUS-MT model translates each individual sentence on CPU. An unusable
   translation gets a single-film writing prompt. Runtime and rating come
   directly from the catalog. For an explicit genre with a broad preference
   such as “atmospheric”, the ranked genre matches can still be shown when
   the selector abstains.
4. Redis stores the user message and intent, and marks returned cards as shown.
   `POST /feedback` replaces the user's earlier reaction to that movie.
   Defaults are five recent turns, ten reactions and a 24-hour inactivity TTL.
