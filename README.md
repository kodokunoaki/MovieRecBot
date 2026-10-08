# movie-rec-bot — «Что посмотреть?»

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![uv managed](https://img.shields.io/badge/dependencies-uv-654FF0?logo=uv&logoColor=white)
![ruff format](https://img.shields.io/badge/format-ruff-D7FF64?logo=ruff&logoColor=111111)
[![Lint](https://github.com/kodokunoaki/MovieRecBot/actions/workflows/lint.yml/badge.svg)](https://github.com/kodokunoaki/MovieRecBot/actions/workflows/lint.yml)
[![Tests](https://github.com/kodokunoaki/MovieRecBot/actions/workflows/test.yml/badge.svg)](https://github.com/kodokunoaki/MovieRecBot/actions/workflows/test.yml)

A Telegram chatbot that recommends movies using a local LLM (Qwen2.5-3B-Instruct
via llama.cpp) and RAG over a movie catalog stored in Qdrant.

---

## What it does

You can send the orchestrator a movie request (for example, "something
atmospheric like Dune"), and it currently:

1. Loads recent conversation turns, shown movie IDs, and feedback from Redis
2. Extracts a validated structured intent with the local LLM, carrying prior
   preferences into follow-up messages and considering relevant likes/dislikes
   as soft stylistic context; a small context gate keeps history and feedback
   out of independent new requests and older topics out of later refinements,
   including comparative follow-ups; misplaced canonical genre references
   are normalized into an empty genre field
3. Embeds descriptive intent prose and retrieves Qdrant candidates with genre,
   runtime, and explicit rating filters, excluding already shown movies even
   when preference filters are relaxed
4. Produces a structured recommendation reply and per-movie reasons from only
   those candidates
5. Saves the user message and intent, plus the IDs of cards actually shown

Sessions retain five recent turns by default and expire after 24 hours of
inactivity. Each movie has 👍/👎 buttons with a confirmation toast. Redis keeps
the ten most recent movie reactions by default; changing a reaction replaces
the previous one. Feedback nudges relevant follow-ups without adding retrieval
filters or a permanent profile.

---

## Services

| Service        | What it does                                            |
|----------------|-----------------------------------------------------------|
| `bot`          | Telegram interface (aiogram)                                |
| `orchestrator` | FastAPI service: intent extraction, retrieval, and recommendations |
| `llm_server`   | llama.cpp server running Qwen2.5-3B-Instruct GGUF             |
| `ingestion`    | One-time load of the TMDB CSV snapshot into Qdrant            |
| `qdrant`       | Vector store for the movie catalog                            |
| `redis`        | Conversation history, shown movies, and temporary feedback                 |

---

## Prerequisites

- Docker and Docker Compose
- [uv](https://docs.astral.sh/uv/) for local (non-Docker) development
- A GPU is recommended for `llm_server` (CUDA image, `--n-gpu-layers`
  configurable — see below) but not strictly required; it will run on CPU
  more slowly if no GPU is available
- A Telegram bot token (from [@BotFather](https://t.me/BotFather))
- The TMDB CSV snapshot (see "Data" below)

---

## Setup

1. Copy the environment template and fill in your values:
   ```bash
   cp .env.example .env
   ```

2. Place the TMDB dataset at `ingestion/data/TMDB_movie_dataset_v11.csv`
   (see "Data" section below for details — this file is not committed to
   the repo).

3. Install dependencies (for local dev outside Docker):
   ```bash
   uv sync --all-packages
   ```

4. Bring up the stack:
   ```bash
   docker compose up -d
   ```

   On first run, `llm_server` downloads the model from Hugging Face — this
   can take several minutes depending on your connection. Subsequent
   restarts reuse the cached model (`model-cache` volume).

5. Run the ingestion pipeline once, to populate Qdrant (only needed the
   first time, or after intentionally replacing the CSV snapshot):
   ```bash
   cd ingestion
   uv run python -m app.load_dump
   QDRANT_URL=http://127.0.0.1:6333 uv run python -m app.embed_and_upsert
   ```

6. Check that things are up:
   ```bash
   curl http://localhost:8000/health        # orchestrator
   curl http://localhost:8081/v1/models      # llm_server
   ```

---

## Configuration

All configuration is via environment variables — see `.env.example` for the
full, current list. Key ones:

| Variable | Purpose |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Token from BotFather |
| `LLM_IMAGE` | llama.cpp server image (default: prebuilt CUDA image) |
| `LLM_BASE_URL` | OpenAI-compatible llama.cpp URL used by the orchestrator |
| `LLM_API_KEY` | API key sent by the orchestrator (not required by default llama.cpp) |
| `LLM_REQUEST_TIMEOUT_SECONDS` | Timeout for one orchestrator-to-LLM request |
| `HF_TOKEN` | Optional Hugging Face token used when downloading embedding model files |
| `QDRANT_URL` | Qdrant URL used by the orchestrator and ingestion service |
| `RETRIEVAL_TOP_K` | Number of vector-search candidates considered per request |
| `REDIS_URL` | Redis connection URL for orchestrator sessions |
| `SESSION_TTL_SECONDS` | Session inactivity expiry, default 86400 seconds |
| `HISTORY_TURN_LIMIT` | Maximum saved and prompted conversation turns, default 5 |
| `FEEDBACK_LIMIT` | Maximum saved and prompted movie reactions, default 10 |
| `MODEL_REPO` / `MODEL_FILE` | Which GGUF model to pull from Hugging Face |
| `LLM_CONTEXT_SIZE` | Context window for the LLM server |
| `LLM_GPU_LAYERS` | Number of layers offloaded to GPU |
| `TMDB_DUMP_PATH` | Path to the local, frozen TMDB CSV snapshot |
| `EMBEDDING_MODEL_NAME` | Embedding model used for Qdrant vectors |
| `MOVIE_INGESTION_LIMIT` | Number of highest-popularity usable movies to ingest |
| `INGESTION_BATCH_SIZE` | Number of documents embedded and upserted per batch |

This section must stay in sync with the actual `Settings` fields in each
service — update it whenever configuration changes.

---

## Data

The movie catalog comes from a **frozen TMDB CSV snapshot**
(dated 2026-07-15), not a live API. This is a
deliberate choice for this personal, non-commercial project.

---

## Development

Quick reference for pre-commit checklist:

```bash
uv run ruff format .                                    # format
uv run pylint bot orchestrator ingestion shared          # lint
uv run pytest tests/unit                                 # unit tests
uv run pytest tests/integration -m integration            # integration tests (needs docker compose up)
```
