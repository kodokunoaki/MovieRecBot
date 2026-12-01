# AGENTS.md

Rules for AI agents (Codex, Claude, Cursor, etc.) and project developers.
Follow these instructions for any code changes in this project.

---

## Context — read this first

This is a monorepo with 4 independent services: `bot/`, `orchestrator/`,
`ingestion/`, `llm_server/`, plus a `shared/` package for cross-service contracts.

**Before starting any task, read `ARCHITECTURE.md`** — it describes service
responsibilities, the Qdrant collection schema, the JSON contracts between
services, and the current build phase (see `PROGRESS.md` for what's already
done). Do not re-derive the architecture from scratch or guess at contracts —
if something isn't in ARCHITECTURE.md, ask rather than invent it.

Each task targets exactly one phase from PROGRESS.md. Do not touch files
belonging to a later phase unless the task explicitly says so.

---

## Code style

- Formatter: **ruff format** (Black-compatible) — applied to every `.py` file,
  in every service.
- Linter: **pylint**, one shared `.pylintrc` at the repo root, used by all
  services — must pass with no errors before a task is done.
- Before committing: `uv run ruff format .` and `uv run pylint bot orchestrator
  ingestion shared` (run from repo root).
- Lines no longer than 88 characters.
- Type hints are mandatory on all function arguments and return values.

---

## Project structure (monorepo, uv workspace)

```
movie-rec-bot/
├── pyproject.toml          # uv workspace root, shared dev deps (ruff, pylint, pytest)
├── uv.lock
├── docker-compose.yml
├── .env.example
├── ARCHITECTURE.md
├── PROGRESS.md
├── AGENTS.md
│
├── bot/                     # Telegram layer (aiogram)
│   ├── pyproject.toml        # workspace member
│   └── app/
│       ├── main.py
│       ├── handlers/
│       ├── keyboards.py
│       └── core/config.py
│
├── orchestrator/            # FastAPI brain service
│   ├── pyproject.toml
│   └── app/
│       ├── main.py
│       ├── api/routes.py
│       ├── core/
│       │   ├── intent_extractor.py
│       │   ├── retriever.py
│       │   ├── recommender.py
│       │   └── session_store.py
│       ├── llm_client.py
│       ├── embedding_client.py
│       └── core/config.py
│
├── ingestion/                # frozen TMDB CSV snapshot -> Qdrant, one-time load
│   ├── pyproject.toml
│   ├── data/
│   │   └── TMDB_movie_dataset_v11.csv  # gitignored, snapshot as of 2026-07-15
│   └── app/
│       ├── load_dump.py       # reads the local CSV, no live API calls
│       ├── build_documents.py
│       ├── embed_and_upsert.py
│       └── core/config.py
│
├── llm_server/               # no custom code — see docker-compose.yml
│                              # uses ghcr.io/ggml-org/llama.cpp:server-cuda,
│                              # pulls model from HF via --hf-repo/--hf-file
│                              # into a named volume (model-cache), no local
│                              # models/ dir, no Dockerfile
│
├── shared/                   # cross-service contracts, workspace member
│   ├── pyproject.toml
│   └── app/
│       ├── schemas.py          # Pydantic models used by 2+ services
│       │                        # (ChatRequest, ChatResponse, Intent, MovieCard)
│       └── prompts/
│           ├── intent_extraction.txt
│           └── final_recommendation.txt
│
└── tests/
    ├── unit/                   # mirrors service structure, e.g. tests/unit/orchestrator/
    └── integration/
```

**Not allowed:**
- Business logic in any `main.py` — orchestration only.
- Creating `.py` files outside a service's `app/` or outside `tests/` without
  prior agreement.
- Duplicating a schema that already exists in `shared/app/schemas.py` inside a
  single service — if 2+ services need it, it belongs in `shared`.
- Calling the LLM HTTP API from anywhere except `orchestrator/app/llm_client.py`.
- Calling Qdrant from anywhere except `orchestrator/app/core/retriever.py` (query
  side) and `ingestion/app/embed_and_upsert.py` (write side).
- Committing `ingestion/data/` (the TMDB CSV snapshot, or any derived exports
  of it) to git — this is a personal, non-commercial, non-distributed project
  (see ARCHITECTURE.md's data source note); the dump stays local and out of
  the repo (`ingestion/data/` is gitignored).

---

## Configuration

- Each service has its own `Settings` model (`app/core/config.py`) via
  **pydantic-settings** — do not create a single shared settings object across
  services; they deploy and scale independently.
- Values come from `.env` / environment variables — every field must be listed
  in the root `.env.example`.
- Exactly one instance per service: `settings = Settings()` at the end of
  `config.py`.
- No `os.environ.get(...)` or hardcoded values anywhere outside `config.py`.
- Cross-service URLs (e.g. orchestrator's URL for the bot, llm_server's URL for
  the orchestrator) always default to the Docker Compose service name
  (`http://orchestrator:8000`, `http://llm_server:8080/v1`,
  `http://qdrant:6333`, `http://redis:6379`) — never hardcode `localhost`
  outside local dev overrides.

---

## Data schemas & contracts

- Every entity exchanged **between services** (ChatRequest, ChatResponse,
  Intent, MovieCard, embedding request/response) lives in
  `shared/app/schemas.py` — both sides import from there, never redefine.
- Entities used only **within one service** can live in that service's own
  `app/schemas.py` if needed, but check `shared` first.
- Do not pass raw `dict`s across a service boundary where a shared schema
  exists.
- Sampling parameters (temperature, top_p, min_p) have valid ranges/defaults
  defined once via Pydantic field constraints in `shared/app/schemas.py`.

---

## Imports

Absolute imports rooted at each service's own package:

```python
# ✅ Correct, inside orchestrator/
from app.core.config import settings
from app.llm_client import LLMClient
from shared.app.schemas import ChatRequest, Intent

# ❌ Incorrect
from core.config import settings
from .llm_client import LLMClient
import schemas
```

---

## Entry points

- `bot`: `uv run python -m app.main` (from `bot/`)
- `orchestrator`: `uv run uvicorn app.main:app --host 0.0.0.0 --port 8000` (from
  `orchestrator/`)
- `ingestion`: `uv run python -m app.load_dump` and
  `uv run python -m app.embed_and_upsert` (from `ingestion/`) — one-time load
  of the frozen CSV snapshot (`ingestion/data/TMDB_movie_dataset_v11.csv`, as
  of 2026-07-15). No scheduler, no live API, no automated refresh.

Every service's `main.py` (where applicable) must have:

```python
if __name__ == "__main__":
    main()
```

---

## Dependencies

- **uv workspace** — the root `pyproject.toml` declares the workspace members
  (`bot`, `orchestrator`, `ingestion`, `shared`). No bare `pip`, `poetry`, or
  `conda` anywhere.
- Add a dependency to a specific service: `cd <service> && uv add <package>`
  (or `--group dev`).
- `shared` is added as a path dependency by any service that needs it — do not
  copy-paste its contents.
- Install everything from repo root: `uv sync --all-packages`
- Never edit `uv.lock` by hand.

---

## Docker

- Every service runs via its own `Dockerfile` using `uv` internally — no
  `pip install` inside any image.
- `llm_server` is the exception — it runs a prebuilt image
  (`ghcr.io/ggml-org/llama.cpp:server-cuda`) directly via docker-compose, with
  no custom Dockerfile and no local model files. It downloads its GGUF model
  from Hugging Face on first start (`--hf-repo`/`--hf-file`) into a named
  volume — do not add a `llm_server/Dockerfile` or a local `models/` dir
  unless we deliberately decide to pin/vendor a model file later.
- The embedding model is loaded in-process via `fastembed` in both
  `ingestion` and `orchestrator` — it is not a separate service or container.
  Mount a named volume (e.g. `embedding-model-cache`) to each of those
  services' Dockerfiles/compose entries so the model weights persist across
  container recreation instead of re-downloading from Hugging Face each time.
- Any new env var read by a service's `config.py` must be added to the root
  `.env.example` and to that service's block in `docker-compose.yml`.
- Never hardcode inter-service URLs — always through `settings`, defaulting to
  the Compose network service name.

---

## Tests

- Tests live in `tests/`, split into `tests/unit/<service>/` and
  `tests/integration/`, files named `test_*.py`.
- Any new functionality needs a test.
- Run everything: `uv run pytest tests/` (from repo root)
- Unit tests: `uv run pytest tests/unit` — no network, no Docker, no real LLM
  or Qdrant calls. Mock HTTP with `respx`/`httpx` mock transport or
  `pytest-mock`.
- Integration tests assume `docker compose up -d llm_server qdrant redis` is
  running, marked with `@pytest.mark.integration`.
- Orchestrator's two LLM calls (intent extraction, final recommendation) and
  the Qdrant retrieval must each have a unit test with a mocked response, plus
  at least one integration test exercising the full `/chat` flow.

---

## Linting & CI

- Root `.pylintrc` is the single source of truth across all services.
- No inline `# pylint: disable=...` to dodge a real issue — fix the code, or
  disable narrowly at the line with a one-line reason if it's a genuine
  false positive.
- CI must pass before a task is done. Locally: `uv run pylint bot orchestrator
  ingestion shared` and `uv run pytest tests/unit --cov`.

---

## Design principles (SOLID / OOP)

Applies to all services — not abstract theory, concrete rules for this
codebase:

- **Single Responsibility**: the module split already encodes this — don't
  let `intent_extractor.py` also do retrieval, or `retriever.py` also format
  the final reply. If a module starts doing two things, split it.
- **Dependency Inversion**: high-level orchestration code
  (`intent_extractor.py`, `recommender.py`, `retriever.py`) depends on
  abstractions, not concrete clients. Define narrow `typing.Protocol`
  interfaces for the things that have more than one possible implementation
  or need mocking in tests — at minimum: `LLMClientProtocol` (used by
  `llm_client.py`'s concrete implementation), `EmbeddingClientProtocol`
  (`embedding_client.py`), `VectorStoreProtocol` (`retriever.py`'s Qdrant
  calls), `SessionStoreProtocol` (`session_store.py`'s Redis calls). Classes
  that use these take them as constructor arguments (dependency injection),
  not as global imports — this is what makes the "mock the HTTP calls to the
  LLM server" rule in the Tests section actually easy to do.
- **Interface Segregation**: keep each Protocol to the methods actually
  called — e.g. `EmbeddingClientProtocol` needs `embed(text: str) ->
  list[float]`, not a grab-bag of every method the underlying library
  happens to expose.
- **Open/Closed**: if we ever add a second LLM backend or swap the embedding
  library, that should mean writing a new class that satisfies the existing
  Protocol, not editing every call site that uses `LLMClientProtocol`.
- **Liskov Substitution**: any class implementing a Protocol must honor its
  contract (same return type and shape, same error behavior) — a test double
  and the real client must be interchangeable without the caller knowing.
- **Not everything needs to be a class.** Pure, stateless transformations
  (`build_documents.py`'s document formatting, Pydantic validation logic) stay
  as plain functions. Reach for classes where there's actual state or an
  external dependency to inject (API clients, stores) — not by default.

---

## Security

Proportionate to a personal, non-commercial pet project — not enterprise
theater, but the basics that are cheap to get right from the start:

- **Secrets**: `.env` is gitignored (already required by the Docker section).
  Never log a full token/API key/value from `settings` — if a client logs
  request details for debugging, redact `LLM_API_KEY`, `TELEGRAM_BOT_TOKEN`,
  and similar fields. Never put a real secret in `.env.example` — placeholder
  values only.
- **Network exposure**: services with no reason to be reachable from outside
  the host (`qdrant`, `redis`, `llm_server`) bind their ports to `127.0.0.1`
  only in `docker-compose.yml` (e.g. `"127.0.0.1:6333:6333"`), matching the
  pattern already proven in `local-llm-chat`. `orchestrator`'s port follows
  the same rule unless there's a deliberate reason to expose it more widely.
  `bot` needs no exposed ports at all if using long polling (no webhook).
- **Prompt injection / untrusted text awareness**: user messages and
  retrieved Qdrant document content (`overview`, `keywords`, etc.) are
  untrusted text, not instructions. The `Intent` extracted from an LLM call
  must be validated against its Pydantic schema before `retriever.py` uses
  it — never build a raw Qdrant filter or query string by string-interpolating
  unvalidated LLM output. Never treat LLM output as a command to execute,
  shell out to, or use to alter application control flow — it's a text field
  for a chat reply, nothing else has that capability in this codebase and it
  should stay that way.
- **Basic abuse protection**: since `llm_server` runs on local hardware
  (not infinitely scalable, no per-request cost ceiling like a paid API),
  `bot`/`orchestrator` should apply a simple per-`user_id` rate limit (exact
  mechanism TBD when `session_store.py`/Redis is built in Phase 7) so one
  user spamming messages can't starve the LLM for everyone else testing the
  bot.

---

## Prompt conventions (orchestrator-specific)

- Prompt templates live only in `shared/app/prompts/*.txt` — never inline
  f-strings scattered across `intent_extractor.py` / `recommender.py`.
- Intent extraction must request strict JSON output matching the `Intent`
  schema in `shared/app/schemas.py` — if the model's output fails Pydantic
  validation, retry once with a corrective system message before falling back
  to a clarifying question.
- Final recommendation prompt receives candidates as a compact JSON list
  (id, title, year, short overview) — never the full Qdrant payload.

---

## README

- On any change to a service's behavior, config, or structure, update that
  service's own `README.md` in the same commit, plus the root `README.md` if
  the overall flow changed.
- Root README's hardware note (16GB RAM / 2GB VRAM, default model) stays
  accurate if the default model or GPU-layer settings change.

---

## Checklist before finishing a task

- [ ] Read ARCHITECTURE.md + PROGRESS.md for this task's phase
- [ ] New/changed clients and stores depend on a `Protocol`, injected via
      constructor — not imported and instantiated inline where used
- [ ] Code formatted: `uv run ruff format .`
- [ ] Lint passes: `uv run pylint bot orchestrator ingestion shared`
- [ ] Types annotated everywhere
- [ ] New functionality covered by tests: `uv run pytest tests/`
- [ ] Shared contracts added to `shared/app/schemas.py`, not duplicated
- [ ] README(s) updated if needed
- [ ] Imports are `from app.* import ...` or `from shared.app.* import ...`
- [ ] No hardcoded values — everything through `settings`
- [ ] No direct LLM calls outside `orchestrator/app/llm_client.py`
- [ ] No direct Qdrant calls outside `retriever.py` / `embed_and_upsert.py`
- [ ] New env var reflected in `.env.example` and `docker-compose.yml`
- [ ] No secrets logged or hardcoded; `.env.example` has placeholders only
- [ ] Internal-only services (`qdrant`, `redis`, `llm_server`) bound to
      `127.0.0.1` in `docker-compose.yml`, not `0.0.0.0`
- [ ] PROGRESS.md checklist updated for this phase
