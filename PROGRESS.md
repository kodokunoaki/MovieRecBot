# Build status

- [x] 1 — Docker Compose services, uv workspace and health endpoint.
- [x] 2 — Orchestrator-to-llama.cpp chat completion.
- [x] 3 — Offline TMDB ingestion and populated Qdrant catalog.
- [x] 4 — Multilingual vector retrieval in the orchestrator.
- [x] 5 — Validated intent, filtered retrieval and candidate-based recommendations.
- [x] 6 — Telegram polling, movie cards and clarification replies.
- [x] 7a — Redis conversation history, session expiry and shown-movie exclusion.
- [x] 7b — Per-movie reactions, follow-up context and colloquial genre handling.
- [x] 8 — Russian chat evaluation, hard catalog filters and explicit relaxation.
- [x] 9 — Catalog facts in cards, plot-aware retrieval and clarification for unsuitable candidates.
- [x] 10 — One catalog-based Russian plot sentence for recommended films, including genre, runtime and rating requests.
- [x] 11 — Mood and audience ranking with checks for a rainy evening, comedy without romance and family films without animation.
- [x] 12 — Completed blind comparison with separate votes for selection and wording, plus missing descriptions and local response latency.
- [x] 13 — Chat length and per-user rate limits before inference. Regression
  tests cover concurrent requests and enforce catalog filters with untrusted text.
- [x] Documented the [recommendation flow](docs/showcase/movie-rec-flow.excalidraw)
  and [service architecture](docs/showcase/services.excalidraw) in Excalidraw.

The Telegram conversation and feedback buttons were verified manually on
2026-10-07. Automated checks live in [unit tests](tests/unit) and
[integration tests](tests/integration).
