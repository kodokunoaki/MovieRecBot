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

The Telegram conversation and feedback buttons were verified manually on
2026-10-07. Automated checks live in [unit tests](tests/unit) and
[integration tests](tests/integration).

## Next goals

- [ ] 10 — Give each movie card with a usable synopsis one concrete plot sentence
  in natural Russian, including cards returned by genre, runtime or rating alone.
- [ ] 11 — Improve selection for mood and audience preferences. Recheck the
  rainy-evening film, comedy without romance and live-action family film cases.
- [ ] 12 — Score film relevance and Russian prose separately in the blind eval.
  Track missing descriptions and response latency on the reference machine.
- [ ] 13 — Cap input length and per-user request rate before calling the local
  model. Test that untrusted text cannot bypass validated catalog filters.
