# Build progress

## Phase 1 — Infra skeleton

- [x] Docker Compose topology and uv workspace created.
- [x] Bot and orchestrator starter services created.
- [x] Shared `Ping` contract created.
- [x] Qdrant, Redis, and llama.cpp server definitions added.

### Handoff note

`llm_server` uses the prebuilt CUDA image and downloads its GGUF model from
Hugging Face into the named `model-cache` volume on first boot. The first start
can take several minutes; after it becomes healthy, its API is available at
`http://localhost:8081/v1/models`.
