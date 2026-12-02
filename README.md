# MovieRec — What should I watch?

A Telegram bot for choosing a movie. Describe what you want to watch in Russian,
refine the request, or react to a recommendation with 👍 or 👎. The bot searches
a local TMDB catalog and describes each recommendation using its synopsis.
Chat defaults to 1000 characters per message and five requests per minute
per user. The [orchestrator settings](orchestrator/README.md) control both limits.

You can also ask in English. In a local run,
`Recommend a science fiction film about first contact.` returned *Contact*
with an English plot description. The Telegram welcome message, feedback
confirmations and some clarifying questions are in Russian. The 30-message
chat evaluation covers Russian conversations.

[Recommendation flow](docs/showcase/README.md#from-request-to-movie-card) ·
[Service diagram](docs/showcase/README.md#movierec-services) ·
[Screenshot walkthrough](docs/showcase/README.md#screenshot-walkthrough)

## Run locally

Use Docker Compose with NVIDIA GPU support. The reference machine has 16 GB RAM
and 2 GB VRAM. The default is Qwen2.5-3B-Instruct Q4_K_M with 18 layers
offloaded to the GPU. Russian plot sentences use a CPU translator with about
235 MiB of cached weights. First startup needs internet access for the models.

1. From the repository root, create a local configuration if you need one.

   ```bash
   cp -n .env.example .env
   ```

   For Telegram, set `TELEGRAM_BOT_TOKEN` to your token from
   [BotFather](https://t.me/BotFather). Clear the example `HF_TOKEN` value
   or supply a valid Hugging Face token for model downloads.

2. Start the backend and wait for both endpoints to respond.

   ```bash
   docker compose up -d qdrant redis llm_server orchestrator
   curl -fsS http://127.0.0.1:8081/v1/models
   curl -fsS http://127.0.0.1:8000/health
   ```

3. Check the movie catalog.

   ```bash
   curl -fsS http://127.0.0.1:6333/collections/movies
   ```

   A completed import of the project snapshot has `result.points_count = 50000`
   at the default limit. Reuse that catalog on restart. For a first or interrupted
   import, place the frozen CSV at `ingestion/data/TMDB_movie_dataset_v11.csv`
   and run from the repository root with Python 3.12+ and [uv](https://docs.astral.sh/uv/).

   ```bash
   uv sync --all-packages --frozen
   PYTHONPATH=ingestion:. QDRANT_URL=http://127.0.0.1:6333 \
     uv run --env-file .env python -m app.embed_and_upsert
   ```

4. Start the bot, open its Telegram chat and send `/start`.
   To try the backend directly, use the [HTTP example](orchestrator/README.md).

   ```bash
   docker compose up -d bot
   ```

## Development

Run the checks from the repository root. The integration suite needs the running
backend, a populated catalog and the FastEmbed and OPUS-MT models or download access.
For a release comparison, run the [Russian chat eval](tests/eval/README.md).
Movie cards pair catalog runtime and rating with a short plot description.
Plot requests can return a clarifying question when the retrieved stories do not fit.

```bash
uv sync --all-packages --frozen
uv run ruff format --check .
uv run ruff check .
uv run pylint bot orchestrator ingestion shared
uv run pytest tests/unit
uv run pytest tests/integration -m integration
```

[Configuration](.env.example) · [Architecture and data](ARCHITECTURE.md) ·
[Build status](PROGRESS.md) · [Telegram bot](bot/README.md) ·
[Orchestrator API](orchestrator/README.md) · [Showcase](docs/showcase/README.md) 
