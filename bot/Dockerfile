FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /workspace

COPY pyproject.toml uv.lock ./
COPY bot/pyproject.toml ./bot/pyproject.toml
COPY orchestrator/pyproject.toml ./orchestrator/pyproject.toml
COPY ingestion/pyproject.toml ./ingestion/pyproject.toml
COPY shared/pyproject.toml ./shared/pyproject.toml
COPY shared/app ./shared/app
RUN uv sync --frozen --no-dev --package movie-rec-bot --no-install-package movie-rec-bot

COPY bot/app ./bot/app
COPY shared/app ./bot/shared/app

WORKDIR /workspace/bot
CMD ["uv", "run", "python", "-m", "app.main"]
