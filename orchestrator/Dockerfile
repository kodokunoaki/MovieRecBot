FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /workspace
ENV PYTHONPATH=/workspace

COPY pyproject.toml uv.lock ./
COPY bot/pyproject.toml ./bot/pyproject.toml
COPY orchestrator/pyproject.toml ./orchestrator/pyproject.toml
COPY ingestion/pyproject.toml ./ingestion/pyproject.toml
COPY shared/pyproject.toml ./shared/pyproject.toml
COPY shared/app ./shared/app
RUN uv sync --frozen --no-dev --package movie-rec-orchestrator \
    --no-install-package movie-rec-orchestrator

COPY orchestrator/app ./orchestrator/app

WORKDIR /workspace/orchestrator
CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
