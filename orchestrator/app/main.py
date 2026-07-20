"""Entrypoint for the orchestrator HTTP service."""

import uvicorn
from fastapi import FastAPI

from app.api.routes import router
from app.core.config import settings
from app.llm_client import LLMClientProtocol, LlamaCppClient


def create_app(llm_client: LLMClientProtocol) -> FastAPI:
    """Create the HTTP application with its injected LLM dependency."""
    application = FastAPI()
    application.state.llm_client = llm_client
    application.include_router(router)
    return application


app = create_app(
    LlamaCppClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        request_timeout_seconds=settings.llm_request_timeout_seconds,
    )
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok"}


def main() -> None:
    """Run the HTTP server for local execution."""
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
