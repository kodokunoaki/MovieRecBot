"""Entrypoint for the orchestrator HTTP service."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI

from app.api.routes import router
from app.core.config import settings
from app.core.intent_extractor import IntentExtractor
from app.core.recommender import Recommender
from app.core.retriever import QdrantRetriever
from app.core.session_store import RedisSessionStore
from app.embedding_client import FastEmbedClient
from app.synopsis_translator import CatalogTranslator
from app.llm_client import LLMClientProtocol, LlamaCppClient
from shared.app.protocols import (
    ConversationHistoryProtocol,
    FeedbackProtocol,
    MovieRetrieverProtocol,
    SeenMoviesProtocol,
)
from shared.app.qdrant_store import QdrantStore


@asynccontextmanager
async def _lifespan(application: FastAPI) -> AsyncGenerator[None]:
    """Initialize live dependencies once when the service starts."""
    session_store = None
    if any(
        not hasattr(application.state, name)
        for name in ("history_store", "seen_movies_store", "feedback_store")
    ):
        session_store = RedisSessionStore(
            settings.redis_url,
            settings.session_ttl_seconds,
            settings.history_turn_limit,
            settings.feedback_limit,
        )
        if not hasattr(application.state, "history_store"):
            application.state.history_store = session_store
        if not hasattr(application.state, "seen_movies_store"):
            application.state.seen_movies_store = session_store
        if not hasattr(application.state, "feedback_store"):
            application.state.feedback_store = session_store
    if not hasattr(application.state, "llm_client"):
        application.state.llm_client = LlamaCppClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            request_timeout_seconds=settings.llm_request_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
        )
    if not hasattr(application.state, "intent_extractor"):
        application.state.intent_extractor = IntentExtractor(
            application.state.llm_client
        )
    if not hasattr(application.state, "recommender"):
        application.state.recommender = Recommender(
            application.state.llm_client, CatalogTranslator(settings.synopsis_cache_dir)
        )
    if not hasattr(application.state, "movie_retriever"):
        embedding_client = FastEmbedClient(settings.embedding_model_name)
        vector_store = QdrantStore(settings.qdrant_url)
        application.state.movie_retriever = QdrantRetriever(
            embedding_client=embedding_client,
            vector_store=vector_store,
            retrieval_top_k=settings.retrieval_top_k,
        )
    try:
        yield
    finally:
        if session_store is not None:
            await session_store.close()


def create_app(
    llm_client: LLMClientProtocol | None = None,
    movie_retriever: MovieRetrieverProtocol | None = None,
    intent_extractor: IntentExtractor | None = None,
    recommender: Recommender | None = None,
    *,
    history_store: ConversationHistoryProtocol | None = None,
    seen_movies_store: SeenMoviesProtocol | None = None,
    feedback_store: FeedbackProtocol | None = None,
) -> FastAPI:
    """Create the HTTP app with injected test doubles or startup dependencies."""
    application = FastAPI(lifespan=_lifespan)
    if llm_client is not None:
        application.state.llm_client = llm_client
    if movie_retriever is not None:
        application.state.movie_retriever = movie_retriever
    if intent_extractor is not None:
        application.state.intent_extractor = intent_extractor
    if recommender is not None:
        application.state.recommender = recommender
    if history_store is not None:
        application.state.history_store = history_store
    if seen_movies_store is not None:
        application.state.seen_movies_store = seen_movies_store
    if feedback_store is not None:
        application.state.feedback_store = feedback_store
    application.include_router(router)
    return application


app = create_app()


@app.get("/health")
async def health() -> dict[str, str]:
    """Return the service health status."""
    return {"status": "ok"}


def main() -> None:
    """Run the HTTP server for local execution."""
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
