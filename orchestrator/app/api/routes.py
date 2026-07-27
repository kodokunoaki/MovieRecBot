"""HTTP routes for the orchestrator service."""

from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request

from app.llm_client import LLMClientProtocol
from shared.app.protocols import MovieRetrieverProtocol
from shared.app.schemas import ChatRequest, ChatResponse

router = APIRouter()


async def get_llm_client(request: Request) -> LLMClientProtocol:
    """Provide the LLM client configured on the application instance."""
    return cast(LLMClientProtocol, request.app.state.llm_client)


async def get_movie_retriever(request: Request) -> MovieRetrieverProtocol:
    """Provide the movie retriever configured on the application instance."""
    return cast(MovieRetrieverProtocol, request.app.state.movie_retriever)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    chat_request: ChatRequest,
    llm_dependency: Annotated[object, Depends(get_llm_client)],
    movie_retriever_dependency: Annotated[object, Depends(get_movie_retriever)],
) -> ChatResponse:
    """Return the passthrough reply and raw-message vector candidates."""
    llm_client = cast(LLMClientProtocol, llm_dependency)
    movie_retriever = cast(MovieRetrieverProtocol, movie_retriever_dependency)
    reply_text = await llm_client.complete(chat_request.message)
    movie_cards = movie_retriever.retrieve(chat_request.message)
    return ChatResponse(reply_text=reply_text, movie_cards=movie_cards)
