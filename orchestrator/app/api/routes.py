"""HTTP routes for the orchestrator service."""

from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request

from app.llm_client import LLMClientProtocol
from shared.app.schemas import ChatRequest, ChatResponse

router = APIRouter()


def get_llm_client(request: Request) -> LLMClientProtocol:
    """Provide the LLM client configured on the application instance."""
    return cast(LLMClientProtocol, request.app.state.llm_client)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    chat_request: ChatRequest,
    llm_client: Annotated[LLMClientProtocol, Depends(get_llm_client)],
) -> ChatResponse:
    """Pass a user's raw message through to the configured LLM."""
    reply_text = await llm_client.complete(chat_request.message)
    return ChatResponse(reply_text=reply_text)
