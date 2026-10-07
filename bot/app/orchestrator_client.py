"""HTTP client for the orchestrator chat endpoint."""

from typing import Protocol

import httpx

from shared.app.schemas import (
    ChatRequest,
    ChatResponse,
    Feedback,
    FeedbackRequest,
    FeedbackResponse,
)


class OrchestratorClientProtocol(Protocol):
    """Minimal interface for requesting a movie recommendation."""

    async def chat(self, user_id: str, message: str) -> ChatResponse:
        """Return the orchestrator's response for one user message."""

    async def send_feedback(
        self, user_id: str, tmdb_id: int, title: str, feedback: Feedback
    ) -> None:
        """Record a reaction for one recommended movie."""


class HttpOrchestratorClient:
    """Call the orchestrator's HTTP chat endpoint."""

    def __init__(self, base_url: str, request_timeout_seconds: float) -> None:
        self._base_url = base_url.rstrip("/")
        self._request_timeout_seconds = request_timeout_seconds

    async def chat(self, user_id: str, message: str) -> ChatResponse:
        """Send a message to the orchestrator and validate its response."""
        request = ChatRequest(user_id=user_id, message=message)
        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._request_timeout_seconds,
        ) as client:
            response = await client.post("/chat", json=request.model_dump())
        response.raise_for_status()
        return ChatResponse.model_validate(response.json())

    async def send_feedback(
        self, user_id: str, tmdb_id: int, title: str, feedback: Feedback
    ) -> None:
        """Send shared, validated feedback and verify acknowledgement."""
        request = FeedbackRequest(
            user_id=user_id, tmdb_id=tmdb_id, title=title, feedback=feedback
        )
        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=self._request_timeout_seconds,
        ) as client:
            response = await client.post(
                "/feedback", json=request.model_dump(mode="json")
            )
        response.raise_for_status()
        FeedbackResponse.model_validate(response.json())
