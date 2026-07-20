"""Unit tests for the orchestrator chat route."""

import asyncio
import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).parents[3]
ORCHESTRATOR_DIR = PROJECT_ROOT / "orchestrator"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_DIR))

from app.main import create_app  # noqa: E402  # Import follows test-specific paths.


class StubLLMClient:
    """In-memory LLM implementation used to keep the unit test offline."""

    async def complete(self, message: str) -> str:
        """Return a deterministic reply containing the received message."""
        return f"Reply: {message}"


def test_chat_returns_the_passthrough_response_shape() -> None:
    """The chat endpoint returns the stable response contract without I/O."""
    app = create_app(StubLLMClient())

    async def post_chat() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/chat",
                json={"user_id": "1", "message": "Привет, как дела?"},
            )

    response = asyncio.run(post_chat())

    assert response.status_code == 200
    assert response.json() == {
        "reply_text": "Reply: Привет, как дела?",
        "movie_cards": [],
        "clarification_needed": False,
    }
