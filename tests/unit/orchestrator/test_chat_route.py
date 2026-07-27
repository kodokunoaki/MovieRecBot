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
from shared.app.schemas import MovieCard  # noqa: E402  # Import follows paths.


class StubLLMClient:
    """In-memory LLM implementation used to keep the unit test offline."""

    async def complete(self, message: str) -> str:
        """Return a deterministic reply containing the received message."""
        return f"Reply: {message}"


class StubMovieRetriever:
    """In-memory retrieval implementation used to keep the unit test offline."""

    def retrieve(self, query_text: str) -> list[MovieCard]:
        """Return a deterministic result for the supplied query."""
        assert query_text == "Привет, как дела?"
        return [MovieCard(tmdb_id=438631, title="Dune", year=2021)]


def test_chat_returns_the_passthrough_response_shape() -> None:
    """The chat endpoint returns the stable response contract without I/O."""
    app = create_app(StubLLMClient(), StubMovieRetriever())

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
        "movie_cards": [
            {"tmdb_id": 438631, "title": "Dune", "year": 2021, "reason": ""}
        ],
        "clarification_needed": False,
    }
