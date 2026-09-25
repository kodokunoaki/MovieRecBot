"""Unit tests for the orchestrator's two-stage chat pipeline."""

import asyncio
import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).parents[3]
ORCHESTRATOR_DIR = PROJECT_ROOT / "orchestrator"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_DIR))

from app.core.intent_extractor import IntentExtractor  # noqa: E402
from app.core.recommender import Recommender  # noqa: E402
from app.main import create_app  # noqa: E402
from shared.app.schemas import Intent, MovieCandidate  # noqa: E402


class StubLLMClient:
    """In-memory LLM implementation that returns queued JSON completions."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses

    async def complete(self, message: str, system_message: str | None = None) -> str:
        """Return the next response and require that a system prompt was supplied."""
        assert system_message is not None
        return self._responses.pop(0)


class StubMovieRetriever:
    """In-memory retrieval implementation that records the extracted intent."""

    def __init__(self) -> None:
        self.received_intent: Intent | None = None

    def retrieve(self, intent: Intent) -> list[MovieCandidate]:
        """Return a deterministic candidate for the extracted intent."""
        self.received_intent = intent
        return [
            MovieCandidate(
                tmdb_id=438631,
                title="Dune",
                year=2021,
                overview="A desert planet becomes the center of a conflict.",
            )
        ]


def test_chat_runs_the_two_stage_pipeline_and_merges_candidate_details() -> None:
    """The route uses intent, retrieval, and validated recommendation output."""
    llm_client = StubLLMClient(
        [
            (
                '{"genres":["Science Fiction"],"mood":"atmospheric",'
                '"similar_to":[],"exclude":[],"max_runtime":120,'
                '"clarification_needed":false}'
            ),
            (
                '{"reply_text":"Попробуйте Дюну.","recommendations":['
                '{"index":1,"reason":"Эпичный и атмосферный мир."}]}'
            ),
        ]
    )
    retriever = StubMovieRetriever()
    app = create_app(
        llm_client,
        retriever,
        IntentExtractor(llm_client),
        Recommender(llm_client),
    )

    response = asyncio.run(_post_chat(app, "хочу атмосферную фантастику"))

    assert response.status_code == 200
    assert response.json() == {
        "reply_text": "Попробуйте Дюну.",
        "movie_cards": [
            {
                "tmdb_id": 438631,
                "title": "Dune",
                "year": 2021,
                "reason": "Эпичный и атмосферный мир.",
            }
        ],
        "clarification_needed": False,
    }
    assert retriever.received_intent is not None
    assert retriever.received_intent.max_runtime == 120


def test_chat_skips_retrieval_and_recommendation_for_a_clarification() -> None:
    """A clarification intent returns early without invoking the retriever."""
    llm_client = StubLLMClient(
        [
            (
                '{"genres":[],"mood":"","similar_to":[],"exclude":[],'
                '"max_runtime":null,"clarification_needed":true}'
            )
        ]
    )
    app = create_app(
        llm_client,
        RaisingMovieRetriever(),
        IntentExtractor(llm_client),
        Recommender(llm_client),
    )

    response = asyncio.run(_post_chat(app, "посоветуй что-нибудь"))

    assert response.status_code == 200
    assert response.json()["clarification_needed"] is True
    assert response.json()["movie_cards"] == []


async def _post_chat(app: object, message: str) -> httpx.Response:
    """Post one request through the FastAPI ASGI transport."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.post("/chat", json={"user_id": "1", "message": message})


class RaisingMovieRetriever:
    """Test double that proves the clarification branch returns before retrieval."""

    def retrieve(self, intent: Intent) -> list[MovieCandidate]:
        """Fail if a clarification request incorrectly reaches retrieval."""
        raise AssertionError(f"Retriever was called for {intent}")
