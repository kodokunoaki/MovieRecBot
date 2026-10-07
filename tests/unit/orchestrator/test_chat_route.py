"""Unit tests for the orchestrator's two-stage chat pipeline."""

import asyncio
import httpx
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.intent_extractor import IntentExtractor  # noqa: E402
from app.core.recommender import Recommender  # noqa: E402
from app.main import create_app  # noqa: E402
from shared.app.schemas import Intent, MovieCandidate  # noqa: E402
from tests.unit.orchestrator.test_session_store import FakeSessionStore  # noqa: E402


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
        self.received_seen: set[int] | None = None

    def retrieve(
        self, intent: Intent, seen_movie_ids: set[int] | None = None
    ) -> list[MovieCandidate]:
        """Return a deterministic candidate for the extracted intent."""
        self.received_intent = intent
        self.received_seen = seen_movie_ids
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
                '"min_vote_average":null,"clarification_needed":false}'
            ),
            (
                '{"reply_text":"Попробуйте Дюну.","recommendations":['
                '{"index":1,"reason":"Эпичный и атмосферный мир."}]}'
            ),
        ]
    )
    retriever = StubMovieRetriever()
    store = FakeSessionStore()
    store.seen = {62}
    app = create_app(
        llm_client,
        retriever,
        IntentExtractor(llm_client),
        Recommender(llm_client),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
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
    assert retriever.received_seen == {62}
    assert store.events == [
        "load_history",
        "load_seen",
        "load_feedback",
        "append_turn",
        "add_seen",
    ]
    assert store.turns[0].user_message == "хочу атмосферную фантастику"
    assert store.turns[0].intent == retriever.received_intent
    assert set(store.turns[0].model_dump()) == {"user_message", "intent"}
    assert store.shown_batches == [[438631]]
    assert store.seen == {62, 438631}


def test_chat_skips_retrieval_and_recommendation_for_a_clarification() -> None:
    """A clarification intent returns early without invoking the retriever."""
    llm_client = StubLLMClient(
        [
            (
                '{"genres":[],"mood":"","similar_to":[],"exclude":[],'
                '"max_runtime":null,"min_vote_average":null,'
                '"clarification_needed":true}'
            )
        ]
    )
    store = FakeSessionStore()
    app = create_app(
        llm_client,
        RaisingMovieRetriever(),
        IntentExtractor(llm_client),
        Recommender(llm_client),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
    )

    response = asyncio.run(_post_chat(app, "посоветуй что-нибудь"))

    assert response.status_code == 200
    assert response.json()["clarification_needed"] is True
    assert response.json()["movie_cards"] == []
    assert store.events == ["load_history", "load_seen", "load_feedback", "append_turn"]
    assert store.turns[0].intent.clarification_needed
    assert not store.seen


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

    def retrieve(
        self, intent: Intent, seen_movie_ids: set[int] | None = None
    ) -> list[MovieCandidate]:
        """Fail if a clarification request incorrectly reaches retrieval."""
        raise AssertionError(f"Retriever was called for {intent}")
