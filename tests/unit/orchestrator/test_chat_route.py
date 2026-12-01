"""Unit tests for the orchestrator's two-stage chat pipeline."""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.config import settings  # noqa: E402
from app.core.explicit_constraints import only_catalog_constraints  # noqa: E402
from app.core.intent_extractor import IntentExtractor  # noqa: E402
from app.core.recommender import Recommender  # noqa: E402
from app.main import create_app  # noqa: E402
from shared.app.protocols import MovieRetrieverProtocol  # noqa: E402
from shared.app.schemas import FeedbackEntry, Intent, MovieCandidate  # noqa: E402
from shared.app.schemas import Turn  # noqa: E402
from tests.unit.orchestrator.test_session_store import FakeSessionStore  # noqa: E402


@pytest.mark.parametrize(
    "message,limit_result,status",
    [
        ("🎬" * 9, 0, 413),
        ("🎬" * 8, 0, 200),
        ("короткий", 17, 429),
        ("короткий", RedisConnectionError(), 503),
    ],
)
def test_chat_admission_precedes_history_and_model(
    message: str,
    limit_result: int | Exception,
    status: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "chat_max_message_chars", 8)
    limiter = AsyncMock()
    if isinstance(limit_result, Exception):
        limiter.reserve_chat.side_effect = limit_result
    else:
        limiter.reserve_chat.return_value = limit_result
    llm = AsyncMock()
    llm.complete.return_value = Intent(clarification_needed=True).model_dump_json()
    store = FakeSessionStore()
    app = create_app(
        llm,
        RaisingMovieRetriever(),
        IntentExtractor(llm),
        Recommender(llm),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
        rate_limiter=limiter,
    )
    reply = asyncio.run(_post_chat(app, message))
    assert reply.status_code == status
    if status == 413:
        limiter.reserve_chat.assert_not_awaited()
        assert "8" in reply.json()["detail"]
    else:
        limiter.reserve_chat.assert_awaited_once_with(
            "1", settings.chat_rate_limit, settings.chat_rate_window_seconds
        )
    if status == 200:
        llm.complete.assert_awaited_once()
        assert store.turns[0].user_message == message
    else:
        llm.complete.assert_not_awaited()
        assert not store.events
    if status == 429:
        assert reply.headers["retry-after"] == "17"


def test_raw_filter_instead_of_intent_never_reaches_retrieval() -> None:
    llm = AsyncMock()
    llm.complete.return_value = '{"query_filter":{"must":[]}}'
    store = FakeSessionStore()
    app = create_app(
        llm,
        RaisingMovieRetriever(),
        IntentExtractor(llm),
        Recommender(llm),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
        rate_limiter=store,
    )
    reply = asyncio.run(_post_chat(app, "Фильм до 90 минут"))
    assert reply.status_code == 200 and reply.json()["clarification_needed"]
    assert reply.json()["movie_cards"] == []
    assert llm.complete.await_count == 2
    assert not store.seen


def test_legacy_turn_and_feedback_text_are_bounded_on_followup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "chat_max_message_chars", 8)
    original = Turn(user_message="комедия " * 20, intent=Intent(max_runtime=90))
    store = FakeSessionStore([original])
    store.feedback.append(FeedbackEntry(tmdb_id=1, title="а" * 100, feedback="like"))
    llm = AsyncMock()
    llm.complete.return_value = Intent().model_dump_json()
    retriever = Mock(spec=MovieRetrieverProtocol)
    retriever.retrieve.return_value = []
    app = create_app(
        llm,
        retriever,
        IntentExtractor(llm),
        Recommender(llm),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
        rate_limiter=store,
    )
    assert asyncio.run(_post_chat(app, "Ещё")).status_code == 200
    context = json.loads(llm.complete.await_args.args[0])
    assert context["recent_turns"][0]["user_message"] == original.user_message[:8]
    assert context["recent_turns"][0]["intent"]["max_runtime"] == 90
    assert context["recent_feedback"][0]["title"] == "а" * 8
    assert (
        retriever.retrieve.call_args.kwargs["search_text"]
        == original.user_message[:8] + "\nЕщё"
    )


class StubLLMClient:
    """In-memory LLM implementation that returns queued JSON completions."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses

    async def complete(
        self,
        message: str,
        system_message: str | None = None,
        *,
        response_schema: dict[str, object] | None = None,
    ) -> str:
        """Return the next response and require that a system prompt was supplied."""
        assert system_message is not None
        return self._responses.pop(0)


class StubMovieRetriever:
    """In-memory retrieval implementation that records the extracted intent."""

    def __init__(self) -> None:
        self.received_intent: Intent | None = None
        self.received_seen: set[int] | None = None
        self.search_text = ""

    def retrieve(
        self,
        intent: Intent,
        seen_movie_ids: set[int] | None = None,
        *,
        search_text: str = "",
    ) -> list[MovieCandidate]:
        """Return a deterministic candidate for the extracted intent."""
        self.received_intent = intent
        self.received_seen = seen_movie_ids
        self.search_text = search_text
        return [
            MovieCandidate(
                tmdb_id=438631,
                title="Dune",
                year=2021,
                runtime_minutes=155,
                vote_average=7.789,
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
                '{"index":1,"evidence":"A desert planet","reason":"Эпичный и атмосферный мир."}]}'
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
        rate_limiter=store,
    )

    response = asyncio.run(_post_chat(app, "хочу атмосферную фантастику"))

    assert response.status_code == 200
    assert response.json() == {
        "reply_text": "Вот что может подойти:",
        "movie_cards": [
            {
                "tmdb_id": 438631,
                "title": "Dune",
                "year": 2021,
                "runtime_minutes": 155,
                "vote_average": 7.789,
                "reason": "Эпичный и атмосферный мир.",
            }
        ],
        "clarification_needed": False,
    }
    assert retriever.received_intent is not None
    assert retriever.received_intent.max_runtime == 120
    assert retriever.received_seen == {62}
    assert retriever.search_text == "хочу атмосферную фантастику"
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
        rate_limiter=store,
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
        self,
        intent: Intent,
        seen_movie_ids: set[int] | None = None,
        *,
        search_text: str = "",
    ) -> list[MovieCandidate]:
        """Fail if a clarification request incorrectly reaches retrieval."""
        raise AssertionError(f"Retriever was called for {intent}")


@pytest.mark.parametrize(
    "intent,words",
    [
        (
            Intent(genres=["Western"], max_runtime=5, min_vote_average=9.9),
            ("минут", "рейтинг"),
        ),
        (Intent(max_runtime=80), ("минут",)),
        (Intent(min_vote_average=8), ("рейтинг",)),
        (Intent(exclude=["Horror"]), ("жанр",)),
        (Intent(mood="quiet"), ("тему",)),
    ],
)
def test_empty_search_requests_new_conditions_and_remembers_intent(
    intent: Intent, words: tuple[str, ...]
) -> None:
    client = StubLLMClient([intent.model_dump_json()])
    retriever = Mock(spec=MovieRetrieverProtocol)
    retriever.retrieve.return_value = []
    store = FakeSessionStore()
    app = create_app(
        client,
        retriever,
        IntentExtractor(client),
        Recommender(client),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
        rate_limiter=store,
    )
    message = "Хочу фильм"
    if intent.min_vote_average is not None:
        message += f" с рейтингом от {intent.min_vote_average}"
    result = asyncio.run(_post_chat(app, message)).json()
    assert result["clarification_needed"] and result["movie_cards"] == []
    assert all(word in result["reply_text"] for word in words)
    assert result["reply_text"].endswith("?")
    assert store.turns[-1].intent == intent
    assert not store.shown_batches


def test_topic_followup_reaches_both_stages_and_abstention_marks_no_cards() -> None:
    first = "Хочу фильм про репетиции театральной труппы"
    current = "А что-нибудь до 95 минут?"
    client = StubLLMClient(
        [
            Intent(max_runtime=95).model_dump_json(),
            '{"reply_text":"?","recommendations":[]}',
        ]
    )
    retriever = StubMovieRetriever()
    store = FakeSessionStore()
    store.turns = [
        Turn(user_message="Хочу вестерн", intent=Intent(genres=["Western"])),
        Turn(user_message=first, intent=Intent()),
    ]
    app = create_app(
        client,
        retriever,
        IntentExtractor(client),
        Recommender(client),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
        rate_limiter=store,
    )
    reply = asyncio.run(_post_chat(app, current)).json()
    assert retriever.search_text == f"{first}\n{current}"
    assert reply["clarification_needed"] and reply["movie_cards"] == []
    assert reply["reply_text"].count("?") == 1
    assert store.shown_batches == [] and store.turns[-1].intent.max_runtime == 95


def test_verified_catalog_only_match_gets_a_synopsis_on_retry() -> None:
    client = StubLLMClient(
        [
            Intent(genres=["Science Fiction"]).model_dump_json(),
            '{"ru":"Недостоверно: рейтинг 9."}',
            '{"ru":"Пустынная планета оказывается в центре конфликта."}',
        ]
    )
    store = FakeSessionStore()
    app = create_app(
        client,
        StubMovieRetriever(),
        IntentExtractor(client),
        Recommender(client),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
        rate_limiter=store,
    )
    reply = asyncio.run(
        _post_chat(app, "Хочу фантастический фильм до 160 минут")
    ).json()
    assert not reply["clarification_needed"] and store.shown_batches == [[438631]]
    card = reply["movie_cards"][0]
    assert (card["runtime_minutes"], card["vote_average"], card["reason"]) == (
        155,
        7.789,
        "Пустынная планета оказывается в центре конфликта.",
    )


@pytest.mark.parametrize(
    ("request_text", "intent", "expected"),
    [
        ("Хочу фильм до 90 минут", Intent(max_runtime=90), True),
        ("Что-нибудь с рейтингом от 7", Intent(min_vote_average=7), True),
        ("Кино про космос до 90 минут", Intent(max_runtime=90), False),
        (
            "Хочу уютную комедию до 90 минут",
            Intent(genres=["Comedy"], max_runtime=90),
            False,
        ),
        ("Хочу фильм", Intent(), False),
    ],
)
def test_catalog_writing_requires_filters_to_cover_the_whole_request(
    request_text: str, intent: Intent, expected: bool
) -> None:
    assert only_catalog_constraints(request_text, intent) == expected


def test_atmospheric_genre_abstention_uses_the_mood_ranked_filtered_pool() -> None:
    client = StubLLMClient(
        [
            Intent(max_runtime=180).model_dump_json(),
            '{"recommendations":[]}',
            '{"ru":"Семья попадает на пустынную планету."}',
        ]
    )
    store = FakeSessionStore()
    app = create_app(
        client,
        StubMovieRetriever(),
        IntentExtractor(client),
        Recommender(client),
        history_store=store,
        seen_movies_store=store,
        feedback_store=store,
        rate_limiter=store,
    )
    reply = asyncio.run(
        _post_chat(app, "Хочу атмосферное фантастическое кино, не длиннее 3 часов")
    ).json()
    assert [card["tmdb_id"] for card in reply["movie_cards"]] == [438631]
    assert not reply["clarification_needed"]
    assert not only_catalog_constraints(
        "Хочу мрачный детектив", Intent(genres=["Mystery"]), allow_general_taste=True
    )
