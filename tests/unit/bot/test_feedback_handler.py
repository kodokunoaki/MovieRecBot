"""Movie button, callback, and HTTP feedback client regression tests."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from aiogram.types import CallbackQuery, InaccessibleMessage

from tests.service_imports import activate_service_app

activate_service_app("bot")

from app.handlers.feedback import handle_feedback  # noqa: E402
from app.keyboards import feedback_keyboard  # noqa: E402
from app.orchestrator_client import HttpOrchestratorClient  # noqa: E402
from shared.app.schemas import ChatResponse, Feedback, MovieCard  # noqa: E402


def _response() -> ChatResponse:
    """Include unicode and punctuation that must survive title recovery."""
    return ChatResponse(
        reply_text="Варианты",
        movie_cards=[
            MovieCard(tmdb_id=438631, title="Dune", year=2021),
            MovieCard(tmdb_id=2, title='Луна: "👍" 🌙', year=None),
        ],
    )


def test_keyboard_has_one_compact_button_pair_per_card() -> None:
    """Titles stay in labels; each payload fits Telegram's 64-byte bound."""
    keyboard = feedback_keyboard(_response())
    assert keyboard is not None
    assert [[b.callback_data for b in row] for row in keyboard.inline_keyboard] == [
        ["fb:438631:like", "fb:438631:dislike"],
        ["fb:2:like", "fb:2:dislike"],
    ]
    assert all(
        len(b.callback_data.encode()) < 64
        for row in keyboard.inline_keyboard
        for b in row
    )
    assert feedback_keyboard(ChatResponse(reply_text="Какой жанр?")) is None


def _callback(data: str) -> CallbackQuery:
    """Build the actual Telegram callback shape including its original markup."""
    keyboard = feedback_keyboard(_response())
    return CallbackQuery.model_validate(
        {
            "id": "tap",
            "from": {"id": 42, "is_bot": False, "first_name": "Test"},
            "chat_instance": "test",
            "data": data,
            "message": {
                "message_id": 1,
                "date": 1,
                "chat": {"id": 42, "type": "private"},
                "text": "Cards",
                "reply_markup": keyboard.model_dump(),
            },
        }
    )


@pytest.mark.parametrize("action", [Feedback.LIKE, Feedback.DISLIKE])
def test_callback_sends_title_id_and_action_and_only_answers(action: Feedback) -> None:
    """A tap records the callback user's reaction and acknowledges with a toast."""
    callback = _callback(f"fb:2:{action.value}")
    client = AsyncMock()
    with patch.object(CallbackQuery, "answer", new_callable=AsyncMock) as answer:
        asyncio.run(handle_feedback(callback, client))
    client.send_feedback.assert_awaited_once_with(
        user_id="42",
        tmdb_id=2,
        title='Луна: "👍" 🌙',
        feedback=action,
    )
    answer.assert_awaited_once()
    assert (
        "понравившиеся" in answer.call_args.args[0]
        if action == Feedback.LIKE
        else "Учтено" in answer.call_args.args[0]
    )


@pytest.mark.parametrize(
    "data", ["fb:x:like", "fb:2:other", "fb:2:like:extra", "fb:99:like"]
)
def test_invalid_callback_does_not_send_feedback(data: str) -> None:
    """Malformed or unmatched callbacks end the spinner without an HTTP call."""
    client = AsyncMock()
    with patch.object(CallbackQuery, "answer", new_callable=AsyncMock) as answer:
        asyncio.run(handle_feedback(_callback(data), client))
    client.send_feedback.assert_not_awaited()
    answer.assert_awaited_once()


def test_inaccessible_message_gets_a_toast() -> None:
    """An old message without accessible markup cannot provide a title."""
    client = AsyncMock()
    callback = _callback("fb:2:like")
    callback = callback.model_copy(
        update={
            "message": InaccessibleMessage(
                message_id=1,
                chat=callback.message.chat,
                date=0,
            )
        }
    )
    with patch.object(CallbackQuery, "answer", new_callable=AsyncMock) as answer:
        asyncio.run(handle_feedback(callback, client))
    client.send_feedback.assert_not_awaited()
    answer.assert_awaited_once()


@pytest.mark.parametrize(
    "error",
    [
        httpx.ReadTimeout("timeout"),
        httpx.HTTPStatusError(
            "unavailable",
            request=httpx.Request("POST", "http://test/feedback"),
            response=httpx.Response(503),
        ),
    ],
)
def test_feedback_failure_answers_without_claiming_success(
    error: httpx.HTTPError,
) -> None:
    """Network and server errors receive a retry toast."""
    client = AsyncMock()
    client.send_feedback.side_effect = error
    with patch.object(CallbackQuery, "answer", new_callable=AsyncMock) as answer:
        asyncio.run(handle_feedback(_callback("fb:2:like"), client))
    assert "Не удалось сохранить" in answer.call_args.args[0]


def test_http_client_posts_the_shared_feedback_contract() -> None:
    """The concrete client sends the exact endpoint and JSON without a network."""
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"status": "ok"})

    real_client = httpx.AsyncClient
    with patch(
        "httpx.AsyncClient",
        side_effect=lambda **kw: real_client(
            **kw, transport=httpx.MockTransport(respond)
        ),
    ):
        asyncio.run(
            HttpOrchestratorClient("http://orchestrator:8000", 120).send_feedback(
                "42",
                2,
                "Луна",
                Feedback.LIKE,
            )
        )
    assert requests[0].url.path == "/feedback"
    assert json.loads(requests[0].content) == {
        "user_id": "42",
        "tmdb_id": 2,
        "title": "Луна",
        "feedback": "like",
    }
