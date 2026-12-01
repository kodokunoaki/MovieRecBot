"""Unit tests for the ordinary chat handler."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from tests.service_imports import activate_service_app

activate_service_app("bot")

from app.handlers.chat import handle_chat_message  # noqa: E402
from shared.app.schemas import ChatResponse, MovieCard  # noqa: E402


class TimeoutOrchestratorClient:
    """Fake client that reproduces an orchestrator timeout."""

    async def chat(self, user_id: str, message: str) -> object:
        """Raise a timeout instead of returning a recommendation."""
        raise httpx.ReadTimeout("The orchestrator did not respond")


@pytest.mark.parametrize(
    "status,detail",
    [
        (413, "Сократите запрос до 1000 символов."),
        (429, "Слишком много запросов. Попробуйте через 12 с."),
    ],
)
def test_handler_explains_rejections_without_retrying(status: int, detail: str) -> None:
    request = httpx.Request("POST", "http://orchestrator/chat")
    response = httpx.Response(status, json={"detail": detail}, request=request)
    client = AsyncMock()
    client.chat.side_effect = httpx.HTTPStatusError(
        "rejected", request=request, response=response
    )
    message = SimpleNamespace(
        from_user=SimpleNamespace(id=42),
        text="Фильм",
        chat=SimpleNamespace(id=42),
        bot=SimpleNamespace(send_chat_action=AsyncMock()),
        answer=AsyncMock(),
    )
    asyncio.run(handle_chat_message(message, client))
    client.chat.assert_awaited_once_with(user_id="42", message="Фильм")
    message.answer.assert_awaited_once_with(detail, parse_mode=None)


def test_chat_handler_replies_after_an_orchestrator_timeout() -> None:
    """A connection problem still produces a friendly Telegram reply."""
    message = SimpleNamespace(
        from_user=SimpleNamespace(id=42),
        text="Посоветуй фантастику",
        bot=SimpleNamespace(send_chat_action=AsyncMock()),
        chat=SimpleNamespace(id=42),
        answer=AsyncMock(),
    )

    asyncio.run(handle_chat_message(message, TimeoutOrchestratorClient()))

    message.bot.send_chat_action.assert_awaited_once()
    message.answer.assert_awaited_once_with(
        "Что-то пошло не так. Попробуйте ещё раз чуть позже."
    )


def test_chat_handler_attaches_feedback_to_movie_cards() -> None:
    """The sent recommendation contains the button pair for its movie."""
    response = ChatResponse(
        reply_text="Вариант",
        movie_cards=[MovieCard(tmdb_id=1, title="Moon", year=2009)],
    )
    client = SimpleNamespace(chat=AsyncMock(return_value=response))
    message = SimpleNamespace(
        from_user=SimpleNamespace(id=42),
        text="Фантастику",
        bot=SimpleNamespace(send_chat_action=AsyncMock()),
        chat=SimpleNamespace(id=42),
        answer=AsyncMock(),
    )
    asyncio.run(handle_chat_message(message, client))
    markup = message.answer.call_args.kwargs["reply_markup"]
    assert [b.callback_data for b in markup.inline_keyboard[0]] == [
        "fb:1:like",
        "fb:1:dislike",
    ]
