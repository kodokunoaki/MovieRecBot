"""Integration coverage for the Telegram dispatcher and live orchestrator."""

import asyncio
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from aiogram import Bot
from aiogram.client.session.base import BaseSession
from aiogram.methods import AnswerCallbackQuery, SendMessage
from aiogram.methods.base import TelegramMethod
from aiogram.types import Update
from redis import Redis

from shared.app.schemas import FeedbackEntry

PROJECT_ROOT = Path(__file__).parents[2]
BOT_DIR = PROJECT_ROOT / "bot"
TEST_TOKEN = "123456:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghi"


class RecordingSession(BaseSession):
    """In-memory Telegram session that records outgoing API methods."""

    def __init__(self) -> None:
        super().__init__()
        self.methods: list[TelegramMethod[Any]] = []

    async def close(self) -> None:
        """Close the in-memory session."""

    async def make_request(
        self,
        bot: Bot,
        method: TelegramMethod[Any],
        timeout: int | None = None,
    ) -> Any:
        """Record a bot API call without sending it to Telegram."""
        self.methods.append(method)
        return True

    async def stream_content(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        timeout: int = 30,
        chunk_size: int = 65536,
        raise_for_status: bool = True,
    ) -> AsyncGenerator[bytes, None]:
        """Provide the required unused streaming interface."""
        if False:
            yield b""


@pytest.mark.integration
def test_dispatcher_sends_a_nonempty_reply_from_live_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A synthetic Telegram update reaches the live orchestrator successfully."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TEST_TOKEN)
    saved_app_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "app" or name.startswith("app.")
    }
    for module_name in saved_app_modules:
        del sys.modules[module_name]
    sys.path.insert(0, str(BOT_DIR))
    try:
        from app.main import create_dispatcher
        from app.orchestrator_client import HttpOrchestratorClient

        session = RecordingSession()
        bot = Bot(token=TEST_TOKEN, session=session)
        dispatcher = create_dispatcher(
            HttpOrchestratorClient("http://127.0.0.1:8000", 120.0)
        )
        user_id = int(uuid4().hex[:12], 16)
        update = Update.model_validate(
            {
                "update_id": 1,
                "message": {
                    "message_id": 1,
                    "date": 0,
                    "chat": {"id": user_id, "type": "private"},
                    "from": {"id": user_id, "is_bot": False, "first_name": "Test"},
                    # A catalog-only match exercises both delivery and the keyboard.
                    "text": "хочу фантастический фильм",
                },
            },
            context={"bot": bot},
        )

        asyncio.run(dispatcher.feed_update(bot, update))
        sent_messages = [
            method for method in session.methods if isinstance(method, SendMessage)
        ]
        assert sent_messages
        assert sent_messages[-1].text.strip()
        markup = sent_messages[-1].reply_markup
        assert markup is not None
        button = markup.inline_keyboard[0][0]
        callback_update = Update.model_validate(
            {
                "update_id": 2,
                "callback_query": {
                    "id": "feedback-tap",
                    "chat_instance": "test",
                    "from": {"id": user_id, "is_bot": False, "first_name": "Test"},
                    "data": button.callback_data,
                    "message": {
                        "message_id": 2,
                        "date": 1,
                        "chat": {"id": user_id, "type": "private"},
                        "text": sent_messages[-1].text,
                        "reply_markup": markup.model_dump(),
                    },
                },
            },
            context={"bot": bot},
        )
        asyncio.run(dispatcher.feed_update(bot, callback_update))
        toasts = [m for m in session.methods if isinstance(m, AnswerCallbackQuery)]
        assert toasts[-1].text == "Добавлено в понравившиеся"
        with Redis.from_url("redis://127.0.0.1:6379", decode_responses=True) as redis:
            entries = [
                FeedbackEntry.model_validate_json(v)
                for v in redis.lrange(
                    f"session:{user_id}:feedback",
                    0,
                    -1,
                )
            ]
        assert entries == [
            FeedbackEntry(
                tmdb_id=int(button.callback_data.split(":")[1]),
                title=button.text.removeprefix("👍 "),
                feedback="like",
            )
        ]
    finally:
        sys.path.remove(str(BOT_DIR))
        for module_name in list(sys.modules):
            if module_name == "app" or module_name.startswith("app."):
                del sys.modules[module_name]
