"""Unit tests for the ordinary chat handler."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import app

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "bot"))
# The orchestrator tests may have imported their own `app` package first.
app.__path__.append(str(PROJECT_ROOT / "bot" / "app"))

from app.handlers.chat import handle_chat_message  # noqa: E402


class TimeoutOrchestratorClient:
    """Fake client that reproduces an orchestrator timeout."""

    async def chat(self, user_id: str, message: str) -> object:
        """Raise a timeout instead of returning a recommendation."""
        raise httpx.ReadTimeout("The orchestrator did not respond")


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
