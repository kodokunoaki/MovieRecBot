"""Entrypoint for the Telegram bot service."""

import asyncio
import logging

from aiogram import Bot, Dispatcher

from app.core.config import settings
from app.handlers.chat import router as chat_router
from app.handlers.feedback import router as feedback_router
from app.handlers.start import router as start_router
from app.orchestrator_client import HttpOrchestratorClient, OrchestratorClientProtocol

LOGGER = logging.getLogger(__name__)


def create_dispatcher(orchestrator_client: OrchestratorClientProtocol) -> Dispatcher:
    """Create a dispatcher with the chat client injected into its workflow data."""
    dispatcher = Dispatcher(orchestrator_client=orchestrator_client)
    dispatcher.include_router(start_router)
    dispatcher.include_router(chat_router)
    dispatcher.include_router(feedback_router)
    return dispatcher


async def run_bot() -> None:
    """Create dependencies and start Telegram long polling."""
    orchestrator_client = HttpOrchestratorClient(
        base_url=settings.orchestrator_url,
        request_timeout_seconds=settings.orchestrator_request_timeout_seconds,
    )
    dispatcher = create_dispatcher(orchestrator_client)
    async with Bot(token=settings.telegram_bot_token) as bot:
        LOGGER.info("bot polling started")
        await dispatcher.start_polling(bot)


def main() -> None:
    """Configure logging and run the bot process."""
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()
