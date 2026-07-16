"""Entrypoint for the Telegram bot service."""

import asyncio
import logging

from aiogram import Dispatcher

from app.core.config import settings

LOGGER = logging.getLogger(__name__)


async def run_bot() -> None:
    """Start the phase-one bot process without connecting to Telegram yet."""
    _dispatcher = Dispatcher()
    _ = settings.telegram_bot_token
    LOGGER.info("bot started")
    await asyncio.Event().wait()


def main() -> None:
    """Configure logging and run the bot process."""
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()
