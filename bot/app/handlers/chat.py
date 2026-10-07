"""Handler for ordinary text messages."""

import logging

import httpx
from aiogram import F, Router
from aiogram.enums import ChatAction, ParseMode
from aiogram.types import Message

from app.formatting import format_chat_response
from app.keyboards import feedback_keyboard
from app.orchestrator_client import OrchestratorClientProtocol

LOGGER = logging.getLogger(__name__)
router = Router()


@router.message(F.text & ~F.text.startswith("/"))
async def handle_chat_message(
    message: Message,
    orchestrator_client: OrchestratorClientProtocol,
) -> None:
    """Request a recommendation and send the formatted result to the user."""
    if message.from_user is None or message.text is None:
        return

    await message.bot.send_chat_action(
        chat_id=message.chat.id,
        action=ChatAction.TYPING,
    )
    try:
        response = await orchestrator_client.chat(
            user_id=str(message.from_user.id),
            message=message.text,
        )
    except httpx.RequestError:
        LOGGER.warning("Could not reach the orchestrator for a chat request")
        await message.answer("Что-то пошло не так. Попробуйте ещё раз чуть позже.")
        return

    await message.answer(
        format_chat_response(response),
        parse_mode=ParseMode.HTML,
        reply_markup=feedback_keyboard(response),
    )
