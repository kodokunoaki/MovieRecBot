"""Handle inline movie reactions without redrawing the original message."""

import logging

import httpx
from aiogram import F, Router
from aiogram.types import CallbackQuery, Message
from pydantic import ValidationError

from app.orchestrator_client import OrchestratorClientProtocol
from shared.app.schemas import Feedback, FeedbackEntry

LOGGER = logging.getLogger(__name__)
router = Router()


@router.callback_query(F.data.startswith("fb:"))
async def handle_feedback(
    callback: CallbackQuery, orchestrator_client: OrchestratorClientProtocol
) -> None:
    """Validate a button tap, save it, and acknowledge with a short toast."""
    entry = _feedback_entry(callback)
    if entry is None:
        await callback.answer("Эта кнопка недоступна. Запросите новую рекомендацию.")
        return
    try:
        await orchestrator_client.send_feedback(
            user_id=str(callback.from_user.id),
            tmdb_id=entry.tmdb_id,
            title=entry.title,
            feedback=entry.feedback,
        )
    except (httpx.HTTPError, ValidationError):
        LOGGER.warning("Could not record movie feedback")
        await callback.answer("Не удалось сохранить. Попробуйте ещё раз чуть позже.")
        return
    toast = (
        "Добавлено в понравившиеся"
        if entry.feedback == Feedback.LIKE
        else "Учтено, постараемся не предлагать похожее"
    )
    await callback.answer(toast)


def _feedback_entry(callback: CallbackQuery) -> FeedbackEntry | None:
    """Recover the title from the matching button, keeping callback data short."""
    if not isinstance(callback.message, Message) or not callback.data:
        return None
    keyboard = callback.message.reply_markup
    if keyboard is None:
        return None
    try:
        prefix, movie_id, action = callback.data.split(":")
        if prefix != "fb":
            return None
        feedback = Feedback(action)
        emoji = "👍" if feedback == Feedback.LIKE else "👎"
        for row in keyboard.inline_keyboard:
            for button in row:
                if button.callback_data == callback.data and button.text.startswith(
                    f"{emoji} "
                ):
                    return FeedbackEntry(
                        tmdb_id=int(movie_id),
                        title=button.text.removeprefix(f"{emoji} "),
                        feedback=feedback,
                    )
    except (ValueError, ValidationError):
        return None
    return None
