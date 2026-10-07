"""Inline movie reactions with compact callback payloads."""

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from shared.app.schemas import ChatResponse, Feedback


def feedback_keyboard(response: ChatResponse) -> InlineKeyboardMarkup | None:
    """Build one titled like/dislike row per card, or no keyboard."""
    if not response.movie_cards:
        return None
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=f"{emoji} {card.title}",
                    callback_data=f"fb:{card.tmdb_id}:{action.value}",
                )
                for emoji, action in (("👍", Feedback.LIKE), ("👎", Feedback.DISLIKE))
            ]
            for card in response.movie_cards
        ]
    )
