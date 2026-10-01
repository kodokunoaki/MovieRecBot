"""Pure Telegram message formatting helpers."""

from html import escape

from shared.app.schemas import ChatResponse, MovieCard


def format_chat_response(chat_response: ChatResponse) -> str:
    """Format a response without repeating LLM prose beside its movie cards."""
    if chat_response.clarification_needed or not chat_response.movie_cards:
        return escape(chat_response.reply_text)

    cards = "\n\n".join(
        _format_movie_card(index, card)
        for index, card in enumerate(chat_response.movie_cards, start=1)
    )
    return f"<b>Что посмотреть:</b>\n{cards}"


def _format_movie_card(index: int, movie_card: MovieCard) -> str:
    """Format one recommended movie as safe Telegram HTML."""
    year = str(movie_card.year) if movie_card.year is not None else "год не указан"
    title = escape(movie_card.title)
    reason = escape(movie_card.reason)
    return f"<b>{index}. {title} ({year})</b>\n{reason}"
