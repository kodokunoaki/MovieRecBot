"""Unit tests for Telegram response formatting."""

import sys
from pathlib import Path

import app
from shared.app.schemas import ChatResponse, MovieCard

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "bot"))
# The orchestrator tests may have imported their own `app` package first.
app.__path__.append(str(PROJECT_ROOT / "bot" / "app"))

from app.formatting import format_chat_response  # noqa: E402


def test_formats_a_normal_response_with_multiple_cards() -> None:
    """A recommendation emits the escaped intro before its movie cards."""
    response = ChatResponse(
        reply_text="Вот что подойдёт <вам>:",
        movie_cards=[
            MovieCard(
                tmdb_id=1,
                title="Dune & Friends",
                year=2021,
                reason="Эпичный <мир>.",
            ),
            MovieCard(
                tmdb_id=2,
                title="Arrival",
                year=None,
                reason="Тихая фантастика.",
            ),
        ],
    )

    formatted = format_chat_response(response)

    assert formatted.startswith("Вот что подойдёт &lt;вам&gt;:\n\n")
    assert formatted.index("Вот что подойдёт") < formatted.index("<b>1.")
    assert "<b>Что посмотреть:</b>" not in formatted
    assert "<b>1. Dune &amp; Friends (2021)</b>" in formatted
    assert "Эпичный &lt;мир&gt;." in formatted
    assert "<b>2. Arrival (год не указан)</b>" in formatted


def test_formats_a_clarification_without_movie_cards() -> None:
    """A clarification response contains only its escaped reply text."""
    response = ChatResponse(
        reply_text="Уточните <жанр>.",
        clarification_needed=True,
    )

    assert format_chat_response(response) == "Уточните &lt;жанр&gt;."


def test_formats_an_empty_movie_list_without_a_heading() -> None:
    """An ordinary response with no cards remains a readable reply."""
    response = ChatResponse(reply_text="Ничего не нашёл.")

    assert format_chat_response(response) == "Ничего не нашёл."
