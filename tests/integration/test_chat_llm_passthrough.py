"""Integration coverage for the live two-stage recommendation flow."""

import httpx
import pytest

from shared.app.schemas import ChatResponse


@pytest.mark.integration
def test_chat_returns_reasoned_cards_for_a_specific_request() -> None:
    """The running stack returns real candidates with per-movie reasoning."""
    response = httpx.post(
        "http://localhost:8000/chat",
        json={
            "user_id": "integration-test",
            "message": "хочу атмосферное фантастическое кино, не длиннее 2 часов",
        },
        timeout=120.0,
    )

    assert response.status_code == 200
    chat_response = ChatResponse.model_validate(response.json())
    assert chat_response.reply_text.strip()
    assert chat_response.movie_cards
    assert all(card.title.strip() for card in chat_response.movie_cards)
    assert all(card.tmdb_id > 0 for card in chat_response.movie_cards)
    assert all(card.reason.strip() for card in chat_response.movie_cards)
    assert chat_response.clarification_needed is False


@pytest.mark.integration
def test_chat_returns_a_clarification_for_a_vague_request() -> None:
    """The running stack skips retrieval for a request with no useful signal."""
    response = httpx.post(
        "http://localhost:8000/chat",
        json={"user_id": "integration-test", "message": "посоветуй что-нибудь"},
        timeout=120.0,
    )

    assert response.status_code == 200
    chat_response = ChatResponse.model_validate(response.json())
    assert chat_response.reply_text.strip()
    assert chat_response.movie_cards == []
    assert chat_response.clarification_needed is True
