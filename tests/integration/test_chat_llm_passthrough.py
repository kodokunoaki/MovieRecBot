"""Integration coverage for the live LLM passthrough."""

import httpx
import pytest

from shared.app.schemas import ChatResponse


@pytest.mark.integration
def test_chat_returns_an_llm_reply_and_real_vector_candidates() -> None:
    """The running stack returns an LLM reply and populated movie cards."""
    response = httpx.post(
        "http://localhost:8000/chat",
        json={
            "user_id": "integration-test",
            "message": "atmospheric science fiction space movie",
        },
        timeout=120.0,
    )

    assert response.status_code == 200
    chat_response = ChatResponse.model_validate(response.json())
    assert chat_response.reply_text.strip()
    assert chat_response.movie_cards
    assert all(card.title.strip() for card in chat_response.movie_cards)
    assert all(card.tmdb_id > 0 for card in chat_response.movie_cards)
    assert chat_response.clarification_needed is False
