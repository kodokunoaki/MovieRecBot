"""Integration coverage for the live LLM passthrough."""

import httpx
import pytest

from shared.app.schemas import ChatResponse


@pytest.mark.integration
def test_chat_round_trips_through_the_running_llm_server() -> None:
    """The running orchestrator returns a non-empty LLM reply."""
    response = httpx.post(
        "http://localhost:8000/chat",
        json={"user_id": "integration-test", "message": "Say hello in Russian."},
        timeout=120.0,
    )

    assert response.status_code == 200
    chat_response = ChatResponse.model_validate(response.json())
    assert chat_response.reply_text.strip()
    assert chat_response.movie_cards == []
    assert chat_response.clarification_needed is False
