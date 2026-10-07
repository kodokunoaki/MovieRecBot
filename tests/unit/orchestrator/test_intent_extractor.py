"""Unit tests for LLM intent extraction and validation recovery."""

import asyncio
import pytest
from pydantic import ValidationError
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.intent_extractor import IntentExtractor  # noqa: E402
from shared.app.schemas import Intent, Turn  # noqa: E402
from tests.unit.orchestrator.test_session_store import FakeSessionStore  # noqa: E402


class FakeLLMClient:
    """Queued LLM fake that records each system prompt used."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.system_messages: list[str | None] = []
        self.messages: list[str] = []

    async def complete(self, message: str, system_message: str | None = None) -> str:
        """Return the next response without using a network connection."""
        assert message
        self.system_messages.append(system_message)
        self.messages.append(message)
        return self._responses.pop(0)


def test_extract_returns_validated_intent_from_valid_json() -> None:
    """A valid strict-JSON reply becomes the matching shared Intent."""
    client = FakeLLMClient(
        [
            (
                '{"genres":["Science Fiction"],"mood":"atmospheric",'
                '"similar_to":["Dune"],"exclude":[],"max_runtime":120,'
                '"min_vote_average":null,"clarification_needed":false}'
            )
        ]
    )

    intent = asyncio.run(IntentExtractor(client).extract("хочу фантастику"))

    assert intent == Intent(
        genres=["Science Fiction"],
        mood="atmospheric",
        similar_to=["Dune"],
        max_runtime=120,
    )
    assert len(client.system_messages) == 1


def test_extract_retries_once_after_invalid_json() -> None:
    """An invalid first completion receives a corrective retry."""
    client = FakeLLMClient(
        [
            "not json",
            (
                '{"genres":["Drama"],"mood":"quiet","similar_to":[],'
                '"exclude":[],"max_runtime":null,"min_vote_average":null,'
                '"clarification_needed":false}'
            ),
        ]
    )

    intent = asyncio.run(IntentExtractor(client).extract("хочу фантастику"))

    assert intent.genres == ["Drama"]
    assert len(client.system_messages) == 2
    assert "previous response was invalid" in client.system_messages[1]


def test_extract_falls_back_to_clarification_after_two_invalid_responses() -> None:
    """Invalid JSON twice returns a safe clarification intent."""
    client = FakeLLMClient(["{}", "[]"])

    intent = asyncio.run(IntentExtractor(client).extract("хочу фантастику"))

    assert intent.clarification_needed is True
    assert intent.genres == []
    assert len(client.system_messages) == 2


def test_extract_clarifies_a_known_signal_free_request() -> None:
    """A generic request stays a clarification even if the LLM invents intent."""
    client = FakeLLMClient(
        [
            (
                '{"genres":["Romance"],"mood":"","similar_to":[],'
                '"exclude":[],"max_runtime":null,"min_vote_average":null,'
                '"clarification_needed":false}'
            )
        ]
    )

    intent = asyncio.run(IntentExtractor(client).extract("посоветуй что-нибудь"))

    assert intent.clarification_needed is True


def test_extract_sets_explicit_minimum_rating() -> None:
    """A numeric user rating is retained as a validated hard filter."""
    client = FakeLLMClient(
        [
            '{"genres":["Science Fiction"],"mood":"","similar_to":[],'
            '"exclude":[],"max_runtime":null,"min_vote_average":7,'
            '"clarification_needed":false}'
        ]
    )

    intent = asyncio.run(
        IntentExtractor(client).extract("хочу фантастический фильм с рейтингом выше 7")
    )

    assert intent.genres == ["Science Fiction"]
    assert intent.min_vote_average == 7
    assert len(client.system_messages) == 1
    assert "explicitly" in client.system_messages[0]


def test_extract_keeps_vague_quality_rating_unset() -> None:
    """A quality adjective clears a rating invented by the LLM."""
    client = FakeLLMClient(
        [
            '{"genres":["Science Fiction"],"mood":"","similar_to":[],'
            '"exclude":[],"max_runtime":null,"min_vote_average":7,'
            '"clarification_needed":false}'
        ]
    )

    intent = asyncio.run(
        IntentExtractor(client).extract("хочу хороший фантастический фильм")
    )

    assert intent.min_vote_average is None
    assert len(client.system_messages) == 1


@pytest.mark.parametrize("rating", [-0.1, 10.1])
def test_intent_rejects_out_of_range_minimum_rating(rating: float) -> None:
    """TMDB rating constraints reject values outside its 0–10 scale."""
    with pytest.raises(ValidationError):
        Intent(min_vote_average=rating)


def test_follow_up_uses_fake_history_and_retains_previous_constraints() -> None:
    """The prompt includes previous intent and the numeric refinement on retry."""
    import json

    previous = Turn(
        user_message="хочу фантастику до 120 минут",
        intent=Intent(genres=["Science Fiction"], max_runtime=120),
    )
    expected = Intent(genres=["Science Fiction"], max_runtime=120, min_vote_average=7)
    history = FakeSessionStore([previous])
    client = FakeLLMClient(["invalid", expected.model_dump_json()])

    async def extract() -> Intent:
        turns = await history.get_recent_turns("alice", 5)
        return await IntentExtractor(client).extract(
            "а что-то с рейтингом повыше 7?", turns
        )

    assert asyncio.run(extract()) == expected
    assert client.messages[0] == client.messages[1]
    context = json.loads(client.messages[0])
    assert context["recent_turns"] == [previous.model_dump()]
    assert context["current_message"] == "а что-то с рейтингом повыше 7?"
    assert "merge" in client.system_messages[0]


def test_follow_up_preserves_an_existing_explicit_rating() -> None:
    """A runtime-only refinement does not erase the prior rating constraint."""
    previous = Turn(
        user_message="фантастика с рейтингом выше 7",
        intent=Intent(genres=["Science Fiction"], min_vote_average=7),
    )
    expected = previous.intent.model_copy(update={"max_runtime": 90})
    client = FakeLLMClient([expected.model_dump_json()])
    result = asyncio.run(
        IntentExtractor(client).extract("покороче, до 90 минут", [previous])
    )
    assert result == expected


def test_new_request_can_reset_previous_preferences() -> None:
    """History does not force genre or rating inheritance for a new request."""
    previous = Turn(
        user_message="фантастика с рейтингом выше 7",
        intent=Intent(genres=["Science Fiction"], min_vote_average=7),
    )
    expected = Intent(genres=["Comedy"])
    result = asyncio.run(
        IntentExtractor(FakeLLMClient([expected.model_dump_json()])).extract(
            "теперь хочу комедию, любой рейтинг", [previous]
        )
    )
    assert result == expected
