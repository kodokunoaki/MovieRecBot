"""Unit tests for LLM intent extraction and validation recovery."""

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
ORCHESTRATOR_DIR = PROJECT_ROOT / "orchestrator"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_DIR))

from app.core.intent_extractor import IntentExtractor  # noqa: E402
from shared.app.schemas import Intent  # noqa: E402


class FakeLLMClient:
    """Queued LLM fake that records each system prompt used."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.system_messages: list[str | None] = []

    async def complete(self, message: str, system_message: str | None = None) -> str:
        """Return the next response without using a network connection."""
        assert message
        self.system_messages.append(system_message)
        return self._responses.pop(0)


def test_extract_returns_validated_intent_from_valid_json() -> None:
    """A valid strict-JSON reply becomes the matching shared Intent."""
    client = FakeLLMClient(
        [
            (
                '{"genres":["Science Fiction"],"mood":"atmospheric",'
                '"similar_to":["Dune"],"exclude":[],"max_runtime":120,'
                '"clarification_needed":false}'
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
                '"exclude":[],"max_runtime":null,"clarification_needed":false}'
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
                '"exclude":[],"max_runtime":null,"clarification_needed":false}'
            )
        ]
    )

    intent = asyncio.run(IntentExtractor(client).extract("посоветуй что-нибудь"))

    assert intent.clarification_needed is True
