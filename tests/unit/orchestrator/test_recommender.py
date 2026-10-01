"""Unit tests for safe LLM-backed movie recommendation selection."""

import asyncio
import logging
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parents[3]
ORCHESTRATOR_DIR = PROJECT_ROOT / "orchestrator"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(ORCHESTRATOR_DIR))

from app.core.recommender import Recommender  # noqa: E402
from shared.app.schemas import MovieCandidate  # noqa: E402


class FakeLLMClient:
    """Queued LLM fake that verifies the compact candidate context."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.messages: list[str] = []

    async def complete(self, message: str, system_message: str | None = None) -> str:
        """Record the prompt payload and return the next fake completion."""
        assert system_message is not None
        self.messages.append(message)
        return self._responses.pop(0)


def _candidates() -> list[MovieCandidate]:
    """Return compact candidates shared by recommender test cases."""
    return [
        MovieCandidate(
            tmdb_id=438631,
            title="Dune",
            year=2021,
            overview="A desert planet becomes the center of a conflict.",
        ),
        MovieCandidate(
            tmdb_id=157336,
            title="Interstellar",
            year=2014,
            overview="Astronauts seek a new home for humanity.",
        ),
    ]


def test_recommender_maps_valid_candidate_indexes() -> None:
    """Only recommendations with supplied candidate indexes survive."""
    client = FakeLLMClient(
        [
            (
                '{"reply_text":"Два варианта.","recommendations":['
                '{"index":1,"reason":"Атмосферный космос."},'
                '{"index":99,"reason":"Выдуманный фильм."}]}'
            )
        ]
    )

    result = asyncio.run(
        Recommender(client).recommend("хочу атмосферную фантастику", _candidates())
    )

    assert result.reply_text == "Два варианта."
    assert [(item.tmdb_id, item.reason) for item in result.recommendations] == [
        (438631, "Атмосферный космос.")
    ]
    assert "overview" in client.messages[0]
    assert '"index": 1' in client.messages[0]
    assert "tmdb_id" not in client.messages[0]
    assert "runtime_minutes" not in client.messages[0]


def test_recommender_logs_invalid_replies_before_using_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Repeated invalid JSON returns a short intro and fallback reasons."""
    client = FakeLLMClient(["not json", "{}"])
    caplog.set_level(logging.DEBUG, logger="app.core.recommender")

    result = asyncio.run(Recommender(client).recommend("что посмотреть", _candidates()))

    assert result.reply_text == "Вот подходящие варианты:"
    assert [(item.tmdb_id, item.reason) for item in result.recommendations] == [
        (438631, "Подходящий вариант из результатов поиска."),
        (157336, "Подходящий вариант из результатов поиска."),
    ]
    assert "not json" in caplog.text
    assert "{}" in caplog.text


def test_recommender_keeps_full_reply_when_no_candidates_exist() -> None:
    """An empty result still explains to the user that nothing was found."""
    client = FakeLLMClient(["not json", "{}"])

    result = asyncio.run(Recommender(client).recommend("что посмотреть", []))

    assert result.reply_text == "К сожалению, подходящих вариантов не нашлось."
    assert result.recommendations == []
