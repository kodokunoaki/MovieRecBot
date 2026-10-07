"""Unit tests for safe LLM-backed movie recommendation selection."""

import asyncio
import json
import logging
import pytest
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.recommender import Recommender  # noqa: E402
from shared.app.schemas import MovieCandidate  # noqa: E402


class FakeLLMClient:
    """Queued LLM fake that verifies the compact candidate context."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.messages: list[str] = []
        self.system_messages: list[str] = []

    async def complete(self, message: str, system_message: str | None = None) -> str:
        """Record the prompt payload and return the next fake completion."""
        assert system_message is not None
        self.messages.append(message)
        self.system_messages.append(system_message)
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


@pytest.mark.parametrize(
    ("reply_text", "reasons"),
    [
        ("Here are some movies:", ["Атмосферная фантастика."]),
        ("这些电影适合你：", ["Атмосферная фантастика."]),
        ("Вот что может подойти:", ["An atmospheric science-fiction film."]),
        (
            "Вот что может подойти:",
            ["科幻实验可能导致时空改变，非常符合用户对科幻电影的期待"],
        ),
        (
            "Вот что может подойти:",
            ["Атмосферная фантастика.", "Astronauts seek a new home for humanity."],
        ),
        (
            "Вот что может подойти:",
            [
                "Вера представляет вам драматический научно-фантастический фильм "
                "о космическом航行者在火星上，与他的恋人联合，参与太空飞机会飞往红色星球。"
            ],
        ),
        (
            "Вот что может подойти: 这些电影适合你",
            ["Атмосферная фантастика."],
        ),
    ],
)
def test_wrong_language_retries_once_then_falls_back(
    reply_text: str,
    reasons: list[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each generated prose field must pass, including later card reasons."""
    response = json.dumps(
        {
            "reply_text": reply_text,
            "recommendations": [
                {"index": index, "reason": reason}
                for index, reason in enumerate(reasons, start=1)
            ],
        },
        ensure_ascii=False,
    )
    client = FakeLLMClient([response, response])
    caplog.set_level(logging.DEBUG, logger="app.core.recommender")

    result = asyncio.run(
        Recommender(client).recommend("хочу фантастический фильм", _candidates())
    )

    assert len(client.messages) == 2
    assert client.messages[0] == client.messages[1]
    assert "Your previous response was invalid" in client.system_messages[1]
    assert "same language as original_user_message" in client.system_messages[1]
    assert "Cyrillic language guard on attempt 1" in caplog.text
    assert "Cyrillic language guard on attempt 2" in caplog.text
    assert result.reply_text == "Вот подходящие варианты:"
    assert [(item.tmdb_id, item.reason) for item in result.recommendations] == [
        (438631, "Подходящий вариант из результатов поиска."),
        (157336, "Подходящий вариант из результатов поиска."),
    ]


@pytest.mark.parametrize("first_response", ["not json", "wrong language"])
def test_corrective_retry_accepts_russian_response(first_response: str) -> None:
    """JSON and language failures share the existing single corrective retry."""
    if first_response == "wrong language":
        first_response = (
            '{"reply_text":"Here are some movies:","recommendations":'
            '[{"index":1,"reason":"An atmospheric science-fiction film."}]}'
        )
    client = FakeLLMClient(
        [
            first_response,
            '{"reply_text":"Вот что может подойти:","recommendations":'
            '[{"index":1,"reason":"Атмосферная фантастика о далёкой планете."}]}',
        ]
    )

    result = asyncio.run(
        Recommender(client).recommend("хочу фантастический фильм", _candidates())
    )

    assert len(client.messages) == 2
    assert result.reply_text == "Вот что может подойти:"
    assert [(item.tmdb_id, item.reason) for item in result.recommendations] == [
        (438631, "Атмосферная фантастика о далёкой планете.")
    ]


@pytest.mark.parametrize(
    ("message", "reply_text", "reason"),
    [
        (
            "хочу атмосферную фантастику вроде Dune",
            "Вот что может подойти:",
            "Dune — атмосферная фантастика о борьбе за далёкую планету.",
        ),
        ("recommend science fiction", "Here are some movies:", "Atmospheric sci-fi."),
        ("推荐科幻电影", "这些电影适合你：", "科幻实验可能导致时空改变。"),
    ],
)
def test_same_language_response_passes_without_retry(
    message: str, reply_text: str, reason: str
) -> None:
    """Russian prose allows Latin titles; other scripts stay outside the guard."""
    client = FakeLLMClient(
        [
            json.dumps(
                {
                    "reply_text": reply_text,
                    "recommendations": [{"index": 1, "reason": reason}],
                },
                ensure_ascii=False,
            )
        ]
    )

    result = asyncio.run(Recommender(client).recommend(message, _candidates()))

    assert len(client.messages) == 1
    assert result.reply_text == reply_text
    assert [(item.tmdb_id, item.reason) for item in result.recommendations] == [
        (438631, reason)
    ]
