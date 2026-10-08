"""Repeated real-model checks for fresh requests and contextual refinements."""

import asyncio
import json

import pytest

from tests.service_imports import activate_service_app
from shared.app.schemas import FeedbackEntry, Intent, Turn

activate_service_app("orchestrator")

from app.core.intent_extractor import IntentExtractor  # noqa: E402
from app.llm_client import LlamaCppClient  # noqa: E402


@pytest.mark.integration
@pytest.mark.parametrize("repeat", range(3))
def test_live_horror_refinement_sequence(repeat: int) -> None:
    """Replay all five human messages from empty history before checking results."""
    extractor = IntentExtractor(
        LlamaCppClient("http://127.0.0.1:8081", "not-needed", 120)
    )

    async def conversation() -> list[Turn]:
        turns: list[Turn] = []
        for message in (
            "Хочу посмотреть ужастик",
            "а есть что-нибудь пострашнее?",
            "давай что-то поновее",
            "не такое мрачное",
            "а что-нибудь менее известное?",
        ):
            intent = await extractor.extract(message, turns)
            turns.append(Turn(user_message=message, intent=intent))
        return turns

    turns = asyncio.run(conversation())
    print(
        json.dumps(
            {"repeat": repeat, "turns": [turn.model_dump() for turn in turns]},
            ensure_ascii=False,
        )
    )
    assert all(turn.intent.genres == ["Horror"] for turn in turns)
    assert all(not turn.intent.clarification_needed for turn in turns)
    assert all(turn.intent.min_vote_average is None for turn in turns)
    assert all(turn.intent.max_runtime is None for turn in turns)


@pytest.mark.integration
@pytest.mark.parametrize("repeat", range(3))
@pytest.mark.parametrize(
    "message, genre",
    [
        ("хочу боевик", "Action"),
        ("что-нибудь из мультиков", "Animation"),
        ("хочу страшилку", "Horror"),
        ("хочу комедийку", "Comedy"),
    ],
)
def test_live_colloquial_genre(message: str, genre: str, repeat: int) -> None:
    """Single-turn slang genre requests must become canonical genre filters."""
    extractor = IntentExtractor(
        LlamaCppClient("http://127.0.0.1:8081", "not-needed", 120)
    )
    actual = asyncio.run(extractor.extract(message))
    print(
        json.dumps(
            {"repeat": repeat, "message": message, "actual": actual.model_dump()},
            ensure_ascii=False,
        )
    )
    assert actual.genres == [genre]
    assert not actual.clarification_needed


@pytest.mark.integration
@pytest.mark.parametrize("repeat", range(3))
@pytest.mark.parametrize(
    "message, expected",
    [
        ("Хочу посмотреть ужастик", Intent(genres=["Horror"])),
        (
            "а что-то с рейтингом повыше 7?",
            Intent(genres=["Science Fiction"], min_vote_average=7),
        ),
        ("ещё что-нибудь похожее", Intent(genres=["Science Fiction"])),
        (
            "хочу комедию до полутора часов",
            Intent(genres=["Comedy"], max_runtime=90),
        ),
    ],
)
def test_live_intent_context_boundary(
    message: str, expected: Intent, repeat: int
) -> None:
    """A real sci-fi turn supplies history to each independently checked request."""
    extractor = IntentExtractor(
        LlamaCppClient("http://127.0.0.1:8081", "not-needed", 120)
    )

    async def conversation() -> tuple[Intent, Intent]:
        first_message = "хочу фантастический фильм"
        first = await extractor.extract(first_message)
        second = await extractor.extract(
            message,
            [Turn(user_message=first_message, intent=first)],
            [FeedbackEntry(tmdb_id=438631, title="Dune", feedback="like")],
        )
        return first, second

    first, actual = asyncio.run(conversation())
    print(
        json.dumps(
            {
                "repeat": repeat,
                "message": message,
                "first": first.model_dump(),
                "actual": actual.model_dump(),
            },
            ensure_ascii=False,
        )
    )
    assert first.genres == ["Science Fiction"]
    assert not first.clarification_needed
    assert actual.genres == expected.genres
    assert actual.min_vote_average == expected.min_vote_average
    assert actual.max_runtime == expected.max_runtime
    assert not actual.clarification_needed


@pytest.mark.integration
@pytest.mark.parametrize("repeat", range(3))
def test_live_refinement_after_topic_change(repeat: int) -> None:
    """An earlier rated sci-fi topic cannot override a later Horror refinement."""
    extractor = IntentExtractor(
        LlamaCppClient("http://127.0.0.1:8081", "not-needed", 120)
    )

    async def conversation() -> list[Turn]:
        turns: list[Turn] = []
        for message in (
            "хочу фантастический фильм с рейтингом выше 7",
            "Хочу посмотреть ужастик",
            "ещё что-нибудь похожее",
        ):
            intent = await extractor.extract(
                message,
                turns,
                [FeedbackEntry(tmdb_id=438631, title="Dune", feedback="like")],
            )
            turns.append(Turn(user_message=message, intent=intent))
        return turns

    turns = asyncio.run(conversation())
    print(
        json.dumps(
            {"repeat": repeat, "turns": [turn.model_dump() for turn in turns]},
            ensure_ascii=False,
        )
    )
    assert turns[0].intent.genres == ["Science Fiction"]
    assert turns[0].intent.min_vote_average == 7
    for turn in turns[1:]:
        assert turn.intent.genres == ["Horror"]
        assert turn.intent.min_vote_average is None
        assert not turn.intent.clarification_needed
