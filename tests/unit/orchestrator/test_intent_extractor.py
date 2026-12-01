"""Unit tests for LLM intent extraction and validation recovery."""

import asyncio
import json
import pytest
from pydantic import ValidationError
from tests.service_imports import activate_service_app

activate_service_app("orchestrator")

from app.core.intent_extractor import IntentExtractor  # noqa: E402
from shared.app.schemas import FeedbackEntry, Intent, Turn  # noqa: E402
from tests.unit.orchestrator.test_session_store import FakeSessionStore  # noqa: E402


class FakeLLMClient:
    """Queued LLM fake that records each system prompt used."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self.system_messages: list[str | None] = []
        self.messages: list[str] = []

    async def complete(
        self,
        message: str,
        system_message: str | None = None,
        *,
        response_schema: dict[str, object] | None = None,
    ) -> str:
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

    intent = asyncio.run(IntentExtractor(client).extract("что-нибудь задумчивое"))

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


class HistoryBiasedLLMClient:
    """Reproduce history copying while extracting fresh messages correctly."""

    def __init__(self, fresh_intent: Intent) -> None:
        self.fresh_intent = fresh_intent
        self.messages: list[str] = []

    async def complete(
        self,
        message: str,
        system_message: str | None = None,
        *,
        response_schema: dict[str, object] | None = None,
    ) -> str:
        """Copy old constraints whenever they are supplied to the fake model."""
        self.messages.append(message)
        context = json.loads(message)
        turns = context["recent_turns"]
        if turns:
            result = Intent.model_validate(turns[0]["intent"])
            if "рейтингом" in context["current_message"]:
                result.min_vote_average = 7
            return result.model_dump_json()
        return self.fresh_intent.model_dump_json()


@pytest.mark.parametrize(
    "message, fresh_intent, expected",
    [
        (
            "Хочу посмотреть ужастик",
            Intent(genres=["Horror"]),
            Intent(genres=["Horror"]),
        ),
        (
            "а что-то с рейтингом повыше 7?",
            Intent(min_vote_average=7),
            Intent(genres=["Science Fiction"], min_vote_average=7),
        ),
        (
            "ещё что-нибудь похожее",
            Intent(clarification_needed=True),
            Intent(genres=["Science Fiction"]),
        ),
        (
            "хочу комедию до полутора часов",
            Intent(genres=["Comedy"], max_runtime=90),
            Intent(genres=["Comedy"], max_runtime=90),
        ),
    ],
)
def test_context_boundary_with_history_biased_model(
    message: str, fresh_intent: Intent, expected: Intent
) -> None:
    """Both failure modes are tested with a fake that depends on actual context."""
    previous = Turn(
        user_message="хочу фантастический фильм",
        intent=Intent(genres=["Science Fiction"]),
    )
    client = HistoryBiasedLLMClient(fresh_intent)
    actual = asyncio.run(IntentExtractor(client).extract(message, [previous]))
    print(json.dumps({"message": message, "actual": actual.model_dump()}))
    assert actual == expected


@pytest.mark.parametrize(
    "message",
    [
        "Хочу посмотреть ужастик",
        "теперь хочу комедию, любой рейтинг",
        "хочу комедию до полутора часов",
        "ещё хочу комедию",
        "Recommend a horror film",
        "комедию",
        "давай боевик пострашнее",
        "а есть что-нибудь из мультиков?",
        "давай фильм про космос",
        "посоветуй что-то поновее про пиратов",
    ],
)
def test_fresh_request_omits_history_and_feedback_on_both_attempts(
    message: str,
) -> None:
    """Old rating and soft feedback cannot leak through the corrective retry."""
    previous = Turn(
        user_message="фантастика с рейтингом выше 7",
        intent=Intent(
            genres=["Science Fiction"],
            mood="quiet",
            similar_to=["Dune"],
            exclude=["violence"],
            max_runtime=120,
            min_vote_average=7,
        ),
    )
    invented_rating = Intent(genres=["Comedy"], min_vote_average=7)
    client = FakeLLMClient(["invalid", invented_rating.model_dump_json()])
    feedback = [FeedbackEntry(tmdb_id=438631, title="Dune", feedback="like")]
    actual = asyncio.run(IntentExtractor(client).extract(message, [previous], feedback))
    assert client.messages[0] == client.messages[1]
    context = json.loads(client.messages[0])
    assert context["recent_turns"] == []
    assert "recent_feedback" not in context
    assert actual.min_vote_average is None
    assert previous.intent.min_vote_average == 7


@pytest.mark.parametrize(
    "message",
    [
        "ещё что-нибудь похожее",
        "еще похожее",
        "хочу ещё что-нибудь похожее",
        "а что-то с рейтингом повыше 7?",
        "без насилия",
        "another one like that",
        "something similar but shorter",
        "а есть что-нибудь пострашнее?",
        "давай что-то поновее",
        "не такое мрачное",
        "а что-нибудь менее известное?",
    ],
)
def test_refinement_keeps_context_and_existing_rating(message: str) -> None:
    """Refinement cues preserve full history and soft feedback on both attempts."""
    previous = Turn(
        user_message="фантастика с рейтингом выше 7",
        intent=Intent(genres=["Science Fiction"], min_vote_average=7),
    )
    client = FakeLLMClient(["invalid", previous.intent.model_dump_json()])
    feedback = [FeedbackEntry(tmdb_id=438631, title="Dune", feedback="like")]
    actual = asyncio.run(IntentExtractor(client).extract(message, [previous], feedback))
    assert actual == previous.intent
    assert client.messages[0] == client.messages[1]
    context = json.loads(client.messages[0])
    assert context["recent_turns"] == [previous.model_dump()]
    assert context["recent_feedback"] == [entry.model_dump() for entry in feedback]


def test_refinement_after_topic_change_cannot_revive_old_genre() -> None:
    """A fake anchored to the first supplied turn sees only the new topic."""
    turns = [
        Turn(
            user_message="хочу фантастику с рейтингом выше 7",
            intent=Intent(genres=["Science Fiction"], min_vote_average=7),
        ),
        Turn(user_message="Хочу посмотреть ужастик", intent=Intent(genres=["Horror"])),
    ]
    client = HistoryBiasedLLMClient(Intent(clarification_needed=True))
    result = asyncio.run(IntentExtractor(client).extract("ещё похожее", turns))
    assert result == Intent(genres=["Horror"])
    assert json.loads(client.messages[0])["recent_turns"] == [turns[1].model_dump()]
    assert len(turns) == 2


@pytest.mark.parametrize("include_fresh_request", [False, True])
def test_context_scope_preserves_refinements_and_skips_clarification_resets(
    include_fresh_request: bool,
) -> None:
    """Truncated histories and clarification-only turns retain usable context."""
    turns = [
        Turn(
            user_message="а что-то с рейтингом повыше 7?",
            intent=Intent(genres=["Horror"], min_vote_average=7),
        ),
        Turn(
            user_message="посоветуй что-нибудь",
            intent=Intent(clarification_needed=True),
        ),
    ]
    if include_fresh_request:
        turns.insert(
            0,
            Turn(
                user_message="хочу ужастик",
                intent=Intent(genres=["Horror"]),
            ),
        )
    expected = Intent(genres=["Horror"], min_vote_average=7, max_runtime=90)
    client = FakeLLMClient([expected.model_dump_json()])
    result = asyncio.run(
        IntentExtractor(client).extract("покороче, до 90 минут", turns)
    )
    assert result == expected
    assert json.loads(client.messages[0])["recent_turns"] == [
        turn.model_dump() for turn in turns
    ]


@pytest.mark.parametrize(
    "references, expected_genres, expected_references",
    [
        (["Horror"], ["Horror"], []),
        ([" horror ", "Dune"], ["Horror"], ["Dune"]),
        (["Action", "action", "Comedy"], ["Action", "Comedy"], []),
        (["Dune", "Horror Story"], [], ["Dune", "Horror Story"]),
    ],
)
def test_genre_in_similar_to_is_normalized(
    references: list[str],
    expected_genres: list[str],
    expected_references: list[str],
) -> None:
    """Exact canonical labels repair an empty genre field, preserving titles."""
    client = FakeLLMClient([Intent(similar_to=references).model_dump_json()])
    actual = asyncio.run(IntentExtractor(client).extract("что-то атмосферное"))
    assert actual.genres == expected_genres
    assert actual.similar_to == expected_references


def test_genre_normalization_does_not_replace_existing_genres() -> None:
    """A nonempty explicit genre list is not expanded by ambiguous references."""
    expected = Intent(genres=["Drama"], similar_to=["Horror", "Dune"])
    client = FakeLLMClient([expected.model_dump_json()])
    actual = asyncio.run(IntentExtractor(client).extract("хочу драму"))
    assert actual == expected


@pytest.mark.parametrize(
    "message, genre",
    [
        ("Хочу посмотреть ужастик", "Horror"),
        ("хочу боевик", "Action"),
        ("что-нибудь из мультиков", "Animation"),
        ("хочу страшилку", "Horror"),
        ("хочу комедийку", "Comedy"),
    ],
)
def test_short_colloquial_genre_does_not_depend_on_model(
    message: str, genre: str
) -> None:
    """Repair even malformed references or a contradictory genre in valid JSON."""
    wrong = Intent(genres=["Drama"], similar_to=["mультis"], clarification_needed=True)
    client = FakeLLMClient([wrong.model_dump_json()])
    actual = asyncio.run(IntentExtractor(client).extract(message))
    assert actual.genres == [genre]
    assert actual.similar_to == []
    assert not actual.clarification_needed


@pytest.mark.parametrize(
    "message",
    [
        "не хочу ужастик",
        'хочу фильм "Страшилка"',
        "комедийку или боевик",
    ],
)
def test_slang_repair_skips_negations_titles_and_complex_requests(message: str) -> None:
    """Only a complete unambiguous positive slang request overrides extraction."""
    expected = Intent(genres=["Drama"], similar_to=["Dune"], exclude=["Horror"])
    client = FakeLLMClient([expected.model_dump_json()])
    actual = asyncio.run(IntentExtractor(client).extract(message))
    assert actual == expected


@pytest.mark.parametrize(
    "message, initial, genres, excluded",
    [
        (
            "Посоветуй комедию с рейтингом не ниже 7.5",
            Intent(min_vote_average=7.5),
            ["Comedy"],
            [],
        ),
        (
            "Хочу детектив без ужасов и комедии",
            Intent(genres=["Drama"]),
            ["Mystery"],
            ["Horror", "Comedy"],
        ),
        (
            "Что-нибудь без боевиков",
            Intent(genres=["Action"], exclude=["violence"]),
            [],
            ["violence", "Action"],
        ),
        ("Фильм как «Без ужасов»", Intent(genres=["Drama"]), ["Drama"], []),
        (
            "Хочу атмосферное фантастическое кино, не длиннее 2 часов",
            Intent(max_runtime=120, plot_query="atmospheric science fiction"),
            ["Science Fiction"],
            [],
        ),
        ("Посоветуй мрачный детектив", Intent(mood="dark"), ["Mystery"], []),
        (
            "Хочу комедию или триллер",
            Intent(genres=["Comedy", "Thriller"]),
            ["Comedy", "Thriller"],
            [],
        ),
    ],
)
def test_explicit_genre_constraints(
    message: str, initial: Intent, genres: list[str], excluded: list[str]
) -> None:
    client = FakeLLMClient([initial.model_dump_json()])
    actual = asyncio.run(IntentExtractor(client).extract(message))
    assert actual.genres == genres
    assert actual.exclude == excluded
    assert actual.min_vote_average == initial.min_vote_average


@pytest.mark.parametrize(
    "message, minutes, rating",
    [
        ("До 85 минут с рейтингом от 7,5", 85, 7.5),
        ("Рейтинг не ниже 10", None, 10),
        ("Комедия до полутора часов", 90, None),
        ("Посоветуй триллер, не длиннее 2 часов", 120, None),
        ("Фильм до 2 часов 15 минут", None, None),
        ("Что-то вроде «До 30 минут»", None, None),
        ("Не менее 60 минут, рейтинг не выше 5", None, None),
    ],
)
def test_literal_bounds_survive_missing_model_fields(
    message: str, minutes: int | None, rating: float | None
) -> None:
    client = FakeLLMClient([Intent().model_dump_json()])
    intent = asyncio.run(IntentExtractor(client).extract(message))
    assert (intent.max_runtime, intent.min_vote_average) == (minutes, rating)


@pytest.mark.parametrize(
    "message,minutes,rating",
    [
        ("покороче, до 90 минут", 90, 7),
        ("увеличим длительность до 120 минут", 120, 7),
        ("давай снизим рейтинг до 6", 100, 6),
        ("а что-то с рейтингом повыше 8?", 100, 8),
        ("а есть что-нибудь пострашнее?", 100, 7),
        ("давай что-то поновее", 100, 7),
        ("не такое мрачное", 100, 7),
        ("а что-нибудь менее известное?", 100, 7),
        ("ещё что-нибудь похожее", 100, 7),
    ],
)
def test_pure_refinement_retains_other_explicit_constraints(
    message: str, minutes: int, rating: float
) -> None:
    previous = Turn(
        user_message="Хочу фантастику без ужасов до 100 минут от 7",
        intent=Intent(
            genres=["Science Fiction"],
            exclude=["Horror"],
            max_runtime=100,
            min_vote_average=7,
        ),
    )
    client = FakeLLMClient([Intent(genres=["Drama"]).model_dump_json()])
    actual = asyncio.run(IntentExtractor(client).extract(message, [previous]))
    assert actual == previous.intent.model_copy(
        update={"max_runtime": minutes, "min_vote_average": rating}
    )
