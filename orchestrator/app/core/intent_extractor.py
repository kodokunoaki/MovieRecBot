"""LLM-backed extraction and validation of structured movie-search intent."""

import json
import logging
import re
from importlib.resources import files
from typing import get_args

from pydantic import ValidationError

from app.core.explicit_constraints import apply_explicit_constraints
from app.llm_client import InvalidCompletionError, LLMClientProtocol
from shared.app.schemas import FeedbackEntry, Intent, TMDBGenre, Turn

LOGGER = logging.getLogger(__name__)

CLARIFYING_QUESTION = "Что вам хочется посмотреть: жанр, настроение или пример фильма?"
_CORRECTIVE_SYSTEM_MESSAGE = (
    "Your previous response was invalid. Return only a JSON object matching "
    "the requested schema exactly."
)
_INTENT_FIELDS = frozenset(
    {
        "genres",
        "mood",
        "similar_to",
        "exclude",
        "max_runtime",
        "min_vote_average",
        "clarification_needed",
    }
)
_VAGUE_REQUESTS = {
    "посоветуй что-нибудь",
    "посоветуй что нибудь",
    "хочу что-нибудь посмотреть",
    "хочу что нибудь посмотреть",
}
_RATING_CUE = r"(?:рейтинг\w*|оценк\w*|балл\w*|зв[её]зд\w*|rating|score|stars?)"
_RATING_QUANTITY = (
    r"(?:\b(?:10|[0-9])(?:[.,][0-9]+)?\b|"
    r"\b(?:ноль|один|одна|два|две|три|четыре|пять|шесть|семь|"
    r"семи|восемь|девять|десять)\b)"
)
_BACK_REFERENCE = re.compile(
    r"\b(?:похож\w*|так(?:ое|ой|ую|ие)|similar|same)\b"
    r"(?!\s+(?:на|to)\b)"
)
_INDEPENDENT_REQUEST = re.compile(
    r"\b(?:хочу|хотел\w*|посоветуй|порекомендуй|подбери|ищу|"
    r"want|recommend|suggest|looking\s+for)\b"
)
_REFINEMENT_START = re.compile(
    r"^(?:(?:а|но|and|but)\s+)?"
    r"(?:(?:есть|можно|давай)\s+)?"
    r"(?:(?:что[- ](?:то|нибудь)|something)\s+)?"
    r"(?:ещ[её]|покороче|подлиннее|короче|длиннее|повеселее|пострашнее|"
    r"поновее|новее|страшнее|веселее|мрачнее|светлее|легче|менее|более|"
    r"(?:снизим|снизь|увеличим|увеличь|поднимем)\s+"
    r"(?:рейтинг\w*|оценк\w*|длительность|лимит)|"
    r"без|не|до|с\s+(?:рейтинг\w*|оценк\w*)|рейтинг\w*|"
    r"another|more|less|newer|scarier|lighter|shorter|longer|"
    r"without|under|rated|rating)\b"
)
_CANONICAL_GENRES: dict[str, TMDBGenre] = {
    genre.casefold(): genre for genre in get_args(TMDBGenre)
}
_COLLOQUIAL_REQUEST = re.compile(
    r"^(?:(?:хочу(?:\s+посмотреть)?|посоветуй|порекомендуй|подбери|давай)\s+)?"
    r"(?:(?:что[- ](?:то|нибудь))\s+(?:из\s+)?)?"
    r"(?P<genre>ужастик\w*|страшилк\w*|боевик\w*|мультик\w*|комедийк\w*)$"
)
_COLLOQUIAL_GENRES: dict[str, TMDBGenre] = {
    "ужастик": "Horror",
    "страшилк": "Horror",
    "боевик": "Action",
    "мультик": "Animation",
    "комедийк": "Comedy",
}


class InvalidIntentResponse(ValueError):
    """Raised when an LLM reply is JSON but has the wrong object shape."""


class IntentExtractor:
    """Turn a user message into a validated Intent with one repair attempt."""

    def __init__(self, llm_client: LLMClientProtocol) -> None:
        self._llm_client = llm_client
        self._response_schema = Intent.model_json_schema()
        self._response_schema["required"] = list(Intent.model_fields)
        self._system_prompt = _load_prompt("intent_extraction.txt")

    async def extract(
        self,
        user_message: str,
        recent_turns: list[Turn] | None = None,
        recent_feedback: list[FeedbackEntry] | None = None,
    ) -> Intent:
        """Extract an intent or return a safe clarification fallback."""
        is_refinement = _is_refinement(user_message)
        turns = request_context(user_message, recent_turns or [])
        previous_intent = next(
            (
                turn.intent
                for turn in reversed(turns)
                if not turn.intent.clarification_needed
            ),
            None,
        )
        context_data = {
            "recent_turns": [turn.model_dump() for turn in turns],
            "current_message": user_message,
        }
        if recent_feedback and is_refinement:
            context_data["recent_feedback"] = [
                entry.model_dump(mode="json") for entry in recent_feedback
            ]
            LOGGER.debug(
                "Intent prompt recent_feedback: %s",
                json.dumps(context_data["recent_feedback"], ensure_ascii=False),
            )
        context = json.dumps(context_data, ensure_ascii=False)
        for system_message in (self._system_prompt, self._retry_system_prompt):
            try:
                response = await self._llm_client.complete(
                    context, system_message, response_schema=self._response_schema
                )
                intent = apply_explicit_constraints(
                    _normalize_genres(_parse_intent(response), user_message),
                    user_message,
                    previous_intent,
                )
            except (
                json.JSONDecodeError,
                InvalidCompletionError,
                InvalidIntentResponse,
                ValidationError,
            ):
                continue
            if not turns and _is_too_vague(user_message):
                return Intent(clarification_needed=True)
            if intent.min_vote_average is not None and not _has_rating_quantity(
                user_message
            ):
                previous_rating = (
                    previous_intent.min_vote_average if previous_intent else None
                )
                if intent.min_vote_average != previous_rating:
                    return intent.model_copy(update={"min_vote_average": None})
            return intent
        return Intent(clarification_needed=True)

    @property
    def _retry_system_prompt(self) -> str:
        """Return the original requirements with a correction instruction."""
        return f"{self._system_prompt}\n\n{_CORRECTIVE_SYSTEM_MESSAGE}"


def _load_prompt(filename: str) -> str:
    """Load a shared prompt template packaged alongside the shared contract."""
    return files("shared.app").joinpath("prompts", filename).read_text(encoding="utf-8")


def _parse_intent(response: str) -> Intent:
    """Parse a complete JSON object rather than silently applying defaults."""
    response_data = json.loads(response)
    if (
        not isinstance(response_data, dict)
        or response_data.keys() - {"plot_query"} != _INTENT_FIELDS
    ):
        raise InvalidIntentResponse(
            "LLM intent response did not match the required shape"
        )
    return Intent.model_validate(response_data)


def _is_too_vague(user_message: str) -> bool:
    """Recognize examples with no preference despite a valid LLM reply."""
    normalized_message = user_message.lower().strip(" .!?,:;")
    return normalized_message in _VAGUE_REQUESTS


def _normalize_genres(intent: Intent, user_message: str) -> Intent:
    """Repair short slang requests and exact misplaced canonical genre labels."""
    message = user_message.casefold().strip(" .!?,:;")
    slang_request = _COLLOQUIAL_REQUEST.fullmatch(message)
    if slang_request:
        genre = next(
            genre
            for stem, genre in _COLLOQUIAL_GENRES.items()
            if slang_request["genre"].startswith(stem)
        )
        return intent.model_copy(
            update={"genres": [genre], "similar_to": [], "clarification_needed": False}
        )
    if intent.genres:
        return intent
    genres: list[TMDBGenre] = []
    references: list[str] = []
    for reference in intent.similar_to:
        genre = _CANONICAL_GENRES.get(reference.strip().casefold())
        if genre is None:
            references.append(reference)
        elif genre not in genres:
            genres.append(genre)
    return intent.model_copy(update={"genres": genres, "similar_to": references})


def _is_refinement(user_message: str) -> bool:
    """Admit history for references and constraint fragments, not fresh requests.

    Unknown phrasing starts fresh. This deliberately small Russian/English gate
    decides only whether to supply context; the LLM still extracts preferences.
    """
    message = user_message.casefold().strip(" .!?,:;")
    if _BACK_REFERENCE.search(message):
        return True
    if _INDEPENDENT_REQUEST.search(message):
        return False
    return bool(_REFINEMENT_START.search(message))


def request_context(message: str, turns: list[Turn]) -> list[Turn]:
    """Keep the current request and its refinements, skipping failed resets."""
    if not _is_refinement(message):
        return []
    for index in range(len(turns) - 1, -1, -1):
        turn = turns[index]
        if not turn.intent.clarification_needed and not _is_refinement(
            turn.user_message
        ):
            return turns[index:]
    return turns


def _has_rating_quantity(user_message: str) -> bool:
    """Require a stated rating quantity before accepting the LLM's number."""
    message = user_message.lower()
    near_cue = (
        rf"{_RATING_CUE}.{{0,30}}{_RATING_QUANTITY}|"
        rf"{_RATING_QUANTITY}.{{0,30}}{_RATING_CUE}"
    )
    return bool(
        re.search(near_cue, message)
        or re.search(r"\b(?:10|[0-9])(?:[.,][0-9]+)?\s*/\s*10\b", message)
    )
