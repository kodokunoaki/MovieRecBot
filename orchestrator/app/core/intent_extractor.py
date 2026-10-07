"""LLM-backed extraction and validation of structured movie-search intent."""

import json
import logging
import re
from importlib.resources import files

from pydantic import ValidationError

from app.llm_client import LLMClientProtocol
from shared.app.schemas import FeedbackEntry, Intent, Turn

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


class InvalidIntentResponse(ValueError):
    """Raised when an LLM reply is JSON but has the wrong object shape."""


class IntentExtractor:
    """Turn a user message into a validated Intent with one repair attempt."""

    def __init__(self, llm_client: LLMClientProtocol) -> None:
        self._llm_client = llm_client
        self._system_prompt = _load_prompt("intent_extraction.txt")

    async def extract(
        self,
        user_message: str,
        recent_turns: list[Turn] | None = None,
        recent_feedback: list[FeedbackEntry] | None = None,
    ) -> Intent:
        """Extract an intent or return a safe clarification fallback."""
        turns = recent_turns or []
        previous_intent = next(
            (
                turn.intent
                for turn in reversed(turns)
                if not turn.intent.clarification_needed
            ),
            Intent(),
        )
        context_data = {
            "recent_turns": [turn.model_dump() for turn in turns],
            "current_message": user_message,
        }
        if recent_feedback:
            context_data["recent_feedback"] = [
                entry.model_dump(mode="json") for entry in recent_feedback
            ]
            LOGGER.debug(
                "Intent prompt recent_feedback: %s",
                json.dumps(context_data["recent_feedback"], ensure_ascii=False),
            )
        context = json.dumps(context_data, ensure_ascii=False)
        for system_message in (self._system_prompt, self._retry_system_prompt):
            response = await self._llm_client.complete(context, system_message)
            try:
                intent = _parse_intent(response)
            except (json.JSONDecodeError, InvalidIntentResponse, ValidationError):
                continue
            if not turns and _is_too_vague(user_message):
                return Intent(clarification_needed=True)
            if intent.min_vote_average is not None and not _has_rating_quantity(
                user_message
            ):
                previous_rating = previous_intent.min_vote_average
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
    if not isinstance(response_data, dict) or set(response_data) != _INTENT_FIELDS:
        raise InvalidIntentResponse(
            "LLM intent response did not match the required shape"
        )
    return Intent.model_validate(response_data)


def _is_too_vague(user_message: str) -> bool:
    """Recognize examples with no preference despite a valid LLM reply."""
    normalized_message = user_message.lower().strip(" .!?,:;")
    return normalized_message in _VAGUE_REQUESTS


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
