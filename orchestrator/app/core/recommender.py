"""LLM-backed recommendation selection from validated retrieval candidates."""

import json
import logging
from importlib.resources import files

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm_client import LLMClientProtocol
from shared.app.schemas import MovieCandidate

_CORRECTIVE_SYSTEM_MESSAGE = (
    "Your previous response was invalid. Return only a JSON object matching "
    "the requested schema exactly."
)
_MAX_OVERVIEW_LENGTH = 500

LOGGER = logging.getLogger(__name__)


class Recommendation(BaseModel):
    """One LLM-selected candidate and its explanation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    tmdb_id: int
    reason: str


class RecommendationSelection(BaseModel):
    """One candidate reference returned by the LLM."""

    model_config = ConfigDict(extra="forbid", strict=True)

    index: int = Field(ge=1)
    reason: str


class RecommendationSelectionResult(BaseModel):
    """Structured selection output requested from the recommendation LLM."""

    model_config = ConfigDict(extra="forbid", strict=True)

    reply_text: str = Field(min_length=1)
    recommendations: list[RecommendationSelection] = Field(min_length=1)


class RecommendationResult(BaseModel):
    """Structured output requested from the final recommendation LLM call."""

    model_config = ConfigDict(extra="forbid", strict=True)

    reply_text: str = Field(min_length=1)
    recommendations: list[Recommendation]


class Recommender:
    """Select candidates with the LLM and safely resolve their indexes."""

    def __init__(self, llm_client: LLMClientProtocol) -> None:
        self._llm_client = llm_client
        self._system_prompt = _load_prompt("final_recommendation.txt")

    async def recommend(
        self,
        original_message: str,
        candidates: list[MovieCandidate],
    ) -> RecommendationResult:
        """Recommend validated candidates, with a deterministic repair fallback."""
        user_message = _recommendation_request(original_message, candidates)
        for attempt, system_message in enumerate(
            (self._system_prompt, self._retry_system_prompt), start=1
        ):
            response = await self._llm_client.complete(user_message, system_message)
            try:
                result = RecommendationSelectionResult.model_validate(
                    json.loads(response)
                )
            except (json.JSONDecodeError, ValidationError):
                LOGGER.debug(
                    "Invalid recommender response on attempt %d: %s", attempt, response
                )
                continue
            result = _map_candidate_indexes(result, candidates)
            if result.recommendations:
                return result
            LOGGER.debug(
                "Recommender response had no valid candidate indexes on attempt %d: %s",
                attempt,
                response,
            )
        return _fallback_result(candidates)

    @property
    def _retry_system_prompt(self) -> str:
        """Return the original requirements with a correction instruction."""
        return f"{self._system_prompt}\n\n{_CORRECTIVE_SYSTEM_MESSAGE}"


def _recommendation_request(
    original_message: str,
    candidates: list[MovieCandidate],
) -> str:
    """Build the compact, untrusted candidate context for the final LLM call."""
    compact_candidates = [
        {
            "index": index,
            "title": candidate.title,
            "year": candidate.year,
            "overview": candidate.overview[:_MAX_OVERVIEW_LENGTH],
        }
        for index, candidate in enumerate(candidates, start=1)
    ]
    return json.dumps(
        {
            "original_user_message": original_message,
            "candidates": compact_candidates,
        },
        ensure_ascii=False,
    )


def _map_candidate_indexes(
    result: RecommendationSelectionResult,
    candidates: list[MovieCandidate],
) -> RecommendationResult:
    """Map valid one-based LLM indexes back to their retrieved candidates."""
    seen_indexes: set[int] = set()
    recommendations: list[Recommendation] = []
    for recommendation in result.recommendations:
        if recommendation.index > len(candidates):
            continue
        if recommendation.index in seen_indexes:
            continue
        seen_indexes.add(recommendation.index)
        candidate = candidates[recommendation.index - 1]
        recommendations.append(
            Recommendation(tmdb_id=candidate.tmdb_id, reason=recommendation.reason)
        )
    return RecommendationResult(
        reply_text=result.reply_text,
        recommendations=recommendations,
    )


def _fallback_result(candidates: list[MovieCandidate]) -> RecommendationResult:
    """Return candidates plainly when the LLM cannot provide valid JSON."""
    titles = ", ".join(candidate.title for candidate in candidates)
    reply_text = (
        f"Вот подходящие варианты: {titles}."
        if titles
        else "К сожалению, подходящих вариантов не нашлось."
    )
    return RecommendationResult(
        reply_text=reply_text,
        recommendations=[
            Recommendation(
                tmdb_id=candidate.tmdb_id,
                reason="Подходящий вариант из результатов поиска.",
            )
            for candidate in candidates
        ],
    )


def _load_prompt(filename: str) -> str:
    """Load a shared prompt template packaged alongside the shared contract."""
    return files("shared.app").joinpath("prompts", filename).read_text(encoding="utf-8")
