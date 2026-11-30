"""LLM-backed recommendation selection from validated retrieval candidates."""

import json
import logging
import re
from importlib.resources import files

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.llm_client import InvalidCompletionError, LLMClientProtocol
from shared.app.schemas import MovieCandidate

_CORRECTIVE_SYSTEM_MESSAGE = (
    "Your previous response was invalid. Return only a JSON object matching "
    "the requested schema exactly. Write reply_text and EVERY reason in the "
    "same language as original_user_message. For a Russian message, use Russian, "
    "even when the candidate titles and overviews are English."
)
_MAX_OVERVIEW_LENGTH = 500
_CATALOG_METRIC = re.compile(
    r"\b(?:рейтинг\w*|хронометраж\w*|продолжительност\w*|"
    r"длительност\w*|минут\w*|час(?:а|ов)?|балл\w*|из десяти|"
    r"runtime|ratings?|rated|minutes?|hours?|out of ten)\b|/\s*10\b",
    re.IGNORECASE,
)
_DISAVOWAL = re.compile(
    r"\b(?:не (?:связан\w*|соответству\w*|подходит|имеет отношения?)"
    r"|does not (?:match|fit)|unrelated to)\b",
    re.IGNORECASE,
)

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
    evidence: str = Field(min_length=1)
    reason: str


class RecommendationSelectionResult(BaseModel):
    """Structured selection output requested from the recommendation LLM."""

    model_config = ConfigDict(extra="forbid", strict=True)

    recommendations: list[RecommendationSelection]
    reply_text: str = ""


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
        if not candidates:
            return _ask_for_detail(original_message)
        user_message = _recommendation_request(original_message, candidates)
        schema = _selection_schema(candidates, original_message)
        for attempt, system_message in enumerate(
            (self._system_prompt, self._retry_system_prompt), start=1
        ):
            try:
                response = await self._llm_client.complete(
                    user_message, system_message, response_schema=schema
                )
                result = RecommendationSelectionResult.model_validate(
                    json.loads(response)
                )
            except InvalidCompletionError:
                LOGGER.debug(
                    "Server rejected the generated selection on attempt %d", attempt
                )
                continue
            except (json.JSONDecodeError, ValidationError):
                LOGGER.debug(
                    "Invalid recommender response on attempt %d: %s", attempt, response
                )
                continue
            if not result.recommendations:
                return _ask_for_detail(original_message)
            if not _matches_message_script(original_message, result):
                LOGGER.debug(
                    "Recommender response failed the Cyrillic language guard "
                    "on attempt %d: %s",
                    attempt,
                    response,
                )
                continue
            mapped = _map_candidate_indexes(result, candidates, original_message)
            if mapped.recommendations:
                return mapped
            if all(_DISAVOWAL.search(item.reason) for item in result.recommendations):
                return _ask_for_detail(original_message)
            LOGGER.debug(
                "Recommender response had no valid candidate indexes on attempt %d: %s",
                attempt,
                response,
            )
        return _ask_for_detail(original_message)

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
            "runtime_minutes": candidate.runtime_minutes,
            "vote_average": candidate.vote_average,
            "overview": candidate.overview[:_MAX_OVERVIEW_LENGTH],
        }
        for index, candidate in enumerate(candidates, start=1)
    ]
    return json.dumps(
        {
            "original_user_message": original_message,
            "reason_language": "Русский"
            if _is_predominantly_cyrillic(original_message)
            else "language of the viewer",
            "candidates": compact_candidates,
        },
        ensure_ascii=False,
    )


def _selection_schema(
    candidates: list[MovieCandidate], message: str
) -> dict[str, object]:
    """Bind each selectable index to short, literal passages from that movie."""
    russian = _is_predominantly_cyrillic(message)
    schema = RecommendationSelectionResult.model_json_schema()
    item = schema.pop("$defs")["RecommendationSelection"]
    reason = (
        {"type": "string", "pattern": "^[А-Яа-яЁё].*$"}
        if russian
        else {"type": "string"}
    )
    choices = []
    for index, movie in enumerate(candidates, 1):
        sentences = re.split(
            r"(?<=[.!?])\s+", movie.overview[:_MAX_OVERVIEW_LENGTH].strip()
        )
        excerpts = [" ".join(s.split()[:24]) for s in sentences if s.strip()]
        if excerpts:
            choices.append(
                {
                    **item,
                    "properties": {
                        "index": {"const": index},
                        "evidence": {"enum": excerpts},
                        "reason": reason,
                    },
                }
            )
    picks = schema["properties"]["recommendations"]
    picks.update(
        items={"anyOf": choices} if choices else {}, maxItems=2 if choices else 0
    )
    if russian or message.isascii():
        del schema["properties"]["reply_text"]
    return schema


def _map_candidate_indexes(
    result: RecommendationSelectionResult,
    candidates: list[MovieCandidate],
    message: str,
) -> RecommendationResult:
    """Map valid one-based LLM indexes back to their retrieved candidates."""
    seen_indexes: set[int] = set()
    recommendations: list[Recommendation] = []
    for recommendation in result.recommendations:
        if recommendation.index > len(candidates):
            continue
        if recommendation.index in seen_indexes:
            continue
        if _DISAVOWAL.search(recommendation.reason):
            continue
        candidate = candidates[recommendation.index - 1]
        reason = _grounded_reason(
            recommendation, candidate, _is_predominantly_cyrillic(message)
        )
        if not reason:
            continue
        seen_indexes.add(recommendation.index)
        recommendations.append(Recommendation(tmdb_id=candidate.tmdb_id, reason=reason))
    return RecommendationResult(
        reply_text=(
            "Вот что может подойти:"
            if _is_predominantly_cyrillic(message)
            else "Here are some options:"
            if message.isascii()
            else result.reply_text or "Here are some options:"
        ),
        recommendations=recommendations,
    )


def _grounded_reason(
    selection: RecommendationSelection, candidate: MovieCandidate, russian: bool
) -> str:
    """Accept one plot sentence when its source belongs to the selected movie."""
    evidence = " ".join(selection.evidence.casefold().split()).strip(' ."“”')
    overview = " ".join(
        candidate.overview[:_MAX_OVERVIEW_LENGTH].casefold().split()
    ).strip(' ."“”')
    if (
        not evidence
        or evidence not in overview
        or (len(evidence.split()) < 3 and evidence != overview)
    ):
        return ""
    for sentence in re.split(r"(?<=[.!?])\s+", selection.reason.strip()):
        prose = sentence.replace(candidate.title, "")
        if _CATALOG_METRIC.search(prose):
            continue
        if set(re.findall(r"\d+", prose)) - set(re.findall(r"\d+", evidence)):
            continue
        if re.search(r"[а-яё][a-z]|[a-z][а-яё]", prose, re.IGNORECASE):
            continue
        if russian and re.search(
            r"[\u4e00-\u9fff]|\b[a-z]{2,}(?:[\s,]+[a-z]{2,}){2,}\b",
            prose,
            re.IGNORECASE | re.ASCII,
        ):
            continue
        if sentence.strip():
            return sentence.strip()
    return ""


def _matches_message_script(
    original_message: str,
    result: RecommendationSelectionResult,
) -> bool:
    """Catch non-Cyrillic prose returned for a predominantly Cyrillic request."""
    # Pragmatic Russian-language guard, not general language detection: only
    # Cyrillic-majority requests activate it. Check each field separately so a
    # Russian intro cannot hide an English/Chinese reason. Latin movie names
    # are allowed when the surrounding prose remains predominantly Cyrillic.
    # Live testing also found a Russian reason ending in a Chinese clause;
    # reject substantial CJK text even when Cyrillic still holds a majority.
    if not _is_predominantly_cyrillic(original_message):
        return True
    texts = [item.reason for item in result.recommendations]
    if result.reply_text:
        texts.append(result.reply_text)
    return all(
        _is_predominantly_cyrillic(text) and not _has_substantial_cjk(text)
        for text in texts
    )


def _is_predominantly_cyrillic(text: str) -> bool:
    """Require a strict majority of letters from the core Cyrillic block."""
    letters = [character for character in text if character.isalpha()]
    cyrillic_count = sum("\u0400" <= character <= "\u04ff" for character in letters)
    return cyrillic_count * 2 > len(letters)


def _has_substantial_cjk(text: str) -> bool:
    """Catch Chinese clauses above 10% of letters, allowing brief title mentions."""
    letter_count = sum(character.isalpha() for character in text)
    cjk_count = sum("\u4e00" <= character <= "\u9fff" for character in text)
    return cjk_count * 10 > letter_count


def _ask_for_detail(message: str) -> RecommendationResult:
    """Ask one question without presenting unselected search results."""
    return RecommendationResult(
        reply_text=(
            "Среди найденных фильмов не вижу точного совпадения. "
            "Что важнее всего сохранить в подборке?"
            if _is_predominantly_cyrillic(message)
            else "Which part of your request matters most for the recommendation?"
        ),
        recommendations=[],
    )


def _load_prompt(filename: str) -> str:
    """Load a shared prompt template packaged alongside the shared contract."""
    return files("shared.app").joinpath("prompts", filename).read_text(encoding="utf-8")
