"""LLM-backed recommendation selection from validated retrieval candidates."""

import asyncio
import json
import logging
import re
from importlib.resources import files

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.synopsis import (
    SynopsisTranslatorProtocol,
    catalog_sentence,
    translation_source,
)
from app.core.viewing_mood import GENTLE_STORY, gentle_viewing_text
from app.llm_client import InvalidCompletionError, LLMClientProtocol
from shared.app.schemas import MovieCandidate

_CORRECTIVE_SYSTEM_MESSAGE = (
    "Your previous response was invalid. Return only a JSON object matching "
    "the requested schema exactly. Cite a passage from the selected movie. "
    "Write any requested prose in the same language as original_user_message."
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
    reason: str = ""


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

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        translator: SynopsisTranslatorProtocol | None = None,
    ) -> None:
        self._llm_client = llm_client
        self._translator = translator
        self._system_prompt = _load_prompt("final_recommendation.txt")
        self._synopsis_prompt = _load_prompt("catalog_synopsis.txt")
        self._selection_prompt = _load_prompt("select_plot.txt")
        self._shorten_prompt = _load_prompt("shorten_synopsis.txt")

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
        russian = _is_predominantly_cyrillic(original_message)
        prompt = self._selection_prompt if russian else self._system_prompt
        retry_prompt = f"{prompt}\n\n{_CORRECTIVE_SYSTEM_MESSAGE}"
        for attempt in (1, 2):
            try:
                response = await self._llm_client.complete(
                    user_message,
                    prompt if attempt == 1 else retry_prompt,
                    response_schema=schema,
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
                # Retry a viewing occasion in the catalog language without the
                # incidental weather. Keep any other words supplied by the viewer.
                if attempt == 1 and (mood := gentle_viewing_text(original_message)):
                    retry_prompt = self._system_prompt
                    user_message = _recommendation_request(
                        f"{GENTLE_STORY}\n{mood}", candidates
                    )
                    continue
                return _ask_for_detail(original_message)
            if russian and all(not pick.reason for pick in result.recommendations):
                selected = _movies_with_evidence(result, candidates)
                if selected:
                    return await self.describe_movies(
                        selected, intro="Вот что может подойти:"
                    )
                continue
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

    async def describe_movies(
        self,
        candidates: list[MovieCandidate],
        *,
        intro: str = "По вашим условиям подходят:",
    ) -> RecommendationResult:
        """Describe verified filter matches, retrying only unfinished summaries."""
        chosen = candidates[:2]
        sources = {c.tmdb_id: catalog_sentence(c.overview) for c in chosen}
        reasons = {
            key: source
            for key, source in sources.items()
            if _is_predominantly_cyrillic(source)
        }
        pending = {
            key: source
            for key, source in sources.items()
            if source and key not in reasons
        }
        english = {
            key: source
            for key, source in pending.items()
            if re.search("[a-z]", source, re.I)
        }
        if self._translator and english:
            passages = [
                await self._short_source(translation_source(source))
                for source in english.values()
            ]
            translated = await asyncio.to_thread(self._translator.translate, passages)
            for (key, source), text in zip(english.items(), translated, strict=True):
                if _is_predominantly_cyrillic(text):
                    reasons[key] = _translated_sentence(text, source)
        for key, source in pending.items():
            if not reasons.get(key):
                reasons[key] = await self._write_one(source)
        cards = [
            Recommendation(tmdb_id=c.tmdb_id, reason=reasons.get(c.tmdb_id, ""))
            for c in chosen
            if reasons.get(c.tmdb_id) or not c.overview.strip()
        ]
        if not cards:
            return RecommendationResult(
                reply_text=(
                    "Фильмы нашлись, но подготовить описания не удалось. "
                    "Попробуем ещё раз?"
                ),
                recommendations=[],
            )
        return RecommendationResult(reply_text=intro, recommendations=cards)

    async def _short_source(self, source: str) -> str:
        """Simplify a long English passage before translation on the local CPU."""
        if len(source.split()) <= 22:
            return source
        draft = (await self._llm_client.complete(source, self._shorten_prompt)).strip()
        if (
            not draft.isascii()
            or not 5 <= len(draft.split()) <= 24
            or len(draft.splitlines()) != 1
            or set(re.findall(r"\d+", draft)) - set(re.findall(r"\d+", source))
        ):
            return source
        source_terms = {w[:4] for w in re.findall(r"[a-z]{4,}", source.lower())}
        draft_terms = {w[:4] for w in re.findall(r"[a-z]{4,}", draft.lower())}
        return draft if len(source_terms & draft_terms) >= 2 else source

    async def _write_one(self, source: str) -> str:
        """Recover one unsupported translation without exposing neighbouring plots."""
        schema = {
            "type": "object",
            "properties": {"ru": {"type": "string", "pattern": "^[А-ЯЁ].*$"}},
            "required": ["ru"],
            "additionalProperties": False,
        }
        for _ in range(2):
            try:
                raw = await self._llm_client.complete(
                    source, self._synopsis_prompt, response_schema=schema
                )
                parsed = json.loads(raw)
            except (InvalidCompletionError, json.JSONDecodeError):
                continue
            text = parsed.get("ru") if isinstance(parsed, dict) else None
            if isinstance(text, str) and _is_predominantly_cyrillic(text):
                sentence = _plot_sentence(text, source, "", True)
                if sentence:
                    return sentence
        return ""


def _translated_sentence(text: str, source: str) -> str:
    """Keep one translated sentence and reject new numbers."""
    if set(re.findall(r"\d+", text)) - set(re.findall(r"\d+", source)):
        return ""
    return catalog_sentence(text)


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
    choices = []
    if not russian:
        item["required"] = ["index", "evidence", "reason"]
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
                        **({} if russian else {"reason": {"type": "string"}}),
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


def _movies_with_evidence(
    picks: RecommendationSelectionResult, candidates: list[MovieCandidate]
) -> list[MovieCandidate]:
    """Resolve each verified passage to its movie, at most once per card."""
    selected: dict[int, MovieCandidate] = {}
    for pick in picks.recommendations:
        if pick.index <= len(candidates):
            movie = candidates[pick.index - 1]
            if _verified_excerpt(pick.evidence, movie.overview):
                selected.setdefault(
                    movie.tmdb_id,
                    movie.model_copy(
                        update={
                            "overview": catalog_sentence(movie.overview, pick.evidence)
                        }
                    ),
                )
    return list(selected.values())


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
    if not _verified_excerpt(selection.evidence, candidate.overview):
        return ""
    return _plot_sentence(
        selection.reason, selection.evidence, candidate.title, russian
    )


def _verified_excerpt(quote: str, source: str) -> bool:
    evidence = " ".join(quote.casefold().split()).strip(' ."“”')
    overview = " ".join(source[:_MAX_OVERVIEW_LENGTH].casefold().split()).strip(' ."“”')
    return bool(
        evidence
        and evidence in overview
        and (len(evidence.split()) >= 3 or evidence == overview)
    )


def _plot_sentence(reason: str, evidence: str, title: str, russian: bool) -> str:
    """Keep one complete sentence and reject mixed-language or unsupported facts."""
    for sentence in re.split(r"(?<=[.!?])\s+", reason.strip()):
        prose = sentence.replace(title, "") if title else sentence
        if _CATALOG_METRIC.search(prose):
            continue
        if set(re.findall(r"\d+", prose)) - set(re.findall(r"\d+", evidence)):
            continue
        if re.search(r"[а-яё][a-z]|[a-z][а-яё]", prose, re.IGNORECASE):
            continue
        if russian and re.search(
            r"[\u4e00-\u9fff]|[a-z]",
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
