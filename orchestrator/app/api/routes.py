"""HTTP routes for the orchestrator service."""

from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from redis.exceptions import RedisError

from app.core.config import settings
from app.core.explicit_constraints import only_catalog_constraints
from app.core.intent_extractor import (
    CLARIFYING_QUESTION,
    IntentExtractor,
    request_context,
)
from app.core.recommender import RecommendationResult, Recommender
from app.core.session_store import ChatRateLimiterProtocol
from shared.app.protocols import (
    ConversationHistoryProtocol,
    FeedbackProtocol,
    MovieRetrieverProtocol,
    SeenMoviesProtocol,
)
from shared.app.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackEntry,
    FeedbackRequest,
    FeedbackResponse,
    Intent,
    MovieCard,
    MovieCandidate,
    Turn,
)

router = APIRouter()


async def get_intent_extractor(request: Request) -> IntentExtractor:
    """Provide the configured structured-intent extraction dependency."""
    return cast(IntentExtractor, request.app.state.intent_extractor)


async def get_recommender(request: Request) -> Recommender:
    """Provide the configured final recommendation dependency."""
    return cast(Recommender, request.app.state.recommender)


async def get_movie_retriever(request: Request) -> MovieRetrieverProtocol:
    """Provide the movie retriever configured on the application instance."""
    return cast(MovieRetrieverProtocol, request.app.state.movie_retriever)


async def get_history_store(request: Request) -> ConversationHistoryProtocol:
    """Provide only the conversation-history interface."""
    return cast(ConversationHistoryProtocol, request.app.state.history_store)


async def get_seen_movies_store(request: Request) -> SeenMoviesProtocol:
    """Provide only the shown-movie interface."""
    return cast(SeenMoviesProtocol, request.app.state.seen_movies_store)


async def get_feedback_store(request: Request) -> FeedbackProtocol:
    """Provide only the session-feedback interface."""
    return cast(FeedbackProtocol, request.app.state.feedback_store)


@router.post("/feedback", response_model=FeedbackResponse)
async def feedback(
    feedback_request: FeedbackRequest,
    feedback_store: Annotated[FeedbackProtocol, Depends(get_feedback_store)],
) -> FeedbackResponse:
    """Remember a validated reaction for this conversation."""
    await feedback_store.record_feedback(
        feedback_request.user_id,
        FeedbackEntry(
            tmdb_id=feedback_request.tmdb_id,
            title=feedback_request.title,
            feedback=feedback_request.feedback,
        ),
    )
    return FeedbackResponse()


async def admit_chat_request(
    chat_request: ChatRequest, request: Request
) -> ChatRequest:
    """Reject oversized or over-quota messages before touching conversation state."""
    limit = settings.chat_max_message_chars
    if len(chat_request.message) > limit:
        raise HTTPException(413, f"Сократите запрос до {limit} символов.")
    limiter: ChatRateLimiterProtocol = request.app.state.rate_limiter
    try:
        wait = await limiter.reserve_chat(
            chat_request.user_id,
            settings.chat_rate_limit,
            settings.chat_rate_window_seconds,
        )
    except RedisError as exc:
        raise HTTPException(503, "Сервис временно недоступен.") from exc
    if wait:
        raise HTTPException(
            429,
            f"Слишком много запросов. Попробуйте через {wait} с.",
            headers={"Retry-After": str(wait)},
        )
    return chat_request


@router.post("/chat", response_model=ChatResponse)
async def chat(
    chat_request: Annotated[ChatRequest, Depends(admit_chat_request)],
    intent_extractor: Annotated[IntentExtractor, Depends(get_intent_extractor)],
    movie_retriever: Annotated[MovieRetrieverProtocol, Depends(get_movie_retriever)],
    recommender: Annotated[Recommender, Depends(get_recommender)],
    *,
    history_store: Annotated[ConversationHistoryProtocol, Depends(get_history_store)],
    seen_movies_store: Annotated[SeenMoviesProtocol, Depends(get_seen_movies_store)],
    feedback_store: Annotated[FeedbackProtocol, Depends(get_feedback_store)],
) -> ChatResponse:
    """Extract intent, retrieve filtered candidates, and recommend them."""
    limit = settings.chat_max_message_chars
    # Older turns predate the cap. Keep their validated intent for follow-ups.
    recent_turns = [
        turn.model_copy(update={"user_message": turn.user_message[:limit]})
        for turn in await history_store.get_recent_turns(
            chat_request.user_id, settings.history_turn_limit
        )
    ]
    seen_movie_ids = await seen_movies_store.get_seen_movie_ids(chat_request.user_id)
    intent = await intent_extractor.extract(
        chat_request.message,
        recent_turns,
        recent_feedback=[
            item.model_copy(update={"title": item.title[:limit]})
            for item in await feedback_store.get_recent_feedback(
                chat_request.user_id, settings.feedback_limit
            )
        ],
    )
    search_text = "\n".join(
        [
            *(
                turn.user_message
                for turn in request_context(chat_request.message, recent_turns)
                if not turn.intent.clarification_needed
            ),
            chat_request.message,
        ]
    )
    candidates = (
        []
        if intent.clarification_needed
        else movie_retriever.retrieve(intent, seen_movie_ids, search_text=search_text)
    )
    if not candidates:
        await history_store.append_turn(
            chat_request.user_id, Turn(user_message=chat_request.message, intent=intent)
        )
        return ChatResponse(
            reply_text=(
                CLARIFYING_QUESTION
                if intent.clarification_needed
                else _no_matches_question(intent)
            ),
            clarification_needed=True,
        )

    if only_catalog_constraints(search_text, intent):
        recommendation_result = await recommender.describe_movies(candidates)
    else:
        recommendation_result = await recommender.recommend(search_text, candidates)
        if not recommendation_result.recommendations and only_catalog_constraints(
            search_text, intent, allow_general_taste=True
        ):
            # A broad preference such as "atmospheric" already influenced retrieval.
            # Specific plots and emotional tones still require selector evidence.
            recommendation_result = await recommender.describe_movies(candidates)
    cards = _movie_cards(recommendation_result, candidates)
    await history_store.append_turn(
        chat_request.user_id, Turn(user_message=chat_request.message, intent=intent)
    )
    if cards:
        await seen_movies_store.add_seen_movie_ids(
            chat_request.user_id, [card.tmdb_id for card in cards]
        )
    return ChatResponse(
        reply_text=recommendation_result.reply_text,
        movie_cards=cards,
        clarification_needed=not cards,
    )


def _movie_cards(
    result: RecommendationResult, candidates: list[MovieCandidate]
) -> list[MovieCard]:
    """Join selected titles to the catalog. Plain filter matches need no model claim."""
    candidates_by_id = {candidate.tmdb_id: candidate for candidate in candidates}
    return [
        MovieCard(
            tmdb_id=recommendation.tmdb_id,
            title=candidates_by_id[recommendation.tmdb_id].title,
            year=candidates_by_id[recommendation.tmdb_id].year,
            runtime_minutes=candidates_by_id[recommendation.tmdb_id].runtime_minutes,
            vote_average=candidates_by_id[recommendation.tmdb_id].vote_average,
            reason=recommendation.reason,
        )
        for recommendation in result.recommendations
    ]


def _no_matches_question(intent: Intent) -> str:
    """Invite the viewer to explicitly change the active constraints."""
    if intent.max_runtime and intent.min_vote_average is not None:
        question = (
            "До скольких минут увеличить лимит или до какой оценки снизить рейтинг?"
        )
    elif intent.max_runtime:
        question = "До скольких минут можно увеличить длительность?"
    elif intent.min_vote_average is not None:
        question = "До какой оценки можно снизить минимальный рейтинг?"
    elif intent.genres or intent.exclude:
        question = "Какие жанровые ограничения можно изменить?"
    else:
        question = "Какой ещё жанр или тему попробуем?"
    return f"По этим условиям больше ничего не нашлось. {question}"
