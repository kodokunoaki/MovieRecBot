"""HTTP routes for the orchestrator service."""

from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request

from app.core.config import settings
from app.core.intent_extractor import CLARIFYING_QUESTION, IntentExtractor
from app.core.recommender import Recommender
from shared.app.protocols import (
    ConversationHistoryProtocol,
    MovieRetrieverProtocol,
    SeenMoviesProtocol,
)
from shared.app.schemas import ChatRequest, ChatResponse, MovieCard, Turn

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


@router.post("/chat", response_model=ChatResponse)
async def chat(
    chat_request: ChatRequest,
    intent_extractor: Annotated[IntentExtractor, Depends(get_intent_extractor)],
    movie_retriever: Annotated[MovieRetrieverProtocol, Depends(get_movie_retriever)],
    recommender: Annotated[Recommender, Depends(get_recommender)],
    *,
    history_store: Annotated[ConversationHistoryProtocol, Depends(get_history_store)],
    seen_movies_store: Annotated[SeenMoviesProtocol, Depends(get_seen_movies_store)],
) -> ChatResponse:
    """Extract intent, retrieve filtered candidates, and recommend them."""
    recent_turns = await history_store.get_recent_turns(
        chat_request.user_id, settings.history_turn_limit
    )
    seen_movie_ids = await seen_movies_store.get_seen_movie_ids(chat_request.user_id)
    intent = await intent_extractor.extract(chat_request.message, recent_turns)
    if intent.clarification_needed:
        await history_store.append_turn(
            chat_request.user_id, Turn(user_message=chat_request.message, intent=intent)
        )
        return ChatResponse(
            reply_text=CLARIFYING_QUESTION,
            clarification_needed=True,
        )

    candidates = movie_retriever.retrieve(intent, seen_movie_ids)
    recommendation_result = await recommender.recommend(
        chat_request.message,
        candidates,
    )
    candidates_by_id = {candidate.tmdb_id: candidate for candidate in candidates}
    movie_cards = [
        MovieCard(
            tmdb_id=recommendation.tmdb_id,
            title=candidates_by_id[recommendation.tmdb_id].title,
            year=candidates_by_id[recommendation.tmdb_id].year,
            reason=recommendation.reason,
        )
        for recommendation in recommendation_result.recommendations
    ]
    response = ChatResponse(
        reply_text=recommendation_result.reply_text,
        movie_cards=movie_cards,
    )
    await history_store.append_turn(
        chat_request.user_id, Turn(user_message=chat_request.message, intent=intent)
    )
    await seen_movies_store.add_seen_movie_ids(
        chat_request.user_id, [card.tmdb_id for card in response.movie_cards]
    )
    return response
