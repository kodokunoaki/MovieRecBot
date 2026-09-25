"""HTTP routes for the orchestrator service."""

from typing import Annotated, cast

from fastapi import APIRouter, Depends, Request

from app.core.intent_extractor import CLARIFYING_QUESTION, IntentExtractor
from app.core.recommender import Recommender
from shared.app.protocols import MovieRetrieverProtocol
from shared.app.schemas import ChatRequest, ChatResponse, MovieCard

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


@router.post("/chat", response_model=ChatResponse)
async def chat(
    chat_request: ChatRequest,
    intent_extractor_dependency: Annotated[object, Depends(get_intent_extractor)],
    movie_retriever_dependency: Annotated[object, Depends(get_movie_retriever)],
    recommender_dependency: Annotated[object, Depends(get_recommender)],
) -> ChatResponse:
    """Extract intent, retrieve filtered candidates, and recommend them."""
    intent_extractor = cast(IntentExtractor, intent_extractor_dependency)
    movie_retriever = cast(MovieRetrieverProtocol, movie_retriever_dependency)
    recommender = cast(Recommender, recommender_dependency)

    intent = await intent_extractor.extract(chat_request.message)
    if intent.clarification_needed:
        return ChatResponse(
            reply_text=CLARIFYING_QUESTION,
            clarification_needed=True,
        )

    candidates = movie_retriever.retrieve(intent)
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
    return ChatResponse(
        reply_text=recommendation_result.reply_text,
        movie_cards=movie_cards,
    )
