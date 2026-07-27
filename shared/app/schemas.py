"""Cross-service data schemas."""

from pydantic import BaseModel, Field


class Ping(BaseModel):
    """Minimal connectivity response used during the infrastructure phase."""

    status: str


class ChatRequest(BaseModel):
    """A user message sent from the bot to the orchestrator."""

    user_id: str
    message: str


class MovieCard(BaseModel):
    """A compact movie result returned to the Telegram layer."""

    tmdb_id: int
    title: str
    year: int | None
    reason: str = ""


class ChatResponse(BaseModel):
    """The orchestrator's response to a chat message."""

    reply_text: str
    movie_cards: list[MovieCard] = Field(default_factory=list)
    clarification_needed: bool = False
