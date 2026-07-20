"""Cross-service data schemas."""

from pydantic import BaseModel, Field


class Ping(BaseModel):
    """Minimal connectivity response used during the infrastructure phase."""

    status: str


class ChatRequest(BaseModel):
    """A user message sent from the bot to the orchestrator."""

    user_id: str
    message: str


class ChatResponse(BaseModel):
    """The orchestrator's response to a chat message."""

    reply_text: str
    movie_cards: list[object] = Field(default_factory=list)
    clarification_needed: bool = False
