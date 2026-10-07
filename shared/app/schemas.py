"""Cross-service data schemas."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TMDBGenre = Literal[
    "Action",
    "Adventure",
    "Animation",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "History",
    "Horror",
    "Music",
    "Mystery",
    "Romance",
    "Science Fiction",
    "TV Movie",
    "Thriller",
    "War",
    "Western",
]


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


class Intent(BaseModel):
    """Validated structured search preferences extracted from a user message."""

    model_config = ConfigDict(extra="forbid", strict=True)

    genres: list[TMDBGenre] = Field(default_factory=list)
    mood: str = ""
    similar_to: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    max_runtime: int | None = Field(default=None, gt=0)
    min_vote_average: float | None = Field(default=None, ge=0, le=10)
    clarification_needed: bool = False


class Turn(BaseModel):
    """Minimal conversation context: the request and its validated intent."""

    user_message: str
    intent: Intent


class MovieCandidate(BaseModel):
    """Internal compact representation of a Qdrant retrieval result."""

    tmdb_id: int
    title: str
    year: int | None
    overview: str = ""
