"""Cross-service data schemas."""

from enum import StrEnum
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


class Feedback(StrEnum):
    """The two supported reactions to a recommended movie."""

    LIKE = "like"
    DISLIKE = "dislike"


class FeedbackEntry(BaseModel):
    """Lean session feedback, also used as soft intent-extraction context."""

    tmdb_id: int = Field(gt=0, le=2**63 - 1)
    title: str = Field(min_length=1)
    feedback: Feedback


class FeedbackRequest(FeedbackEntry):
    """A bot reaction sent to the orchestrator."""

    user_id: str = Field(min_length=1)


class FeedbackResponse(BaseModel):
    """Acknowledgement that session feedback was stored."""

    status: Literal["ok"] = "ok"


class CatalogMovie(BaseModel):
    """Identity and measured facts projected from the movie catalog."""

    tmdb_id: int
    title: str
    year: int | None
    runtime_minutes: int | None = Field(default=None, gt=0)
    vote_average: float | None = Field(default=None, ge=0, le=10)


class MovieCard(CatalogMovie):
    """A compact movie result returned to the Telegram layer."""

    reason: str = ""

    def catalog_line(self) -> str:
        """Display only known facts, preserving the catalog's rating precision."""
        details: list[str] = []
        if self.runtime_minutes is not None:
            details.append(f"{self.runtime_minutes} мин")
        if self.vote_average is not None:
            rating = str(self.vote_average).removesuffix(".0").replace(".", ",")
            details.append(f"{rating}/10")
        return " · ".join(details)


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
    plot_query: str = Field(default="", max_length=500)
    exclude: list[str] = Field(default_factory=list)
    max_runtime: int | None = Field(default=None, gt=0)
    min_vote_average: float | None = Field(default=None, ge=0, le=10)
    clarification_needed: bool = False


class Turn(BaseModel):
    """Minimal conversation context: the request and its validated intent."""

    user_message: str
    intent: Intent


class MovieCandidate(CatalogMovie):
    """Internal compact representation of a Qdrant retrieval result."""

    overview: str = ""
