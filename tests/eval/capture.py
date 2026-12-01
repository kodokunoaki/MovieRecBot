"""Capture a local /chat run and check displayed cards against catalog facts."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client import QdrantClient

from shared.app.schemas import ChatRequest, ChatResponse, TMDBGenre


class Case(BaseModel):
    """Independent expectations written from the user's message."""

    model_config = ConfigDict(extra="forbid")
    id: str
    message: str
    session: str | None = None
    genre: TMDBGenre | None = None
    exclude: list[TMDBGenre] = Field(default_factory=list)
    minutes: int | None = None
    rating: float | None = None
    expect: Literal["cards", "clarify", "relax"] = "cards"


class Facts(BaseModel):
    """Catalog evidence used for automatic checks and manual review."""

    title: str
    release_year: int | None
    genres: list[str]
    runtime_minutes: int | None
    vote_average: float | None
    overview: str


class Result(BaseModel):
    """One captured reply, its test case and the independently retrieved facts."""

    case: Case
    reply: ChatResponse | None
    facts: dict[int, Facts]
    errors: list[str]
    latency_ms: int | None = Field(default=None, ge=0)


def cases() -> list[Case]:
    """Read the fixed, ordered Russian requests, including follow-ups."""
    rows = json.loads(Path(__file__).with_name("cases.json").read_text("utf-8"))
    return [Case.model_validate(row) for row in rows]


def violations(
    case: Case, reply: ChatResponse, facts: dict[int, Facts], seen: set[int]
) -> list[str]:
    """Check independently labelled constraints, response shape and session repeats."""
    errors: list[str] = []
    if case.expect == "cards":
        if not reply.movie_cards or reply.clarification_needed:
            errors.append("expected recommendations")
    elif reply.movie_cards or not reply.clarification_needed:
        errors.append(f"expected {case.expect} question and zero cards")
    if case.expect != "cards" and "?" not in reply.reply_text:
        errors.append("expected a question")
    if case.expect == "relax" and not any(
        word in reply.reply_text.lower()
        for word in ("длительност", "минут", "рейтинг", "оценк", "ограничени")
    ):
        errors.append("did not ask which constraint to change")
    if not reply.reply_text.strip():
        errors.append("missing reply")
    current: set[int] = set()
    for card in reply.movie_cards:
        ident = card.tmdb_id
        if ident in seen or ident in current:
            errors.append(f"{ident}: repeat")
        current.add(ident)
        movie = facts.get(ident)
        if movie is None:
            errors.append(f"{ident}: absent from catalog")
            continue
        if (card.title, card.year) != (movie.title, movie.release_year):
            errors.append(f"{ident}: catalog identity mismatch")
        # Historical responses have no displayed metadata. Compare reported fields
        # even when null: dropping a known value is also a display regression.
        minutes = movie.runtime_minutes
        rating = movie.vote_average
        if "runtime_minutes" in card.model_fields_set and card.runtime_minutes != (
            minutes if minutes is not None and minutes > 0 else None
        ):
            errors.append(f"{ident}: displayed runtime differs from catalog")
        if "vote_average" in card.model_fields_set and card.vote_average != (
            rating if rating is not None and 0 <= rating <= 10 else None
        ):
            errors.append(f"{ident}: displayed rating differs from catalog")
        if case.genre and case.genre not in movie.genres:
            errors.append(f"{ident}: missing {case.genre}")
        for genre in set(case.exclude).intersection(movie.genres):
            errors.append(f"{ident}: excluded {genre}")
        if case.minutes is not None and not (
            movie.runtime_minutes and 0 < movie.runtime_minutes <= case.minutes
        ):
            errors.append(f"{ident}: runtime {movie.runtime_minutes}")
        if case.rating is not None and (
            movie.vote_average is None or movie.vote_average < case.rating
        ):
            errors.append(f"{ident}: rating {movie.vote_average}")
    return errors


def capture_one(
    case: Case,
    user_id: str,
    seen: set[int],
    client: httpx.Client,
    catalog: QdrantClient,
) -> Result:
    """Send a single real turn and look up its displayed IDs independently."""
    request = ChatRequest(user_id=user_id, message=case.message)
    started = perf_counter()
    try:
        response = client.post("/chat", json=request.model_dump())
        elapsed = round((perf_counter() - started) * 1000)
        response.raise_for_status()
        reply = ChatResponse.model_validate_json(response.content)
    except (httpx.HTTPError, ValidationError) as exc:
        # A failed POST may already have changed the session. Record it once.
        error = (
            f"HTTP {exc.response.status_code}"
            if isinstance(exc, httpx.HTTPStatusError)
            else type(exc).__name__
        )
        return Result(
            case=case,
            reply=None,
            facts={},
            errors=[error],
            latency_ms=round((perf_counter() - started) * 1000),
        )
    ids = [card.tmdb_id for card in reply.movie_cards]
    facts: dict[int, Facts] = {}
    if ids:
        points = catalog.retrieve(
            "movies", ids=ids, with_payload=list(Facts.model_fields), with_vectors=False
        )
        facts = {int(p.id): Facts.model_validate(p.payload) for p in points}
    return Result(
        case=case,
        reply=reply,
        facts=facts,
        latency_ms=elapsed,
        errors=violations(case, reply, facts, seen),
    )


def capture(output: Path, chat_url: str, catalog_url: str) -> int:
    """Save every response and independent fact check locally, including failures."""
    prefix = f"eval-{uuid4().hex}"
    seen: dict[str, set[int]] = {}
    failures = 0
    with (
        output.open("x", encoding="utf-8") as stream,
        httpx.Client(base_url=chat_url, timeout=180) as client,
        closing(QdrantClient(url=catalog_url, timeout=30)) as catalog,
    ):
        for case in cases():
            session = case.session or case.id
            previous = seen.setdefault(session, set())
            result = capture_one(case, f"{prefix}-{session}", previous, client, catalog)
            if result.reply:
                previous.update(card.tmdb_id for card in result.reply.movie_cards)
            stream.write(result.model_dump_json(exclude_unset=True) + "\n")
            stream.flush()
            failures += bool(result.errors)
            print(case.id, result.errors or "ok", flush=True)
    print(f"{failures} cases failed", flush=True)
    return int(bool(failures))


def main() -> None:
    """Run from the repository root against a populated local stack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--chat-url", default="http://127.0.0.1:8000")
    parser.add_argument("--catalog-url", default="http://127.0.0.1:6333")
    args = parser.parse_args()
    raise SystemExit(capture(args.output, args.chat_url, args.catalog_url))


if __name__ == "__main__":
    main()
