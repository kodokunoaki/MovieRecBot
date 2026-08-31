"""Pure transformations from TMDB rows to searchable movie documents."""

import heapq
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TypeAlias

from app.load_dump import RawMovieRow

Payload: TypeAlias = dict[str, object]

MINIMUM_OVERVIEW_LENGTH = 20


@dataclass(frozen=True)
class MovieDocument:
    """A validated movie payload paired with its embedding text."""

    tmdb_id: int
    text: str
    payload: Payload
    popularity: float


def build_documents(
    rows: Iterable[RawMovieRow],
    ingestion_limit: int,
) -> list[MovieDocument]:
    """Filter TMDB rows and return the most popular usable movie documents."""
    candidates = (
        document for row in rows if (document := _build_document(row)) is not None
    )
    return heapq.nlargest(
        ingestion_limit,
        candidates,
        key=lambda document: document.popularity,
    )


def select_top_movie_ids(
    rows: Iterable[RawMovieRow],
    ingestion_limit: int,
) -> list[int]:
    """Select the highest-popularity usable IDs without retaining payloads."""
    selected_scores: dict[int, float] = {}
    candidate_heap: list[tuple[float, int]] = []
    for row in rows:
        tmdb_id = _usable_movie_id(row)
        if tmdb_id is None:
            continue
        popularity = _popularity_value(row)
        previous_popularity = selected_scores.get(tmdb_id)
        if previous_popularity is not None:
            if popularity > previous_popularity:
                selected_scores[tmdb_id] = popularity
                heapq.heappush(candidate_heap, (popularity, tmdb_id))
            continue
        if len(selected_scores) < ingestion_limit:
            selected_scores[tmdb_id] = popularity
            heapq.heappush(candidate_heap, (popularity, tmdb_id))
            continue
        _discard_stale_candidates(candidate_heap, selected_scores)
        lowest_popularity, lowest_id = candidate_heap[0]
        if popularity > lowest_popularity:
            heapq.heappop(candidate_heap)
            del selected_scores[lowest_id]
            selected_scores[tmdb_id] = popularity
            heapq.heappush(candidate_heap, (popularity, tmdb_id))
    return [
        tmdb_id
        for tmdb_id, _ in sorted(
            selected_scores.items(),
            key=lambda candidate: candidate[1],
            reverse=True,
        )
    ]


def _discard_stale_candidates(
    candidate_heap: list[tuple[float, int]],
    selected_scores: dict[int, float],
) -> None:
    """Remove superseded heap entries before checking the current cutoff."""
    while candidate_heap:
        popularity, tmdb_id = candidate_heap[0]
        if selected_scores.get(tmdb_id) == popularity:
            return
        heapq.heappop(candidate_heap)


def iter_documents_for_ids(
    rows: Iterable[RawMovieRow],
    movie_ids: set[int],
) -> Iterable[MovieDocument]:
    """Build only the documents selected during the lightweight ranking pass."""
    for row in rows:
        document = _build_document(row)
        if document is not None and document.tmdb_id in movie_ids:
            yield document


def _build_document(row: RawMovieRow) -> MovieDocument | None:
    """Build a document when a raw row meets the catalog quality rules."""
    tmdb_id = _usable_movie_id(row)
    title = _string_value(row, "title")
    if tmdb_id is None or not title:
        return None

    overview = _string_value(row, "overview")

    genres = _list_value(row, "genres")
    keywords = _list_value(row, "keywords")
    text = (
        "passage: "
        f"Фильм: {title}. Жанр: {', '.join(genres)}. О чём: {overview}. "
        f"Темы: {', '.join(keywords)}."
    )
    payload: Payload = {
        "tmdb_id": tmdb_id,
        "title": title,
        "overview": overview,
        "genres": genres,
        "release_year": _release_year(row),
        "runtime_minutes": _integer_value(row, "runtime"),
        "keywords": keywords,
        "vote_average": _float_value(row, "vote_average"),
        "original_language": _string_value(row, "original_language"),
    }
    return MovieDocument(
        tmdb_id=tmdb_id,
        text=text,
        payload=payload,
        popularity=_popularity_value(row),
    )


def _usable_movie_id(row: RawMovieRow) -> int | None:
    """Return a row ID when it satisfies the catalog quality requirements."""
    if _string_value(row, "status") != "Released":
        return None
    if len(_string_value(row, "overview")) < MINIMUM_OVERVIEW_LENGTH:
        return None
    if not _string_value(row, "title"):
        return None
    return _integer_value(row, "id")


def _popularity_value(row: RawMovieRow) -> float:
    """Return a sortable popularity score for a raw TMDB row."""
    return _float_value(row, "popularity") or 0.0


def _string_value(row: RawMovieRow, field_name: str) -> str:
    """Return a stripped textual field, treating absent values as empty."""
    value = row.get(field_name)
    return value.strip() if isinstance(value, str) else ""


def _list_value(row: RawMovieRow, field_name: str) -> list[str]:
    """Return a normalized list field from a parsed TMDB row."""
    value = row.get(field_name)
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _integer_value(row: RawMovieRow, field_name: str) -> int | None:
    """Parse an optional integer-like numeric field."""
    value = row.get(field_name)
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return None


def _float_value(row: RawMovieRow, field_name: str) -> float | None:
    """Parse an optional floating-point numeric field."""
    value = row.get(field_name)
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _release_year(row: RawMovieRow) -> int | None:
    """Extract a release year from a TMDB ISO date field."""
    release_date = _string_value(row, "release_date")
    if len(release_date) < 4:
        return None
    try:
        return int(release_date[:4])
    except ValueError:
        return None
