"""Intent-based vector retrieval with Qdrant payload filtering."""

from typing import Any

from qdrant_client.http import models

from shared.app.protocols import EmbeddingClientProtocol, VectorSearchProtocol
from shared.app.schemas import Intent, MovieCandidate

MOVIE_CANDIDATE_PAYLOAD_FIELDS = [
    "tmdb_id",
    "title",
    "release_year",
    "overview",
]
_MIN_FILTERED_CANDIDATES = 3


class QdrantRetriever:
    """Embed an Intent and retrieve filtered or safely broadened candidates."""

    def __init__(
        self,
        embedding_client: EmbeddingClientProtocol,
        vector_store: VectorSearchProtocol,
        retrieval_top_k: int,
    ) -> None:
        self._embedding_client = embedding_client
        self._vector_store = vector_store
        self._retrieval_top_k = retrieval_top_k

    def retrieve(
        self, intent: Intent, seen_movie_ids: set[int] | None = None
    ) -> list[MovieCandidate]:
        """Return candidates, broadening a too-narrow filtered result once."""
        search_text = _search_text_from_intent(intent)
        vector = self._embedding_client.embed(f"query: {search_text}")
        query_filter = _filter_from_intent(intent)
        exclusion_filter = _seen_movie_filter(seen_movie_ids or set())
        if exclusion_filter is not None:
            if query_filter is None:
                query_filter = exclusion_filter
            else:
                query_filter.must_not = exclusion_filter.must_not
        payloads = self._vector_store.search(
            vector,
            self._retrieval_top_k,
            MOVIE_CANDIDATE_PAYLOAD_FIELDS,
            query_filter,
        )
        if (
            query_filter is not None
            and query_filter.must
            and len(payloads) < _MIN_FILTERED_CANDIDATES
        ):
            payloads = self._vector_store.search(
                vector,
                self._retrieval_top_k,
                MOVIE_CANDIDATE_PAYLOAD_FIELDS,
                exclusion_filter,
            )
        return [_movie_candidate_from_payload(payload) for payload in payloads]


def _search_text_from_intent(intent: Intent) -> str:
    """Create descriptive prose suitable for semantic query embedding."""
    details: list[str] = []
    if intent.mood:
        details.append(f"with a {intent.mood} mood")
    if intent.similar_to:
        details.append(f"similar in spirit to {', '.join(intent.similar_to)}")
    if intent.genres:
        details.append(f"in the {', '.join(intent.genres)} genres")
    if not details:
        return "A movie that suits the viewer's request"
    return f"A film {' and '.join(details)}"


def _filter_from_intent(intent: Intent) -> models.Filter | None:
    """Build genre, runtime, and minimum-rating payload filters."""
    conditions: list[models.FieldCondition] = []
    if intent.genres:
        conditions.append(
            models.FieldCondition(
                key="genres",
                match=models.MatchAny(any=intent.genres),
            )
        )
    if intent.max_runtime is not None:
        conditions.append(
            models.FieldCondition(
                key="runtime_minutes",
                range=models.Range(lte=float(intent.max_runtime)),
            )
        )
    if intent.min_vote_average is not None:
        conditions.append(
            models.FieldCondition(
                key="vote_average",
                range=models.Range(gte=intent.min_vote_average),
            )
        )
    if not conditions:
        return None
    return models.Filter(must=conditions)


def _seen_movie_filter(movie_ids: set[int]) -> models.Filter | None:
    """Exclude seen payload IDs even when preference filters are relaxed."""
    if not movie_ids:
        return None
    return models.Filter(
        must_not=[
            models.FieldCondition(
                key="tmdb_id", match=models.MatchAny(any=sorted(movie_ids))
            )
        ]
    )


def _movie_candidate_from_payload(payload: dict[str, Any]) -> MovieCandidate:
    """Convert a compact Qdrant payload projection into a candidate."""
    tmdb_id = payload.get("tmdb_id")
    title = payload.get("title")
    year = payload.get("release_year")
    overview = payload.get("overview", "")
    if not isinstance(tmdb_id, int) or isinstance(tmdb_id, bool):
        raise ValueError("Qdrant result did not include an integer tmdb_id")
    if not isinstance(title, str):
        raise ValueError("Qdrant result did not include a title")
    if year is not None and (not isinstance(year, int) or isinstance(year, bool)):
        raise ValueError("Qdrant result included an invalid release_year")
    if not isinstance(overview, str):
        raise ValueError("Qdrant result included an invalid overview")
    return MovieCandidate(tmdb_id=tmdb_id, title=title, year=year, overview=overview)
