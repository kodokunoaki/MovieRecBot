"""Intent-based vector retrieval with Qdrant payload filtering."""

from itertools import zip_longest
import re
from typing import Any

from qdrant_client.http import models

from app.core.explicit_constraints import excluded_tmdb_genres, only_catalog_constraints
from app.core.viewing_mood import GENTLE_STORY, gentle_viewing_text
from shared.app.protocols import EmbeddingClientProtocol, VectorSearchProtocol
from shared.app.schemas import Intent, MovieCandidate

MOVIE_CANDIDATE_PAYLOAD_FIELDS = [
    "tmdb_id",
    "title",
    "release_year",
    "overview",
    "runtime_minutes",
    "vote_average",
    "keywords",
]

_GENRE_STORY = {
    "Family": (
        "Children and their family share an adventure and solve a problem together."
    ),
    "Comedy": "An amusing story about characters caught in a funny misunderstanding.",
}

_STOP_WORDS = frozenset(
    "the and for with this that who what where which when from into about "
    "movie movies film films finds learns how their they are being has his "
    "her she him something story featuring like similar".split()
)


def _plot_terms(text: str) -> set[str]:
    """Match English inflections and compounds in the synopsis and TMDB keywords."""
    return {
        word[:5]
        for word in re.findall(r"[a-z]{3,}", text.casefold())
        if word not in _STOP_WORDS
    }


class QdrantRetriever:
    """Embed an intent and search the catalog within its constraints."""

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
        self,
        intent: Intent,
        seen_movie_ids: set[int] | None = None,
        *,
        search_text: str = "",
    ) -> list[MovieCandidate]:
        """Return the matching candidates, even when fewer than requested."""
        original = search_text.strip() or _search_text_from_intent(intent)
        semantic = intent.plot_query.strip() or (
            intent.mood.strip() if search_text else ""
        )
        catalog_only = bool(
            search_text and only_catalog_constraints(search_text, intent)
        )
        gentle_occasion = "" if intent.similar_to else gentle_viewing_text(original)
        if gentle_occasion:
            # The entire request concerns a viewing experience. Synopses often
            # express this tone through friendships and people helping one another.
            queries = [GENTLE_STORY, gentle_occasion]
        elif catalog_only:
            # Exclusions already live in the Qdrant filter. Embedding a negated genre
            # can retrieve stories about the very topic the viewer wants to avoid.
            genres = ", ".join(intent.genres) or "feature"
            queries = [f"A {genres} film. {_GENRE_STORY.get(genres, '')}".strip()]
        else:
            queries = list(dict.fromkeys(filter(None, (semantic, original))))
        query_filter = _filter_from_intent(intent, seen_movie_ids or set())
        rankings = [
            self._vector_store.search(
                self._embedding_client.embed(f"query: {query}"),
                self._retrieval_top_k * 3 if catalog_only else self._retrieval_top_k,
                MOVIE_CANDIDATE_PAYLOAD_FIELDS,
                query_filter,
            )
            for query in queries
        ]
        ranking_intent = (
            intent.model_copy(update={"plot_query": ""}) if gentle_occasion else intent
        )
        return _rank_movies(
            rankings, ranking_intent, self._retrieval_top_k, catalog_only
        )


def _rank_movies(
    rankings: list[list[dict[str, Any]]],
    intent: Intent,
    limit: int,
    catalog_only: bool = False,
) -> list[MovieCandidate]:
    references = {title.strip().casefold() for title in intent.similar_to}
    terms = _plot_terms(intent.plot_query)
    movies: dict[int, tuple[MovieCandidate, int]] = {}
    for rank in zip_longest(*rankings):
        for payload in rank:
            if payload is None or payload.get("tmdb_id") in movies:
                continue
            movie = _movie_candidate_from_payload(payload)
            if movie.title.casefold() in references:
                continue
            keywords = payload.get("keywords") or []
            document = " ".join([movie.overview, *keywords])
            movies[movie.tmdb_id] = (
                movie,
                len(terms & _plot_terms(document)) if terms else 0,
            )
    if catalog_only:
        # Keep semantic neighbours competitive while favouring well-rated options.
        ordered_catalog = sorted(
            enumerate(movie for movie, _ in movies.values()),
            key=lambda item: (item[1].vote_average or 0) - item[0] / limit,
            reverse=True,
        )
        return [movie for _, movie in ordered_catalog[:limit]]
    ordered = sorted(movies.values(), key=lambda item: item[1], reverse=True)
    # Prefer multi-term evidence over single-word distractors when it exists.
    # Otherwise preserve the semantic pool, including paraphrases with no shared word.
    if ordered and ordered[0][1] >= 2:
        ordered = [item for item in ordered if item[1] >= 2]
    return [movie for movie, _ in ordered[:limit]]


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


def _filter_from_intent(intent: Intent, seen_ids: set[int]) -> models.Filter | None:
    """Apply preferences and exclude both unwanted genres and shown movies."""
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
                range=models.Range(gt=0, lte=intent.max_runtime),
            )
        )
    if intent.min_vote_average is not None:
        conditions.append(
            models.FieldCondition(
                key="vote_average",
                range=models.Range(gte=intent.min_vote_average),
            )
        )
    genres = excluded_tmdb_genres(intent.exclude)
    must_not: list[models.FieldCondition] = []
    if genres:
        must_not.append(
            models.FieldCondition(key="genres", match=models.MatchAny(any=genres))
        )
    if intent.similar_to:
        must_not.append(
            models.FieldCondition(
                key="title", match=models.MatchAny(any=intent.similar_to)
            )
        )
    if seen_ids:
        must_not.append(
            models.FieldCondition(
                key="tmdb_id", match=models.MatchAny(any=sorted(seen_ids))
            )
        )
    if conditions or must_not:
        return models.Filter(must=conditions or None, must_not=must_not or None)
    return None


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
    runtime = payload.get("runtime_minutes")
    rating = payload.get("vote_average")
    return MovieCandidate(
        tmdb_id=tmdb_id,
        title=title,
        year=year,
        overview=overview,
        runtime_minutes=runtime
        if isinstance(runtime, int) and not isinstance(runtime, bool) and runtime > 0
        else None,
        vote_average=rating
        if isinstance(rating, (float, int))
        and not isinstance(rating, bool)
        and 0 <= rating <= 10
        else None,
    )
