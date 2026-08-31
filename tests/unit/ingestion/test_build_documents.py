"""Unit coverage for pure TMDB document construction."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "ingestion"))

from app.build_documents import build_documents, select_top_movie_ids  # noqa: E402

for module_name in tuple(sys.modules):
    if module_name == "app" or module_name.startswith("app."):
        del sys.modules[module_name]


def _row(**overrides: object) -> dict[str, object]:
    """Build one valid raw row with focused test overrides."""
    row: dict[str, object] = {
        "id": "1",
        "title": "Space Film",
        "status": "Released",
        "overview": "A detailed overview that is long enough to retain.",
        "popularity": "10.0",
        "genres": ["Science Fiction", "Adventure"],
        "keywords": ["space", "journey"],
        "release_date": "2020-01-01",
        "runtime": "120",
        "vote_average": "7.5",
        "original_language": "en",
    }
    row.update(overrides)
    return row


def test_build_documents_filters_then_ranks_by_popularity() -> None:
    """Only released rows with substantive overviews are retained and capped."""
    rows = [
        _row(id="1", title="Lower", popularity="10"),
        _row(id="2", title="Highest", popularity="99"),
        _row(id="3", status="Post Production", popularity="100"),
        _row(id="4", overview="Too short", popularity="101"),
    ]

    documents = build_documents(rows, ingestion_limit=1)

    assert [document.tmdb_id for document in documents] == [2]
    assert documents[0].payload["title"] == "Highest"


def test_build_documents_uses_the_documented_text_and_payload_shape() -> None:
    """Embedding text and Qdrant payload use normalized row values."""
    document = build_documents([_row()], ingestion_limit=5)[0]

    assert document.text == (
        "passage: Фильм: Space Film. Жанр: Science Fiction, Adventure. О чём: "
        "A detailed overview that is long enough to retain.. Темы: space, journey."
    )
    assert document.payload == {
        "tmdb_id": 1,
        "title": "Space Film",
        "overview": "A detailed overview that is long enough to retain.",
        "genres": ["Science Fiction", "Adventure"],
        "release_year": 2020,
        "runtime_minutes": 120,
        "keywords": ["space", "journey"],
        "vote_average": 7.5,
        "original_language": "en",
    }


def test_select_top_movie_ids_ranks_unique_tmdb_ids() -> None:
    """Duplicate source rows cannot consume multiple places in the ingestion cap."""
    movie_ids = select_top_movie_ids(
        [
            _row(id="1", popularity="100"),
            _row(id="1", popularity="99"),
            _row(id="2", popularity="90"),
            _row(id="3", popularity="80"),
        ],
        ingestion_limit=2,
    )

    assert movie_ids == [1, 2]
