"""Read and normalize the frozen TMDB CSV snapshot."""

import ast
import csv
import json
import logging
import warnings
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import TypeAlias

from app.core.config import settings

RawMovieRow: TypeAlias = dict[str, object]

LOGGER = logging.getLogger(__name__)
LIST_COLUMNS = (
    "genres",
    "keywords",
    "production_companies",
    "production_countries",
    "spoken_languages",
)


def parse_list_field(value: object, field_name: str) -> list[str]:
    """Normalize one of TMDB's inconsistently serialized list fields."""
    if isinstance(value, list):
        return _string_items(value)
    if not isinstance(value, str) or not value.strip():
        return []

    parsed = _parse_serialized_list(value)
    if parsed is not None:
        return _string_items(parsed)

    if value.startswith(("[", "{", "(")):
        _log_malformed_field(field_name)
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _parse_serialized_list(value: str) -> object | None:
    """Try the two encodings found in TMDB exports."""
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        if not value.startswith(("[", "{", "(")):
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            try:
                return ast.literal_eval(value)
            except (SyntaxError, ValueError):
                return None


@lru_cache(maxsize=None)
def _log_malformed_field(field_name: str) -> None:
    """Log one concise warning per malformed TMDB field name."""
    LOGGER.warning("Skipping malformed %s values in TMDB CSV", field_name)


def _string_items(value: object) -> list[str]:
    """Return cleaned string values from a parsed list-like value."""
    if not isinstance(value, (list, tuple)):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def load_dump(dump_path: Path) -> Iterator[RawMovieRow]:
    """Yield rows from the local snapshot with list-like fields normalized."""
    with dump_path.open(encoding="utf-8", newline="") as dump_file:
        for raw_row in csv.DictReader(dump_file):
            row: RawMovieRow = dict(raw_row)
            for column in LIST_COLUMNS:
                row[column] = parse_list_field(row.get(column), column)
            yield row


def main() -> None:
    """Report that the local dump can be read and normalized."""
    row_count = sum(1 for _ in load_dump(settings.tmdb_dump_path))
    LOGGER.info("Read %d rows from %s", row_count, settings.tmdb_dump_path)


if __name__ == "__main__":
    main()
