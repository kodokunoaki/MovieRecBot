"""Recognize when the viewer describes a viewing occasion and a desired tone."""

import re

GENTLE_STORY = (
    "A gentle heartwarming story of kindness, friendship and people helping each other."
)
_OCCASION = re.compile(
    r"\b(?:(?:для|на)\s+(?:[а-яё-]+\s+){0,2}(?:вечер[а-яё]*|выходн[а-яё]*)"
    r"|после (?:[а-яё-]+ ){0,2}дня|за окном [а-яё-]+)\b",
    re.IGNORECASE,
)
_PLOT = re.compile(r"\b(?:про|об?|где|котор\w*|сюжет\w*|в духе)\b", re.IGNORECASE)
_TONE = r"(?:добр|уютн|душевн|спокойн|тепл|тёпл)\w*"
_GENTLE = re.compile(rf"\b{_TONE}", re.IGNORECASE)
_NEGATED = re.compile(rf"\b(?:не|без)\s+(?:\w+\s+){{0,2}}{_TONE}", re.IGNORECASE)


def gentle_viewing_text(message: str) -> str:
    """Keep the request's wording apart from the occasion, for tone-based retrieval."""
    if (
        _PLOT.search(message)
        or _NEGATED.search(message)
        or not _GENTLE.search(message)
        or not _OCCASION.search(message)
    ):
        return ""
    return _OCCASION.sub("", message).strip(" .,!?:;")
