"""Recover unambiguous catalog constraints from Russian movie requests."""

import re
from typing import get_args

from shared.app.schemas import Intent, TMDBGenre

# Only genre nouns and conventional film labels. Inflected forms cover «хочу X»
# and «без X»; words such as «история» or «семья» alone could describe a plot.
_GENRE_FORMS: dict[TMDBGenre, tuple[str, ...]] = {
    "Action": ("боевик", "боевика", "боевиков"),
    "Adventure": ("приключения", "приключений", "приключенческий фильм"),
    "Animation": ("мультфильм", "мультфильмов", "мультиков", "анимация", "анимации"),
    "Comedy": ("комедию", "комедия", "комедии", "комедий"),
    "Crime": ("криминальный фильм", "криминала"),
    "Documentary": ("документальный фильм", "документального кино"),
    "Drama": ("драму", "драма", "драмы", "драм"),
    "Family": ("семейный фильм", "семейного кино"),
    "Fantasy": ("фэнтези",),
    "History": ("исторический фильм", "исторических фильмов"),
    "Horror": ("ужасы", "ужасов", "ужастиков", "хоррора", "хорроров"),
    "Music": ("музыкальный фильм", "музыкальных фильмов"),
    "Mystery": ("детектив", "детектива", "детективов"),
    "Romance": ("мелодраму", "мелодрамы", "мелодрам", "романтики"),
    "Science Fiction": (
        "фантастику",
        "фантастики",
        "научную фантастику",
        "научной фантастики",
        "фантастический фильм",
        "фантастическое кино",
    ),
    "Thriller": ("триллер", "триллера", "триллеров"),
    "TV Movie": ("телефильм", "телефильмов"),
    "War": ("военный фильм", "военных фильмов"),
    "Western": ("вестерн", "вестерна", "вестернов"),
}
_GENRES = {form: genre for genre, forms in _GENRE_FORMS.items() for form in forms}
_FORMS = "|".join(sorted(_GENRES, key=len, reverse=True))
_REQUEST = re.compile(
    rf"^(?:(?:хочу(?: посмотреть)?|посоветуй|подбери|порекомендуй|давай)\s+)?"
    r"(?:(?P<tone>(?:атмосферн|интересн|хорош|мрачн|напряж[её]нн|вес[её]л|"
    r"уютн|спокойн)\w*)\s+)?"
    rf"(?P<genre>{_FORMS})(?=$|[ ,]+(?:только без|без|до|не длиннее|максимум|"
    rf"с рейтингом|с оценкой|про)\b)"
)
_GENERIC_INTRO = re.compile(
    r"^(?:(?:хочу(?: посмотреть)?|посоветуй|подбери|порекомендуй|давай)\s+)?"
    r"(?:(?:фильм|кино|что[- ]нибудь)\b\s*)?"
)
_EXCLUSION = re.compile(
    rf"\bбез\s+(?P<genres>(?:{_FORMS})(?:\s*(?:,|\bи\b)\s*"
    rf"(?:{_FORMS}))*)\b"
)
_QUOTED = re.compile(r'«[^»]*»|"[^"]*"|“[^”]*”')


_RATING_FLOOR = re.compile(
    r"\b(?:(?:рейтинг\w*|оценк\w*)\s+"
    r"(?:от|не ниже|не меньше|не менее|(?:по)?выше|минимум)"
    r"|(?:снизим|снизь)\s+(?:минимальный\s+)?рейтинг\s+до)"
    r"\s*(?P<value>(?:10|[0-9])(?:[.,][0-9]+)?)(?![.,]?[0-9])\b"
)
_MINUTE_CAP = re.compile(
    r"\b(?:до|максимум|не дольше|не длиннее|не более|не больше)\s+"
    r"(?P<minutes>[1-9][0-9]{0,3})\s*мин(?:ут[а-я]*)?\b"
)
_HOUR_CAP = re.compile(
    r"\b(?:до|максимум|не дольше|не длиннее|не более|не больше)\s+"
    r"(?P<hours>[1-9][0-9]?)\s+час(?:а|ов)?\b"
    r"(?=$|\s*[,!.?;]|\s+(?:с рейтингом|с оценкой|без)\b)"
)
_LIMIT_CONNECTORS = re.compile(
    r"(?:[\s,]|\b(?:а|и|с|давай|можно|что-(?:нибудь|то)|покороче|пожалуйста|"
    r"лимит|длительность|увеличим|увеличь)\b)*"
)
_REPEAT = re.compile(r"(?:а )?ещ[её](?: что-нибудь)?(?: похожее)?")
_MOOD_REFINEMENT = re.compile(
    r"(?:а )?(?:(?:давай|есть|можно) )?(?:что-(?:то|нибудь) )?"
    r"(?:(?:по)?(?:новее|страшнее|веселее|мрачнее|светлее|легче)|"
    r"(?:менее|более|не такое) (?:мрачное|страшное|известное|вес[её]лое))"
)
_HOUR_AND_HALF = re.compile(r"\b(?:до|не (?:дольше|длиннее)) полутора часов\b")


_COLLOQUIAL_REQUEST = re.compile(
    r"^(?:(?:хочу(?:\s+посмотреть)?|посоветуй|порекомендуй|подбери|давай)\s+)?"
    r"(?:(?:что[- ](?:то|нибудь))\s+(?:из\s+)?)?"
    r"(?P<genre>ужастик\w*|страшилк\w*|боевик\w*|мультик\w*|комедийк\w*)$"
)
_COLLOQUIAL_GENRES: dict[str, TMDBGenre] = {
    "ужастик": "Horror",
    "страшилк": "Horror",
    "боевик": "Action",
    "мультик": "Animation",
    "комедийк": "Comedy",
}


def colloquial_genre(message: str) -> TMDBGenre | None:
    """Recognize a complete colloquial genre request."""
    match = _COLLOQUIAL_REQUEST.fullmatch(message)
    if match:
        return next(
            genre
            for stem, genre in _COLLOQUIAL_GENRES.items()
            if match["genre"].startswith(stem)
        )
    return None


def excluded_tmdb_genres(values: list[str]) -> list[TMDBGenre]:
    """Resolve exact catalog names and Russian genre labels saved in older turns."""
    names = {value.casefold().strip() for value in values}
    genres = {_GENRES[name] for name in names if name in _GENRES}
    return [g for g in get_args(TMDBGenre) if g in genres or g.casefold() in names]


def only_catalog_constraints(
    messages: str, intent: Intent, *, allow_general_taste: bool = False
) -> bool:
    """True only when catalog filters account for the entire conversation topic."""
    lines = [line.casefold().strip(" .!?,:;") for line in messages.splitlines()]
    genre = _REQUEST.match(lines[0]) if lines else None
    if not lines:
        return False
    if colloquial_genre(lines[0]) in intent.genres:
        lines[0] = ""
    elif genre and _GENRES[genre["genre"]] in intent.genres:
        if genre["tone"] and not (
            allow_general_taste
            and genre["tone"].startswith(("атмосферн", "интересн", "хорош"))
        ):
            return False
        lines[0] = lines[0][genre.end() :]
    elif (
        intent.max_runtime
        and (_MINUTE_CAP.search(lines[0]) or _HOUR_AND_HALF.search(lines[0]))
    ) or (intent.min_vote_average is not None and _RATING_FLOOR.search(lines[0])):
        lines[0] = _GENERIC_INTRO.sub("", lines[0], count=1)
    else:
        return False
    for line in lines:
        if _REPEAT.fullmatch(line):
            continue
        remainder = _EXCLUSION.sub("", line).replace("только ", "")
        hours = _HOUR_CAP.search(remainder)
        if hours and intent.max_runtime == int(hours["hours"]) * 60:
            remainder = _HOUR_CAP.sub("", remainder, count=1)
        for pattern in (_MINUTE_CAP, _RATING_FLOOR, _HOUR_AND_HALF):
            remainder = pattern.sub("", remainder)
        if not _LIMIT_CONNECTORS.fullmatch(remainder):
            return False
    return True


def _explicit_genres(intent: Intent, text: str) -> Intent:
    # Leave optional, negated and alternative requests to the full intent parser.
    if re.search(r"\b(?:не обязательно|можно и без|не хочу|или)\b", text):
        return intent
    requested = _REQUEST.match(text)
    excluded = [
        _GENRES[form]
        for match in _EXCLUSION.finditer(text)
        for form in re.split(r"\s*(?:,|\bи\b)\s*", match["genres"])
    ]
    if not requested and not excluded:
        return intent
    exclusions = list(dict.fromkeys([*intent.exclude, *excluded]))
    genres = (
        [_GENRES[requested["genre"]]]
        if requested
        else [genre for genre in intent.genres if genre not in excluded]
    )
    return intent.model_copy(
        update={"genres": genres, "exclude": exclusions, "clarification_needed": False}
    )


def apply_explicit_constraints(
    intent: Intent, message: str, previous: Intent | None
) -> Intent:
    """Keep numeric upper/lower bounds and exclusions when the model drops them."""
    text = _QUOTED.sub("…", message.casefold()).strip(" .!?,:;")
    intent = _explicit_genres(intent, text)
    # Leave conditional or alternative bounds to the semantic extraction.
    if re.search(r"\b(?:или|например|не обязательно|не хочу|вместо|не до)\b", text):
        return intent
    rating = _RATING_FLOOR.search(text)
    minutes = _MINUTE_CAP.search(text)
    hours = _HOUR_CAP.search(text)
    half = _HOUR_AND_HALF.search(text)
    remainder = text
    for constraint in (_RATING_FLOOR, _MINUTE_CAP, _HOUR_CAP, _HOUR_AND_HALF):
        remainder = constraint.sub("", remainder)
    limit_only = (rating or minutes or hours or half) and _LIMIT_CONNECTORS.fullmatch(
        remainder
    )
    if previous and (
        limit_only or _REPEAT.fullmatch(text) or _MOOD_REFINEMENT.fullmatch(text)
    ):
        # A change of mood, a repeat or a limit alone keeps the other hard filters.
        intent = intent.model_copy(
            update={
                "genres": previous.genres,
                "exclude": previous.exclude,
                "min_vote_average": previous.min_vote_average,
                "max_runtime": previous.max_runtime,
                "plot_query": intent.plot_query or previous.plot_query,
                "clarification_needed": False,
            }
        )
    if rating:
        floor = float(rating["value"].replace(",", "."))
        if floor <= 10:
            intent = intent.model_copy(
                update={"min_vote_average": floor, "clarification_needed": False}
            )
    if minutes:
        return intent.model_copy(
            update={
                "max_runtime": int(minutes["minutes"]),
                "clarification_needed": False,
            }
        )
    if hours:
        return intent.model_copy(
            update={
                "max_runtime": int(hours["hours"]) * 60,
                "clarification_needed": False,
            }
        )
    if half:
        return intent.model_copy(
            update={"max_runtime": 90, "clarification_needed": False}
        )
    return intent
