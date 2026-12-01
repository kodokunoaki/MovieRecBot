"""Select one intact catalog sentence for a movie card."""

import re
from typing import Protocol


_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-ZА-ЯЁ0-9"«“])')
_ABBREVIATION = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr)|\b[A-Z])\.$")
_BOILERPLATE = re.compile(
    r"^(?:originally (?:titled|released)|(?:a |the )?(?:remake|sequel|adaptation) of|"
    r"(?:based on|directed by)\b|(?:this |the )?film (?:was released|is based)|"
    r"captures (?:a|the) (?:generational|cultural|historical) moment)",
    re.I,
)


class SynopsisTranslatorProtocol(Protocol):
    """Translate independent English catalog sentences in their original order."""

    def translate(self, sources: list[str]) -> list[str]:
        """Return one Russian translation for each source sentence."""


def catalog_sentence(overview: str, evidence: str = "") -> str:
    """Recover a complete cited sentence, or prefer a short premise near the start."""
    sentences: list[str] = []
    for part in _BOUNDARY.split(" ".join(overview.split())):
        if sentences and _ABBREVIATION.search(sentences[-1]):
            sentences[-1] += " " + part
        elif part:
            sentences.append(part)
    if not sentences:
        return ""
    if evidence:
        quote = " ".join(evidence.casefold().split()).strip(' ."“”')
        for sentence in sentences:
            if (
                quote
                and quote in sentence.casefold()
                and not _BOILERPLATE.match(sentence)
            ):
                return sentence

    def cost(item: tuple[int, str]) -> int:
        index, sentence = item
        size = len(sentence.split())
        return (
            index * 5
            + max(0, size - 26)
            + max(0, 5 - size) * 5
            + 36 * bool(_BOILERPLATE.match(sentence))
        )

    return min(enumerate(sentences[:4]), key=cost)[1]


def translation_source(sentence: str) -> str:
    """Disambiguate film vocabulary only where the English context warrants it."""
    if re.search(
        r"\b(?:land(?:ed)?|ships?|extraterrestrial|spacecraft)\b", sentence, re.I
    ):
        sentence = re.sub(
            r"\balien crafts?\b", "alien spacecraft", sentence, flags=re.I
        )
    if re.search(r"\b(?:theat(?:er|re)|troupe|backstage)\b", sentence, re.I):
        sentence = re.sub(
            r"\bdresser\b(?=,?\s+(?:is devoted|works|helps|cares|supports)\b)",
            "theatrical costumer",
            sentence,
            flags=re.I,
        )
    return re.sub(
        r"\bmeet(s?) (?:their|his|her) match when (?=attempting|trying)",
        r"face\1 a difficult challenge when ",
        sentence,
        flags=re.I,
    )
