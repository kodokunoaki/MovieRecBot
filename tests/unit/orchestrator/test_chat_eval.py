"""Offline checks for the Russian request fixture and its acceptance gates."""

import csv
import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from openpyxl import load_workbook
from qdrant_client import QdrantClient, models

from shared.app.schemas import ChatResponse, MovieCard
from tests.eval.capture import Case, Facts, Result, capture_one, cases, violations
from tests.eval.review import load_run, metrics, prepare, score
from tests.eval.workbook import CATALOG_SEPARATOR, export_workbook, workbook_votes


def test_control_set_has_30_distinct_requests_and_ordered_dialogues() -> None:
    suite = cases()
    assert len(suite) == len({case.id for case in suite}) == 30
    assert len({case.message for case in suite}) == 30
    assert all(any("а" <= c <= "я" for c in case.message.lower()) for case in suite)
    assert {case.expect for case in suite} == {"cards", "clarify", "relax"}
    for dialogue in {case.session for case in suite if case.session}:
        assert sum(case.session == dialogue for case in suite) >= 2


def test_auditor_checks_facts_independently_of_generated_prose() -> None:
    case = Case(
        id="example",
        message="Фантастика без ужасов до 90 минут от 8",
        genre="Science Fiction",
        exclude=["Horror"],
        minutes=90,
        rating=8,
    )
    card = MovieCard(
        tmdb_id=1, title="Film", year=2000, reason="Подходит по всем условиям."
    )
    reply = ChatResponse(reply_text="Вот фильм", movie_cards=[card])
    movie = Facts(
        title="Film",
        release_year=2000,
        genres=["Science Fiction"],
        runtime_minutes=90,
        vote_average=8,
        overview="A movie.",
    )
    assert violations(case, reply, {1: movie}, set()) == []
    wrong = movie.model_copy(
        update={
            "genres": ["Horror"],
            "runtime_minutes": 0,
            "vote_average": None,
            "release_year": 2001,
        }
    )
    assert set(violations(case, reply, {1: wrong}, {1})) == {
        "1: repeat",
        "1: catalog identity mismatch",
        "1: missing Science Fiction",
        "1: excluded Horror",
        "1: runtime 0",
        "1: rating None",
    }
    assert violations(case, reply, {}, set()) == ["1: absent from catalog"]
    reply.movie_cards.append(card)
    assert violations(case, reply, {1: movie}, set()) == ["1: repeat"]


def test_an_empty_generic_clarification_cannot_pass_every_case() -> None:
    reply = ChatResponse(
        reply_text="Что вы хотите посмотреть?", clarification_needed=True
    )
    for expected in ["cards", "relax"]:
        case = Case(id="empty", message="пример", expect=expected)
        assert violations(case, reply, {}, set())
    assert not violations(
        Case(id="vague", message="пример", expect="clarify"), reply, {}, set()
    )


@pytest.mark.parametrize(
    "valid,prefer_new,passes",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_blind_review_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    valid: bool,
    prefer_new: bool,
    passes: bool,
) -> None:
    case = Case(id="one", message="Посоветуй что-нибудь", expect="clarify")
    monkeypatch.setattr("tests.eval.review.cases", lambda: [case])
    old, new = tmp_path / "old", tmp_path / "new"

    def write_run(path: Path, version: str, asks: bool) -> None:
        row = Result(
            case=case,
            reply=ChatResponse(
                reply_text=f"{version}: какой жанр?", clarification_needed=asks
            ),
            facts={},
            errors=[],
        )
        path.write_text(row.model_dump_json() + "\n", encoding="utf-8")

    write_run(old, "первый вариант", True)
    new.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="fixture order"):
        load_run(new)
    write_run(new, "второй вариант", valid)
    out = tmp_path / "pair"
    prepare(old, new, out)
    key = json.loads((out / "key.json").read_text())
    ballot = out / "ballot.csv"
    with ballot.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    with pytest.raises(ValueError, match="expected one vote"):
        score(out)
    ballot.write_text("id;подбор;текст\n1;A;\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="expected one vote"):
        score(ballot)
    ballot.write_text("id;подбор;текст\n1;A;A\n1;B;B\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="expected one vote"):
        score(ballot)
    ballot.write_text("id;подбор;текст\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="Missing case IDs"):
        score(ballot)
    for row in rows:
        assert "второй вариант" in row[key["candidate"][row["id"]]]
        row["подбор"] = "ничья"
        row["текст"] = key["candidate"][row["id"]] if prefer_new else "ничья"
    with ballot.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    assert score(ballot) is passes
    workbook = out / "ballot.xlsx"
    book = load_workbook(workbook)
    book["Оценка"]["B2"] = rows[0]["подбор"]
    book["Оценка"]["C2"] = rows[0]["текст"]
    book.save(workbook)
    book.close()
    assert score(out) is passes


def test_excel_preserves_multiline_answers_catalog_quotes_and_vote(
    tmp_path: Path,
) -> None:
    ballot = tmp_path / "ballot.csv"
    entry = {
        "id": "1",
        "запросы по порядку": 'Хочу фильм "А, Б".\nА покороче?',
        "A": '=ответ, один\n"продолжение"' + CATALOG_SEPARATOR + 'Фильм "А", 90 мин',
        "B": "Что вы хотите посмотреть?",
        "выбор": "ничья",
        "заметка": "Оба варианта требуют уточнения",
    }
    with ballot.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(entry))
        writer.writeheader()
        writer.writerow(entry)
    workbook = tmp_path / "ballot.xlsx"
    export_workbook(ballot, workbook)
    book = load_workbook(workbook)
    sheet = book["Оценка"]
    assert sheet["C2"].value == entry["запросы по порядку"]
    assert sheet["D2"].data_type == "s"
    assert (
        sheet["D2"].value + CATALOG_SEPARATOR + book["Каталог"]["B2"].value
        == entry["A"]
    )
    assert sheet["E2"].value == entry["B"]
    assert sheet["F2"].value == entry["заметка"]
    assert "B2" in sheet.data_validations.dataValidation[0].sqref
    book.close()
    assert workbook_votes(workbook) == [("1", "ничья")]
    with pytest.raises(FileExistsError):
        export_workbook(ballot, workbook)


@pytest.mark.parametrize(
    "status,expected", [(500, "HTTP 500"), (200, "ValidationError")]
)
def test_capture_records_failed_turn_without_retrying(
    status: int, expected: str
) -> None:
    posts = []

    def handle(request: httpx.Request) -> httpx.Response:
        posts.append(json.loads(request.content))
        return httpx.Response(status, json={"invalid": "schema"})

    catalog = Mock(spec=QdrantClient)
    case = Case(id="one", message="Хочу фантастику")
    with httpx.Client(
        transport=httpx.MockTransport(handle), base_url="http://test"
    ) as client:
        row = capture_one(case, "isolated", set(), client, catalog)
    assert row.reply is None and row.errors == [expected]
    assert posts == [{"user_id": "isolated", "message": case.message}]
    catalog.retrieve.assert_not_called()


def test_capture_checks_real_response_ids_against_projected_catalog_facts() -> None:
    case = Case(id="short", message="Комедия до 90 минут", genre="Comedy", minutes=90)
    card = MovieCard(tmdb_id=42, title="Film", year=2000, reason="Короткий фильм.")
    reply = ChatResponse(reply_text="Попробуйте", movie_cards=[card])
    facts = Facts(
        title="Film",
        release_year=2000,
        genres=["Comedy"],
        runtime_minutes=100,
        vote_average=8,
        overview="An example.",
    )
    catalog = Mock(spec=QdrantClient)
    catalog.retrieve.return_value = [models.Record(id=42, payload=facts.model_dump())]

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=reply.model_dump())

    with httpx.Client(
        transport=httpx.MockTransport(handle), base_url="http://test"
    ) as client:
        row = capture_one(case, "isolated", set(), client, catalog)
    assert row.reply == reply and row.facts == {42: facts}
    assert set(row.errors) == {
        "42: runtime 100",
        "42: displayed rating differs from catalog",
        "42: displayed runtime differs from catalog",
    }
    catalog.retrieve.assert_called_once_with(
        "movies", ids=[42], with_payload=list(Facts.model_fields), with_vectors=False
    )


def test_metrics_compare_timed_captures_with_historical_runs() -> None:
    case = Case(id="timing", message="Комедия")
    reply = ChatResponse(
        reply_text="Вот фильмы",
        movie_cards=[
            MovieCard(tmdb_id=1, title="Film", year=2000),
            MovieCard(tmdb_id=2, title="Show", year=None, reason="Идёт спектакль."),
        ],
    )
    old = Result(case=case, reply=reply, errors=[], facts={})
    assert metrics([old]) == {
        "cards": 2,
        "missing_descriptions": 1,
        "missing_description_rate": 0.5,
        "failed_cases": 0,
        "timed_replies": 0,
        "median_ms": None,
        "p95_ms": None,
    }
    timed = [old.model_copy(update={"latency_ms": i}) for i in range(1, 21)]
    report = metrics(
        [
            *timed,
            old.model_copy(
                update={"reply": None, "latency_ms": 1000, "errors": ["HTTP 500"]}
            ),
        ]
    )
    assert (report["median_ms"], report["p95_ms"], report["timed_replies"]) == (
        10.5,
        19,
        20,
    )
    assert report["failed_cases"] == 1


def test_separate_votes_do_not_hide_a_relevance_regression(tmp_path: Path) -> None:
    (tmp_path / "key.json").write_text(
        json.dumps(
            {"candidate": {"1": "B"}, "failed_cases": 0, "axes": ["подбор", "текст"]}
        )
    )
    csv_path = tmp_path / "ballot.csv"
    csv_path.write_text("id;подбор;текст\n1;A;B\n", encoding="utf-8-sig")
    assert not score(csv_path)
    (tmp_path / "key.json").write_text('{"candidate":{"1":"B"},"failed_cases":0}')
    csv_path.write_text("id;выбор\n1;B\n", encoding="utf-8-sig")
    assert score(csv_path)
