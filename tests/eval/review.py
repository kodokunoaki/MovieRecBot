"""Prepare an anonymous paired ballot and score a completed human review."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import median
from random import SystemRandom
from zipfile import BadZipFile

from tests.eval.capture import Result, cases, violations
from tests.eval.workbook import (
    AXES,
    CATALOG_SEPARATOR,
    csv_rows,
    export_workbook,
    workbook_votes,
)


def load_run(path: Path) -> list[Result]:
    """Reject incomplete or mismatched runs before pairing any responses."""
    rows = [
        Result.model_validate_json(line)
        for line in path.read_text("utf-8").splitlines()
    ]
    if [row.case for row in rows] != cases():
        raise ValueError(f"{path}: expected one result per case in fixture order")
    seen: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        if row.reply is None:
            row.errors = row.errors or ["missing reply"]
            continue
        previous = seen[row.case.session or row.case.id]
        row.errors = violations(row.case, row.reply, row.facts, previous)
        previous.update(card.tmdb_id for card in row.reply.movie_cards)
    return rows


def answer(row: Result) -> str:
    """Render what the viewer saw, followed by independent catalog evidence."""
    if row.reply is None:
        return "Ответ не получен."
    lines = ["Ответ", row.reply.reply_text]
    evidence = []
    for card in row.reply.movie_cards:
        lines.extend(
            filter(
                None, [f"{card.title} ({card.year})", card.catalog_line(), card.reason]
            )
        )
        movie = row.facts.get(card.tmdb_id)
        if movie:
            evidence.append(
                f"{movie.title} · {', '.join(movie.genres)} · "
                f"{movie.runtime_minutes} мин · {movie.vote_average}/10\n"
                f"{movie.overview}"
            )
    if evidence:
        return "\n".join(lines) + CATALOG_SEPARATOR + "\n".join(evidence)
    return "\n".join(lines)


def metrics(rows: list[Result]) -> dict[str, int | float | None]:
    """Describe card coverage and successful POST latency (excluding catalog reads)."""
    cards = [c for row in rows if row.reply for c in row.reply.movie_cards]
    missing = sum(not c.reason.strip() for c in cards)
    times = sorted(
        row.latency_ms for row in rows if row.reply and row.latency_ms is not None
    )
    return {
        "cards": len(cards),
        "missing_descriptions": missing,
        "missing_description_rate": missing / len(cards) if cards else None,
        "failed_cases": sum(bool(row.errors) for row in rows),
        "timed_replies": len(times),
        "median_ms": median(times) if times else None,
        "p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
    }


def prepare(baseline: Path, candidate: Path, directory: Path) -> None:
    """Randomize the A/B positions independently and save the key separately."""
    old, new = load_run(baseline), load_run(candidate)
    directory.mkdir(exist_ok=False)
    choices: dict[str, str] = {}
    histories: dict[str, list[str]] = defaultdict(list)
    random = SystemRandom()
    with (directory / "ballot.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "запросы по порядку", "A", "B", *AXES, "заметка"])
        for number, (before, after) in enumerate(zip(old, new, strict=True), 1):
            ident = str(number)
            case = before.case
            history = histories[case.session or case.id]
            history.append(case.message)
            choices[ident] = random.choice(["A", "B"])
            a, b = (after, before) if choices[ident] == "A" else (before, after)
            writer.writerow(
                [ident, "\n".join(history), answer(a), answer(b), "", "", ""]
            )
    key = {
        "candidate": choices,
        "axes": AXES,
        "failed_cases": sum(bool(row.errors) for row in new),
    }
    report = {"baseline": metrics(old), "candidate": metrics(new)}
    (directory / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "key.json").write_text(json.dumps(key), encoding="utf-8")
    export_workbook(directory / "ballot.csv", directory / "ballot.xlsx")


def _votes(path: Path, axes: tuple[str, ...]) -> list[tuple[str, ...]]:
    if path.suffix.lower() == ".xlsx":
        return workbook_votes(path, axes)
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv_rows(file)
        if not {"id", *axes}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected ballot columns: id, {', '.join(axes)}")
        return [tuple(row[k] or "" for k in ("id", *axes)) for row in reader]


def score(path: Path) -> bool:
    """Require all votes, then report both the preference and correctness gates."""
    if path.is_dir():
        path = path / (
            "ballot.xlsx" if (path / "ballot.xlsx").exists() else "ballot.csv"
        )
    key = json.loads((path.parent / "key.json").read_text("utf-8"))
    sides = key["candidate"]
    counted: set[str] = set()
    axes = tuple(key.get("axes", ["выбор"]))
    totals = {axis: Counter() for axis in axes}
    for ident, *votes in _votes(path, axes):
        if ident not in sides or ident in counted:
            raise ValueError(f"{ident}: expected one vote per axis and case")
        counted.add(ident)
        for axis, raw in zip(axes, votes, strict=True):
            vote = raw.strip().upper()
            if vote in {"НИЧЬЯ", "="}:
                outcome = "tie"
            elif vote in {"A", "B"}:
                outcome = "candidate" if vote == sides[ident] else "baseline"
            else:
                raise ValueError(f"{ident} ({axis}): expected one vote (A, B or ничья)")
            totals[axis][outcome] += 1
    if counted != set(sides):
        raise ValueError("Missing case IDs in ballot")
    margins = []
    for axis, tally in totals.items():
        print(
            f"{axis}: candidate {tally['candidate']}, baseline {tally['baseline']}, ties {tally['tie']}"
        )
        margins.append(tally["candidate"] - tally["baseline"])
    print(f"failed automatic cases {key['failed_cases']}")
    return key["failed_cases"] == 0 and min(margins) >= 0 and max(margins) > 0


def main() -> None:
    """Generate a new ballot or score one with all 30 human votes."""
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("baseline", type=Path)
    make.add_argument("candidate", type=Path)
    make.add_argument("directory", type=Path)
    commands.add_parser("score").add_argument("ballot", type=Path)
    args = cli.parse_args()
    try:
        if args.command == "prepare":
            prepare(args.baseline, args.candidate, args.directory)
        else:
            raise SystemExit(int(not score(args.ballot)))
    except (OSError, ValueError, csv.Error, BadZipFile) as exc:
        cli.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
