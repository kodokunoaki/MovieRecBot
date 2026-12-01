"""Editable blind-review workbook for Russian-language spreadsheet applications."""

import csv
from pathlib import Path
from textwrap import wrap
from typing import TextIO

from openpyxl import Workbook, load_workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

REVIEW = "Оценка"
AXES = ("подбор", "текст")
CATALOG_SEPARATOR = "\n\nДля проверки по каталогу\n"


def csv_rows(stream: TextIO) -> csv.DictReader:
    """Read the locale delimiter while preserving standard CSV quote escaping."""
    delimiter = csv.Sniffer().sniff(stream.readline(), delimiters=",;\t").delimiter
    stream.seek(0)
    return csv.DictReader(stream, delimiter=delimiter)


def _append(sheet: Worksheet, values: list[str], widths: tuple[int, ...]) -> None:
    """Wrap content and reserve enough height for the longest side of a pair."""
    sheet.append(values)
    lines = 1
    for cell, value, width in zip(sheet[sheet.max_row], values, widths, strict=True):
        cell.data_type = "s"
        cell.alignment = Alignment(vertical="top", wrap_text=True)
        length = sum(max(1, len(wrap(line, width - 5))) for line in value.splitlines())
        lines = max(lines, length)
    sheet.row_dimensions[sheet.max_row].height = min(409, 16 * lines + 8)


def _header(sheet: Worksheet, names: list[str], widths: tuple[int, ...]) -> None:
    _append(sheet, names, widths)
    for cell, width in zip(sheet[1], widths, strict=True):
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="24465A")
        sheet.column_dimensions[get_column_letter(cell.column)].width = width
    sheet.sheet_view.zoomScale = 80


def export_workbook(source: Path, target: Path) -> None:
    """Use the original CSV's IDs and A/B assignments when creating a workbook."""
    book = Workbook()
    review = book.active
    review.title = REVIEW
    catalog = book.create_sheet("Каталог")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv_rows(stream)
        axes = AXES if set(AXES).issubset(reader.fieldnames or []) else ("выбор",)
        widths = (8, *(12 for _ in axes), 34, 63, 63, 28)
        catalog_widths = (8, 84, 84)
        _header(
            review, ["id", *axes, "запросы по порядку", "A", "B", "заметка"], widths
        )
        if axes == AXES:
            review["B1"].comment = Comment(
                "Какой подбор лучше отвечает запросу? Для уточнения оцените уместность вопроса.",
                "MovieRec",
            )
            review["C1"].comment = Comment(
                "В каком ответе яснее и естественнее написан текст? Выбирайте независимо от подбора.",
                "MovieRec",
            )
        _header(catalog, ["id", "A", "B"], catalog_widths)
        review.freeze_panes = f"{get_column_letter(2 + len(axes))}2"
        catalog.freeze_panes = "B2"
        for row in reader:
            left, _, facts_a = row["A"].partition(CATALOG_SEPARATOR)
            right, _, facts_b = row["B"].partition(CATALOG_SEPARATOR)
            _append(
                review,
                [
                    row["id"],
                    *(row[axis] for axis in axes),
                    row["запросы по порядку"],
                    left,
                    right,
                    row["заметка"],
                ],
                widths,
            )
            for column in range(2, 2 + len(axes)):
                review.cell(review.max_row, column).fill = PatternFill(
                    "solid", fgColor="FFF2C6"
                )
            _append(catalog, [row["id"], facts_a, facts_b], catalog_widths)
    choices = DataValidation(
        type="list",
        formula1='"A,B,ничья"',
        allow_blank=True,
        showErrorMessage=True,
        error="Выберите A, B или ничью из списка.",
    )
    review.add_data_validation(choices)
    choices.add(f"B2:{get_column_letter(1 + len(axes))}{review.max_row}")
    with target.open("xb") as output:
        book.save(output)


def workbook_votes(
    path: Path, axes: tuple[str, ...] = ("выбор",)
) -> list[tuple[str, ...]]:
    """Read votes by their case IDs even after rows or columns have been moved."""
    book = load_workbook(path, read_only=True)
    try:
        if REVIEW not in book.sheetnames:
            raise ValueError(f"Expected worksheet {REVIEW}")
        rows = book[REVIEW].values
        header = next(rows, ())
        if not {"id", *axes}.issubset(header):
            raise ValueError(f"Expected ballot columns: id, {', '.join(axes)}")
        columns = [header.index(name) for name in ("id", *axes)]
        return [
            tuple(str(row[column] or "") for column in columns)
            for row in rows
            if any(value is not None for value in row)
        ]
    finally:
        book.close()
