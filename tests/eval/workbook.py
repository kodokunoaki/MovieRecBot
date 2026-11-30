"""Editable blind-review workbook for Russian-language spreadsheet applications."""

import csv
from pathlib import Path
from textwrap import wrap
from typing import TextIO

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.worksheet import Worksheet

REVIEW = "Оценка"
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
    widths = (8, 12, 34, 63, 63, 28)
    catalog_widths = (8, 84, 84)
    _header(review, ["id", "выбор", "запросы по порядку", "A", "B", "заметка"], widths)
    _header(catalog, ["id", "A", "B"], catalog_widths)
    review.freeze_panes = "C2"
    catalog.freeze_panes = "B2"
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv_rows(stream):
            left, _, facts_a = row["A"].partition(CATALOG_SEPARATOR)
            right, _, facts_b = row["B"].partition(CATALOG_SEPARATOR)
            _append(
                review,
                [
                    row["id"],
                    row["выбор"],
                    row["запросы по порядку"],
                    left,
                    right,
                    row["заметка"],
                ],
                widths,
            )
            review.cell(review.max_row, 2).fill = PatternFill("solid", fgColor="FFF2C6")
            _append(catalog, [row["id"], facts_a, facts_b], catalog_widths)
    choices = DataValidation(
        type="list",
        formula1='"A,B,ничья"',
        allow_blank=True,
        showErrorMessage=True,
        error="Выберите A, B или ничью из списка.",
    )
    review.add_data_validation(choices)
    choices.add(f"B2:B{review.max_row}")
    with target.open("xb") as output:
        book.save(output)


def workbook_votes(path: Path) -> list[tuple[str, str]]:
    """Read votes by their case IDs even after rows or columns have been moved."""
    book = load_workbook(path, read_only=True)
    try:
        if REVIEW not in book.sheetnames:
            raise ValueError(f"Expected worksheet {REVIEW}")
        rows = book[REVIEW].values
        header = next(rows, ())
        if not {"id", "выбор"}.issubset(header):
            raise ValueError("Expected ballot columns id and выбор")
        ident, vote = header.index("id"), header.index("выбор")
        return [
            (str(row[ident] or ""), str(row[vote] or ""))
            for row in rows
            if any(value is not None for value in row)
        ]
    finally:
        book.close()
