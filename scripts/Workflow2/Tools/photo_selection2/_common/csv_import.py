"""Flexible CSV reading and conversion to selection import entries."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .domain import ImportEntry
from .number_parser import extract_numbers
from .roster import StudentRoster


@dataclass(frozen=True)
class CsvTable:
    path: Path
    headers: tuple[str, ...]
    rows: tuple[dict[str, str], ...]
    encoding: str
    delimiter: str


def _read_text(path: Path) -> tuple[str, str]:
    """Read a CSV-like text file without letting a permissive codec hide its BOM."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding), encoding
        except UnicodeError:
            continue
    raise ValueError(f"Не удалось определить кодировку CSV: {path}")


def read_csv_table(path: Path, *, delimiter: str | None = None) -> CsvTable:
    """Read headers and rows, preserving separators inside quoted multiline cells."""
    text, encoding_used = _read_text(path)
    if delimiter is None:
        # Multiline fields can confuse Sniffer. The header alone is a second sample.
        sample = text[:8192]
        for candidate in (sample, sample.partition("\n")[0]):
            try:
                delimiter = csv.Sniffer().sniff(candidate, delimiters=";,\t").delimiter
                break
            except csv.Error:
                continue
        else:
            delimiter = ";"
    reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("CSV не содержит строку заголовков.")
    headers = tuple(str(header or "").strip() for header in reader.fieldnames)
    seen = set()
    for header in headers:
        if header and header in seen:
            raise ValueError(f"В CSV повторяется заголовок «{header}». Уточните названия столбцов.")
        seen.add(header)
    rows = tuple(
        {str(key or "").strip(): str(value or "").strip() for key, value in row.items()}
        for row in reader
    )
    return CsvTable(path, headers, rows, encoding_used, delimiter)


@dataclass(frozen=True)
class CsvIdentity:
    """The main column holds an ID, a whole name or the surname in split mode."""

    mode: str
    column: str
    name: str = ""
    patronymic: str = ""

    @property
    def columns(self) -> tuple[str, ...]:
        if self.mode == "parts":
            return (self.column, self.name) + ((self.patronymic,) if self.patronymic else ())
        return (self.column,)

    def match(self, row: dict[str, str], roster: StudentRoster) -> tuple[str, tuple[str, ...], str]:
        """Return the CSV label, matching IDs and a reason if no match is possible."""
        values = [row.get(column, "").strip() for column in self.columns]
        person = " ".join(filter(None, values))
        if self.mode == "parts":
            if not all(values[:2]):
                return person, (), "Не заполнена фамилия или имя"
            candidates = roster.candidates_by_parts(*values)
            if not candidates and len(values) == 3 and values[2] and roster.candidates_by_parts(*values[:2]):
                return person, (), "Отчество не совпадает со списком учеников"
            return person, candidates, "ФИО не найдено"
        if not person:
            return "", (), "Не заполнен столбец идентификации"
        student_id = person.upper()
        if self.mode == "id" or (self.mode == "auto" and student_id in roster.by_id):
            matches = (student_id,) if student_id in roster.by_id else ()
            return person, matches, "student_id не найден в списке учеников"
        return person, roster.name_candidates(person), "ФИО не найдено"


def suggest_columns(headers: Iterable[str]) -> tuple[dict[str, str], list[str]]:
    """Recognize explicit names before guessing, preserving the CSV photo order."""
    headers = list(headers)
    normalized = {
        re.sub(r"[\s._-]+", "", header.casefold()): header
        for header in headers if not header.startswith("@")
    }

    def find(*aliases):
        return next((normalized[key] for key in aliases if key in normalized), "")

    fields = {
        "id": find("studentid", "идентификаторученика", "idученика", "id"),
        "full": find("фио", "фиоученика", "фамилияимя", "фамилияимяотчество",
                     "имяфамилия", "ученик", "fullname", "studentname", "student"),
        "surname": find("фамилия", "фамилияученика", "surname", "lastname"),
        "name": find("имя", "имяученика", "firstname", "givenname", "name"),
        "patronymic": find("отчество", "отчествоученика", "patronymic", "middlename"),
    }
    if not fields["full"] and not fields["surname"]:
        fields["full"] = fields["name"] or next(
            (header for key, header in normalized.items() if "фио" in key), ""
        )
    numbers = [header for header in headers if header.startswith("@")]
    if not numbers:
        number_words = ("фото", "номер", "кадр", "photo", "image")
        numbers = [header for header in headers if header not in fields.values()
                   and any(word in header.casefold() for word in number_words)]
    return fields, numbers


def import_table(
    table: CsvTable,
    roster: StudentRoster,
    identity_column: CsvIdentity | str,
    number_columns: Iterable[str],
    *,
    min_digits: int,
    max_digits: int,
    pad_to_digits: int = 0,
) -> tuple[list[ImportEntry], list[dict[str, object]]]:
    """Resolve rows without changing the selection. A string keeps legacy ID/name lookup."""
    identity = CsvIdentity("auto", identity_column) if isinstance(identity_column, str) else identity_column
    if identity.mode not in {"id", "full", "parts", "auto"}:
        raise ValueError("Выберите способ идентификации ученика.")
    number_columns = tuple(number_columns)
    if any(not column or column not in table.headers for column in identity.columns):
        raise ValueError("Выберите обязательные столбцы для идентификации ученика.")
    if len(set(identity.columns)) != len(identity.columns):
        raise ValueError("Для фамилии, имени и отчества нужны разные столбцы.")
    if not number_columns or not set(number_columns).issubset(table.headers):
        raise ValueError("Выберите хотя бы один столбец с номерами фотографий.")
    if set(number_columns).intersection(identity.columns):
        raise ValueError("Столбцы идентификации нельзя использовать для номеров фотографий.")
    entries: list[ImportEntry] = []
    unresolved: list[dict[str, object]] = []
    for row_number, row in enumerate(table.rows, start=2):
        if not any(row.values()):
            continue
        source_person, candidates, reason = identity.match(row, roster)
        numbers = extract_numbers(
            (row.get(column, "") for column in number_columns),
            min_digits=min_digits,
            max_digits=max_digits,
            pad_to_digits=pad_to_digits,
        )
        if len(candidates) != 1:
            unresolved.append({
                "source_person": source_person,
                "selected_numbers": numbers,
                "reason": "ФИО неоднозначно" if candidates else reason,
                "candidates": list(candidates),
                "row": row_number,
            })
            continue
        entries.append(ImportEntry(candidates[0], tuple(numbers), source_person, True))
    return entries, unresolved


def import_personal_file(
    path: Path,
    roster: StudentRoster,
    *,
    min_digits: int,
    max_digits: int,
    pad_to_digits: int = 0,
) -> ImportEntry | None:
    student_id = roster.resolve_name(path.stem)
    if student_id is None:
        return None
    numbers = read_personal_numbers(
        path,
        min_digits=min_digits,
        max_digits=max_digits,
        pad_to_digits=pad_to_digits,
    )
    return ImportEntry(student_id, tuple(numbers), path.stem, True)


def read_personal_numbers(
    path: Path,
    *,
    min_digits: int,
    max_digits: int,
    pad_to_digits: int = 0,
) -> list[str]:
    text, _encoding = _read_text(path)
    return extract_numbers(
        text.splitlines(),
        min_digits=min_digits,
        max_digits=max_digits,
        pad_to_digits=pad_to_digits,
    )
