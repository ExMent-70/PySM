"""Ordered manual photo placements extracted from the published layout plan."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .roster import normalize_student_id


def virtual_name(value: str) -> str:
    """Normalize user input once and enforce the SESSION/location contract."""
    suffix = re.sub(r"^(?:virt_)+", "", value.strip(), flags=re.I).strip()
    if not suffix or suffix.endswith(".") or any(
        ord(char) < 32 or char in '<>:"/\\|?*' for char in suffix
    ):
        raise ValueError("Укажите допустимое название виртуального кластера после virt_.")
    return "virt_" + suffix


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Повтор ключа {key!r} в плане вёрстки.")
        result[key] = value
    return result


@dataclass
class VirtualLocations:
    """Keep empty columns and move order, including pending obsolete placements."""

    names: list[str] = field(default_factory=list)
    moves: dict[tuple[str, str], str] = field(default_factory=dict)

    @classmethod
    def read(cls, path: Path, list_id: str) -> VirtualLocations:
        """Only restore declared virtual columns, never old calculated assignments."""
        if not path.exists():
            return cls()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            return cls.from_payload(payload, list_id)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Не удалось открыть план {path}. Файл не изменён. {exc}") from exc

    @classmethod
    def from_payload(cls, payload, list_id: str) -> VirtualLocations:
        """Validate the published plan before recovering its personal placements."""
        if not isinstance(payload, dict) or payload.get("schema_version") != 2:
            raise ValueError("Ожидается план версии 2.")
        if payload.get("list_id") != list_id:
            raise ValueError("План относится к другому списку учеников.")
        names = payload.get("virtual_locations", [])
        entries = payload.get("assignments")
        if not isinstance(names, list) or not isinstance(entries, dict):
            raise ValueError("Неверная структура virtual_locations или assignments.")
        plan = cls()
        for name in names:
            if not isinstance(name, str) or virtual_name(name) != name:
                raise ValueError(f"Некорректный виртуальный кластер {name!r}.")
            plan.names.append(plan.check_name(name, ()))
        declared = {name.casefold(): name for name in names}
        real_locations = {}
        for student, locations in entries.items():
            if normalize_student_id(student, list_id) != student:
                raise ValueError(f"Лишние пробелы в student_id {student!r}.")
            if not isinstance(locations, dict) or not locations:
                raise ValueError(f"Некорректные назначения {student}.")
            seen = set()
            keys = set()
            for location, numbers in locations.items():
                key = location.casefold()
                if (not location.strip() or location.strip() != location or location.endswith(".")
                        or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in location)
                        or key in keys or not isinstance(numbers, list)
                        or not numbers or declared.get(key, location) != location):
                    raise ValueError(f"Некорректная локация {location!r} у {student}.")
                keys.add(key)
                for number in numbers:
                    if not isinstance(number, str) or not re.fullmatch(r"\d{6}", number) or number in seen:
                        raise ValueError(f"Недопустимый или повторный номер {number!r} у {student}.")
                    seen.add(number)
                    if key in declared:
                        plan.moves[student, number] = location
                    elif real_locations.setdefault(number, key) != key:
                        raise ValueError(f"Номер {number} имеет разные реальные локации.")
        return plan

    def check_name(self, value, real_names, *, replacing=None):
        name = virtual_name(value)
        if any(name.casefold() == real.casefold() for real in real_names):
            raise ValueError(f"Название {name} занято реальной локацией.")
        if any(name.casefold() == old.casefold() for old in self.names if old != replacing):
            raise ValueError(f"Кластер {name} уже существует.")
        return name

    def conflicts(self, real_names):
        real = {name.casefold() for name in real_names}
        return [name for name in self.names if name.casefold() in real]

    def next_name(self, real_names):
        used = {name.casefold() for name in (*self.names, *real_names)}
        index = 1
        while f"virt_spread_{index:02d}" in used:
            index += 1
        return f"virt_spread_{index:02d}"

    def move(self, student, number, target, real_names):
        """Move to a virtual column or return to the current real location."""
        if target is not None and target not in self.names:
            target = self.check_name(target, real_names)
            self.names.append(target)
        key = student, number
        if self.moves.get(key) != target:
            self.moves.pop(key, None)
            if target is not None:
                self.moves[key] = target

    def rename(self, old, value, real_names):
        name = self.check_name(value, real_names, replacing=old)
        self.names[self.names.index(old)] = name
        self.moves = {key: name if loc == old else loc for key, loc in self.moves.items()}
        return name

    def remove(self, name):
        self.names.remove(name)
        self.moves = {key: loc for key, loc in self.moves.items() if loc != name}

    def columns(self):
        """Compare order within a person's column, independent of JSON key order."""
        grouped = {}
        for (student, number), location in self.moves.items():
            grouped.setdefault((student, location), []).append(number)
        return grouped

    def __eq__(self, other):
        return (isinstance(other, VirtualLocations) and self.names == other.names
                and self.columns() == other.columns())

    def stale(self, assignments, progress=None):
        """Keep obsolete moves in the draft until the operator confirms removal."""
        """Identify moves that can no longer be applied, without discarding them."""
        available = {sid: set(numbers) for sid, numbers in assignments.items()}
        obsolete = []
        total = len(self.moves)
        for index, ((student, number), location) in enumerate(self.moves.items(), 1):
            if number not in available.get(student, ()):
                obsolete.append((student, number, location))
            if progress and (index == total or index % max(1, total // 100) == 0):
                progress(index, total)
        return tuple(obsolete)
