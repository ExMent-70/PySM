"""Non-blocking checks of imported numbers against face analysis."""
from __future__ import annotations

import json
import re
from pathlib import Path

from ..._common.assignment_core import extract_one_photo_number


class SelectionAnalysis:
    """Index all analyzed variants of each frame and their recognized people."""

    def __init__(self, path: Path):
        self.people: dict[str, set[str]] = {}
        self.portraits: dict[str, set[str]] = {}
        self.error = ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or any(not isinstance(item, dict) for item in data.values()):
                raise ValueError("ожидался объект с записями фотографий")
            for key, item in data.items():
                number = extract_one_photo_number(str(item.get("filename") or key))
                if number is None:
                    continue
                people = self.people.setdefault(number, set())
                faces = item.get("faces", [])
                if isinstance(faces, list):
                    record_people = {
                        str(face.get("student_id") or "").strip()
                        for face in faces
                        if isinstance(face, dict) and face.get("student_id")
                    }
                    people.update(record_people)
                    location = str(item.get("location_name") or "").strip().casefold()
                    if re.fullmatch(r"portrait(?:_\d+)?", location):
                        # Use this portrait record's people, not the union of
                        # other variants (which may include group photographs).
                        for student_id in record_people:
                            if student_id:
                                self.portraits.setdefault(student_id, set()).add(number)
        except (OSError, UnicodeError, ValueError) as exc:
            self.people.clear()
            self.portraits.clear()
            self.error = f"Проверка по info_faces.json недоступна: {exc}"

    def portrait_hint(self, student_id: str, numbers) -> str:
        """Suggest portrait bounds only when a known frame lacks this student."""
        if self.error or not any(
            number in self.people and student_id not in self.people[number]
            for number in numbers
        ):
            return ""
        portraits = self.portraits.get(student_id)
        if not portraits:
            return "Портретные фотографии ученика в info_faces.json не найдены."
        # Canonical numbers have six digits; lexical order keeps leading zeros.
        return f"Портретные фотографии ученика: с {min(portraits)} по {max(portraits)}."

    def warnings(self, student_id: str, numbers, student_name: str) -> list[str]:
        if self.error:
            return []
        result = []
        for number in numbers:
            if number not in self.people:
                result.append(f"{number}: номер отсутствует в info_faces.json.")
            elif student_id not in self.people[number]:
                result.append(f"{number}: ученик {student_name} не найден на фотографии.")
        return result
