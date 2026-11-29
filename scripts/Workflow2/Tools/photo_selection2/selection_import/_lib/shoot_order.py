"""Порядок съёмки для карточки ученика в текущей фотосессии."""

from __future__ import annotations


def resolve_shoot_order(roster, photo_session, context):
    """Возвращает номера для отображения и сообщение об ошибке контекста."""
    if context is None or not context.is_managed:
        return {student.student_id: student.raw_data.get("shoot_order") for student in roster.students}, ""

    name = str(photo_session or "").strip()
    if not name or "." in name:
        return {}, "Не удалось определить порядок съёмки: некорректное имя фотосессии."
    key = f"wf_student_ids_order.{name}_ids_order"
    missing = object()
    try:
        value = context.get_structured(key, default=missing)
        if value is missing:
            students = sorted(roster.students, key=lambda student: (student.surname.lower(), student.name.lower()))
            return {student.student_id: index for index, student in enumerate(students, 1)}, ""
        if not isinstance(value, list):
            raise ValueError("ожидается массив student_id")
        result = {}
        for index, raw in enumerate(value, 1):
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"некорректный student_id на позиции {index}")
            student_id = raw.strip().upper()
            if student_id not in roster.by_id:
                raise ValueError(f"неизвестный student_id {student_id}")
            if student_id in result:
                raise ValueError(f"повторяется student_id {student_id}")
            result[student_id] = index
        return result, ""
    except Exception as exc:
        return {}, f"Порядок съёмки недоступен ({key}): {exc}"
