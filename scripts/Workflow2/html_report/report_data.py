"""Проверка JSON-контракта и подготовка данных HTML-отчёта."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from student_roster import StudentRoster, normalize_student_id


def load_required_json(path: Path) -> dict[str, Any]:
    """Строго загружает обязательный JSON-объект."""

    if not path.is_file():
        raise FileNotFoundError(f"Обязательный файл не найден: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Не удалось прочитать JSON {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Корень {path.name} должен быть JSON-объектом.")
    return data


def normalize_cluster_label(value: Any, field_name: str) -> int:
    if value is None:
        return -1
    if isinstance(value, bool):
        raise ValueError(f"{field_name} содержит неверное значение {value!r}.")
    try:
        label = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} содержит неверное значение {value!r}.") from exc
    if str(value).strip() != str(label):
        raise ValueError(f"{field_name} содержит неверное значение {value!r}.")
    return label


def _get_faces(filename: str, photo: Any) -> list[dict[str, Any]]:
    if not isinstance(photo, dict):
        raise ValueError(f"{filename}: запись фотографии должна быть объектом.")
    faces = photo.get("faces", [])
    if not isinstance(faces, list):
        raise ValueError(f"{filename}: поле faces должно быть массивом.")
    for index, face in enumerate(faces):
        if not isinstance(face, dict):
            raise ValueError(f"{filename}: faces[{index}] должен быть объектом.")
    return faces


def is_portrait(photo: dict[str, Any]) -> bool:
    """Явный тип снимка имеет приоритет над количеством обнаруженных лиц."""

    image_type = photo.get("image_type")
    if image_type is None:
        return photo.get("face_count") == 1
    if image_type not in ("portrait", "group"):
        raise ValueError(f"Некорректный image_type: {image_type!r}.")
    return image_type == "portrait"


def _assigned_labels(records: dict[str, Any]) -> set[int]:
    """Номера кластеров, на которые ссылаются лица текущих групповых снимков."""
    labels = set()
    for filename, photo in records.items():
        faces = _get_faces(filename, photo)
        if is_portrait(photo):
            continue
        for face in faces:
            label = normalize_cluster_label(
                face.get("matched_portrait_cluster_label"), "matched_portrait_cluster_label"
            )
            if label >= 0:
                labels.add(label)
    return labels


def prepare_portrait_clusters(
    records: dict[str, Any],
    roster: StudentRoster,
    face_info_factory: Callable[[str, dict[str, Any]], dict[str, Any]],
    *,
    reference_clusters: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Собирает эталоны или дополняет их портретами для местных назначений."""

    assigned = _assigned_labels(records) if reference_clusters is not None else None
    references = reference_clusters or {}
    clusters: dict[str, dict[str, Any]] = {}
    labels_by_student = {
        cluster["student_id"]: cluster["cluster_label"]
        for cluster in references.values() if cluster["student_id"]
    }

    for filename, photo in records.items():
        faces = _get_faces(filename, photo)
        if not is_portrait(photo):
            continue
        if len(faces) != 1:
            raise ValueError(
                f"{filename}: для портретной фотографии ожидалось ровно одно лицо."
            )
        face = faces[0]
        label = normalize_cluster_label(face.get("cluster_label"), "cluster_label")
        key = str(label)

        if assigned is not None:
            # Не добавляем местный шум и портреты без назначений, но проверяем
            # совпадающие номера даже для пока не использованных эталонов.
            if label < 0 or (label not in assigned and key not in references):
                continue
        if label < 0:
            cluster = clusters.setdefault(key, {
                "cluster_label": label,
                "student_id": None,
                "display_name": "Шум (Ref)",
                "files": [],
            })
        else:
            try:
                student_id = normalize_student_id(face.get("student_id"), roster.list_id)
                display_name = roster.name_for(student_id)
            except ValueError as exc:
                raise ValueError(
                    f"{filename}: портретный кластер {label}: {exc} "
                    "Завершите идентификацию в cluster_editor."
                ) from exc

            reference = references.get(key)
            if reference is not None:
                if reference["student_id"] != student_id:
                    raise ValueError(
                        f"{filename}: портретный кластер {label} в эталонной съёмке "
                        f"принадлежит {reference['student_id']}, в текущей — {student_id}."
                    )
                continue

            previous_label = labels_by_student.setdefault(student_id, label)
            if previous_label != label:
                raise ValueError(
                    f"student_id {student_id} назначен портретным кластерам "
                    f"{previous_label} и {label}."
                )
            cluster = clusters.setdefault(key, {
                "cluster_label": label,
                "student_id": student_id,
                "display_name": display_name,
                "files": [],
            })
            if cluster["student_id"] != student_id:
                raise ValueError(
                    f"Портретный кластер {label} содержит student_id "
                    f"{cluster['student_id']} и {student_id}."
                )
        cluster["files"].append(face_info_factory(filename, face))

    for cluster in clusters.values():
        cluster["files"].sort(key=lambda item: item["filename"])
    clusters.update(references)
    return dict(sorted(clusters.items(), key=lambda item: int(item[0]))), set(labels_by_student)


def prepare_matches(
    target_data: dict[str, Any],
    portrait_clusters: dict[str, dict[str, Any]],
    roster: StudentRoster,
    path_factory: Callable[[str], str],
) -> dict[str, dict[str, Any]]:
    """Собирает карточки по назначениям лиц только из текущей съёмки."""
    faces_by_photo = _index_target_faces(target_data, portrait_clusters)
    labels_by_student = {
        cluster["student_id"]: cluster["cluster_label"]
        for cluster in portrait_clusters.values() if cluster["student_id"]
    }
    prepared = {}
    for label, photos in sorted(faces_by_photo.items()):
        portrait = portrait_clusters.get(str(label))
        student_id = portrait["student_id"] if portrait else None
        group_photos = []
        for filename, faces in photos.items():
            for face in faces:
                try:
                    assigned_id = normalize_student_id(face.get("student_id"), roster.list_id)
                    if student_id is None:
                        # У ручного кластера нет портрета: ID берём у первого лица.
                        student_id = assigned_id
                except ValueError as exc:
                    raise ValueError(f"{filename}, кластер {label}: {exc}") from exc
                if assigned_id != student_id:
                    raise ValueError(
                        f"{filename}: student_id лица {assigned_id} не совпадает "
                        f"с {student_id} кластера {label}."
                    )
            group_photos.append(_group_photo(filename, faces, path_factory(filename)))

        previous_label = labels_by_student.setdefault(student_id, label)
        if previous_label != label:
            raise ValueError(
                f"student_id {student_id} назначен кластерам "
                f"{previous_label} и {label}."
            )
        prepared[str(label)] = {
            "cluster_label": label,
            "student_id": student_id,
            "display_name": roster.name_for(student_id),
            "group_photos": group_photos,
            "manual_cluster": portrait is None,
        }
    return prepared


def _index_target_faces(
    target_data: dict[str, Any],
    portrait_clusters: dict[str, dict[str, Any]],
) -> dict[int, dict[str, list[dict[str, Any]]]]:
    """Индексирует назначения текущей съёмки, не создавая фиктивных портретов."""

    indexed: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for filename, photo in target_data.items():
        faces = _get_faces(filename, photo)
        if is_portrait(photo):
            continue
        for index, face in enumerate(faces):
            label = normalize_cluster_label(
                face.get("matched_portrait_cluster_label"), "matched_portrait_cluster_label"
            )
            manual = face.get("manual_person_cluster") is True
            if label < 0:
                if manual:
                    raise ValueError(f"{filename}, лицо {index}: ручной кластер без номера.")
                continue
            has_portrait = str(label) in portrait_clusters
            if manual and has_portrait:
                raise ValueError(
                    f"{filename}, лицо {index}: номер ручного кластера {label} "
                    "уже занят эталонным портретным кластером."
                )
            if not has_portrait and not manual:
                raise ValueError(
                    f"{filename}, лицо {index}: у кластера {label} нет эталонного "
                    "портрета и признака manual_person_cluster."
                )
            indexed.setdefault(label, {}).setdefault(filename, []).append(face)
    return indexed


def _group_photo(filename: str, faces: list[dict[str, Any]], rel_path: str) -> dict[str, Any]:
    """Одна запись на снимок и кластер. Измеренный ноль не означает ручное назначение."""
    distances = [face["match_distance"] for face in faces if face.get("match_distance") is not None]
    if distances:
        minimum = min(distances)
        text = f"Мин. расстояние: {minimum:.4f}"
        if len(distances) < len(faces):
            text += " · Есть ручные назначения"
    else:
        minimum = 0.0
        text = "Назначено кластеру вручную"
    return {
        "filename": filename,
        "rel_path": rel_path,
        "num_faces": len(faces),
        "min_distance": round(minimum, 4),
        "confidence": round(minimum, 4),
        "assignment_text": text,
    }
