"""Общий контракт подсказки ближайшего портретного эталона."""

import hashlib
import json
from math import isfinite
from pathlib import Path


CANDIDATE_KEY = "nearest_portrait_candidate"


def _valid_distance(value: object) -> bool:
    """Ноль — измерение; bool, отрицательные и нечисловые значения им не являются."""
    if type(value) not in (float, int) or value < 0:
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def current_portrait_candidate(face: dict, revision: str | None) -> dict | None:
    """Для рекомендации допустима только подсказка проверенной версии."""
    candidate = face.get(CANDIDATE_KEY)
    if (revision and isinstance(candidate, dict)
            and candidate.get("input_revision") == revision
            and type(candidate.get("cluster_label")) is int
            and isinstance(candidate.get("student_id"), str)
            and _valid_distance(candidate.get("distance"))):
        return candidate
    return None


def get_report_match_distance(face: dict, revision: str | None = None) -> float:
    """Последняя известная дистанция для error_matches.json, не для назначения."""
    current = current_portrait_candidate(face, revision)
    if current is not None:
        return round(float(current["distance"]), 4)

    # Снятие назначения удаляет match_distance, но сохраняет измерение.
    saved = face.get(CANDIDATE_KEY)
    historical = saved.get("distance") if isinstance(saved, dict) else None
    for distance in (face.get("match_distance"), historical):
        if _valid_distance(distance):
            return round(float(distance), 4)
    return -1.0


def is_group_photo(info: dict) -> bool:
    """Ручной тип приоритетен; для старых записей используется число лиц."""
    image_type = info.get("image_type")
    if image_type in ("portrait", "group"):
        return image_type == "group"
    return info.get("face_count") != 1


def reference_faces(records: dict):
    """Перебирает первые лица одиночных портретов, используемых как эталоны."""
    for filename, info in records.items():
        if not isinstance(info, dict) or is_group_photo(info) or info.get("face_count") != 1:
            continue
        faces = info.get("faces", [])
        yield filename, info, faces[0] if faces else None


def candidate_input_revision(working_dir: Path, reference_dir: Path, records: dict) -> str | None:
    """Помечает набор эталонов и хранилища векторов без загрузки матриц.

    Не учитывает геометрию лиц и ручные назначения в JSON. Замена файлов
    хранилища инвалидирует подсказки консервативно, даже при той же выборке.
    """
    try:
        working, reference = working_dir.resolve(), reference_dir.resolve()
        stores = {}
        for directory in dict.fromkeys((working, reference)):
            stamps = []
            for filename in ("faces_embeddings.npy", "faces_index.json"):
                stat = (directory / "_Embeddings" / filename).stat()
                stamps.append((stat.st_size, stat.st_mtime_ns))
            stores[str(directory)] = stamps
    except OSError:
        return None

    members = []
    for filename, info, face in reference_faces(records):
        if not isinstance(face, dict) or face.get("cluster_label") in (None, -1):
            continue
        slot = face.get("face_index")
        if slot is None and not info.get("removed_faces"):
            slot = 0  # Эквивалентная запись старого одиночного портрета.
        members.append((filename, face["cluster_label"], face.get("student_id"), slot))
    payload = [str(working), str(reference), stores, sorted(members)]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
