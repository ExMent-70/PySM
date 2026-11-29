"""Планирование и применение объединения фотосъёмок.

Исходные файлы не перемещаются до подтверждения результата. Служебный каталог
операции содержит журнал и резервные копии для восстановления после сбоя.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from html import escape
from pathlib import Path

import numpy as np
from pysm_lib.pysm_progress_reporter import tqdm


class MergeError(Exception):
    """Данные невозможно безопасно объединить."""


@contextmanager
def _byte_progress(total: int, desc: str):
    """Передаёт прогресс в МиБ, чтобы большие объёмы помещались в QProgressBar."""
    unit = 1024 * 1024
    total_mib = (total + unit - 1) // unit
    with tqdm(total=total_mib, desc=desc, unit="МиБ") as bar:
        class ByteProgress:
            processed = 0
            shown = 0

            def update(self, amount):
                self.processed += amount
                current = min(total_mib, self.processed // unit)
                if self.processed >= total:
                    current = total_mib
                if current > self.shown:
                    bar.update(current - self.shown)
                    self.shown = current

            def set_description(self, text):
                bar.set_description(text)

        yield ByteProgress()


@contextmanager
def _compact_thumbnail_deletion_log(operations, source_root: Path):
    """Скрывает сообщения о вложенных папках миниатюр, сохраняя ошибки и итог."""
    original_context = operations.pysm_context
    prefix = "Папка удалена: " + escape(str(source_root / ".thumbnails")) + escape(os.sep)

    class ContextProxy:
        def __getattr__(self, name):
            return getattr(original_context, name)

        def log_html(self, html_content, *args, **kwargs):
            if prefix not in html_content:
                return original_context.log_html(html_content, *args, **kwargs)

    operations.pysm_context = ContextProxy()
    try:
        yield
    finally:
        operations.pysm_context = original_context


def _json(path: Path, default):
    if not path.exists():
        return copy.deepcopy(default)
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _digest(path: Path, progress=None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
            if progress is not None:
                progress.update(len(block))
    return digest.hexdigest()


def _copy(src: Path, dest: Path, progress=None) -> None:
    with src.open("rb") as source, dest.open("wb") as target:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            target.write(block)
            if progress is not None:
                progress.update(len(block))
    shutil.copystat(src, dest)


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())


def _walk(root: Path) -> list[Path]:
    if not root.exists():
        return []
    if root.is_symlink() or not root.is_dir():
        raise MergeError(f"Недопустимая папка: {root}")
    result = []
    def raise_error(error):
        raise error
    for folder, dirs, files in os.walk(root, followlinks=False, onerror=raise_error):
        for name in dirs + files:
            path = Path(folder) / name
            attrs = path.lstat().st_file_attributes if os.name == "nt" else 0
            if path.is_symlink() or attrs & 0x400:
                raise MergeError(f"Ссылки и точки повторной обработки не поддерживаются: {path}")
        result.extend(Path(folder) / name for name in files)
    return sorted(result)


def _reject_link(path: Path) -> None:
    if path.exists() and (path.is_symlink() or getattr(path.lstat(), "st_file_attributes", 0) & 0x400):
        raise MergeError(f"Ссылка или точка повторной обработки не поддерживается: {path}")


def _merge_dicts(left: dict, right: dict, name: str) -> dict:
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise MergeError(f"Ожидался JSON-объект: {name}")
    occupied = {str(key).casefold() for key in left}
    if len(occupied) != len(left) or len({str(key).casefold() for key in right}) != len(right):
        raise MergeError(f"Ключи различаются только регистром в {name}")
    duplicate = [key for key in right if str(key).casefold() in occupied]
    if duplicate:
        raise MergeError(f"Повторяющиеся записи {name}: {duplicate[:5]}")
    return {**left, **right}


def _records(path: Path) -> dict:
    """Читает и проверяет основные записи анализа одной съёмки."""
    data = _json(path, {})
    if not isinstance(data, dict):
        raise MergeError(f"Некорректный формат: {path}")
    for name, record in data.items():
        if not isinstance(record, dict) or record.get("filename", name) != name:
            raise MergeError(f"Некорректная запись кадра {name} в {path}")
        for key in ("faces", "removed_faces"):
            if not isinstance(record.get(key, []), list) or any(not isinstance(x, dict) for x in record.get(key, [])):
                raise MergeError(f"Некорректный список {key}: {name}")
    return data


def _cluster_id(value, field: str):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise MergeError(f"Некорректный {field}: {value!r}")
    return value


def _faces(records):
    for record in records.values():
        yield from record.get("faces", [])
        yield from record.get("removed_faces", [])


def _portrait_students(records: dict) -> tuple[dict, dict]:
    """Строит взаимно однозначное соответствие портретных кластеров ученикам."""
    by_cluster, by_student = {}, {}
    for name, record in records.items():
        faces = record.get("faces", [])
        if len(faces) != 1 or record.get("face_count", len(faces)) != 1:
            continue
        face = faces[0]
        label = _cluster_id(face.get("cluster_label"), "cluster_label")
        student = face.get("student_id")
        if label is None or label < 0 or not student:
            continue
        if not isinstance(student, str):
            raise MergeError(f"Некорректный student_id: {name}")
        student = student.strip().upper()
        if label in by_cluster and by_cluster[label] != student:
            raise MergeError(f"В кластере {label} разные ученики")
        if student in by_student and by_student[student] != label:
            raise MergeError(f"Ученик {student} назначен нескольким кластерам")
        by_cluster[label], by_student[student] = student, label
    return by_cluster, by_student


def _add_matched_students(records: dict, by_cluster: dict, by_student: dict) -> set[int]:
    """Учитывает ссылки на портреты, в том числе из внешней съёмки."""
    referenced = set()
    for face in _faces(records):
        label = _cluster_id(face.get("matched_portrait_cluster_label"), "matched_portrait_cluster_label")
        if label is None or label < 0:
            continue
        student = face.get("student_id")
        if not isinstance(student, str) or not student.strip():
            raise MergeError(f"Для сопоставленного кластера {label} не указан student_id")
        student = student.strip().upper()
        if label in by_cluster and by_cluster[label] != student:
            raise MergeError(f"Кластеру {label} соответствуют разные ученики")
        if student in by_student and by_student[student] != label:
            raise MergeError(f"Ученик {student} связан с несколькими кластерами")
        by_cluster[label], by_student[student] = student, label
        referenced.add(label)
    return referenced


def merge_records(base: dict, incoming: dict, base_matches: dict | None = None) -> tuple[dict, list[str]]:
    """Сохраняет ручные метки, сопоставляя портреты и именованные локации."""
    result = _merge_dicts(base, copy.deepcopy(incoming), "info_faces.json")
    incoming = {key: result[key] for key in incoming}
    bclusters, bstudents = _portrait_students(base)
    sclusters, sstudents = _portrait_students(incoming)
    local_source_labels = set(sclusters)
    _add_matched_students(base, bclusters, bstudents)
    if base_matches is not None:
        if not isinstance(base_matches, dict):
            raise MergeError("Некорректный matches_portrait_to_group.json")
        for label, profile in base_matches.items():
            if not str(label).isdigit() or not isinstance(profile, dict) or not isinstance(profile.get("student_id"), str) or not profile["student_id"].strip():
                raise MergeError(f"Некорректный портретный кластер в отчёте: {label}")
            label, student = int(label), profile["student_id"].strip().upper()
            if (label in bclusters and bclusters[label] != student) or (student in bstudents and bstudents[student] != label):
                raise MergeError(f"Кластер {label} и student_id {student} расходятся с отчётом")
            bclusters[label], bstudents[student] = student, label
    external_source = _add_matched_students(incoming, sclusters, sstudents) - local_source_labels
    used = set()
    used.update(bclusters)
    for face in _faces(base):
        for key in ("cluster_label", "matched_portrait_cluster_label", "temp_cluster_label"):
            label = _cluster_id(face.get(key), key)
            if label is not None and label >= 0:
                used.add(label)
    source_labels = set()
    for face in _faces(incoming):
        for key in ("cluster_label", "matched_portrait_cluster_label", "temp_cluster_label"):
            label = _cluster_id(face.get(key), key)
            if label is not None and label >= 0:
                source_labels.add(label)
    def fresh():
        value = max(used, default=-1) + 1
        used.add(value)
        return value
    portrait_map = {}
    for label in sorted(source_labels, key=lambda value: (value not in external_source, value)):
        student = sclusters.get(label)
        if student in bstudents:
            portrait_map[label] = bstudents[student]
        elif label in external_source:
            if label in used:
                raise MergeError(f"Внешний портретный кластер {label} конфликтует с базовой съёмкой")
            portrait_map[label] = label
            used.add(label)
        else:
            portrait_map[label] = fresh()
    temp_map = {label: fresh() for label in sorted(source_labels)}
    for face in _faces(incoming):
        for key in ("cluster_label", "matched_portrait_cluster_label", "temp_cluster_label"):
            label = _cluster_id(face.get(key), key)
            if label is not None and label >= 0:
                face[key] = (temp_map if key == "temp_cluster_label" else portrait_map)[label]
        label = face.get("matched_portrait_cluster_label")
        if label is not None and label >= 0:
            expected = {**{v: k for k, v in bstudents.items()}, **{portrait_map[k]: v for k, v in sclusters.items()}}.get(label)
            if not expected or str(face.get("student_id") or "").strip().upper() != expected:
                raise MergeError("Не удалось согласовать matched_portrait_cluster_label и student_id")
    location_names, location_ids = {}, set()
    for record in base.values():
        label = _cluster_id(record.get("location_cluster"), "location_cluster")
        name = record.get("location_name")
        if name is not None and not isinstance(name, str):
            raise MergeError("Некорректное имя локации")
        if label is not None and label >= 0:
            location_ids.add(label)
            if name:
                if name in location_names and location_names[name] != label:
                    raise MergeError(f"Имя локации {name!r} имеет несколько кластеров")
                location_names[name] = label
    source_locations = {}
    for record in incoming.values():
        label = _cluster_id(record.get("location_cluster"), "location_cluster")
        name = record.get("location_name")
        if name is not None and not isinstance(name, str):
            raise MergeError("Некорректное имя локации")
        if label is not None and label >= 0:
            if label in source_locations and source_locations[label] != name:
                raise MergeError(f"У локации {label} несколько имён")
            source_locations[label] = name
    location_map, notes = {}, []
    for label, name in sorted(source_locations.items()):
        if name and name in location_names:
            target = location_names[name]
            notes.append(f"Локация {name!r}: {label} → {target}")
        else:
            target = max(location_ids, default=-1) + 1
            location_ids.add(target)
            if name:
                location_names[name] = target
        location_map[label] = target
    for record in incoming.values():
        label = record.get("location_cluster")
        if label is not None and label >= 0:
            record["location_cluster"] = location_map[label]
    return result, notes


def _embedding_pair(root: Path, kind: str):
    """Загружает и проверяет совместную пару матрицы и индекса эмбеддингов."""
    if kind.startswith("location_"):
        mode = kind.removeprefix("location_")
        array_path = root / "_Embeddings" / f"location_embeddings_{mode}.npy"
        index_path = root / "_Embeddings" / f"location_index_{mode}.json"
    else:
        array_path = root / "_Embeddings" / f"{kind}_embeddings.npy"
        index_path = root / "_Embeddings" / f"{kind}_index.json"
    if array_path.exists() != index_path.exists():
        raise MergeError(f"Не найдена пара массива и индекса: {kind} в {root}")
    if not array_path.exists():
        return None, {}
    array = np.load(array_path, allow_pickle=False)
    index = _json(index_path, {})
    if array.ndim < 2 or not isinstance(index, dict):
        raise MergeError(f"Некорректный массив или индекс: {kind} в {root}")
    for key, value in index.items():
        values = value if kind == "faces" else [value]
        if not isinstance(values, list) or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or i >= len(array) for i in values):
            raise MergeError(f"Некорректный индекс {kind}: {key}")
    return array, index


def merge_embeddings(base: Path, source: Path, kind: str):
    """Объединяет матрицы и сдвигает глобальные индексы добавляемой съёмки."""
    left, li = _embedding_pair(base, kind)
    right, ri = _embedding_pair(source, kind)
    if left is None and right is None:
        return None
    if left is not None and right is not None and (left.shape[1:] != right.shape[1:] or left.dtype != right.dtype):
        raise MergeError(f"Несовместимые массивы {kind}")
    offset = len(left) if left is not None else 0
    adjusted = {k: ([i + offset for i in v] if kind == "faces" else v + offset) for k, v in ri.items()}
    index = _merge_dicts(li, adjusted, f"{kind}_index.json")
    matrix = np.concatenate((left, right), axis=0) if left is not None and right is not None else (left if right is None else right)
    return matrix, index


def _build_matching_reports(records: dict, base_matches: dict, source_matches: dict, errors: dict) -> tuple[dict, dict]:
    """Пересобирает отчёты из объединённых назначений, сохраняя пустые эталоны."""
    if not all(isinstance(value, dict) for value in (base_matches, source_matches, errors)):
        raise MergeError("Некорректный формат отчётов сопоставления")
    labels: dict[int, str] = {}
    students: dict[str, int] = {}
    templates: dict[int, dict] = {}

    def register(label, student):
        label = _cluster_id(label, "matched_portrait_cluster_label")
        if label is None or label < 0 or not isinstance(student, str) or not student.strip():
            raise MergeError("Отчёт сопоставления содержит некорректный кластер или student_id")
        student = student.strip().upper()
        if (label in labels and labels[label] != student) or (student in students and students[student] != label):
            raise MergeError(f"Несогласованные кластеры и student_id в отчёте: {label}, {student}")
        labels[label], students[student] = student, label
        return label

    for key, value in base_matches.items():
        if not isinstance(value, dict) or not str(key).isdigit() or not isinstance(value.get("group_photos", []), list):
            raise MergeError(f"Некорректная запись matches_portrait_to_group.json: {key}")
        label = register(int(key), value.get("student_id"))
        templates[label] = value
    for record in records.values():
        faces = record.get("faces", [])
        for face in faces:
            match = _cluster_id(face.get("matched_portrait_cluster_label"), "matched_portrait_cluster_label")
            if match is not None and match < 0:
                raise MergeError("Отрицательная метка сопоставления не поддерживается")
            if match is not None:
                register(match, face.get("student_id"))
        if len(faces) == 1:
            label, student = faces[0].get("cluster_label"), faces[0].get("student_id")
            if label is not None and label >= 0 and student:
                register(label, student)
    for key, value in source_matches.items():
        if not isinstance(value, dict) or not str(key).isdigit() or not isinstance(value.get("group_photos", []), list):
            raise MergeError(f"Некорректная запись matches_portrait_to_group.json: {key}")
        student = value.get("student_id")
        if not isinstance(student, str) or not student.strip():
            raise MergeError(f"В отчёте кластера {key} отсутствует student_id")
        student = student.strip().upper()
        label = students.get(student)
        if label is None:
            label = register(max(labels, default=-1) + 1, student)
        templates.setdefault(label, value)

    matches = {}
    for label, student in sorted(labels.items()):
        row = copy.deepcopy(templates.get(label, {}))
        row.update(student_id=student, group_photos=[])
        matches[str(label)] = row
    unmatched_files = []
    for name, record in records.items():
        faces = record.get("faces", [])
        if len(faces) == 1 and faces[0].get("cluster_label") is not None:
            continue
        groups: dict[int, list[float]] = {}
        unmatched = []
        for index, face in enumerate(faces):
            label = face.get("matched_portrait_cluster_label")
            distance = face.get("match_distance")
            if label is None:
                unmatched.append({"face_index": index, "nearest_match_distance": round(float(distance if distance is not None else 1.0), 4)})
            elif label >= 0:
                groups.setdefault(label, []).append(float(distance if distance is not None else 0.0))
        for label, distances in groups.items():
            matches[str(label)]["group_photos"].append({"filename": name, "min_distance": round(min(distances), 4), "num_faces": len(distances)})
        if unmatched:
            unmatched_files.append({"filename": name, "unmatched_count": len(unmatched), "faces": unmatched})
    result_errors = copy.deepcopy(errors)
    result_errors.update(unmatched_files=unmatched_files, total=sum(item["unmatched_count"] for item in unmatched_files))
    return matches, result_errors


def _check_matching_report_files(matches: dict, errors: dict, records: dict) -> None:
    """Не теряет ссылки из существующих отчётов при пересборке."""
    if not isinstance(matches, dict) or not isinstance(errors, dict) or not isinstance(errors.get("unmatched_files", []), list):
        raise MergeError("Некорректный формат отчётов сопоставления")
    photos = []
    for row in matches.values():
        if not isinstance(row, dict) or not isinstance(row.get("group_photos", []), list):
            raise MergeError("Некорректный matches_portrait_to_group.json")
        for photo in row.get("group_photos", []):
            photos.append((photo, row.get("student_id")))
    photos.extend((photo, None) for photo in errors.get("unmatched_files", []))
    for photo, student in photos:
        if not isinstance(photo, dict) or photo.get("filename") not in records:
            raise MergeError(f"Кадр из отчёта сопоставления отсутствует в info_faces.json: {photo!r}")
        faces = records[photo["filename"]].get("faces", [])
        if len(faces) == 1 and faces[0].get("cluster_label") is not None:
            raise MergeError(f"В отчёте указан портретный кадр: {photo['filename']}")
        if student is not None:
            matches_student = any(face.get("matched_portrait_cluster_label") is not None and face.get("student_id") == student for face in faces)
            if not matches_student:
                raise MergeError(f"Сопоставление {student} отсутствует в info_faces.json: {photo['filename']}")
        elif not any(face.get("matched_portrait_cluster_label") is None for face in faces):
            raise MergeError(f"Несопоставленные лица отсутствуют в info_faces.json: {photo['filename']}")


@dataclass
class PortraitClusterSummary:
    source_label: int
    target_label: int
    student_id: str | None
    portraits: int
    merged: bool
    unassigned: int = 0


@dataclass
class Plan:
    session: Path
    base_name: str
    source_name: str
    copies: dict[Path, Path] = field(default_factory=dict)
    generated: dict[Path, object] = field(default_factory=dict)
    snapshots: dict[Path, str] = field(default_factory=dict)
    unknown: list[Path] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    source_roots: list[Path] = field(default_factory=list)
    portrait_clusters: list[PortraitClusterSummary] = field(default_factory=list)
    portraits: int = 0
    groups: int = 0
    no_faces: int = 0
    unclassified: int = 0
    portraits_without_cluster: int = 0
    analysis_present: bool = False
    skipped_thumbnails: int = 0
    jpg_without_record: int = 0


def _summarize_portraits(plan: Plan, base: dict, source: dict, merged: dict) -> None:
    """Строит отчёт по тем же записям и меткам, которые будут сохранены."""
    _, base_students = _portrait_students(base)
    clusters: dict[int, dict] = {}
    for name, record in source.items():
        faces = record.get("faces", [])
        count = record.get("face_count", len(faces))
        if isinstance(count, bool) or not isinstance(count, int) or count != len(faces):
            plan.unclassified += 1
            continue
        if count == 0:
            plan.no_faces += 1
        elif count > 1:
            plan.groups += 1
        else:
            plan.portraits += 1
            label = faces[0].get("cluster_label")
            if label is None or label < 0:
                plan.portraits_without_cluster += 1
                continue
            group = clusters.setdefault(label, {"count": 0, "students": set(), "unassigned": 0, "target": merged[name]["faces"][0]["cluster_label"]})
            group["count"] += 1
            student = faces[0].get("student_id")
            if student and isinstance(student, str) and student.strip():
                group["students"].add(student.strip().upper())
            else:
                group["unassigned"] += 1
    for label, group in sorted(clusters.items()):
        student = next(iter(group["students"])) if group["students"] else None
        plan.portrait_clusters.append(PortraitClusterSummary(
            source_label=label, target_label=group["target"], student_id=student,
            portraits=group["count"], merged=student in base_students,
            unassigned=group["unassigned"],
        ))


def _is_editor_thumbnail(relative_path: Path) -> bool:
    parts = tuple(part.casefold() for part in relative_path.parts)
    return len(parts) >= 3 and parts[:2] == (".thumbnails", "cluster_editor-v1")


def make_plan(session: Path, base_name: str, source_name: str) -> Plan:
    """Проверяет данные и формирует план, не изменяя файлы съёмок."""
    _reject_link(session)
    session = session.resolve(strict=True)
    for name in (base_name, source_name):
        if not name or name in (".", "..") or re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.endswith((".", " ")):
            raise MergeError(f"Некорректное имя съёмки: {name!r}")
    if base_name.casefold() == source_name.casefold():
        raise MergeError("Имена съёмок должны различаться")
    cap_b, cap_s = (session / "Capture" / n for n in (base_name, source_name))
    ana_b, ana_s = (session / "Output" / f"Analysis_{n}" for n in (base_name, source_name))
    for path in (session / "Capture", session / "Output", cap_b, cap_s, ana_b, ana_s, session / ".pysm_photo_merge"):
        _reject_link(path)
    for name, capture, analysis in ((base_name, cap_b, ana_b), (source_name, cap_s, ana_s)):
        if not capture.is_dir() and not analysis.is_dir():
            raise MergeError(
                f"Не найдены данные съёмки {name!r}: ожидается папка "
                f"{capture} или {analysis}"
            )
    plan = Plan(session, base_name, source_name, source_roots=[p for p in (cap_s, ana_s) if p.exists()])
    with tqdm(total=0, desc="Поиск файлов съёмок"):
        base_files = _walk(cap_b) + _walk(ana_b)
        source_files = _walk(cap_s) + _walk(ana_s)
        numbers = lambda files: {m.group(1) for p in files for m in re.finditer(r"(?<!\d)(\d{6})(?!\d)", p.name)}
        # В съёмках без RAW номера кадров проверяются также по подготовленным JPG.
        repeated = numbers([p for p in base_files if p.is_relative_to(cap_b) or p.is_relative_to(ana_b / "JPG")]) & numbers([p for p in source_files if p.is_relative_to(cap_s) or p.is_relative_to(ana_s / "JPG")])
        if repeated:
            raise MergeError(f"Номера кадров повторяются в обеих съёмках: {', '.join(sorted(repeated)[:10])}")
        all_files = base_files + source_files
        total_size = sum(file.stat().st_size for file in all_files)
    with _byte_progress(total_size, "Проверка файлов") as progress:
        for file in all_files:
            plan.snapshots[file] = _digest(file, progress)
    # В Windows имена путей нечувствительны к регистру даже на другом тестовом ОС.
    occupied = {str(p).casefold() for p in base_files}
    specials = {"info_faces.json", "info_faces_landmarks.json", "sync_state.json", "skipped_images.json"}
    # Файлы location называются location_embeddings_clustering, а не наоборот.
    emb_names = {"faces_embeddings.npy", "faces_index.json"} | {f"location_{part}_{mode}.{ext}" for part, ext in (("embeddings", "npy"), ("index", "json")) for mode in ("clustering", "classification")}
    with tqdm(total=0, desc="Подготовка списка файлов"):
        for src in source_files:
            capture = src.is_relative_to(cap_s)
            rel = src.relative_to(cap_s if capture else ana_s)
            if not capture and _is_editor_thumbnail(rel):
                plan.skipped_thumbnails += 1
                continue
            if not capture and (len(rel.parts) == 1 and rel.name in specials or len(rel.parts) == 2 and rel.parts[0] == "_Embeddings" and rel.name in emb_names):
                continue
            known_tree = not capture and rel.parts[0] in {"JPG", "Masks"}
            historical = not capture and (rel.parts[0] == "_Cache" or "Reports" in rel.parts or rel.name in {"info_faces.json.bak", "location_prompts.json", "eye_thresholds_recommendations.txt", "statistics_keypoints.json", "recommendations_keypoints.txt", "matches_portrait_to_group.json", "error_matches.json"})
            if not capture and not known_tree and not historical:
                plan.unknown.append(src)
            dest = (cap_b if capture else ana_b) / rel
            if historical or (not capture and not known_tree):
                dest = ana_b / "_merge_archive" / source_name / rel
            if str(dest).casefold() in occupied or dest in plan.copies:
                raise MergeError(f"Файл назначения уже существует: {dest}")
            occupied.add(str(dest).casefold())
            plan.copies[dest] = src
    with tqdm(total=0, desc="Проверка результатов анализа и кластеров"):
        bdata, sdata = _records(ana_b / "info_faces.json"), _records(ana_s / "info_faces.json")
        match_name, error_name = "matches_portrait_to_group.json", "error_matches.json"
        reports_exist = any((root / name).exists() for root in (ana_b, ana_s) for name in (match_name, error_name))
        base_matches, source_matches = _json(ana_b / match_name, {}), _json(ana_s / match_name, {})
        base_errors, source_errors = _json(ana_b / error_name, {}), _json(ana_s / error_name, {})
        known_names = {name.casefold() for name in sdata}
        plan.jpg_without_record = sum(
            1 for path in source_files
            if path.is_relative_to(ana_s / "JPG") and path.suffix.casefold() in {".jpg", ".jpeg"}
            and path.name.casefold() not in known_names
        )
        if (ana_s / "info_faces.json").exists():
            plan.analysis_present = True
            if reports_exist:
                _check_matching_report_files(base_matches, base_errors, bdata)
                _check_matching_report_files(source_matches, source_errors, sdata)
            merged, plan.notes = merge_records(bdata, sdata, base_matches if reports_exist else None)
            _summarize_portraits(plan, bdata, sdata, merged)
            plan.generated[ana_b / "info_faces.json"] = merged
            if reports_exist:
                matches, errors = _build_matching_reports(merged, base_matches, source_matches, base_errors or source_errors)
                plan.generated[ana_b / match_name] = matches
                plan.generated[ana_b / error_name] = errors
        elif (ana_s / match_name).exists() or (ana_s / error_name).exists():
            raise MergeError("Для объединения отчётов сопоставления отсутствует исходный info_faces.json")
        for filename in ("info_faces_landmarks.json", "sync_state.json"):
            left, right = _json(ana_b / filename, {}), _json(ana_s / filename, {})
            if (ana_s / filename).exists():
                plan.generated[ana_b / filename] = _merge_dicts(left, right, filename)
        left, right = _json(ana_b / "skipped_images.json", []), _json(ana_s / "skipped_images.json", [])
        if not isinstance(left, list) or not isinstance(right, list):
            raise MergeError("Некорректный skipped_images.json")
        if (ana_s / "skipped_images.json").exists():
            plan.generated[ana_b / "skipped_images.json"] = list(dict.fromkeys(left + right))
        for kind in ("faces", "location_clustering", "location_classification"):
            if kind == "faces":
                names = ("faces_embeddings.npy", "faces_index.json")
            else:
                mode = kind.removeprefix("location_")
                names = (f"location_embeddings_{mode}.npy", f"location_index_{mode}.json")
            if any((ana_s / "_Embeddings" / name).exists() for name in names):
                pair = merge_embeddings(ana_b, ana_s, kind)
                plan.generated[ana_b / "_Embeddings" / names[0]] = pair[0]
                plan.generated[ana_b / "_Embeddings" / names[1]] = pair[1]
    return plan


def _journal(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    _write_json(temp, data)
    os.replace(temp, path)


def _check_unchanged(plan: Plan) -> None:
    cap_b = plan.session / "Capture" / plan.base_name
    ana_b = plan.session / "Output" / f"Analysis_{plan.base_name}"
    current = set(_walk(cap_b) + _walk(ana_b))
    for root in (plan.session / "Capture" / plan.source_name,
                 plan.session / "Output" / f"Analysis_{plan.source_name}"):
        current.update(_walk(root))
    if current != set(plan.snapshots):
        raise MergeError("Состав файлов изменился после проверки; повторите запуск")
    with _byte_progress(sum(p.stat().st_size for p in plan.snapshots), "Проверка изменений") as progress:
        for path, digest in plan.snapshots.items():
            if _digest(path, progress) != digest:
                raise MergeError(f"Файл изменился после проверки: {path}")


def _restore(journal_path: Path, data: dict, *, completed: bool = False) -> None:
    """Откатывает запись; завершённую операцию восстанавливает принудительно."""
    for entry in reversed(data["entries"]):
        if not entry.get("intent"):
            continue
        dest, backup = Path(entry["dest"]), Path(entry["backup"])
        current = _digest(dest) if dest.exists() else None
        if current == entry["old_hash"]:
            continue
        if not completed and current != entry["new_hash"]:
            raise MergeError(f"Невозможно автоматически восстановить изменённый файл: {dest}")
        if entry["old_hash"] is None:
            if dest.exists():
                dest.unlink()
        else:
            if not backup.is_file() or _digest(backup) != entry["old_hash"]:
                raise MergeError(f"Повреждена резервная копия: {backup}")
            shutil.copy2(backup, dest)
    for directory in sorted(data.get("created_dirs", []), key=lambda path: len(Path(path).parts), reverse=True):
        path = Path(directory)
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    data["status"] = "rolled_back"
    _journal(journal_path, data)


def recover(session: Path, base_name: str = "") -> list[str]:
    """Откатывает незавершённые операции или последнее завершённое объединение."""
    root = session.resolve(strict=True) / ".pysm_photo_merge"
    _reject_link(root)
    results = []
    if not root.is_dir():
        return results
    journals = [(path, _json(path, {})) for path in root.glob("*/journal.json")]
    if base_name:
        journals = [(path, data) for path, data in journals if str(data.get("base", "")).casefold() == base_name.casefold()]
    pending = [(path, data) for path, data in journals if data.get("status") == "applying"]
    completed = [(path, data) for path, data in journals if data.get("status") == "complete"]
    selected = pending or ([max(completed, key=lambda item: item[0].stat().st_mtime_ns)] if completed else [])
    for journal_path, data in selected:
        if data.get("status") in {"applying", "complete"}:
            base = data.get("base", "")
            if not base or Path(base).name != base or base in (".", ".."):
                raise MergeError(f"Некорректный журнал: {journal_path}")
            allowed = (root.parent / "Capture" / base, root.parent / "Output" / f"Analysis_{base}")
            for entry in data.get("entries", []):
                destination = Path(entry["dest"])
                if not any(destination.is_relative_to(parent) for parent in allowed) or Path(entry["backup"]).parent != journal_path.parent:
                    raise MergeError(f"Недопустимые пути в журнале: {journal_path}")
                backup = Path(entry["backup"])
                if entry.get("intent") and entry.get("old_hash") and (not backup.is_file() or _digest(backup) != entry["old_hash"]):
                    raise MergeError(f"Отсутствует или повреждена резервная копия: {backup}")
            for directory in data.get("created_dirs", []):
                if not any(Path(directory).is_relative_to(parent) for parent in allowed):
                    raise MergeError(f"Недопустимая папка в журнале: {directory}")
            _restore(journal_path, data, completed=data.get("status") == "complete")
            results.append(str(journal_path.parent))
    return results


def apply_plan(plan: Plan, delete_source: bool = False) -> tuple[Path, list[str]]:
    """Публикует подготовленные данные и при необходимости удаляет источник."""
    if delete_source and plan.unknown:
        raise MergeError("Удаление запрещено: есть нераспознанные файлы: " + ", ".join(map(str, plan.unknown[:5])))
    root = plan.session / ".pysm_photo_merge"
    if root.exists() and any(_json(p, {}).get("status") == "applying" for p in root.glob("*/journal.json")):
        raise MergeError("Есть незавершённая операция; сначала выполните --recover")
    _check_unchanged(plan)
    estimated = sum(p.stat().st_size for p in plan.copies.values())
    estimated += sum(p.stat().st_size for p in plan.generated if p.exists())
    estimated += sum(getattr(v, "nbytes", len(json.dumps(v, ensure_ascii=False).encode("utf-8")) if not isinstance(v, np.ndarray) else 0) for v in plan.generated.values())
    if shutil.disk_usage(plan.session).free < estimated:
        raise MergeError("Недостаточно свободного места для копий и резервных файлов")
    root.mkdir(exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="merge-", dir=root))
    journal_path = work / "journal.json"
    data = {"status": "preparing", "base": plan.base_name, "source": plan.source_name, "entries": [], "created_dirs": []}
    _journal(journal_path, data)
    entries = [(dest, src, None) for dest, src in plan.copies.items()] + [(dest, None, value) for dest, value in plan.generated.items()]
    sizes = [src.stat().st_size if src else (value.nbytes if isinstance(value, np.ndarray) else len(json.dumps(value, ensure_ascii=False).encode("utf-8"))) for _, src, value in entries]
    total_bytes = sum(sizes) + sum(dest.stat().st_size for dest, _, _ in entries if dest.exists())
    with _byte_progress(total_bytes, "Подготовка файлов") as progress:
        for number, (dest, src, value) in enumerate(entries):
            staged, backup = work / f"new-{number}", work / f"old-{number}"
            progress.set_description(f"Подготовка: {dest.name}")
            if src:
                _copy(src, staged, progress)
                if _digest(staged) != plan.snapshots[src]:
                    raise MergeError(f"Ошибка проверки копии: {src}")
            elif isinstance(value, np.ndarray):
                with staged.open("wb") as stream:
                    np.save(stream, value, allow_pickle=False)
                progress.update(sizes[number])
            else:
                _write_json(staged, value)
                progress.update(sizes[number])
            old_hash = plan.snapshots.get(dest)
            if old_hash is not None:
                _copy(dest, backup, progress)
                if _digest(backup) != old_hash:
                    raise MergeError(f"Ошибка резервного копирования: {dest}")
            data["entries"].append({"dest": str(dest), "staged": str(staged), "backup": str(backup), "old_hash": old_hash, "new_hash": _digest(staged), "intent": False})
    _check_unchanged(plan)
    data["status"] = "applying"
    _journal(journal_path, data)
    try:
        with tqdm(total=len(data["entries"]), desc="Запись результата", unit="файл") as progress:
            for entry in data["entries"]:
                dest = Path(entry["dest"])
                current = _digest(dest) if dest.exists() else None
                if current != entry["old_hash"]:
                    raise MergeError(f"Файл назначения изменился: {dest}")
                parent = dest.parent
                while not parent.exists() and parent != plan.session:
                    if str(parent) not in data["created_dirs"]:
                        data["created_dirs"].append(str(parent))
                    parent = parent.parent
                entry["intent"] = True
                _journal(journal_path, data)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(entry["staged"], dest)
                if _digest(dest) != entry["new_hash"]:
                    raise MergeError(f"Ошибка проверки результата: {dest}")
                progress.update(1)
        with _byte_progress(sum(Path(entry["dest"]).stat().st_size for entry in data["entries"]), "Итоговая проверка") as progress:
            for entry in data["entries"]:
                dest = Path(entry["dest"])
                if _digest(dest, progress) != entry["new_hash"]:
                    raise MergeError(f"Результат изменился при объединении: {dest}")
        data["status"] = "complete"
        _journal(journal_path, data)
    except Exception:
        _restore(journal_path, data)
        raise
    messages = []
    if delete_source:
        # Перед удалением проверяем оригиналы ещё раз: имена и содержимое.
        unchanged = True
        source_files = {p for p in plan.snapshots if any(p.is_relative_to(r) for r in plan.source_roots)}
        with _byte_progress(sum(p.stat().st_size for p in source_files), "Проверка источника перед удалением") as progress:
            for source_root in plan.source_roots:
                actual = set(_walk(source_root))
                expected = {p for p in source_files if p.is_relative_to(source_root)}
                if actual != expected or any(_digest(p, progress) != plan.snapshots[p] for p in actual):
                    messages.append(f"Источник изменился; удаление не выполнено: {source_root}")
                    unchanged = False
                    break
        if unchanged:
            from pysm_lib import pysm_operations
            with tqdm(total=len(plan.source_roots), desc="Удаление исходных папок", unit="папка") as progress:
                for source_root in plan.source_roots:
                    with _compact_thumbnail_deletion_log(pysm_operations, source_root):
                        status = pysm_operations.perform_directory_operation(str(source_root), None, "delete", "skip", 1, False, ["*"])
                    if status:
                        messages.append(f"Ошибка удаления; проверьте папку и Корзину: {source_root}")
                        break
                    progress.update(1)
                else:
                    messages.append("Исходные папки отправлены в Корзину Windows")
    return journal_path, messages
