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
from scripts.Workflow2.FaceAnalysis._common.match_candidate import get_report_match_distance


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


def _record_faces(record):
    yield from record.get("faces", [])
    yield from record.get("removed_faces", [])


def _faces(records):
    for record in records.values():
        yield from _record_faces(record)


def _is_portrait(record: dict) -> bool:
    """Тип из редактора важнее числа лиц, в том числе для групп с одним лицом."""
    kind = record.get("image_type")
    if kind is None:
        return record.get("face_count", len(record.get("faces", []))) == 1
    if kind not in ("portrait", "group"):
        raise MergeError(f"Некорректный image_type: {kind!r}")
    return kind == "portrait"


def _portrait_students(records: dict) -> tuple[dict, dict]:
    """Строит взаимно однозначное соответствие портретных кластеров ученикам."""
    by_cluster, by_student = {}, {}
    for name, record in records.items():
        faces = record.get("faces", [])
        if len(faces) != 1 or not _is_portrait(record):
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


@dataclass
class _ClusterIndex:
    """Номера действуют внутри съёмки, а student_id связывает съёмки."""

    students: dict[int, str]
    manual: set[int]
    external: set[int]


def _cluster_index(records: dict) -> _ClusterIndex:
    """Проверяет связи внутри одной съёмки независимо от номеров в других съёмках."""
    students, labels = _portrait_students(records)
    portraits = set(students)
    manual = set()
    external = set()

    def register(label, student):
        if not isinstance(student, str) or not student.strip():
            raise MergeError(f"Для сопоставленного кластера {label} не указан student_id")
        student = student.strip().upper()
        if students.setdefault(label, student) != student:
            raise MergeError(f"Кластеру {label} соответствуют разные ученики")
        if labels.setdefault(student, label) != label:
            raise MergeError(f"Ученик {student} связан с несколькими кластерами")

    for face in _faces(records):
        label = _cluster_id(face.get("matched_portrait_cluster_label"), "matched_portrait_cluster_label")
        is_manual = face.get("manual_person_cluster") is True
        if label is not None and label < 0:
            raise MergeError("Отрицательная метка сопоставления не поддерживается")
        if label is None:
            if is_manual:
                raise MergeError("У ручного кластера отсутствует корректный номер")
            continue
        register(label, face.get("student_id"))
        if is_manual:
            manual.add(label)
        elif label not in portraits:
            external.add(label)
    if manual & (portraits | external):
        raise MergeError("Ручной кластер конфликтует с портретным в одной съёмке")

    return _ClusterIndex(students, manual, external)


def _used_labels(records: dict) -> set[int]:
    labels = set()
    for face in _faces(records):
        for key in ("cluster_label", "matched_portrait_cluster_label", "temp_cluster_label"):
            label = _cluster_id(face.get(key), key)
            if label is not None and label >= 0:
                labels.add(label)
    return labels


def merge_records(
    base: dict, incoming: dict, reference: dict | None = None,
) -> tuple[dict, list[str]]:
    """Сопоставляет учеников по student_id. Из эталона берёт только номера портретов."""
    result = copy.deepcopy(_merge_dicts(base, incoming, "info_faces.json"))
    base_index = _cluster_index(base)
    source_index = _cluster_index(incoming)
    target = _portrait_students(reference)[1] if reference is not None else {}
    reserved = set(target.values())
    with_reference = set(target)
    external = set()
    manual = set()
    for index in (base_index, source_index):
        for label, student in index.students.items():
            if label in index.manual:
                manual.add(student)
            elif label in index.external:
                external.add(student)
            else:
                with_reference.add(student)

    if reference is None and (external or manual - with_reference):
        raise MergeError(
            "Для внешних или ручных кластеров укажите reference_photo_session. "
            "Если эталоны находятся в базовой съёмке, укажите её имя."
        )
    missing = external - with_reference
    if missing:
        raise MergeError("Не найдены эталонные портреты для: " + ", ".join(sorted(missing)))

    # Резервируем даже эталоны без совпадений. Сохраняем свободные номера базы.
    base_labels = _used_labels(base)
    source_labels = _used_labels(incoming)
    used = base_labels | reserved

    def fresh():
        value = max(used, default=-1) + 1
        used.add(value)
        return value

    def map_clusters(labels, index, is_base):
        mapping = {}
        for label in sorted(labels):
            student = index.students.get(label)
            if student in target:
                number = target[student]
            elif is_base and label not in reserved:
                number = label
            elif label in index.manual and label not in used:
                number = label
                used.add(number)
            else:
                number = fresh()
            mapping[label] = number
            if student:
                target[student] = number
        return mapping

    base_map = map_clusters(base_labels, base_index, True)
    source_map = map_clusters(source_labels, source_index, False)
    temp_map = {label: fresh() for label in sorted(source_labels)}
    for name, record in result.items():
        mapping = source_map if name in incoming else base_map
        for face in _record_faces(record):
            label = face.get("cluster_label")
            if label is not None and label >= 0:
                face["cluster_label"] = mapping[label]
            temp = face.get("temp_cluster_label")
            if name in incoming and temp is not None and temp >= 0:
                face["temp_cluster_label"] = temp_map[temp]
            match = face.get("matched_portrait_cluster_label")
            if match is not None:
                face["matched_portrait_cluster_label"] = mapping[match]
                if face["student_id"].strip().upper() in with_reference:
                    face.pop("manual_person_cluster", None)
    notes = _merge_locations(base, {key: result[key] for key in incoming})
    return result, notes


def _merge_locations(base: dict, incoming: dict) -> list[str]:
    """Перенумеровывает локации только в копиях добавляемых снимков."""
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
    return notes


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


def _build_error_report(records: dict, errors: dict) -> dict:
    """Пересобирает только список неопознанных лиц по итоговым записям анализа."""
    unmatched_files = []
    for name, record in records.items():
        if _is_portrait(record):
            continue
        unmatched = []
        for index, face in enumerate(record.get("faces", [])):
            if face.get("matched_portrait_cluster_label") is not None:
                continue
            # Версия объединённых векторов ещё не известна: подсказка только историческая.
            unmatched.append({
                "face_index": index,
                "nearest_match_distance": get_report_match_distance(face),
            })
        if unmatched:
            unmatched_files.append({"filename": name, "unmatched_count": len(unmatched), "faces": unmatched})
    return {
        **errors,
        "unmatched_files": unmatched_files,
        "total": sum(item["unmatched_count"] for item in unmatched_files),
    }


def _check_error_report(errors: dict, records: dict) -> None:
    """Не теряет ссылки на неизвестные кадры при пересборке error_matches.json."""
    if not isinstance(errors, dict) or not isinstance(errors.get("unmatched_files", []), list):
        raise MergeError("Некорректный формат error_matches.json")
    for photo in errors.get("unmatched_files", []):
        if not isinstance(photo, dict) or photo.get("filename") not in records:
            raise MergeError(f"Кадр из отчёта отсутствует в info_faces.json: {photo!r}")
        record = records[photo["filename"]]
        if _is_portrait(record):
            raise MergeError(f"В отчёте указан портретный кадр: {photo['filename']}")
        if not any(face.get("matched_portrait_cluster_label") is None for face in record.get("faces", [])):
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
    reference_photo_session: str = ""
    external_info: Path | None = None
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
        elif not _is_portrait(record):
            plan.groups += 1
        elif count != 1:
            plan.unclassified += 1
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


def make_plan(session: Path, base_name: str, source_name: str, reference_photo_session: str = "") -> Plan:
    """Проверяет данные и формирует план, не изменяя файлы съёмок."""
    _reject_link(session)
    session = session.resolve(strict=True)
    names = [base_name, source_name]
    if reference_photo_session:
        names.append(reference_photo_session)
    for name in names:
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
    plan.reference_photo_session = reference_photo_session
    ref_key = reference_photo_session.casefold()
    if reference_photo_session:
        if ref_key == base_name.casefold():
            ref_dir = ana_b
        elif ref_key == source_name.casefold():
            ref_dir = ana_s
        else:
            ref_dir = session / "Output" / f"Analysis_{reference_photo_session}"
            plan.external_info = ref_dir / "info_faces.json"
        _reject_link(ref_dir)
        _reject_link(ref_dir / "info_faces.json")
        if not (ref_dir / "info_faces.json").is_file():
            raise MergeError(f"Нет info_faces.json эталонной съёмки: {ref_dir}")
    with tqdm(total=0, desc="Поиск файлов съёмок"):
        base_files = _walk(cap_b) + _walk(ana_b)
        source_files = _walk(cap_s) + _walk(ana_s)
        numbers = lambda files: {m.group(1) for p in files for m in re.finditer(r"(?<!\d)(\d{6})(?!\d)", p.name)}
        # В съёмках без RAW номера кадров проверяются также по подготовленным JPG.
        repeated = numbers([p for p in base_files if p.is_relative_to(cap_b) or p.is_relative_to(ana_b / "JPG")]) & numbers([p for p in source_files if p.is_relative_to(cap_s) or p.is_relative_to(ana_s / "JPG")])
        if repeated:
            raise MergeError(f"Номера кадров повторяются в обеих съёмках: {', '.join(sorted(repeated)[:10])}")
        all_files = base_files + source_files
        if plan.external_info:
            all_files.append(plan.external_info)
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
        reference = None
        if plan.external_info:
            reference = _records(plan.external_info)
            if not _portrait_students(reference)[0]:
                raise MergeError(f"В эталонной съёмке {reference_photo_session} нет портретов с student_id")
        elif ref_key == base_name.casefold():
            reference = bdata
        elif ref_key == source_name.casefold():
            reference = sdata
        error_name = "error_matches.json"
        errors_exist = any((root / error_name).exists() for root in (ana_b, ana_s))
        base_errors, source_errors = _json(ana_b / error_name, {}), _json(ana_s / error_name, {})
        known_names = {name.casefold() for name in sdata}
        plan.jpg_without_record = sum(
            1 for path in source_files
            if path.is_relative_to(ana_s / "JPG") and path.suffix.casefold() in {".jpg", ".jpeg"}
            and path.name.casefold() not in known_names
        )
        if (ana_s / "info_faces.json").exists():
            plan.analysis_present = True
            if errors_exist:
                _check_error_report(base_errors, bdata)
                _check_error_report(source_errors, sdata)
            merged, plan.notes = merge_records(bdata, sdata, reference)
            _summarize_portraits(plan, bdata, sdata, merged)
            plan.generated[ana_b / "info_faces.json"] = merged
            if errors_exist or any(f.get("matched_portrait_cluster_label") is not None for f in _faces(merged)):
                plan.generated[ana_b / error_name] = _build_error_report(merged, base_errors or source_errors)
        elif (ana_s / error_name).exists():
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
    if plan.external_info:
        _reject_link(plan.external_info.parent)
        _reject_link(plan.external_info)
        if plan.external_info.is_file():
            current.add(plan.external_info)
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
    if delete_source and plan.reference_photo_session.casefold() == plan.source_name.casefold():
        raise MergeError("Нельзя удалить эталонную съёмку. Выберите source_action=keep.")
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
