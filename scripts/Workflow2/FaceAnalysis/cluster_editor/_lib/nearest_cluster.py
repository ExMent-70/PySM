"""Подсказка ближайшего кластера с учётом ручных назначений текущей съёмки."""

from collections import defaultdict
import logging
from threading import Event

import numpy as np

from .similar_faces import FaceEmbeddingIndex, face_address
from .strategies.matches import has_assigned_person


logger = logging.getLogger(__name__)


def _cluster_profiles(samples, index):
    """Строит единичный вектор из среднего исходных эмбеддингов кластера."""
    profiles = {}
    for identity, addresses in samples.items():
        vectors = []
        for address in addresses:
            vector = index.raw_vector(address)
            if vector is not None and np.any(vector):
                vectors.append(vector)
        if not vectors:
            continue
        center = np.mean(vectors, axis=0)
        norm = np.linalg.norm(center)
        if np.isfinite(norm) and norm > 1e-6:
            profiles[identity] = center / norm
    return profiles


def _sample_address(filename, position, face):
    """Пропускает образец с некорректным индексом, не теряя другие образцы."""
    try:
        return face_address(filename, position, face)
    except ValueError:
        return None


class NearestClusterFinder:
    """Кэширует портретные эталоны; ручные образцы читает из текущих назначений."""

    def __init__(self):
        self._reference_index = FaceEmbeddingIndex()
        self._portrait_samples = None
        self._portrait_revision = None
        self._portrait_profiles = {}

    def find(self, manager, working_index, filename, position):
        """Выбирает ближайший доступный кластер в общей косинусной шкале.

        Если сравнивать с ручными кластерами не с чем, прежняя портретная
        подсказка остаётся без изменений.
        """
        target_record = manager.records[filename]
        target_face = target_record.faces[position]
        manual = defaultdict(list)
        for name, record in manager.records.items():
            if record is target_record or record.image_type != "group":
                continue
            for pos, face in enumerate(record.faces):
                if not face.extra_data.get("manual_person_cluster") or face.is_trash:
                    continue
                label = face.extra_data.get("matched_portrait_cluster_label")
                if not face.student_id or not isinstance(label, (int, str)) or not str(label).isdigit():
                    continue
                address = _sample_address(name, pos, face)
                if address is not None:
                    manual[(int(label), face.student_id)].append(address)

        available_manual = {
            key: addresses for key, addresses in manual.items()
            if not has_assigned_person(target_record, str(key[0]), key[1], position)
        }
        address = _sample_address(filename, position, target_face)
        if not available_manual or address is None:
            return None

        try:
            cancel = Event()
            working_index.load(manager.embeddings_dir, cancel, log_count=False)
            vector = working_index.vector(address)
            if vector is None:
                return None
            manual_profiles = _cluster_profiles(available_manual, working_index)
            if not manual_profiles:
                return None
            portraits = self._portraits(manager, working_index, cancel)
        except (OSError, ValueError) as exc:
            logger.debug("Не удалось обновить подсказку ближайшего кластера: %s", exc)
            return None

        best = None
        for is_manual, profiles in ((False, portraits), (True, manual_profiles)):
            for (cluster_id, student_id), center in sorted(profiles.items()):
                if center.shape != vector.shape:
                    if not is_manual:
                        return None  # Нельзя корректно сопоставить разные модели эмбеддингов.
                    continue
                if has_assigned_person(target_record, str(cluster_id), student_id, position):
                    continue
                distance = float(np.clip(1.0 - vector @ center, 0.0, 2.0))
                if best is None or distance < best["distance"]:
                    best = {"cluster_label": cluster_id, "student_id": student_id,
                            "distance": distance, "manual": is_manual}
        return best

    def _portraits(self, manager, working_index, cancel):
        """Переиспользует портретные профили, пока их хранилище не изменилось."""
        external = manager.reference_dir != manager.working_dir
        if self._portrait_samples is None:
            samples = defaultdict(list)
            for filename, record in manager.records.items():
                if record.image_type != "portrait" or record.face_count != 1 or not record.faces:
                    continue
                face = record.faces[0]
                if (bool(face.extra_data.get("is_reference")) != external or face.is_trash
                        or face.cluster_label is None or face.cluster_label < 0 or not face.student_id):
                    continue
                address = _sample_address(filename, 0, face)
                if address is not None:
                    samples[(face.cluster_label, face.student_id)].append(address)
            self._portrait_samples = samples
        if not self._portrait_samples:
            return {}

        index = self._reference_index if external else working_index
        if external:
            index.load(manager.reference_dir / "_Embeddings", cancel, log_count=False)
        if index.revision == self._portrait_revision:
            return self._portrait_profiles

        self._portrait_profiles = _cluster_profiles(self._portrait_samples, index)
        self._portrait_revision = index.revision
        return self._portrait_profiles
