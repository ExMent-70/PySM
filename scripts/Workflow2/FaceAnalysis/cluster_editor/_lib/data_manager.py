
import logging
import json
import os
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional

from _common.match_candidate import CANDIDATE_KEY, candidate_input_revision
from .data_models import ImageRecord, Face
from .json_io import atomic_write_bundle, json_writer
from .nearest_cluster import NearestClusterFinder
from .student_roster import StudentRecord, StudentRoster, load_student_roster
from .strategies import get_strategy

try:
    from _common._shared import EmbeddingLoader
except ImportError:
    EmbeddingLoader = None

logger = logging.getLogger(__name__)

class ClusterDataManager:
    def __init__(self, working_dir: Path, reference_dir: Optional[Path] = None,
                 mode: str = "face", student_list_file: Optional[Path] = None):
        self.working_dir = working_dir
        self.reference_dir = reference_dir if reference_dir else working_dir
        
        self.info_json_path = self.working_dir / "info_faces.json"
        self.embeddings_dir = self.working_dir / "_Embeddings"

        # Основное хранилище данных: {filename: ImageRecord}
        self.records: Dict[str, ImageRecord] = dict()
        self.candidate_input_revision: Optional[str] = None
        self.nearest_cluster_finder = NearestClusterFinder()
        self.last_error = ""
        
        # Список новых пустых кластеров (созданных кнопкой "Создать кластер")
        self.newly_created_clusters: List[Dict] = list()
        
        # Ручные обложки для локаций (legacy/context support)
        self.manual_covers: Dict[str, str] = dict()
        self._has_unsaved_covers = False

        try:
            self.strategy = get_strategy(mode)
            logger.info(f"<b>РЕЖИМ РАБОТЫ: {self.strategy.mode_name.upper()}</b>")
        except ValueError as e:
            logger.critical(f"Failed to initialize strategy: {e}")
            raise

        self.student_roster: Optional[StudentRoster] = None
        if student_list_file is None and self.strategy.mode_name != "cleaning":
            raise ValueError(
                f"Для режима {self.strategy.mode_name} обязателен параметр ce_student_list_file."
            )
        if student_list_file is not None and self.strategy.mode_name != "cleaning":
            self.student_roster = load_student_roster(student_list_file)
            logger.info(
                "Загружен список учеников %s: list_id=%s, записей=%d",
                self.student_roster.path,
                self.student_roster.list_id,
                len(self.student_roster.students),
            )

        self.strategy.set_student_roster(self.student_roster)

    def load_data(self) -> tuple[bool, str]:
        """Загружает JSON. Векторы больше не загружаются в память при старте!"""
        self.strategy.invalidate_cache()
        self.candidate_input_revision = None
        self.nearest_cluster_finder = NearestClusterFinder()
        if not self.info_json_path.exists():
            return False, f"Файл не найден: {self.info_json_path}"

        parsed_records: Dict[str, ImageRecord] = {}
        try:
            with open(self.info_json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Корень info_faces.json должен быть JSON-объектом.")

            for filename, file_data in data.items():
                record = ImageRecord.from_dict(filename, file_data)

                all_faces = record.faces + record.removed_faces
                for i, face in enumerate(all_faces):
                    target_idx = face.face_index if face.face_index is not None else i
                    if record.face_count == 1 and len(all_faces) == 1:
                        face.embedding_key = filename
                    else:
                        face.embedding_key = f"{filename}::{target_idx}"
                    face.commit_changes()

                record.commit_changes()
                parsed_records[filename] = record
        except Exception as e:
            return False, f"JSON load error: {e}"

        self.records = parsed_records
        self.manual_covers.clear()
        self._has_unsaved_covers = False

        if self.strategy.mode_name == 'matches':
            reference_data = data
            if self.reference_dir != self.working_dir:
                reference_data = self._load_reference_clusters()
            if reference_data is not None and any(
                CANDIDATE_KEY in face.extra_data for record in parsed_records.values() for face in record.faces
            ):
                self.candidate_input_revision = candidate_input_revision(
                    self.working_dir, self.reference_dir, reference_data
                )
            portraits = {}
            portrait_students = {}
            for record in self.records.values():
                if record.image_type != 'portrait' or not record.faces:
                    continue
                face = record.faces[0]
                if face.cluster_label is not None and face.cluster_label != -1:
                    portraits[str(face.cluster_label)] = face.student_id
                    if face.student_id:
                        portrait_students[face.student_id] = str(face.cluster_label)
            for record in self.records.values():
                for face in record.faces:
                    if not face.extra_data.get('manual_person_cluster'):
                        continue
                    cid = str(face.extra_data.get('matched_portrait_cluster_label'))
                    if cid in portraits or face.student_id in portrait_students:
                        return False, (f"Ручной кластер {cid} ({face.student_id}) конфликтует с "
                                       "эталонными портретными кластерами. Данные не изменены.")

        return True, ""

    def switch_working_session(self, new_json_path: Path):
        self.working_dir = new_json_path.parent
        self.info_json_path = new_json_path
        self.embeddings_dir = self.working_dir / "_Embeddings"
        logger.info(f"Switched working session to: {self.working_dir}")

    def _load_reference_clusters(self) -> Optional[dict]:
        """Добавляет внешние портреты и возвращает JSON для проверки подсказок."""
        ref_json = self.reference_dir / "info_faces.json"
        if not ref_json.exists(): 
            return None

        try:
            with open(ref_json, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
                for filename, file_data in data.items():
                    if file_data.get("face_count") != 1: continue
                    if filename in self.records: continue 

                    record = ImageRecord.from_dict(filename, file_data)
                    if record.image_type != 'portrait':
                        continue
                    
                    for face in record.faces:
                        face.extra_data['is_reference'] = True
                    
                    self.records[filename] = record
                return data

        except Exception as e:
            logger.error(f"Error loading reference JSON: {e}")
            return None

    def get_clusters(self, mode_config: Dict = None) -> Dict[str, List[Face]]:
        clusters = self.strategy.get_clusters(self.records)
        for new_c in self.newly_created_clusters:
            cid = new_c["id"]
            if cid not in clusters:
                f = Face(bbox=list(), student_id=new_c.get("student_id"))
                f.effective_name = new_c["name"]
                clusters[cid] =[f]
        return clusters

    def get_files_for_cluster(self, mode_config: Dict, cluster_id: str) -> List[str]:
        return self.strategy.get_files_for_cluster(cluster_id, self.records)

    def move_images_to_cluster(self, mode_config: Dict, target_id: str, target_name: str, 
                               filenames: List[str], face_selection_map: Dict[str, int] = None):
        self.strategy.move_images(
            source_id="", 
            target_id=target_id,
            filenames=filenames,
            records=self.records,
            face_selection_map=face_selection_map,
            target_name=target_name
        )

    def rename_cluster(self, mode_config: Dict, cluster_id: str, new_name: str):
        if self.strategy.mode_name == "face":
            self._ensure_student_can_be_assigned(new_name, except_cluster_id=cluster_id)
        self.strategy.rename_cluster(cluster_id, new_name, self.records)
        for c in self.newly_created_clusters:
            if c["id"] == cluster_id:
                prefix = self.strategy.get_name_prefix(cluster_id)
                clean_new_name = new_name
                if prefix and new_name.startswith(prefix):
                    clean_new_name = new_name[len(prefix):]
                if self.strategy.mode_name == "face":
                    c["student_id"] = new_name
                    c["name"] = prefix + self.student_label(new_name)
                else:
                    c["name"] = prefix + clean_new_name

    def create_cluster(self, mode_config: Dict, new_name: str):
        clusters = self.strategy.get_clusters(self.records)
        existing_ids = set(clusters.keys())
        for c in self.newly_created_clusters: 
            existing_ids.add(c["id"])
        
        max_id = 0
        for cid in existing_ids:
            if cid.isdigit(): 
                val = int(cid)
                if val > max_id: max_id = val
                
        new_id = str(max_id + 1)
        prefix = self.strategy.get_name_prefix(new_id)
        
        if self.strategy.mode_name == "face":
            student_id = new_name.strip()
            self._ensure_student_can_be_assigned(student_id)
            name = prefix + self.student_label(student_id)
        else:
            student_id = None
            name = prefix + new_name.strip()

        self.newly_created_clusters.append({
            "id": new_id,
            "name": name,
            "student_id": student_id,
        })

    def student_name(self, student_id: Optional[str]) -> str:
        return self.student_roster.name_for(student_id) if self.student_roster else ""

    def student_label(self, student_id: Optional[str]) -> str:
        return self.student_roster.label_for(student_id) if self.student_roster else ""

    def assigned_portrait_student_ids(self, except_cluster_id: Optional[str] = None) -> set[str]:
        assigned: set[str] = set()
        for record in self.records.values():
            if record.face_count != 1 or not record.faces:
                continue
            face = record.faces[0]
            cid = str(face.cluster_label) if face.cluster_label is not None else "-1"
            if cid == except_cluster_id or cid == "-1" or not face.student_id:
                continue
            assigned.add(face.student_id)
        for cluster in self.newly_created_clusters:
            if cluster["id"] != except_cluster_id and cluster.get("student_id"):
                assigned.add(cluster["student_id"])
        return assigned

    def available_students(self, except_cluster_id: Optional[str] = None) -> tuple[StudentRecord, ...]:
        if not self.student_roster:
            return tuple()
        assigned = self.assigned_portrait_student_ids(except_cluster_id)
        if self.strategy.mode_name == 'matches':
            assigned.update(face.student_id for cid, faces in self.strategy.get_clusters(self.records).items()
                            if cid != except_cluster_id for face in faces if face.student_id)
        return self.student_roster.available(assigned)

    def create_manual_person_cluster(self, filename: str, face_index: int, student_id: str) -> str:
        """Создаёт кластер без портрета одновременно с назначением первого лица."""
        if self.strategy.mode_name != 'matches' or not self.student_roster or not self.student_roster.contains(student_id):
            raise ValueError('Нельзя создать кластер для указанного ученика.')
        if student_id not in {student.student_id for student in self.available_students()}:
            raise ValueError('Этому ученику уже назначен кластер.')
        record = self.records.get(filename)
        if not record or record.image_type != 'group' or not 0 <= face_index < len(record.faces):
            raise ValueError('Выбранное лицо больше недоступно.')
        face = record.faces[face_index]
        if face.is_trash or face.extra_data.get('matched_portrait_cluster_label') is not None:
            raise ValueError('Выбранное лицо уже назначено или удалено.')
        if any(other is not face and other.student_id == student_id for other in record.faces):
            raise ValueError('На фотографии уже есть лицо этого ученика.')
        ids = {int(cid) for cid in self.get_clusters() if cid.isdigit()}
        for item in self.records.values():
            for other in item.faces:
                label = other.extra_data.get('matched_portrait_cluster_label')
                if label is not None and str(label).isdigit():
                    ids.add(int(label))
        cid = str(max(ids, default=-1) + 1)
        self.strategy.move_images('', cid, [filename], self.records, {filename: face_index}, student_id)
        face.extra_data['manual_person_cluster'] = True
        return cid

    def _ensure_student_can_be_assigned(
        self, student_id: str, except_cluster_id: Optional[str] = None
    ) -> None:
        if not self.student_roster or not self.student_roster.contains(student_id):
            raise ValueError(f"student_id {student_id!r} отсутствует в открытом *.list.")
        if student_id in self.assigned_portrait_student_ids(except_cluster_id):
            raise ValueError(f"student_id {student_id} уже назначен другому кластеру.")

    def validate_student_ids(self) -> None:
        """Проверяет идентичность портретов и matches перед сохранением."""
        if self.strategy.mode_name not in {"face", "matches"}:
            return
        if not self.student_roster:
            raise ValueError("Реестр учеников не загружен.")

        cluster_ids: Dict[int, str] = {}
        student_clusters: Dict[str, int] = {}
        for filename, record in self.records.items():
            for face in record.faces:
                if face.student_id and not self.student_roster.contains(face.student_id):
                    raise ValueError(
                        f"{filename}: student_id {face.student_id} отсутствует в {self.student_roster.path.name}."
                    )
            if self.strategy.mode_name == "matches" and record.image_type != "portrait":
                continue
            if record.face_count != 1 or not record.faces:
                continue
            face = record.faces[0]
            if face.cluster_label is None or face.cluster_label == -1:
                continue
            if not face.student_id:
                raise ValueError(
                    f"{filename}: портретный кластер {face.cluster_label} не имеет student_id."
                )
            previous = cluster_ids.setdefault(face.cluster_label, face.student_id)
            if previous != face.student_id:
                raise ValueError(
                    f"Кластер {face.cluster_label} содержит student_id {previous} и {face.student_id}."
                )
            other_cluster = student_clusters.setdefault(face.student_id, face.cluster_label)
            if other_cluster != face.cluster_label:
                raise ValueError(
                    f"student_id {face.student_id} назначен кластерам {other_cluster} и {face.cluster_label}."
                )

        if self.strategy.mode_name == "matches":
            for filename, record in self.records.items():
                for face in record.faces:
                    if not face.extra_data.get('manual_person_cluster'):
                        continue
                    label = face.extra_data.get('matched_portrait_cluster_label')
                    if label is None or not str(label).isdigit() or not face.student_id:
                        raise ValueError(f"{filename}: некорректный ручной кластер лица.")
                    label = int(label)
                    previous = cluster_ids.setdefault(label, face.student_id)
                    other = student_clusters.setdefault(face.student_id, label)
                    if previous != face.student_id or other != label:
                        raise ValueError(f"{filename}: ручной кластер конфликтует с другим кластером ученика.")
            for filename, record in self.records.items():
                is_reference_record = (
                    record.image_type == "portrait"
                    and record.face_count == 1
                    and record.faces
                    and record.faces[0].cluster_label is not None
                )
                if is_reference_record:
                    continue
                for face in record.faces:
                    matched_label = face.extra_data.get("matched_portrait_cluster_label")
                    if matched_label is None:
                        if face.student_id is not None:
                            raise ValueError(
                                f"{filename}: у несопоставленного лица задан student_id {face.student_id}."
                            )
                        continue
                    try:
                        matched_cluster_id = int(matched_label)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"{filename}: неверный matched_portrait_cluster_label {matched_label!r}."
                        ) from exc
                    expected_student_id = cluster_ids.get(matched_cluster_id)
                    if expected_student_id is None:
                        raise ValueError(
                            f"{filename}: эталонный кластер {matched_label} не найден."
                        )
                    if face.student_id != expected_student_id:
                        raise ValueError(
                            f"{filename}: student_id {face.student_id!r} не совпадает с "
                            f"ID {expected_student_id} эталонного кластера {matched_label}."
                        )

    def delete_newly_created_cluster(self, cluster_id: str):
        self.newly_created_clusters =[c for c in self.newly_created_clusters if c['id'] != cluster_id]

    def is_cluster_changed(self, mode: str, cluster_id: str) -> bool:
        if any(c['id'] == cluster_id for c in self.newly_created_clusters): 
            return True
        files = self.strategy.get_files_for_cluster(cluster_id, self.records)
        for fname in files:
            rec = self.records.get(fname)
            if rec and rec.is_changed:
                return True
        return False

    def has_changes(self) -> bool:
        if self.newly_created_clusters: return True
        if self._has_unsaved_covers: return True
        return any(rec.is_changed for rec in self.records.values())

    # --- Saving Logic ---

    def _standard_json_save(
        self,
        additional_outputs: Optional[Dict[Path, Any]] = None,
    ) -> bool:
        output_data = dict()
        for filename, record in self.records.items():
            if any(f.extra_data.get('is_reference') for f in record.faces):
                continue
            output_data[filename] = record.to_dict()
        try:
            if self.info_json_path.exists():
                shutil.copy2(
                    self.info_json_path,
                    self.info_json_path.with_suffix(".json.bak"),
                )
            writers = {self.info_json_path: json_writer(output_data)}
            for path, payload in (additional_outputs or {}).items():
                writers[Path(path)] = json_writer(payload)
            atomic_write_bundle(writers)

            for record in self.records.values():
                record.face_count = len(record.faces)
                record.commit_changes()
            self.newly_created_clusters = list()
            return True
        except Exception as e:
            self.last_error = str(e)
            logger.critical(f"Standard Save error: {e}")
            return False

    def _cleaning_save(self) -> bool:
        """Специфичное деструктивное сохранение: удаление лиц и пересборка NPY."""
        logger.info("DataManager: Starting destructive save for cleaning...")
        
        if not EmbeddingLoader:
            self.last_error = "EmbeddingLoader недоступен."
            logger.error(self.last_error)
            return False

        # 1. Загружаем вектора "на лету"
        try:
            emb_loader = EmbeddingLoader(self.embeddings_dir)
            vecs, idx_map = emb_loader.load("faces")
        except Exception as e:
            self.last_error = str(e)
            logger.error(f"Error loading embeddings for cleaning: {e}")
            return False

        # Строим быстрый словарь векторов для поиска
        if vecs is None or idx_map is None:
            self.last_error = "Не удалось загрузить исходные эмбеддинги и индекс."
            return False

        vector_lookup = dict()
        for fname, indices in idx_map.items():
            if not isinstance(indices, list):
                self.last_error = f"Некорректный индекс эмбеддингов для {fname}."
                return False
            for i, row_idx in enumerate(indices):
                if not isinstance(row_idx, int) or not 0 <= row_idx < len(vecs):
                    self.last_error = f"Некорректная ссылка на эмбеддинг {fname}::{i}."
                    return False
                vector_lookup[f"{fname}::{i}"] = vecs[row_idx]
                if len(indices) == 1 and i == 0:
                    vector_lookup[fname] = vecs[row_idx]

        new_json_data = dict()
        new_vectors = list()
        new_index_map = dict()
        record_updates = dict()

        for filename, record in self.records.items():
            valid_faces = [face for face in record.faces if not face.is_trash]
            if not valid_faces:
                record_updates[filename] = (list(), list(), list())
                continue

            valid_removed_faces = [
                face for face in record.removed_faces if not face.is_trash
            ]
            retained_faces = valid_faces + valid_removed_faces
            file_indices = list()
            serialized_faces = list()
            serialized_removed = list()
            assigned_indices = list()

            for position, face in enumerate(retained_faces):
                candidate_keys = []
                if face.embedding_key:
                    candidate_keys.append(face.embedding_key)
                if face.face_index is not None:
                    candidate_keys.append(f"{filename}::{face.face_index}")
                if len(record.faces) + len(record.removed_faces) == 1:
                    candidate_keys.append(filename)
                candidate_keys.append(f"{filename}::{position}")

                vector = next(
                    (vector_lookup[key] for key in candidate_keys if key in vector_lookup),
                    None,
                )
                if vector is None:
                    self.last_error = (
                        f"Не найден эмбеддинг для сохранённого лица {filename} "
                        f"(face_index={face.face_index})."
                    )
                    return False

                face_index = len(file_indices)
                new_idx = len(new_vectors)
                new_vectors.append(vector)
                file_indices.append(new_idx)
                assigned_indices.append(face_index)

                face_data = face.to_dict()
                face_data["face_index"] = face_index
                if position < len(valid_faces):
                    serialized_faces.append(face_data)
                else:
                    serialized_removed.append(face_data)

            record_data = record.to_dict()
            record_data["face_count"] = len(valid_faces)
            record_data["faces"] = serialized_faces
            if serialized_removed:
                record_data["removed_faces"] = serialized_removed
            else:
                record_data.pop("removed_faces", None)
            new_json_data[filename] = record_data
            new_index_map[filename] = file_indices
            record_updates[filename] = (
                valid_faces,
                valid_removed_faces,
                assigned_indices,
            )

        embedding_width = vecs.shape[1] if getattr(vecs, "ndim", 0) > 1 else 0
        if new_vectors:
            arr = np.asarray(new_vectors, dtype=np.float32)
        else:
            arr = np.empty((0, embedding_width), dtype=np.float32)

        npy_path = self.embeddings_dir / "faces_embeddings.npy"
        index_path = self.embeddings_dir / "faces_index.json"

        def write_embeddings(path: Path) -> None:
            with path.open("wb") as stream:
                np.save(stream, arr)
                stream.flush()
                os.fsync(stream.fileno())

        try:
            if self.info_json_path.exists():
                shutil.copy2(
                    self.info_json_path,
                    self.info_json_path.with_suffix(".json.bak"),
                )
            atomic_write_bundle({
                npy_path: write_embeddings,
                index_path: json_writer(new_index_map),
                self.info_json_path: json_writer(new_json_data),
            })
        except Exception as e:
            self.last_error = str(e)
            logger.critical(f"Cleaning transaction failed: {e}")
            return False

        for filename, (faces, removed_faces, assigned_indices) in record_updates.items():
            if not faces:
                self.records.pop(filename, None)
                continue
            record = self.records[filename]
            record.faces = faces
            record.removed_faces = removed_faces
            record.face_count = len(faces)
            retained_faces = faces + removed_faces
            for face, face_index in zip(retained_faces, assigned_indices):
                face.face_index = face_index
                face.embedding_key = (
                    filename if len(retained_faces) == 1 else f"{filename}::{face_index}"
                )
            record.commit_changes()

        self.newly_created_clusters = list()
        self.strategy.invalidate_cache()
        return True

    def save_data(self) -> bool:
        self.last_error = ""
        try:
            self.validate_student_ids()
        except ValueError as exc:
            self.last_error = str(exc)
            logger.error(f"Сохранение остановлено: {exc}")
            return False
        if self.strategy.mode_name == 'cleaning':
            return self._cleaning_save()
        else:
            paths_config = {
                "json_path": self.info_json_path,
                "embeddings_dir": self.embeddings_dir
            }
            try:
                additional_outputs = self.strategy.build_save_outputs(
                    self.records,
                    paths_config,
                    candidate_revision=self.candidate_input_revision,
                )
            except Exception as exc:
                self.last_error = str(exc)
                logger.error(f"Сохранение режима {self.strategy.mode_name} остановлено: {exc}")
                return False
            return self._standard_json_save(additional_outputs)

    def mark_location_covers_saved(self) -> None:
        self._has_unsaved_covers = False

    # --- Legacy Wrappers & Clean APIs ---

    def ingest_location_covers(self, context_covers: Dict[str, str]):
        if not context_covers: return
        name_to_id = dict()
        for record in self.records.values():
            if record.location_cluster is not None and record.location_name:
                name_to_id[record.location_name] = str(record.location_cluster)
        
        for loc_name, filename in context_covers.items():
            if loc_name in name_to_id:
                cid = name_to_id[loc_name]
                if filename in self.records:
                    self.manual_covers[cid] = filename

    def set_location_cover(self, cluster_id: str, filename: str):
        if self.strategy.mode_name == 'location':
            self.manual_covers[cluster_id] = filename
            self._has_unsaved_covers = True

    def get_representative_file(self, mode_config: Dict, cluster_id: str) -> Optional[str]:
        if self.strategy.mode_name == 'location' and cluster_id in self.manual_covers:
            cover = self.manual_covers[cluster_id]
            record = self.records.get(cover)
            if record and str(record.location_cluster) == cluster_id:
                return cover
            else:
                del self.manual_covers[cluster_id]

        files = self.strategy.get_files_for_cluster(cluster_id, self.records)
        if not files: return None
        
        first_file = files[0]
        faces = self.records[first_file].faces
        return self.strategy.get_preview_image(cluster_id, faces, self.records)

    def get_location_covers_dict(self) -> Dict[str, str]:
        result = dict()
        if self.strategy.mode_name != 'location': return result
        clusters = self.get_clusters()
        for cid, faces in clusters.items():
            if not faces: continue
            loc_name = faces[0].effective_name 
            cover_file = self.get_representative_file(dict(), cid)
            if cover_file and loc_name:
                result[loc_name] = cover_file
        return result
    
    def assign_manual_match(self, filename: str, target_cluster_id: str, target_cluster_name: str, face_index: int):
        self.strategy.move_images(
            source_id="", 
            target_id=target_cluster_id, 
            filenames=[filename], 
            records=self.records,
            face_selection_map={filename: face_index},
            target_name=target_cluster_name
        )
        
    def unassign_manual_match(self, filename: str, current_cluster_id: str):
        self.strategy.move_images(
            source_id=current_cluster_id,
            target_id="error_matches",
            filenames=[filename],
            records=self.records
        )

    def unassign_face_match(self, filename: str, face_index: int) -> bool:
        """Снимает назначение только с указанного группового лица."""
        record = self.records.get(filename)
        if self.strategy.mode_name != 'matches' or record is None:
            return False
        return self.strategy.unassign_face(record, face_index)
        
    def set_cluster_gender(self, cluster_id: str, gender: str):
        """Принудительно устанавливает пол (gender_faceonnx) для всех лиц портретного кластера."""
        if self.strategy.mode_name != 'face': 
            return
            
        files = self.get_files_for_cluster(dict(), cluster_id)
        for fname in files:
            record = self.records.get(fname)
            if not record: 
                continue
            for face in record.faces:
                if str(face.cluster_label if face.cluster_label is not None else -1) == cluster_id:
                    face.extra_data['gender_faceonnx'] = gender
