
import logging
from math import isfinite
from typing import Dict, List, Optional
from pathlib import Path
from collections import defaultdict

from _common.match_candidate import CANDIDATE_KEY
from ..data_models import ImageRecord, Face
from .base import EditorStrategy, natural_sort_key

logger = logging.getLogger(__name__)


def saved_portrait_candidate(face: Face, revision: Optional[str]) -> Optional[dict]:
    """Возвращает только подсказку для загруженной версии эталонов и векторов."""
    candidate = face.extra_data.get(CANDIDATE_KEY)
    if not (revision and isinstance(candidate, dict)
            and candidate.get('input_revision') == revision
            and type(candidate.get('cluster_label')) is int
            and isinstance(candidate.get('student_id'), str)):
        return None
    distance = candidate.get('distance')
    if type(distance) in (float, int) and isfinite(distance):
        return candidate
    return None


def has_assigned_person(record: ImageRecord, cluster_id: Optional[str], student_id: str = "",
                        exclude_index: Optional[int] = None) -> bool:
    """Проверяет наличие другого лица, уже назначенного тому же ученику."""
    for index, face in enumerate(record.faces):
        if index == exclude_index:
            continue
        label = face.extra_data.get('matched_portrait_cluster_label')
        if cluster_id is not None and label is not None and str(label) == str(cluster_id):
            return True
        if student_id and face.student_id == student_id:
            return True
    return False


def _clear_match(face: Face) -> None:
    """Снимает привязку, не меняя исходные данные и подсказку эталона."""
    face.extra_data['matched_portrait_cluster_label'] = None
    face.extra_data.pop('manual_person_cluster', None)
    face.extra_data.pop('match_distance', None)
    face.student_id = None


class MatchesModeStrategy(EditorStrategy):
    @property
    def mode_name(self) -> str:
        return "matches"

    def get_window_title(self, session_name: str) -> str:
        return f"Сопоставление (Портреты -> Группы) - {session_name}"
    
    def get_name_prefix(self, cluster_id: str) -> str:
        if cluster_id.isdigit(): return f"{int(cluster_id):02d}-"
        return ""

    def normalize_cluster_name(self, name: str) -> str:
        if name and '-' in name and name.split('-', 1)[0].isdigit(): 
            return name.split('-', 1)[1].strip()
        return name

    def get_clusters(self, records: Dict[str, ImageRecord]) -> Dict[str, List[Face]]:
        clusters: Dict[str, List[Face]] = defaultdict(list)
        for record in records.values():
            if record.image_type == 'portrait' and record.faces:
                face = record.faces[0]
                cid = str(face.cluster_label if face.cluster_label is not None else -1)
                
                if cid in ["-1", "group"]: continue
                
                prefix = self.get_name_prefix(cid)
                label = self.student_label(face.student_id) or f"Cluster {cid}"
                cname = prefix + label
                
                face.effective_name = cname
                face.filename = record.filename
                clusters[cid].append(face)
        # Ручной кластер не имеет портрета: его представителем служит лицо
        # на групповой фотографии текущей съёмки.
        for record in records.values():
            if record.image_type != 'group':
                continue
            for face in record.faces:
                cid = face.extra_data.get('matched_portrait_cluster_label')
                if not face.extra_data.get('manual_person_cluster') or cid is None:
                    continue
                cid = str(cid)
                face.effective_name = self.get_name_prefix(cid) + (self.student_label(face.student_id) or f"Cluster {cid}")
                face.filename = record.filename
                clusters[cid].append(face)
        return dict(clusters)

    def _build_files_cache(self, records: Dict[str, ImageRecord]) -> Dict[str, List[str]]:
        cache = defaultdict(set)
        for filename, record in records.items():
            # Внешние эталоны задают кластеры и обложки, но не принадлежат текущей съёмке.
            if any(face.extra_data.get('is_reference') for face in record.faces):
                continue
            is_group_record = record.image_type == 'group'
            if is_group_record:
                if any(f.extra_data.get('matched_portrait_cluster_label') is None for f in record.faces):
                    cache["error_matches"].add(filename)
            
            if is_group_record:
                for face in record.faces:
                    lbl = face.extra_data.get('matched_portrait_cluster_label')
                    if lbl is not None:
                        cache[str(lbl)].add(filename)
        return {k: sorted(list(v), key=natural_sort_key) for k, v in cache.items()}

    def unassign_face(self, record: ImageRecord, face_index: int) -> bool:
        """Возвращает в «Неопознанные» одно лицо по позиции в записи снимка."""
        if record.image_type != 'group' or not 0 <= face_index < len(record.faces):
            return False
        face = record.faces[face_index]
        if face.is_trash or face.extra_data.get('matched_portrait_cluster_label') is None:
            return False
        _clear_match(face)
        self.invalidate_cache()
        return True

    def move_images(self, source_id: str, target_id: str, filenames: List[str], 
                    records: Dict[str, ImageRecord], 
                    face_selection_map: Optional[Dict[str, int]] = None,
                    target_name: Optional[str] = None) -> None:
        
        self.invalidate_cache()
        if target_id == "error_matches":
            for fname in filenames:
                record = records.get(fname)
                if record:
                    if record.image_type == 'portrait' and record.faces and record.faces[0].cluster_label not in (None, -1):
                        continue
                    for face in record.faces:
                        if source_id.isdigit():
                             if str(face.extra_data.get('matched_portrait_cluster_label')) == source_id:
                                 _clear_match(face)
            return

        new_id_val = int(target_id) if target_id.isdigit() else None
        target_student_id = target_name or None
        
        if new_id_val is None: return

        manual_cluster = any(
            face.extra_data.get('manual_person_cluster')
            and str(face.extra_data.get('matched_portrait_cluster_label')) == target_id
            for record in records.values() for face in record.faces
        )
        for fname in filenames:
            record = records.get(fname)
            if not record: continue
            if record.image_type == 'portrait' and record.faces and record.faces[0].cluster_label not in (None, -1):
                continue
            
            idx = -1
            if face_selection_map and fname in face_selection_map:
                idx = face_selection_map[fname]
            else:
                for i, f in enumerate(record.faces):
                    if f.extra_data.get('matched_portrait_cluster_label') is None:
                        idx = i; break
            
            if 0 <= idx < len(record.faces):
                if has_assigned_person(record, target_id, target_student_id or '', idx):
                    continue
                face = record.faces[idx]
                face.extra_data['matched_portrait_cluster_label'] = new_id_val
                if manual_cluster:
                    face.extra_data['manual_person_cluster'] = True
                else:
                    face.extra_data.pop('manual_person_cluster', None)
                face.student_id = target_student_id
                face.extra_data.pop('matched_child_name', None)
                # Ручное назначение не измеряет расстояние до эталона.
                face.extra_data.pop('match_distance', None)

    def rename_cluster(self, cluster_id: str, new_name: str, records: Dict[str, ImageRecord]) -> None:
        self.invalidate_cache()

    def build_save_outputs(
        self,
        records: Dict[str, ImageRecord],
        paths_config: Dict[str, Path],
        *,
        candidate_revision: Optional[str] = None,
    ) -> Dict[Path, object]:
        json_path = paths_config.get("json_path")
        if not json_path:
            raise ValueError("Не задан путь основного JSON-файла.")
        
        work_dir = json_path.parent
        matches_path = work_dir / "matches_portrait_to_group.json"
        error_path = work_dir / "error_matches.json"
        
        output_matches = dict()
        clusters = self.get_clusters(records)
        sorted_ids = sorted(clusters.keys(), key=lambda x: int(x) if x.isdigit() else 9999)
        
        for cid in sorted_ids:
            if cid in ["-1", "group"]: continue
            files = self.get_files_for_cluster(cid, records)
            reference_student_id = clusters[cid][0].student_id if clusters[cid] else None
            if not reference_student_id:
                raise ValueError(f"У эталонного кластера {cid} отсутствует student_id.")
            
            group_photos_data = list()
            for fname in files:
                rec = records[fname]
                if rec.image_type == 'portrait' and rec.faces and rec.faces[0].cluster_label is not None:
                    continue
                min_dist = 0.0
                for f in rec.faces:
                    lbl = f.extra_data.get('matched_portrait_cluster_label')
                    if lbl is not None and str(lbl) == cid:
                        if f.student_id != reference_student_id:
                            raise ValueError(
                                f"{fname}: student_id {f.student_id!r} не совпадает с "
                                f"эталонным ID {reference_student_id} кластера {cid}."
                            )
                        min_dist = f.extra_data.get('match_distance', 0.0)
                        break
                
                group_photos_data.append({
                    "filename": fname,
                    "min_distance": round(float(min_dist), 4),
                    "num_faces": 1
                })
            
            output_matches[cid] = {
                "student_id": reference_student_id,
                "group_photos": group_photos_data
            }

        unmatched_files = list()
        total_errors = 0
        for filename, record in records.items():
            is_group_record = record.image_type == 'group'
            if is_group_record:
                unmatched_faces = list()
                for i, face in enumerate(record.faces):
                    if face.extra_data.get('matched_portrait_cluster_label') is None:
                        candidate = saved_portrait_candidate(face, candidate_revision)
                        distance = (candidate['distance'] if candidate is not None
                                    else face.extra_data.get('match_distance', 1.0))
                        unmatched_faces.append({
                            "face_index": i, 
                            "nearest_match_distance": round(float(distance), 4)
                        })
                
                if unmatched_faces:
                    total_errors += len(unmatched_faces)
                    unmatched_files.append({
                        "filename": filename,
                        "unmatched_count": len(unmatched_faces),
                        "faces": unmatched_faces
                    })

        return {
            matches_path: output_matches,
            error_path: {
                "description": "Manually updated via Cluster Editor",
                "unmatched_files": unmatched_files,
                "total": total_errors
            },
        }
