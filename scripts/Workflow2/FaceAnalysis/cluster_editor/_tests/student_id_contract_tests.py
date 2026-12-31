"""Изолированные проверки student_id без запуска GUI и моделей."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest


SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from _lib.data_manager import ClusterDataManager
from _common.match_candidate import CANDIDATE_KEY, candidate_input_revision
from _lib.data_models import Face, ImageRecord
from _lib.strategies.matches import MatchesModeStrategy, saved_portrait_candidate
from _lib.student_roster import load_student_roster


def write_roster(directory: Path, students: list[dict] | None = None) -> Path:
    path = directory / "class.list"
    data = {
        "list_id": "A7K3",
        "students": students or [
            {"student_id": "A7K3-S001", "surname": "Иванов", "name": "Иван"},
            {"student_id": "A7K3-S002", "surname": "Петрова", "name": "Анна"},
        ],
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def record(filename: str, face: Face, *, group: bool = False) -> ImageRecord:
    return ImageRecord(
        filename=filename,
        faces=[face],
        original_shape=(100, 100),
        image_type="group" if group else "portrait",
        original_image_type="group" if group else "portrait",
        face_count=2 if group else 1,
    )


class StudentRosterTests(unittest.TestCase):
    def test_loads_names_by_student_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            roster = load_student_roster(write_roster(Path(tmp)))
            self.assertEqual(roster.list_id, "A7K3")
            self.assertEqual(roster.name_for("A7K3-S001"), "Иванов Иван")
            self.assertEqual(
                roster.label_for("A7K3-S002"), "Петрова Анна [A7K3-S002]"
            )

    def test_rejects_duplicate_student_id(self):
        students = [
            {"student_id": "A7K3-S001", "surname": "Иванов", "name": "Иван"},
            {"student_id": "A7K3-S001", "surname": "Петров", "name": "Пётр"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "повторяется"):
                load_student_roster(write_roster(Path(tmp), students))

    def test_rejects_mixed_list_id(self):
        students = [
            {"student_id": "B7K3-S001", "surname": "Иванов", "name": "Иван"}
        ]
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "ожидался A7K3"):
                load_student_roster(write_roster(Path(tmp), students))


class FaceModelTests(unittest.TestCase):
    def test_serialization_drops_legacy_names_and_keeps_temp_name(self):
        face = Face.from_dict({
            "bbox": [1, 2, 3, 4],
            "student_id": "A7K3-S001",
            "child_name": "Старое имя",
            "matched_child_name": "Старый match",
            "temp_child_name": "Temp_Cluster_0",
        })
        data = face.to_dict()
        self.assertEqual(data["student_id"], "A7K3-S001")
        self.assertEqual(data["temp_child_name"], "Temp_Cluster_0")
        self.assertNotIn("child_name", data)
        self.assertNotIn("matched_child_name", data)

    def test_rejects_invalid_bbox(self):
        with self.assertRaisesRegex(ValueError, "bbox"):
            Face.from_dict({"bbox": [1, 2, 3]})

    def test_rejects_non_finite_bbox_and_untyped_student_id(self):
        with self.assertRaisesRegex(ValueError, "bbox"):
            Face.from_dict({"bbox": [1, 2, float("nan"), 4]})
        with self.assertRaisesRegex(ValueError, "student_id"):
            Face.from_dict({"bbox": [1, 2, 3, 4], "student_id": []})

    def test_rejects_fractional_face_index(self):
        with self.assertRaisesRegex(ValueError, "face_index"):
            Face.from_dict({"bbox": [1, 2, 3, 4], "face_index": 1.5})

    def test_rejects_filename_path_escape(self):
        payload = {
            "face_count": 1,
            "original_shape": [100, 100],
            "faces": [{"bbox": [1, 2, 3, 4]}],
        }
        for filename in ("../escape.jpg", "folder/escape.jpg", "C:\\escape.jpg"):
            with self.subTest(filename=filename):
                with self.assertRaisesRegex(ValueError, "имя файла"):
                    ImageRecord.from_dict(filename, payload)

    def test_rejects_mismatched_face_count(self):
        with self.assertRaisesRegex(ValueError, "face_count"):
            ImageRecord.from_dict(
                "bad.jpg",
                {
                    "face_count": 2,
                    "original_shape": [100, 100],
                    "faces": [{"bbox": [1, 2, 3, 4]}],
                },
            )

    def test_rejects_fractional_original_shape(self):
        with self.assertRaisesRegex(ValueError, "original_shape"):
            ImageRecord.from_dict(
                "bad.jpg",
                {
                    "face_count": 1,
                    "original_shape": [100.5, 100],
                    "faces": [{"bbox": [1, 2, 3, 4]}],
                },
            )


class DataManagerTests(unittest.TestCase):
    def test_manual_assignment_preserves_candidate_and_its_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = write_roster(root)
            reference, working = root / 'SCHOOL', root / 'STREET'
            for session in (reference, working):
                embeddings = session / '_Embeddings'
                embeddings.mkdir(parents=True)
                (embeddings / 'faces_embeddings.npy').write_bytes(b'unchanged')
                (embeddings / 'faces_index.json').write_text('{}', encoding='utf-8')
            ref_data = {
                'p.jpg': {'face_count': 1, 'original_shape': [100, 100], 'faces': [
                    {'bbox': [1, 2, 3, 4], 'cluster_label': 0, 'student_id': 'A7K3-S001'}]},
                'q.jpg': {'face_count': 1, 'original_shape': [100, 100], 'faces': [
                    {'bbox': [1, 2, 3, 4], 'cluster_label': 1, 'student_id': 'A7K3-S002'}]},
            }
            ref_path = reference / 'info_faces.json'
            ref_path.write_text(json.dumps(ref_data), encoding='utf-8')
            revision = candidate_input_revision(working, reference, ref_data)
            candidate = {'cluster_label': 0, 'student_id': 'A7K3-S001',
                         'distance': 0.4832, 'input_revision': revision}
            path = working / 'info_faces.json'
            path.write_text(json.dumps({
                'g.jpg': {'face_count': 1, 'image_type': 'group', 'original_shape': [100, 100],
                          'faces': [{'bbox': [1, 2, 3, 4], CANDIDATE_KEY: candidate}]}
            }), encoding='utf-8')
            manager = ClusterDataManager(working, reference, mode='matches', student_list_file=roster)
            self.assertEqual(manager.load_data(), (True, ''))
            self.assertEqual(manager.candidate_input_revision, revision)
            manager.assign_manual_match('g.jpg', '1', 'A7K3-S002', 0)
            self.assertTrue(manager.save_data(), manager.last_error)
            saved = json.loads(path.read_text(encoding='utf-8'))['g.jpg']['faces'][0]
            self.assertEqual(saved['matched_portrait_cluster_label'], 1)
            self.assertNotIn('match_distance', saved)
            self.assertEqual(saved[CANDIDATE_KEY], candidate)
            self.assertEqual(manager.load_data(), (True, ''))
            manager.unassign_manual_match('g.jpg', '1')
            self.assertTrue(manager.save_data(), manager.last_error)
            self.assertEqual(manager.load_data(), (True, ''))
            face = manager.records['g.jpg'].faces[0]
            self.assertIsNone(face.extra_data['matched_portrait_cluster_label'])
            self.assertEqual(face.extra_data[CANDIDATE_KEY], candidate)
            self.assertEqual(manager.candidate_input_revision, revision)

            # Смена обложки/геометрии не меняет векторы эталона.
            ref_data['p.jpg']['faces'][0]['bbox'] = [5, 6, 7, 8]
            ref_path.write_text(json.dumps(ref_data), encoding='utf-8')
            self.assertEqual(manager.load_data(), (True, ''))
            self.assertEqual(manager.candidate_input_revision, revision)

            # Изменение другого эталона тоже может повлиять на ближайшего кандидата.
            ref_data['q.jpg']['faces'][0]['cluster_label'] = 2
            ref_path.write_text(json.dumps(ref_data), encoding='utf-8')
            self.assertEqual(manager.load_data(), (True, ''))
            self.assertNotEqual(manager.candidate_input_revision, revision)
            ref_data['q.jpg']['faces'][0]['cluster_label'] = 1
            ref_path.write_text(json.dumps(ref_data), encoding='utf-8')
            (working / '_Embeddings' / 'faces_embeddings.npy').write_bytes(b'replaced vectors')
            self.assertEqual(manager.load_data(), (True, ''))
            self.assertNotEqual(manager.candidate_input_revision, revision)

    def test_face_reclassification_clears_only_affected_face_assignments(self):
        from _lib.strategies.face import FaceModeStrategy
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = write_roster(root)
            def face(index, student, cluster):
                return {'bbox': [1, 2, 3, 4], 'face_index': index, 'student_id': student,
                        'matched_portrait_cluster_label': cluster, 'match_distance': 0.2,
                        'det_score': 0.9}
            data = {
                'group.jpg': {'face_count': 2, 'original_shape': [100, 100],
                              'faces': [face(0, 'A7K3-S001', 0), face(1, 'A7K3-S002', 1)]},
                'other.jpg': {'face_count': 1, 'image_type': 'group', 'original_shape': [100, 100],
                              'faces': [face(0, 'A7K3-S001', 0)]},
                'ref.jpg': {'face_count': 1, 'original_shape': [100, 100],
                            'faces': [{'bbox': [1, 2, 3, 4], 'cluster_label': 0,
                                       'student_id': 'A7K3-S001'}]},
            }
            path = root / 'info_faces.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            manager = ClusterDataManager(root, mode='face', student_list_file=roster)
            self.assertTrue(manager.load_data()[0])
            strategy = FaceModeStrategy()
            strategy.move_images('group', '0', ['group.jpg'], manager.records,
                                 {'group.jpg': 1}, 'A7K3-S001')
            record = manager.records['group.jpg']
            self.assertEqual(record.faces[0].student_id, 'A7K3-S001')
            self.assertIsNone(record.removed_faces[0].student_id)
            for item in record.faces + record.removed_faces:
                self.assertNotIn('matched_portrait_cluster_label', item.extra_data)
                self.assertNotIn('match_distance', item.extra_data)
                self.assertEqual(item.extra_data['det_score'], 0.9)
            self.assertTrue(manager.save_data(), manager.last_error)

            restored = ClusterDataManager(root, mode='face', student_list_file=roster)
            self.assertTrue(restored.load_data()[0])
            strategy.move_images('0', 'group', ['group.jpg'], restored.records)
            self.assertTrue(restored.save_data(), restored.last_error)
            saved = json.loads(path.read_text(encoding='utf-8'))
            for item in saved['group.jpg']['faces']:
                self.assertIsNone(item['student_id'])
                self.assertIsNone(item['cluster_label'])
                self.assertNotIn('matched_portrait_cluster_label', item)
                self.assertNotIn('match_distance', item)
            self.assertEqual(saved['other.jpg']['faces'][0]['matched_portrait_cluster_label'], 0)
            self.assertEqual(saved['other.jpg']['faces'][0]['student_id'], 'A7K3-S001')

            matches = ClusterDataManager(root, mode='matches', student_list_file=roster)
            self.assertTrue(matches.load_data()[0])
            self.assertTrue(matches.save_data(), matches.last_error)
            errors = json.loads((root / 'error_matches.json').read_text(encoding='utf-8'))
            self.assertEqual(next(x for x in errors['unmatched_files'] if x['filename'] == 'group.jpg')['unmatched_count'], 2)

    def test_matches_excludes_unassigned_portraits_and_stale_portrait_matches(self):
        strategy = MatchesModeStrategy()
        unassigned = ImageRecord.from_dict('unassigned.jpg', {
            'face_count': 1, 'image_type': 'portrait', 'original_shape': [100, 100],
            'faces': [{'bbox': [1, 2, 3, 4]}],
        })
        portrait = ImageRecord.from_dict('portrait.jpg', {
            'face_count': 1, 'image_type': 'portrait', 'original_shape': [100, 100],
            'faces': [{'bbox': [1, 2, 3, 4], 'cluster_label': 1,
                       'student_id': 'A7K3-S001', 'matched_portrait_cluster_label': 0}],
        })
        records = {'unassigned.jpg': unassigned, 'portrait.jpg': portrait}
        self.assertEqual(strategy.get_files_for_cluster('error_matches', records), [])
        self.assertEqual(strategy.get_files_for_cluster('0', records), [])
        self.assertEqual(strategy.get_files_for_cluster('1', records), [])

    def test_external_reference_is_cluster_cover_not_current_gallery_photo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working = root / 'working'
            reference = root / 'reference'
            working.mkdir()
            reference.mkdir()
            roster = write_roster(root)
            portrait_face = {'bbox': [1, 2, 3, 4], 'cluster_label': 0, 'student_id': 'A7K3-S001'}
            reference_data = {'reference.jpg': {'face_count': 1, 'original_shape': [100, 100],
                                                'faces': [portrait_face]}}
            working_data = {
                'local.jpg': {'face_count': 1, 'original_shape': [100, 100], 'faces': [portrait_face]},
                'group.jpg': {'face_count': 1, 'image_type': 'group', 'original_shape': [100, 100],
                              'faces': [{'bbox': [1, 2, 3, 4], 'student_id': 'A7K3-S001',
                                         'matched_portrait_cluster_label': 0, 'match_distance': 0.1}]},
            }
            (working / 'info_faces.json').write_text(json.dumps(working_data), encoding='utf-8')
            (reference / 'info_faces.json').write_text(json.dumps(reference_data), encoding='utf-8')
            manager = ClusterDataManager(working, reference, mode='matches', student_list_file=roster)
            self.assertTrue(manager.load_data()[0])
            self.assertIn('reference.jpg', [face.filename for face in manager.get_clusters()['0']])
            self.assertEqual(manager.get_files_for_cluster({}, '0'), ['group.jpg'])
            self.assertTrue(manager.save_data(), manager.last_error)
            saved = json.loads((working / 'info_faces.json').read_text(encoding='utf-8'))
            self.assertNotIn('reference.jpg', saved)
            self.assertEqual(saved['group.jpg']['faces'][0]['matched_portrait_cluster_label'], 0)
            self.assertFalse((working / 'matches_portrait_to_group.json').exists())

    def test_matches_gallery_excludes_portraits_and_keeps_group_photos(self):
        strategy = MatchesModeStrategy()
        portrait = ImageRecord.from_dict('portrait.jpg', {
            'face_count': 1, 'original_shape': [100, 100],
            'faces': [{'bbox': [1, 2, 3, 4], 'cluster_label': 0, 'student_id': 'A7K3-S001'}],
        })
        group = ImageRecord.from_dict('group.jpg', {
            'face_count': 1, 'image_type': 'group', 'original_shape': [100, 100],
            'faces': [{'bbox': [1, 2, 3, 4], 'student_id': 'A7K3-S001',
                       'matched_portrait_cluster_label': 0, 'match_distance': 0.1}],
        })
        records = {'portrait.jpg': portrait, 'group.jpg': group}
        self.assertEqual(strategy.get_files_for_cluster('0', records), ['group.jpg'])
        outputs = strategy.build_save_outputs(records, {'json_path': Path('info_faces.json')})
        self.assertEqual(set(outputs), {Path('error_matches.json')})
        self.assertEqual(outputs[Path('error_matches.json')]['total'], 0)
        strategy.move_images('0', 'error_matches', ['portrait.jpg'], records)
        self.assertEqual(portrait.faces[0].student_id, 'A7K3-S001')

    def test_manual_group_type_survives_save_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = write_roster(root)
            path = root / 'info_faces.json'
            path.write_text(json.dumps({
                'noise.jpg': {'face_count': 1, 'original_shape': [100, 100],
                              'faces': [{'bbox': [1, 2, 3, 4], 'cluster_label': -1}]},
            }), encoding='utf-8')
            manager = ClusterDataManager(root, mode='face', student_list_file=roster)
            self.assertTrue(manager.load_data()[0])
            manager.strategy.move_images('-1', 'group', ['noise.jpg'], manager.records)
            self.assertIn('group', manager.get_clusters())
            self.assertTrue(manager.save_data(), manager.last_error)
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['noise.jpg']['image_type'], 'group')

            restored = ClusterDataManager(root, mode='face', student_list_file=roster)
            self.assertTrue(restored.load_data()[0])
            self.assertIn('group', restored.get_clusters())
            self.assertNotIn('-1', restored.get_clusters())
            self.assertEqual(restored.records['noise.jpg'].face_count, 1)

            matches = ClusterDataManager(root, mode='matches', student_list_file=roster)
            self.assertTrue(matches.load_data()[0])
            self.assertIn('noise.jpg', matches.get_files_for_cluster({}, 'error_matches'))

    def test_legacy_type_is_inferred_and_not_persisted_as_manual(self):
        for count in (1, 2):
            with self.subTest(count=count):
                data = {'face_count': count, 'original_shape': [100, 100],
                        'faces': [{'bbox': [1, 2, 3, 4]} for _ in range(count)]}
                item = ImageRecord.from_dict('legacy.jpg', data)
                self.assertEqual(item.image_type, 'portrait' if count == 1 else 'group')
                self.assertNotIn('image_type', item.to_dict())

    def test_manual_portrait_type_and_removed_faces_survive_round_trip(self):
        from _lib.strategies.face import FaceModeStrategy
        item = ImageRecord.from_dict('group.jpg', {
            'face_count': 2, 'original_shape': [100, 100],
            'faces': [{'bbox': [1, 2, 3, 4]}, {'bbox': [5, 6, 7, 8]}],
        })
        FaceModeStrategy().move_images('group', '0', ['group.jpg'],
                                       {'group.jpg': item}, {'group.jpg': 1}, 'A7K3-S001')
        restored = ImageRecord.from_dict('group.jpg', item.to_dict())
        self.assertEqual(restored.image_type, 'portrait')
        self.assertEqual(restored.image_type_override, 'portrait')
        self.assertEqual(len(restored.faces), 1)
        self.assertEqual(len(restored.removed_faces), 1)
        self.assertEqual(restored.faces[0].student_id, 'A7K3-S001')
        FaceModeStrategy().move_images('0', 'group', ['group.jpg'], {'group.jpg': restored})
        grouped = ImageRecord.from_dict('group.jpg', restored.to_dict())
        self.assertEqual(grouped.image_type, 'group')
        self.assertEqual(len(grouped.faces), 2)
        self.assertEqual(len(grouped.removed_faces), 0)

    def test_rejects_invalid_explicit_type(self):
        with self.assertRaisesRegex(ValueError, 'image_type'):
            ImageRecord.from_dict('bad.jpg', {
                'face_count': 1, 'original_shape': [100, 100],
                'faces': [{'bbox': [1, 2, 3, 4]}], 'image_type': 'invalid',
            })

    def test_optional_roster_resolves_student_name_in_location_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(
                root,
                mode="location",
                student_list_file=write_roster(root),
            )

            self.assertEqual(manager.student_name("A7K3-S001"), "Иванов Иван")

    def test_non_cleaning_modes_require_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            for mode in ("face", "location", "matches"):
                with self.subTest(mode=mode):
                    with self.assertRaisesRegex(ValueError, f"Для режима {mode}"):
                        ClusterDataManager(root, mode=mode)

    def test_location_mode_rejects_missing_explicit_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            with self.assertRaises(FileNotFoundError):
                ClusterDataManager(
                    root,
                    mode="location",
                    student_list_file=root / "missing.list",
                )

    def test_cleaning_mode_does_not_require_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            manager = ClusterDataManager(root, mode="cleaning")

            self.assertIsNone(manager.student_roster)

    def test_cleaning_mode_ignores_missing_explicit_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            manager = ClusterDataManager(
                root,
                mode="cleaning",
                student_list_file=root / "missing.list",
            )

            self.assertIsNone(manager.student_roster)

    def test_unassigned_portrait_cluster_blocks_final_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode="face", student_list_file=write_roster(root))
            manager.records = {
                "a.jpg": record("a.jpg", Face([0, 0, 1, 1], 0, None))
            }

            self.assertFalse(manager.save_data())
            self.assertIn("не имеет student_id", manager.last_error)
            self.assertFalse((root / "info_faces.json").exists())

    def test_duplicate_student_between_portrait_clusters_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode="face", student_list_file=write_roster(root))
            manager.records = {
                "a.jpg": record("a.jpg", Face([0, 0, 1, 1], 0, "A7K3-S001")),
                "b.jpg": record("b.jpg", Face([0, 0, 1, 1], 1, "A7K3-S001")),
            }
            with self.assertRaisesRegex(ValueError, "назначен кластерам"):
                manager.validate_student_ids()

    def test_available_students_excludes_assigned_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode="face", student_list_file=write_roster(root))
            manager.records = {
                "a.jpg": record("a.jpg", Face([0, 0, 1, 1], 0, "A7K3-S001"))
            }
            self.assertEqual(
                [student.student_id for student in manager.available_students()],
                ["A7K3-S002"],
            )

    def test_standard_save_writes_only_student_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode="face", student_list_file=write_roster(root))
            face = Face.from_dict({
                "bbox": [0, 0, 1, 1],
                "cluster_label": 0,
                "student_id": "A7K3-S001",
                "child_name": "Устаревшее имя",
            })
            manager.records = {"a.jpg": record("a.jpg", face)}
            self.assertTrue(manager.save_data())
            saved = json.loads((root / "info_faces.json").read_text(encoding="utf-8"))
            saved_face = saved["a.jpg"]["faces"][0]
            self.assertEqual(saved_face["student_id"], "A7K3-S001")
            self.assertNotIn("child_name", saved_face)
            self.assertFalse(list(root.glob(".info_faces.json.*.tmp")))


class MatchesTests(unittest.TestCase):
    def test_unassign_only_selected_face_and_save_consistent_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode='matches', student_list_file=write_roster(root))
            manager.candidate_input_revision = 'current'
            candidate = {
                'cluster_label': 0, 'student_id': 'A7K3-S001', 'distance': 0.40123,
                'input_revision': 'current',
            }
            victim = Face([0, 0, 10, 10], student_id='A7K3-S002', face_index=1, extra_data={
                'matched_portrait_cluster_label': 5, 'manual_person_cluster': True,
                'match_distance': 0.1, 'nearest_portrait_candidate': candidate,
            })
            retained = Face([20, 0, 30, 10], student_id='A7K3-S001', face_index=0, extra_data={
                'matched_portrait_cluster_label': 0, 'match_distance': 0.2,
            })
            manager.records = {
                'group.jpg': ImageRecord('group.jpg', [victim, retained], (100, 100),
                                         image_type='group', face_count=2),
                'ref.jpg': record('ref.jpg', Face([0, 0, 10, 10], cluster_label=0, student_id='A7K3-S001')),
            }
            victim.commit_changes()
            retained.commit_changes()
            self.assertEqual(manager.get_files_for_cluster({}, '5'), ['group.jpg'])
            self.assertEqual(manager.get_files_for_cluster({}, 'error_matches'), [])
            self.assertTrue(manager.unassign_face_match('group.jpg', 0))
            self.assertFalse(manager.unassign_face_match('group.jpg', 0))
            self.assertFalse(manager.unassign_face_match('ref.jpg', 0))
            self.assertFalse(manager.unassign_face_match('group.jpg', -1))
            self.assertEqual(manager.records['group.jpg'].faces, [victim, retained])
            self.assertIsNone(victim.student_id)
            self.assertIsNone(victim.extra_data['matched_portrait_cluster_label'])
            self.assertEqual(victim.extra_data['nearest_portrait_candidate'], candidate)
            self.assertNotIn('manual_person_cluster', victim.extra_data)
            self.assertNotIn('match_distance', victim.extra_data)
            self.assertTrue(victim.is_changed)
            self.assertFalse(retained.is_changed)
            self.assertEqual(manager.get_files_for_cluster({}, '0'), ['group.jpg'])
            self.assertEqual(manager.get_files_for_cluster({}, 'error_matches'), ['group.jpg'])
            self.assertNotIn('5', manager.get_clusters())
            self.assertTrue(manager.save_data(), manager.last_error)

            saved = json.loads((root / 'info_faces.json').read_text(encoding='utf-8'))
            group = saved['group.jpg']['faces']
            self.assertEqual(group[0]['face_index'], 1)
            self.assertEqual(group[0]['bbox'], [0, 0, 10, 10])
            self.assertEqual(group[0]['nearest_portrait_candidate'], candidate)
            self.assertIsNone(group[0]['matched_portrait_cluster_label'])
            self.assertEqual(group[1]['matched_portrait_cluster_label'], 0)
            self.assertFalse((root / 'matches_portrait_to_group.json').exists())
            errors = json.loads((root / 'error_matches.json').read_text(encoding='utf-8'))
            self.assertEqual(errors['unmatched_files'][0]['unmatched_count'], 1)
            self.assertEqual(errors['unmatched_files'][0]['faces'], [
                {'face_index': 0, 'nearest_match_distance': 0.4012},
            ])

    def test_historical_distance_after_unassignment_is_only_for_report(self):
        candidate = {
            'cluster_label': 0, 'student_id': 'A7K3-S001',
            'distance': 0.38254, 'input_revision': 'old',
        }
        face = Face([0, 0, 10, 10], student_id='A7K3-S001', extra_data={
            CANDIDATE_KEY: candidate.copy(), 'matched_portrait_cluster_label': 0,
            'match_distance': 0.38254,
        })
        photo = record('group.jpg', face, group=True)
        strategy = MatchesModeStrategy()
        self.assertTrue(strategy.unassign_face(photo, 0))
        for revision in ('new', None):
            with self.subTest(revision=revision):
                self.assertIsNone(saved_portrait_candidate(face, revision))
                outputs = strategy.build_save_outputs(
                    {'group.jpg': photo}, {'json_path': Path('info_faces.json')},
                    candidate_revision=revision,
                )
                report = outputs[Path('error_matches.json')]
                self.assertEqual(report['unmatched_files'][0]['faces'], [
                    {'face_index': 0, 'nearest_match_distance': 0.3825},
                ])
                self.assertNotIn('match_distance', face.extra_data)
                self.assertEqual(face.extra_data[CANDIDATE_KEY], candidate)
                self.assertIsNone(face.student_id)

    def test_error_report_prefers_current_candidate_over_match_distance(self):
        candidate = {
            'cluster_label': 0, 'student_id': 'A7K3-S001',
            'distance': 0.48324, 'input_revision': 'current',
        }
        cases = (
            (candidate, 'current', 0.4832),
            ({**candidate, 'input_revision': 'stale'}, 'current', 0.72),
            (candidate, None, 0.72),
            ({**candidate, 'distance': True}, 'current', 0.72),
            ({**candidate, 'distance': float('inf')}, 'current', 0.72),
        )
        path = Path('info_faces.json')
        strategy = MatchesModeStrategy()
        for hint, revision, expected in cases:
            with self.subTest(hint=hint, revision=revision):
                face = Face([0, 0, 10, 10], extra_data={CANDIDATE_KEY: hint, 'match_distance': 0.72})
                output = strategy.build_save_outputs(
                    {'group.jpg': record('group.jpg', face, group=True)}, {'json_path': path},
                    candidate_revision=revision,
                )
                errors = output[path.with_name('error_matches.json')]
                self.assertEqual(errors['unmatched_files'][0]['faces'][0]['nearest_match_distance'], expected)

    def test_reassigning_same_cluster_tracks_distance_and_saves_both_json_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = write_roster(root)
            manager = ClusterDataManager(root, mode='matches', student_list_file=roster)
            face = Face([0, 0, 10, 10], student_id='A7K3-S001', extra_data={
                'matched_portrait_cluster_label': 0, 'match_distance': 0.17,
            })
            manager.records = {
                'group.jpg': ImageRecord('group.jpg', [face], (100, 100), image_type='group',
                                         image_type_override='group', face_count=1),
                'ref.jpg': record('ref.jpg', Face([0, 0, 10, 10], cluster_label=0, student_id='A7K3-S001')),
            }
            self.assertTrue(manager.save_data(), manager.last_error)
            reloaded = ClusterDataManager(root, mode='matches', student_list_file=roster)
            self.assertEqual(reloaded.load_data(), (True, ''))
            self.assertFalse(reloaded.has_changes())
            self.assertTrue(reloaded.unassign_face_match('group.jpg', 0))
            reloaded.assign_manual_match('group.jpg', '0', 'A7K3-S001', 0)
            face = reloaded.records['group.jpg'].faces[0]
            self.assertEqual(face.student_id, face.original_student_id)
            self.assertEqual(face.extra_data['matched_portrait_cluster_label'], face.original_matched_label)
            self.assertTrue(reloaded.has_changes())
            self.assertTrue(reloaded.save_data(), reloaded.last_error)
            self.assertFalse(reloaded.has_changes())

            main = json.loads((root / 'info_faces.json').read_text(encoding='utf-8'))
            self.assertFalse((root / 'matches_portrait_to_group.json').exists())
            errors = json.loads((root / 'error_matches.json').read_text(encoding='utf-8'))
            self.assertNotIn('match_distance', main['group.jpg']['faces'][0])
            self.assertEqual(main['group.jpg']['faces'][0]['student_id'], 'A7K3-S001')
            self.assertEqual(errors['total'], 0)
            self.assertEqual(errors['unmatched_files'], [])

    def test_unassign_does_not_clear_second_face_with_same_cluster_label(self):
        strategy = MatchesModeStrategy()
        expected = {'matched_portrait_cluster_label': 0, 'match_distance': 0.2}
        first = Face([0, 0, 10, 10], student_id='A7K3-S001', extra_data=expected.copy())
        second = Face([20, 0, 30, 10], student_id='A7K3-S001', extra_data=expected.copy())
        group = ImageRecord('same.jpg', [first, second], (100, 100), image_type='group', face_count=2)
        self.assertTrue(strategy.unassign_face(group, 1))
        self.assertEqual(first.student_id, 'A7K3-S001')
        self.assertEqual(first.extra_data, expected)
        self.assertIsNone(second.student_id)

    def test_unassigned_single_face_group_with_legacy_label_can_be_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode='matches', student_list_file=write_roster(root))
            face = Face([0, 0, 10, 10], cluster_label=3, student_id='A7K3-S001',
                        extra_data={'matched_portrait_cluster_label': 0})
            manager.records = {
                'group.jpg': ImageRecord('group.jpg', [face], (100, 100), image_type='group',
                                         image_type_override='group', face_count=1),
                'ref.jpg': record('ref.jpg', Face([0, 0, 10, 10], cluster_label=0, student_id='A7K3-S001')),
            }
            self.assertTrue(manager.unassign_face_match('group.jpg', 0))
            self.assertTrue(manager.save_data(), manager.last_error)
            saved = json.loads((root / 'info_faces.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['group.jpg']['image_type'], 'group')
            self.assertEqual(saved['group.jpg']['faces'][0]['cluster_label'], 3)
            self.assertIsNone(saved['group.jpg']['faces'][0]['student_id'])

    def test_manual_person_cluster_survives_save_reload_and_assignments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = write_roster(root)
            manager = ClusterDataManager(root, mode='matches', student_list_file=roster)
            portrait = Face([0, 0, 1, 1], cluster_label=0, student_id='A7K3-S001')
            face = Face([0, 0, 1, 1])
            second = Face([0, 0, 1, 1])
            manager.records = {'ref.jpg': record('ref.jpg', portrait),
                               'a.jpg': record('a.jpg', face, group=True),
                               'b.jpg': record('b.jpg', second, group=True)}
            manager.records['a.jpg'].image_type_override = 'group'
            manager.records['b.jpg'].image_type_override = 'group'
            cid = manager.create_manual_person_cluster('a.jpg', 0, 'A7K3-S002')
            self.assertEqual(cid, '1')
            manager.assign_manual_match('b.jpg', cid, 'A7K3-S002', 0)
            self.assertTrue(second.extra_data['manual_person_cluster'])
            self.assertTrue(manager.save_data(), manager.last_error)
            loaded = ClusterDataManager(root, mode='matches', student_list_file=roster)
            self.assertTrue(loaded.load_data()[0])
            self.assertEqual(set(loaded.get_files_for_cluster({}, cid)), {'a.jpg', 'b.jpg'})
            self.assertEqual(loaded.get_clusters()[cid][0].student_id, 'A7K3-S002')
            self.assertEqual(loaded.available_students(), ())
            loaded.unassign_manual_match('a.jpg', cid)
            self.assertIn(cid, loaded.get_clusters())
            loaded.unassign_manual_match('b.jpg', cid)
            self.assertNotIn(cid, loaded.get_clusters())

    def test_cannot_create_second_cluster_for_student(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode='matches', student_list_file=write_roster(root))
            manager.records = {'a.jpg': record('a.jpg', Face([0, 0, 1, 1]), group=True),
                               'b.jpg': record('b.jpg', Face([0, 0, 1, 1]), group=True)}
            manager.create_manual_person_cluster('a.jpg', 0, 'A7K3-S001')
            with self.assertRaises(ValueError):
                manager.create_manual_person_cluster('b.jpg', 0, 'A7K3-S001')
            self.assertIsNone(manager.records['b.jpg'].faces[0].student_id)

    def test_reference_collision_is_rejected_on_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manager = ClusterDataManager(root, mode='matches', student_list_file=write_roster(root))
            manager.records = {'a.jpg': record('a.jpg', Face([0, 0, 1, 1]), group=True)}
            manager.records['a.jpg'].image_type_override = 'group'
            manager.create_manual_person_cluster('a.jpg', 0, 'A7K3-S002')
            self.assertTrue(manager.save_data(), manager.last_error)
            data = json.loads((root / 'info_faces.json').read_text(encoding='utf-8'))
            data['ref.jpg'] = record('ref.jpg', Face([0, 0, 1, 1], cluster_label=0,
                                                     student_id='A7K3-S001')).to_dict()
            (root / 'info_faces.json').write_text(json.dumps(data), encoding='utf-8')
            ok, message = manager.load_data()
            self.assertFalse(ok)
            self.assertIn('конфликтует', message)

    def test_existing_duplicate_is_preserved_on_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = write_roster(root)
            manager = ClusterDataManager(root, mode='matches', student_list_file=roster)
            first = Face([0, 0, 1, 1], student_id='A7K3-S001',
                         extra_data={'matched_portrait_cluster_label': 0, 'match_distance': 0.1})
            second = Face([2, 0, 3, 1], student_id='A7K3-S001',
                          extra_data={'matched_portrait_cluster_label': 0, 'match_distance': 0.2})
            ref = Face([0, 0, 1, 1], cluster_label=0, student_id='A7K3-S001')
            manager.records = {
                'ref.jpg': record('ref.jpg', ref),
                'group.jpg': ImageRecord('group.jpg', [first, second], (100, 100),
                                         image_type='group', face_count=2),
            }
            self.assertTrue(manager.save_data(), manager.last_error)
            saved = json.loads((root / 'info_faces.json').read_text(encoding='utf-8'))
            self.assertEqual([face['student_id'] for face in saved['group.jpg']['faces']],
                             ['A7K3-S001', 'A7K3-S001'])

    def test_second_manual_assignment_is_rejected_without_touching_existing_data(self):
        strategy = MatchesModeStrategy()
        first = Face([0, 0, 1, 1], student_id='A7K3-S001',
                     extra_data={'matched_portrait_cluster_label': 0, 'match_distance': 0.12})
        second = Face([2, 0, 3, 1])
        other = Face([0, 0, 1, 1])
        records = {
            'same.jpg': ImageRecord('same.jpg', [first, second], (100, 100), face_count=2, image_type='group'),
            'other.jpg': ImageRecord('other.jpg', [other], (100, 100), face_count=1, image_type='group'),
        }
        strategy.move_images('error_matches', '0', ['same.jpg', 'other.jpg'], records,
                             {'same.jpg': 1, 'other.jpg': 0}, 'A7K3-S001')
        self.assertIsNone(second.student_id)
        self.assertNotIn('matched_portrait_cluster_label', second.extra_data)
        self.assertEqual(first.student_id, 'A7K3-S001')
        self.assertEqual(first.extra_data['match_distance'], 0.12)
        self.assertEqual(other.student_id, 'A7K3-S001')

    def test_duplicate_student_id_is_blocked_even_with_different_cluster_label(self):
        strategy = MatchesModeStrategy()
        first = Face([0, 0, 1, 1], student_id='A7K3-S001',
                     extra_data={'matched_portrait_cluster_label': 3})
        second = Face([2, 0, 3, 1])
        item = ImageRecord('same.jpg', [first, second], (100, 100), face_count=2, image_type='group')
        strategy.move_images('error_matches', '0', ['same.jpg'], {'same.jpg': item},
                             {'same.jpg': 1}, 'A7K3-S001')
        self.assertIsNone(second.student_id)

    def test_assignment_and_unassignment_copy_and_clear_student_id(self):
        strategy = MatchesModeStrategy()
        group_face = Face([0, 0, 1, 1])
        records = {"group.jpg": record("group.jpg", group_face, group=True)}
        strategy.move_images(
            "error_matches", "0", ["group.jpg"], records,
            {"group.jpg": 0}, "A7K3-S001"
        )
        self.assertEqual(group_face.student_id, "A7K3-S001")
        self.assertEqual(group_face.extra_data["matched_portrait_cluster_label"], 0)
        strategy.move_images("0", "error_matches", ["group.jpg"], records)
        self.assertIsNone(group_face.student_id)
        self.assertIsNone(group_face.extra_data["matched_portrait_cluster_label"])

    def test_error_report_excludes_matched_faces_and_rounds_distances(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = load_student_roster(write_roster(root))
            strategy = MatchesModeStrategy()
            strategy.set_student_roster(roster)
            portrait = Face([0, 0, 1, 1], 0, "A7K3-S001")
            matched = Face([0, 0, 1, 1], student_id="A7K3-S001")
            matched.extra_data.update({
                "matched_portrait_cluster_label": 0,
                "match_distance": 0.15727099315993642,
            })
            records = {
                "portrait.jpg": record("portrait.jpg", portrait),
                "group.jpg": record("group.jpg", matched, group=True),
                "unknown.jpg": record("unknown.jpg", Face([0, 0, 1, 1], extra_data={
                    "match_distance": 0.789123,
                }), group=True),
            }
            outputs = strategy.build_save_outputs(
                records,
                {"json_path": root / "info_faces.json"},
            )
            self.assertEqual(set(outputs), {root / "error_matches.json"})
            report = outputs[root / "error_matches.json"]
            self.assertEqual(report["total"], 1)
            self.assertEqual(report["unmatched_files"], [{
                "filename": "unknown.jpg",
                "unmatched_count": 1,
                "faces": [{"face_index": 0, "nearest_match_distance": 0.7891}],
            }])


if __name__ == "__main__":
    unittest.main()
