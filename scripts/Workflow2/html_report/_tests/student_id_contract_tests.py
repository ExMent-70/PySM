"""Синтетические проверки student_id-контракта HTML-отчёта."""

from __future__ import annotations

import base64
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest


SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from report_data import (
    load_required_json,
    prepare_matches,
    prepare_portrait_clusters,
)
from run_html_report import ReportGenerator
from student_roster import load_student_roster


def write_roster(root: Path, students: list[dict] | None = None) -> Path:
    path = root / "class.list"
    path.write_text(
        json.dumps(
            {
                "list_id": "A7K3",
                "students": students
                or [
                    {
                        "student_id": "A7K3-S001",
                        "surname": "Иванов",
                        "name": "Иван",
                    },
                    {
                        "student_id": "A7K3-S002",
                        "surname": "О'Коннор",
                        "name": 'Анна "Аня"',
                    },
                    {
                        "student_id": "A7K3-S003",
                        "surname": "Сидоров",
                        "name": "Пётр",
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def face_info(filename: str, face: dict) -> dict:
    return {"filename": filename, "rel_path": f"JPG/{filename}"}


def portrait_data(*faces: tuple[str, int, str | None]) -> dict:
    return {
        filename: {
            "face_count": 1,
            "faces": [{"cluster_label": label, "student_id": student_id}],
        }
        for filename, label, student_id in faces
    }


class RosterAndJsonTests(unittest.TestCase):
    def test_roster_resolves_names_and_rejects_invalid_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            roster = load_student_roster(write_roster(root))
            self.assertEqual(roster.name_for("A7K3-S001"), "Иванов Иван")

            invalid_cases = (
                [
                    {"student_id": "A7K3-S001", "surname": "А", "name": "А"},
                    {"student_id": "A7K3-S001", "surname": "Б", "name": "Б"},
                ],
                [{"student_id": "B7K3-S001", "surname": "А", "name": "А"}],
                [{"student_id": "invalid", "surname": "А", "name": "А"}],
                [{"student_id": "A7K3-S001", "surname": "", "name": "А"}],
            )
            for students in invalid_cases:
                with self.subTest(students=students), self.assertRaises(ValueError):
                    load_student_roster(write_roster(root, students))

    def test_missing_or_damaged_analysis_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing = root / "missing.json"
            with self.assertRaises(FileNotFoundError):
                load_required_json(missing)
            broken = root / "broken.json"
            broken.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_required_json(broken)


class PortraitTests(unittest.TestCase):
    def test_cluster_gets_student_id_and_name_from_roster(self):
        with tempfile.TemporaryDirectory() as tmp:
            roster = load_student_roster(write_roster(Path(tmp)))
            data = portrait_data(
                ("b.jpg", 0, "A7K3-S001"),
                ("a.jpg", 0, "A7K3-S001"),
                ("noise.jpg", -1, None),
            )
            clusters, used = prepare_portrait_clusters(data, roster, face_info)
            self.assertEqual(clusters["0"]["display_name"], "Иванов Иван")
            self.assertEqual(clusters["0"]["student_id"], "A7K3-S001")
            self.assertEqual(
                [item["filename"] for item in clusters["0"]["files"]],
                ["a.jpg", "b.jpg"],
            )
            self.assertIsNone(clusters["-1"]["student_id"])
            self.assertEqual(used, {"A7K3-S001"})

    def test_missing_unknown_mixed_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            roster = load_student_roster(write_roster(Path(tmp)))
            cases = (
                portrait_data(("a.jpg", 0, None)),
                portrait_data(("a.jpg", 0, "A7K3-S999")),
                portrait_data(
                    ("a.jpg", 0, "A7K3-S001"),
                    ("b.jpg", 0, "A7K3-S002"),
                ),
                portrait_data(
                    ("a.jpg", 0, "A7K3-S001"),
                    ("b.jpg", 1, "A7K3-S001"),
                ),
            )
            for data in cases:
                with self.subTest(data=data), self.assertRaises(ValueError):
                    prepare_portrait_clusters(data, roster, face_info)


class MatchesTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.roster = load_student_roster(write_roster(self.root))
        self.ref_data = portrait_data(
            ("portrait0.jpg", 0, "A7K3-S001"),
            ("portrait1.jpg", 1, "A7K3-S002"),
        )
        self.clusters, _ = prepare_portrait_clusters(
            self.ref_data, self.roster, face_info
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_photos_are_grouped_by_cluster_and_filename_without_mutating_source(self):
        def assigned(distance):
            return {"matched_portrait_cluster_label": 0, "student_id": "A7K3-S001",
                    "match_distance": distance}

        target = {
            "group.jpg": {
                "face_count": 5,
                "faces": [
                    assigned(0.43), assigned(None), assigned(0.123456),
                    {"matched_portrait_cluster_label": 1, "student_id": "A7K3-S002"},
                    {},
                ],
                "removed_faces": [assigned(0.01)],
            }
        }
        original = deepcopy((target, self.clusters))
        prepared = prepare_matches(target, self.clusters, self.roster, lambda name: f"JPG/{name}")
        self.assertEqual((target, self.clusters), original)
        self.assertEqual(prepared["0"]["display_name"], "Иванов Иван")
        self.assertEqual(prepared["0"]["student_id"], "A7K3-S001")
        self.assertEqual(prepared["0"]["group_photos"], [{
            "filename": "group.jpg", "rel_path": "JPG/group.jpg", "num_faces": 3,
            "min_distance": 0.1235, "confidence": 0.1235,
            "assignment_text": "Мин. расстояние: 0.1235 · Есть ручные назначения",
        }])
        self.assertEqual(prepared["1"]["group_photos"][0]["num_faces"], 1)

    def test_empty_and_unassigned_photos_are_not_rendered(self):
        for target in ({}, {"unknown.jpg": {"face_count": 2, "faces": [{}, {}]}}):
            self.assertEqual(prepare_matches(target, self.clusters, self.roster, str), {})

    def test_invalid_assignments_are_rejected(self):
        for label, student_id in ((0, "A7K3-S002"), (1, None), (2, "A7K3-S001"), (True, "A7K3-S002")):
            target = {"group.jpg": {"faces": [{
                "matched_portrait_cluster_label": label, "student_id": student_id,
            }]}}
            with self.subTest(label=label, student_id=student_id), self.assertRaises(ValueError):
                prepare_matches(target, self.clusters, self.roster, str)

    def test_manual_cluster_requires_consistent_face_identity_and_links(self):
        face = {
            "matched_portrait_cluster_label": 32,
            "student_id": "A7K3-S003",
            "manual_person_cluster": True,
        }
        for changes in (
            {"manual_person_cluster": False},
            {"manual_person_cluster": "false"},
            {"matched_portrait_cluster_label": None},
            {"student_id": "A7K3-S001"},
            {"student_id": "A7K3-S999"},
            {"student_id": "XXXX-S001"},
        ):
            target = {"group.jpg": {"image_type": "group", "faces": [{**face, **changes}]}}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                prepare_matches(target, self.clusters, self.roster, str)

        for changes in ({"student_id": "A7K3-S002"}, {"matched_portrait_cluster_label": 33}):
            target = {"a.jpg": {"faces": [face]}, "b.jpg": {"faces": [{**face, **changes}]}}
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                prepare_matches(target, self.clusters, self.roster, str)


    def test_manual_cluster_cannot_reuse_portrait_label_even_for_same_student(self):
        face = {
            "matched_portrait_cluster_label": 0,
            "student_id": "A7K3-S001",
            "manual_person_cluster": True,
        }
        target = {"group.jpg": {"face_count": 2, "faces": [face, {}]}}
        with self.assertRaisesRegex(ValueError, "номер ручного кластера 0"):
            prepare_matches(target, self.clusters, self.roster, str)

    def test_manual_assignment_to_portrait_is_not_a_manual_cluster(self):
        target = {}
        for filename, distance in (("manual.jpg", None), ("zero.jpg", 0.0), ("auto.jpg", 0.12345)):
            face = {"matched_portrait_cluster_label": 0, "student_id": "A7K3-S001"}
            if distance is not None:
                face["match_distance"] = distance
            target[filename] = {"face_count": 2, "faces": [face, {}]}
        original = deepcopy(target)
        result = prepare_matches(target, self.clusters, self.roster, str)["0"]
        self.assertFalse(result["manual_cluster"])
        self.assertEqual(target, original)
        self.assertEqual(
            [item["assignment_text"] for item in result["group_photos"]],
            ["Назначено кластеру вручную", "Мин. расстояние: 0.0000", "Мин. расстояние: 0.1235"],
        )


class RenderingTests(unittest.TestCase):
    def test_manual_cluster_in_same_and_cross_session_reports(self):
        from PySide6.QtGui import QColor, QImage

        for cross_session in (False, True):
            with self.subTest(cross_session=cross_session), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = root / "Analysis_STREET"
                ref = root / "Analysis_SCHOOL" if cross_session else target
                (target / "JPG").mkdir(parents=True)
                ref.mkdir(exist_ok=True)
                roster = load_student_roster(write_roster(root))
                portraits = portrait_data(("p.jpg", 0, "A7K3-S001"), ("noise.jpg", -1, None))
                face = {
                    "matched_portrait_cluster_label": 32, "student_id": "A7K3-S003",
                    "manual_person_cluster": True, "bbox": [130, 30, 170, 70],
                }
                groups = {
                    "missing.jpg": {"image_type": "group", "face_count": 1, "faces": [face]},
                    "group.jpg": {
                        "face_count": 2, "original_shape": [100, 200],
                        "faces": [{"bbox": [30, 30, 70, 70]}, face],
                    },
                }
                files = {
                    target / "info_faces.json": groups if cross_session else {**portraits, **groups},
                }
                if cross_session:
                    files[ref / "info_faces.json"] = portraits
                for path, data in files.items():
                    path.write_text(json.dumps(data), encoding="utf-8")
                before = {path: path.read_bytes() for path in files}
                # Уменьшенная копия: чужое лицо слева, назначенное справа.
                image = QImage(100, 50, QImage.Format.Format_RGB32)
                image.fill(QColor("red"))
                for y in range(50):
                    for x in range(50, 100):
                        image.setPixelColor(x, y, QColor("blue"))
                self.assertTrue(image.save(str(target / "JPG" / "group.jpg")))

                generator = ReportGenerator(target, ref, roster)
                html = generator.run().read_text(encoding="utf-8")
                self.assertEqual(before, {path: path.read_bytes() for path in files})
                self.assertNotIn('id="cluster-row-32"', html)
                self.assertIn("Портретные кластеры (1)", html)
                self.assertIn("Ручной кластер · Без эталонного портрета", html)
                self.assertIn("Сидоров Пётр", html)
                self.assertIn("Назначено кластеру вручную", html)
                self.assertNotIn("Мин. расстояние: 0.0000", html)
                self.assertIn('openModal("32", "group", 1)', html)
                encoded = html.split("data:image/jpeg;base64,", 1)[1].split('"', 1)[0]
                crop = QImage.fromData(base64.b64decode(encoded))
                self.assertEqual(crop.size().toTuple(), (150, 150))
                self.assertGreater(crop.pixelColor(75, 75).blue(), 240)
                for title, value in (
                    ("Портретных фото", 2), ("Групповых фото", 2),
                    ("Найдено кластеров (без шума)", 2), ("Портретов помечено как шум", 1),
                    ("Ручных кластеров без портрета", 1), ("Идентифицировано учеников", 2),
                    ("Не использовано записей списка", 1),
                ):
                    self.assertIn(f"{title}:</strong> {value}", html)

    def test_manual_only_report_without_usable_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            roster = load_student_roster(write_roster(target))
            data = {"group.jpg": {"image_type": "group", "face_count": 1, "faces": [{
                "matched_portrait_cluster_label": 0,
                "manual_person_cluster": True, "student_id": "A7K3-S003",
            }]}}
            (target / "info_faces.json").write_text(json.dumps(data), encoding="utf-8")
            html = ReportGenerator(target, target, roster).run().read_text(encoding="utf-8")
            self.assertIn("Миниатюра недоступна", html)
            self.assertIn("Портретные кластеры (0)", html)
            self.assertIn("Совпадения в группах (1)", html)
            self.assertIn("Сидоров Пётр", html)

    def test_report_contains_identity_fields_and_escaped_javascript(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "Analysis_Test"
            (target / "JPG").mkdir(parents=True)
            roster = load_student_roster(write_roster(root))
            data = portrait_data(("portrait.jpg", 0, "A7K3-S002"))
            data["group.jpg"] = {
                "face_count": 2,
                "faces": [
                    {
                        "matched_portrait_cluster_label": 0,
                        "student_id": "A7K3-S002",
                    }
                ],
            }
            (target / "info_faces.json").write_text(
                json.dumps(data, ensure_ascii=False), encoding="utf-8"
            )
            legacy = target / "matches_portrait_to_group.json"
            legacy.write_text("{broken", encoding="utf-8")

            report_path = ReportGenerator(target, target, roster).run()
            html = report_path.read_text(encoding="utf-8")
            self.assertEqual(legacy.read_text(encoding="utf-8"), "{broken")
            self.assertIn("Совпадения в группах (1)", html)
            self.assertIn("О&#39;Коннор Анна &#34;Аня&#34;", html)
            self.assertIn("Student ID: A7K3-S002", html)
            self.assertIn("Cluster ID: 0", html)
            self.assertIn("\\u0027", html)
            self.assertNotIn("child_name", html)
            self.assertFalse(list(target.glob(".face_clustering_report.html.*.tmp")))

    def test_cross_session_uses_reference_portraits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "ref"
            target = root / "target"
            ref.mkdir()
            target.mkdir()
            roster = load_student_roster(write_roster(root))
            (ref / "info_faces.json").write_text(
                json.dumps(portrait_data(("portrait.jpg", 0, "A7K3-S001"))),
                encoding="utf-8",
            )
            (target / "info_faces.json").write_text("{}", encoding="utf-8")
            context = ReportGenerator(target, ref, roster)._prepare_data()
            self.assertTrue(context["is_cross_session"])
            self.assertEqual(context["portrait_clusters"]["0"]["student_id"], "A7K3-S001")
            self.assertEqual(context["summary"]["unused_students"], 2)

    def test_cross_session_uses_only_current_group_assignments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "Analysis_SCHOOL"
            target = root / "Analysis_STREET"
            ref.mkdir()
            target.mkdir()
            roster = load_student_roster(write_roster(root))
            group = {"image_type": "group", "face_count": 1, "faces": [{
                "student_id": "A7K3-S001", "matched_portrait_cluster_label": 0,
                "match_distance": 0.231,
            }]}
            school = portrait_data(("school.jpg", 0, "A7K3-S001"))
            school["school_group.jpg"] = group
            street = portrait_data(("street.jpg", 0, "A7K3-S001"))
            street["street_group.jpg"] = group
            for folder, records in ((ref, school), (target, street)):
                (folder / "info_faces.json").write_text(json.dumps(records), encoding="utf-8")
            context = ReportGenerator(target, ref, roster)._prepare_data()
            portrait = context["portrait_clusters"]["0"]
            self.assertEqual(portrait["files"][0]["filename"], "school.jpg")
            self.assertEqual(portrait["student_id"], "A7K3-S001")
            photos = context["matches"]["0"]["group_photos"]
            self.assertEqual([p["filename"] for p in photos], ["street_group.jpg"])
            self.assertEqual(photos[0]["assignment_text"], "Мин. расстояние: 0.2310")
            self.assertEqual(context["summary"]["total_group_photos"], 1)


class MergedSessionReportTests(unittest.TestCase):
    """Проверяет передачу назначений из photo_session_merge в готовый HTML."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ref = root / "Analysis_SCHOOL"
        self.target = root / "Analysis_STREET"
        for folder in (self.ref, self.target):
            (folder / "JPG").mkdir(parents=True)
        students = [
            {"student_id": f"A7K3-S{i:03d}", "surname": surname, "name": "Иван"}
            for i, surname in enumerate(
                ("Иванов", "Петров", "Сидоров", "Кузнецов", "Смирнов"), start=1
            )
        ]
        roster = load_student_roster(write_roster(root, students))
        self.generator = ReportGenerator(self.target, self.ref, roster)

    def write_sessions(self, school, street):
        for folder, data in ((self.ref, school), (self.target, street)):
            (folder / "info_faces.json").write_text(json.dumps(data), encoding="utf-8")

    def test_merged_portraits_and_manual_clusters(self):
        from scripts.Workflow2.Tools.photo_session_merge._lib.merge import merge_records

        school = portrait_data(("ivanov.jpg", 0, "A7K3-S001"), ("kuznetsov.jpg", 1, "A7K3-S004"))
        school["school_group.jpg"] = {"image_type": "group", "face_count": 1, "faces": [
            {"student_id": "A7K3-S005", "matched_portrait_cluster_label": 9, "manual_person_cluster": True},
        ]}
        base = {"street.jpg": {"image_type": "group", "face_count": 4, "faces": [
            {"student_id": "A7K3-S001", "matched_portrait_cluster_label": 0},
            {"student_id": "A7K3-S002", "matched_portrait_cluster_label": 4, "manual_person_cluster": True},
            {"student_id": "A7K3-S003", "matched_portrait_cluster_label": 5, "manual_person_cluster": True},
            {"student_id": "A7K3-S004", "matched_portrait_cluster_label": 1},
        ]}}
        incoming = portrait_data(
            ("petrov2.jpg", 3, "A7K3-S002"), ("petrov1.jpg", 3, "A7K3-S002"),
            ("kuznetsov_local.jpg", 7, "A7K3-S004"), ("unused.jpg", 8, "A7K3-S005"),
            ("noise.jpg", -1, None),
        )
        incoming["street_02.jpg"] = {"image_type": "group", "face_count": 2, "faces": [
            {"student_id": "A7K3-S001", "matched_portrait_cluster_label": 0},
            {"student_id": "A7K3-S003", "matched_portrait_cluster_label": 6, "manual_person_cluster": True},
        ]}
        merged, _ = merge_records(base, incoming, school)
        self.assertNotIn("manual_person_cluster", merged["street.jpg"]["faces"][1])
        self.write_sessions(school, merged)
        inputs = [folder / "info_faces.json" for folder in (self.ref, self.target)]
        before = [path.read_bytes() for path in inputs]
        html = self.generator.run().read_text(encoding="utf-8")
        self.assertEqual(before, [path.read_bytes() for path in inputs])
        self.assertIn("../Analysis_SCHOOL/JPG/ivanov.jpg", html)
        self.assertIn("../Analysis_SCHOOL/JPG/kuznetsov.jpg", html)
        self.assertIn("JPG/petrov1.jpg", html)
        self.assertIn("JPG/petrov2.jpg", html)
        self.assertNotIn("Analysis_SCHOOL/JPG/petrov", html)
        for excluded in ("kuznetsov_local.jpg", "school_group.jpg", "unused.jpg", "noise.jpg"):
            self.assertNotIn(excluded, html)
        context = self.generator._prepare_data()
        self.assertEqual(list(context["portrait_clusters"]), ["0", "1", "4"])
        self.assertEqual(context["summary"]["total_portraits"], 4)
        self.assertEqual(context["summary"]["identified_students"], 4)
        self.assertEqual(context["summary"]["manual_cluster_count"], 1)
        self.assertEqual(context["summary"]["total_group_photos"], 2)
        self.assertFalse(context["matches"]["4"]["manual_cluster"])
        self.assertTrue(context["matches"]["5"]["manual_cluster"])
        self.assertEqual(len(context["matches"]["5"]["group_photos"]), 2)

    def test_empty_reference_only_adds_assigned_local_portraits(self):
        street = portrait_data(("used.jpg", 0, "A7K3-S001"), ("unused.jpg", 1, "A7K3-S002"))
        street["group.jpg"] = {"image_type": "group", "face_count": 1, "faces": [{
            "student_id": "A7K3-S001", "matched_portrait_cluster_label": 0,
        }]}
        self.write_sessions({}, street)
        html = self.generator.run().read_text(encoding="utf-8")
        self.assertIn('data-src="JPG/used.jpg"', html)
        self.assertNotIn("unused.jpg", html)

    def test_conflicting_portrait_numbers_without_group_assignments(self):
        self.write_sessions(
            portrait_data(("ref.jpg", 14, "A7K3-S001"), ("other.jpg", 17, "A7K3-S002")),
            portrait_data(("local.jpg", 14, "A7K3-S002")),
        )
        with self.assertRaisesRegex(ValueError, "14.*A7K3-S001.*A7K3-S002"):
            self.generator.run()

    def test_inconsistent_sessions_do_not_replace_existing_report(self):
        school = portrait_data(("school.jpg", 0, "A7K3-S001"))
        report = self.target / "face_clustering_report.html"
        for local, label, student, manual, error in (
            (("local.jpg", 0, "A7K3-S002"), 0, "A7K3-S001", False, "0.*A7K3-S001.*A7K3-S002"),
            (("local.jpg", 4, "A7K3-S001"), 4, "A7K3-S001", False, "A7K3-S001.*0.*4"),
            (("local.jpg", 4, "A7K3-S002"), 4, "A7K3-S003", False, "A7K3-S003.*A7K3-S002"),
            (("local.jpg", 4, "A7K3-S002"), 4, "A7K3-S002", True, "номер ручного кластера 4"),
            (None, 4, "A7K3-S002", False, "нет эталонного портрета"),
        ):
            with self.subTest(error=error):
                report.write_text("previous", encoding="utf-8")
                street = portrait_data(local) if local else {}
                street["group.jpg"] = {"image_type": "group", "face_count": 1, "faces": [{
                    "matched_portrait_cluster_label": label, "student_id": student,
                    "manual_person_cluster": manual,
                }]}
                self.write_sessions(school, street)
                with self.assertRaisesRegex(ValueError, error):
                    self.generator.run()
                self.assertEqual(report.read_text(encoding="utf-8"), "previous")


if __name__ == "__main__":
    unittest.main()
