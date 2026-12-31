"""Synthetic contract and real Qt interaction tests for the three stages.

Set PHOTO_SELECTION04_DESKTOP=1 to run the same interactions in visible windows.
No user sessions, workflows, context or photo files are used.
"""

from __future__ import annotations

from argparse import Namespace
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import csv
import hashlib
from html.parser import HTMLParser
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from types import ModuleType
import unittest
from unittest.mock import patch

if not os.environ.get("PHOTO_SELECTION04_DESKTOP"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[5]
SUITE = ROOT / "scripts/Workflow2/Tools/photo_selection2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/Workflow2/Tools"))

from PySide6.QtCore import QPoint, Qt, QTimer, QUrl
from PySide6.QtGui import QImage, QColor
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QHBoxLayout, QHeaderView, QMessageBox, QPlainTextEdit, QPushButton

from photo_selection2._common import assignment_core as core
from photo_selection2._common import copy_service, workers, window_base
from photo_selection2._common.ai_import import validate_ai_response
from photo_selection2._common.config import make_parser
from photo_selection2._common.csv_import import CsvIdentity, read_csv_table, import_table, import_personal_file
from photo_selection2._common.ui_widgets import CsvMappingDialog
from photo_selection2._common.domain import SelectionDocument, ImportEntry
from photo_selection2._common.roster import StudentRecord, StudentRoster, load_roster
from photo_selection2._common.storage import load_document, save_document
from photo_selection2._common.signatures import file_signature
from photo_selection2._common.student_location_table import PHOTOS_ROLE, StudentLocationTable
from photo_selection2.selection_import._lib.app import ImportWindow
from photo_selection2.selection_import._lib import app as import_app
from photo_selection2.selection_import._lib.analysis_validation import SelectionAnalysis
from photo_selection2.selection_copy._lib import runner as copy_runner
from photo_selection2.selection_assignments._lib.app import AssignmentsWindow

# Only the original photo_selection and the core it actually uses are references.
from scripts.Workflow2.FaceAnalysis._common import photo_selection_core as original_core
from scripts.Workflow2.FaceAnalysis._common import photo_selection_copy as original_copy


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def snapshot(path):
    """Compare file contents without depending on the temporary root."""
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file() and ".thumbnails" not in p.parts}


class StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)
        from pysm_lib import theme_api
        theme_api.apply_theme_to_app(cls.app)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.analysis = self.root / "Analysis_SCHOOL"
        self.source = self.root / "Capture"
        self.dest = self.root / "Selects"
        self.list_file = self.root / "Класс.list"
        for folder in (self.analysis, self.source, self.dest):
            folder.mkdir()
        write_json(self.list_file, {"list_id": "A7K3", "students": [
            {"student_id": "A7K3-S001", "surname": "Иванова", "name": "Анна", "rank": "ученик", "alpha_order": 1},
            {"student_id": "A7K3-S002", "surname": "Петров", "name": "Иван", "rank": "ученик", "alpha_order": 2},
        ]})
        self.roster = load_roster(self.list_file)
        self.selection = self.analysis / "photo_selection.json"
        self.assignment = self.dest / "photo_assignments.json"
        self.document = SelectionDocument("A7K3", "Класс", "SCHOOL")
        self.document.apply("A7K3-S001", ["901256"], source="manual")
        save_document(self.selection, self.document)
        self.info = {
            "IMG_901256.jpg": {"filename": "IMG_901256.jpg", "location_name": "portrait", "faces": [{"student_id": "A7K3-S001"}]},
            "IMG_901270.jpg": {"filename": "IMG_901270.jpg", "location_name": "group_photo_01", "faces": [{"student_id": "A7K3-S001"}, {"student_id": "A7K3-S002"}]},
        }
        write_json(self.analysis / "info_faces.json", self.info)
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(window_base, "IS_MANAGED_RUN", False))
        self.log_context = self.stack.enter_context(patch.object(window_base, "pysm_context"))
        self.validation_logs = self.log_context.log_html
        self.messages = []
        for name in ("information", "warning", "critical"):
            self.stack.enter_context(patch.object(QMessageBox, name, side_effect=lambda *args: self.messages.append(args[2])))
        self.windows = []
        self.qt_errors = []
        self.stack.enter_context(patch.object(sys, "excepthook", side_effect=lambda *args: self.qt_errors.append(args)))

    def tearDown(self):
        for window in self.windows:
            if hasattr(window, "_worker"):
                self.wait(lambda: window._worker is None)
            with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Discard), \
                 patch.object(ImportWindow, "_confirm_close", return_value=QMessageBox.StandardButton.Discard), \
                 patch.object(AssignmentsWindow, "_confirm_close", return_value=QMessageBox.StandardButton.Discard):
                window.close()
            if hasattr(window, "_image_pipeline"):
                self.wait(lambda: window._image_pipeline.is_closed)
            window.deleteLater()
        self.app.processEvents()
        self.stack.close()
        self.tmp.cleanup()
        self.assertEqual(self.qt_errors, [], "Qt callback raised an unhandled exception")

    def config(self, **overrides):
        values = dict(student_list_file=str(self.list_file), analysis_dir=str(self.analysis),
                      source_dir=str(self.source), dest_dir=str(self.dest), session_name="Класс",
                      photo_session="SCHOOL", exclude_dirs="Masks", on_conflict="skip", mode="copy", layout="flat", title="Проверка Photo Selection 04",
                      message="<p>Инструкция оператора</p>")
        values.update(overrides)
        return Namespace(**values)

    def inputs(self, **overrides):
        values = dict(student_list_file=self.list_file, analysis_dir=self.analysis,
                      source_dir=self.source, dest_dir=self.dest, exclude_dirs=("Masks",))
        values.update(overrides)
        return values

    def build_plan(self):
        return core.build_assignments(
            student_list_file=self.list_file, analysis_dir=self.analysis, dest_dir=self.dest,
        )

    def photo_snapshot(self):
        return {key: value for key, value in snapshot(self.dest).items()
                if key not in {"photo_assignments.json", "photo_assignments.json.bak"}}

    def copy_config(self):
        """Use the same minimal contract as a fresh copying instance in PySM."""
        return make_parser("selection_copy").parse_args([
            "--analysis_dir", str(self.analysis), "--source_dir", str(self.source),
            "--dest_dir", str(self.dest),
        ])

    def wait(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            QTest.qWait(10)
            # Yield Python's GIL as well as Qt events to filesystem-heavy workers.
            time.sleep(0.001)
        self.assertTrue(predicate(), "Background operation did not complete")

    def open_window(self, cls, config=None):
        window = cls(config or self.config())
        self.windows.append(window)
        window.show()
        QTest.qWait(30)
        if hasattr(window, "_worker"):
            self.wait(lambda: window._worker is None)
            self.assertIsNotNone(window.state.build_result, self.messages)
        return window

    def test_import_displays_current_session_shoot_order_from_context(self):
        before_list = self.list_file.read_bytes()
        before_selection = self.selection.read_bytes()

        class Context:
            is_managed = True
            def get_structured(self, key, default=None):
                values = {
                    "wf_student_ids_order.SCHOOL_ids_order": ["A7K3-S002", "A7K3-S001"],
                    "wf_student_ids_order.STUDIO_ids_order": ["A7K3-S001"],
                }
                return values.get(key, default)

        with patch.object(import_app, "pysm_context", Context()):
            window = self.open_window(ImportWindow)
        window._show_student_report(0)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+2")
        window._show_student_report(1)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+1")
        self.assertEqual(self.list_file.read_bytes(), before_list)
        self.assertEqual(self.selection.read_bytes(), before_selection)

    def test_import_partial_order_and_invalid_context_are_nonblocking(self):
        class Context:
            is_managed = True
            def __init__(self, value):
                self.value = value
            def get_structured(self, key, default=None):
                return self.value

        with patch.object(import_app, "pysm_context", Context(["A7K3-S002"])):
            window = self.open_window(ImportWindow)
        window._show_student_report(0)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+—")
        window._show_student_report(1)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+1")

        with patch.object(import_app, "pysm_context", Context(["A7K3-S999"])):
            invalid_window = self.open_window(ImportWindow)
        invalid_window._show_student_report(0)
        self.assertIn("Порядок съёмки недоступен", invalid_window.import_result.toPlainText())
        self.assertIn("A7K3-S999", invalid_window.import_result.toPlainText())
        self.assertEqual(invalid_window.table.rowCount(), 2)

    def test_import_uses_explicit_photo_session_not_other_context_section(self):
        class Context:
            is_managed = True
            def get_structured(self, key, default=None):
                values = {
                    "wf_student_ids_order.SCHOOL_ids_order": ["A7K3-S002", "A7K3-S001"],
                    "wf_student_ids_order.STUDIO_ids_order": ["A7K3-S001"],
                }
                return values.get(key, default)

        studio = self.root / "Analysis_STUDIO"
        studio.mkdir()
        with patch.object(import_app, "pysm_context", Context()):
            window = self.open_window(ImportWindow, self.config(photo_session="STUDIO", analysis_dir=str(studio)))
        window._show_student_report(0)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+1")
        window._show_student_report(1)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+—")

    def test_import_missing_session_uses_alphabetical_numbers(self):
        class Context:
            is_managed = True
            def get_structured(self, key, default=None):
                return default

        with patch.object(import_app, "pysm_context", Context()):
            window = self.open_window(ImportWindow)
        window._show_student_report(0)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+1")
        window._show_student_report(1)
        self.assertRegex(window.import_result.toPlainText(), r"Порядок съёмки\s+2")

    def click(self, window, title):
        button = next(b for b in window.findChildren(QPushButton) if b.text() == title)
        QTest.mouseClick(button, Qt.MouseButton.LeftButton)
        if hasattr(window, "_worker"):
            self.wait(lambda: window._worker is None)

    def image(self, path, color="steelblue"):
        path.parent.mkdir(parents=True, exist_ok=True)
        image = QImage(240, 180, QImage.Format.Format_RGB32)
        image.fill(QColor(color))
        self.assertTrue(image.save(str(path)))

    def file(self, relative, content=b"raw"):
        path = self.source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def worker(self, operation, **overrides):
        args = self.inputs(**overrides)
        request = workers.BuildRequest(**args, assignment_path=self.assignment,
            selection_signature=file_signature(self.selection), session_name="Класс", photo_session="SCHOOL")
        worker = workers.PhotoSelectionOperationWorker(request, operation)
        outcomes, errors = [], []
        worker.completed.connect(outcomes.append)
        worker.failed.connect(errors.append)
        worker.run()
        self.assertFalse(errors, errors)
        self.assertEqual(len(outcomes), 1)
        return outcomes[0]

    def copy_now(self, config=None):
        """Run the production noninteractive copy stage and capture its report."""
        output, errors = io.StringIO(), io.StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = copy_runner.run_copy(config or self.copy_config())
        self.assertEqual(code, 0, output.getvalue() + errors.getvalue())
        return output.getvalue()


    def test_save_revalidates_analysis_and_destination_before_publication(self):
        self.image(self.dest / "IMG_901256.jpg")
        result = self.build_plan()
        self.assignment.write_bytes(b"previous assignments")
        self.info["IMG_901256.jpg"]["location_name"] = "changed"
        write_json(self.analysis / "info_faces.json", self.info)
        with self.assertRaises(ValueError):
            core.save_assignments(self.assignment, result)
        self.assertEqual(self.assignment.read_bytes(), b"previous assignments")

        self.info["IMG_901256.jpg"]["location_name"] = "portrait"
        write_json(self.analysis / "info_faces.json", self.info)
        result = self.build_plan()
        self.image(self.dest / "IMG_901270.jpg")
        with self.assertRaises(ValueError):
            core.save_assignments(self.assignment, result)
        self.assertEqual(self.assignment.read_bytes(), b"previous assignments")

    def test_only_album_photos_and_plan_are_used(self):
        from psd_tools import PSDImage

        legacy = self.analysis / "photo_assignments.json"
        legacy.write_bytes(b"obsolete")
        self.image(self.source / "PH_IMG_901270.jpg")
        self.image(self.analysis / "JPG/IMG_901256.jpg")
        self.assertIn("assignment_layout_file_missing",
                      {i.code for i in core.publishability_issues(self.build_plan())})
        target = self.dest / "retouched_901256.PSD"
        PSDImage.new("RGB", (100, 80)).save(target)
        self.image(self.dest / "Base_901256.jpg")
        self.image(self.dest / "A_901256.JPEG")
        (self.dest / "901256.CR3").touch()
        config = self.config()
        del config.source_dir, config.exclude_dirs
        window = self.open_window(AssignmentsWindow, config)
        self.assertEqual(window._find_preview("901256"), target)
        self.click(window, "Создать план вёрстки")
        self.assertEqual(json.loads(self.assignment.read_bytes())["assignments"],
                         {"A7K3-S001": {"portrait": ["901256"]}})
        self.assertEqual(legacy.read_bytes(), b"obsolete")

    def test_preview_prefers_jpg_then_filename_without_changing_the_plan(self):
        target = self.dest / "IMG_901256.JPG"
        for path in (self.dest / "A_901256.jpeg", self.dest / "IMG_901256_База.jpg", target):
            self.image(path)
        window = self.open_window(AssignmentsWindow)
        self.assertEqual(window._find_preview("901256"), target)

    def test_save_cannot_bypass_destination_inventory(self):
        self.image(self.dest / "IMG_901256.jpg")
        result = self.build_plan()
        result.destination_inventory = None
        with self.assertRaisesRegex(ValueError, "Проверка целевых файлов"):
            core.save_assignments(self.assignment, result)
        self.assertFalse(self.assignment.exists())

    def test_analysis_change_during_json_write_preserves_previous_plan(self):
        self.image(self.dest / "IMG_901256.jpg")
        result = self.build_plan()
        self.assignment.write_bytes(b"previous plan")
        dump = core.json.dump

        def change_analysis_during_write(*args, **kwargs):
            dump(*args, **kwargs)
            self.info["IMG_901256.jpg"]["location_name"] = "changed"
            write_json(self.analysis / "info_faces.json", self.info)

        with patch.object(core.json, "dump", side_effect=change_analysis_during_write):
            with self.assertRaises(ValueError):
                core.save_assignments(self.assignment, result)
        self.assertEqual(self.assignment.read_bytes(), b"previous plan")
        self.assertFalse(list(self.analysis.glob("*.tmp")))

    def test_location_uses_actual_metadata_not_unknown_client_selection(self):
        self.document.apply("A7K3-S001", ["999999"], source="manual")
        save_document(self.selection, self.document)
        self.image(self.dest / "old/IMG_999999.jpg")
        result = self.build_plan()
        self.assertEqual(result.records["999999"].location, "unknown")
        self.assertEqual(result.assignment_payload()["assignments"]["A7K3-S001"]["unknown"], ["999999"])


    def test_analysis_export_variants_copy_and_move(self):
        """Numbered export variants must not block either transfer mode."""
        variant = "IMG_901256_1.jpg"
        self.info[variant] = dict(self.info["IMG_901256.jpg"], filename=variant)
        write_json(self.analysis / "info_faces.json", self.info)
        originals = [self.file("IMG_901256.jpg", b"base"), self.file(variant, b"variant")]
        before = self.selection.read_bytes()
        self.copy_now()
        self.assertTrue(all(path.exists() for path in originals))
        for path in originals:
            self.assertEqual((self.dest / path.name).read_bytes(), path.read_bytes())
        config = self.copy_config()
        config.mode = "move"
        config.on_conflict = "overwrite"
        self.copy_now(config)
        self.assertTrue(all(not path.exists() for path in originals))
        self.assertEqual(self.selection.read_bytes(), before)

    def test_analysis_variants_merge_recognition_for_assignments(self):
        """Photographer assignments retain recognition from each export variant."""
        variant = "PH_IMG_901256_1.jpg"
        self.info[variant] = dict(self.info["IMG_901256.jpg"], filename=variant,
                                 faces=[{"student_id": "A7K3-S002"}])
        write_json(self.analysis / "info_faces.json", self.info)
        self.file(variant)
        self.copy_now()
        result = self.build_plan()
        self.assertFalse(result.has_errors, result.issues)
        self.assertEqual(result.assignments["A7K3-S001"], ["901256"])
        self.assertEqual(result.assignments["A7K3-S002"], ["901256"])

    def test_analysis_variant_names_and_order(self):
        """Only the six-digit number and location define metadata identity."""
        names = ["IMG_901256.jpg", "IMG_901256_1.jpg", "img_901256_2.JPEG",
                 "PH_IMG_901256 (1).psd", "ph_IMG_901256.NEF",
                 "IMG_901256База.jpg", "IMG_901256Донор.jpg", "IMG_901256бБаза.jpg",
                 "ДругоеИмя_901256произвольнаяПометка.jpg"]
        for ordered in (names, list(reversed(names))):
            with self.subTest(order=ordered):
                issues = []
                records = core._build_records({name: {"filename": name, "location_name": "portrait"}
                                               for name in ordered}, issues)
                self.assertEqual(issues, [])
                self.assertEqual(list(records), ["901256"])

    def test_analysis_conflicting_locations_still_block_transfer(self):
        """One number with different locations must never silently pick a folder."""
        source = self.file("IMG_901256.jpg")
        for name, location in (("OTHER_901256.jpg", "group_photo_01"),
                               ("IMG_901256_1.jpg", "group_photo_01")):
            with self.subTest(name=name, location=location):
                info = dict(self.info)
                info[name] = {"filename": name, "location_name": location}
                write_json(self.analysis / "info_faces.json", info)
                config = self.copy_config()
                config.mode = "move"
                output = io.StringIO()
                with redirect_stdout(output), redirect_stderr(io.StringIO()):
                    self.assertEqual(copy_runner.run_copy(config), 1)
                self.assertIn("IMG_901256.jpg", output.getvalue())
                self.assertIn(name, output.getvalue())
                self.assertTrue(source.exists())
                self.assertEqual(snapshot(self.dest), {})

    def test_number_and_location_merge_copy_and_publish_plan(self):
        """Arbitrary names of one frame retain files and merge recognized students."""
        names = ("IMG_901256.jpg", "IMG_901256База.jpg", "IMG_901256бБаза.jpg",
                 "PH_ДругойПрефикс_901256Донор.jpg")
        for index, name in enumerate(names):
            self.info[name] = {
                "filename": name,
                "location_name": "PORTRAIT" if index % 2 else "portrait",
                "faces": [{"student_id": "A7K3-S001" if index % 2 else "A7K3-S002"}],
            }
            self.file(name, str(index).encode())
        write_json(self.analysis / "info_faces.json", self.info)
        before = snapshot(self.analysis)
        self.copy_now()
        self.assertEqual(snapshot(self.analysis), before)
        for index, name in enumerate(names):
            self.assertEqual((self.dest / name).read_bytes(), str(index).encode())
        outcome = self.worker("build")
        self.assertTrue(outcome.assignment_saved)
        payload = json.loads(self.assignment.read_text(encoding="utf-8"))
        self.assertEqual(payload["assignments"], {
            "A7K3-S001": {"portrait": ["901256"]}, "A7K3-S002": {"portrait": ["901256"]},
        })

    def test_text_variants_ph_prefix_without_client_selection(self):
        """PH_ remains a physical-file selection marker after merging arbitrary names."""
        self.selection.unlink()
        photographer_name = "ph_Произвольное_901256бБаза.jpg"
        self.info[photographer_name] = dict(self.info["IMG_901256.jpg"], filename=photographer_name)
        self.info["IMG_901256Донор.jpg"] = dict(self.info["IMG_901256.jpg"], filename="IMG_901256Донор.jpg")
        write_json(self.analysis / "info_faces.json", self.info)
        self.file("IMG_901256.jpg")
        self.file("IMG_901256Донор.jpg")
        self.copy_now()
        self.assertEqual(snapshot(self.dest), {}, "Metadata PH_ alone must not select files")

        photographer = self.file(photographer_name)
        self.copy_now()
        self.assertEqual({p.name for p in self.dest.iterdir()}, {
            "IMG_901256.jpg", "IMG_901256Донор.jpg", photographer_name,
        })
        photographer.unlink()
        result = copy_runner._calculate(self.copy_config())
        self.assertFalse(result.has_errors, result.issues)
        self.assertTrue(result.records["901256"].photographer_selected,
                        "PH_ in the destination must still mark this frame")
        self.assertFalse(self.selection.exists())

    def test_import_manual_click_without_analysis_or_photo_paths(self):
        self.selection.unlink()
        (self.analysis / "info_faces.json").unlink()
        config = self.config()
        del config.source_dir, config.dest_dir, config.exclude_dirs
        with patch.object(core, "build_assignments", side_effect=AssertionError("Importer scanned photographs")):
            window = self.open_window(ImportWindow, config)
            self.assertFalse(hasattr(window, "_image_pipeline"))
            self.assertFalse(hasattr(window, "view_tabs"))
            self.assertIs(window.main_splitter.widget(0), window.table)
            self.assertEqual([window.table.horizontalHeaderItem(i).text()
                              for i in range(window.table.columnCount())],
                             ["student_id", "Фамилия Имя", "Выбранные номера", "Количество", "Источник"])

            def fill_dialog():
                dialog = self.app.activeModalWidget()
                self.assertIsInstance(dialog, QDialog)
                dialog.findChild(QPlainTextEdit).setPlainText("001234; 901256; 001234")
                dialog.accept()

            QTimer.singleShot(20, fill_dialog)
            self.click(window, "Изменить выбранные номера")
            self.assertFalse(self.selection.exists(), "Editing must not create the selection file")
            self.click(window, "Сохранить")
            self.assertEqual(json.loads(self.selection.read_text(encoding="utf-8"))["students"]["A7K3-S001"]["selected_numbers"], ["001234", "901256"])
            self.assertFalse(self.assignment.exists())
            self.assertIn("Инструкция оператора", window.import_result.toPlainText())
            self.assertNotIn("Инструкция оператора", window._completion_log_html())

    def test_import_clear_and_explicit_empty_answer(self):
        before = self.selection.read_bytes()
        window = self.open_window(ImportWindow)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.click(window, "Очистить")
        self.assertNotIn("A7K3-S001", window.document.students)
        self.assertEqual(self.selection.read_bytes(), before)
        self.assertIsNone(window.table.cellWidget(0, 4))

        def accept_empty_numbers():
            dialog = self.app.activeModalWidget()
            self.assertIsInstance(dialog, QDialog)
            dialog.findChild(QPlainTextEdit).clear()
            dialog.accept()

        QTimer.singleShot(20, accept_empty_numbers)
        self.click(window, "Изменить выбранные номера")
        self.assertEqual(window.table.item(0, 4).toolTip(), "Данные введены вручную")
        self.assertEqual(self.selection.read_bytes(), before)
        self.click(window, "Сохранить")
        record = json.loads(self.selection.read_text())["students"]["A7K3-S001"]
        self.assertEqual(record["selected_numbers"], [])
        self.assertTrue(record["responded"])

    def test_csv_encodings_separators_and_personal_import(self):
        for encoding, delimiter in [("utf-8-sig", ";"), ("utf-16", "\t"), ("cp1251", ",")]:
            with self.subTest(encoding=encoding):
                path = self.root / "input.csv"
                path.write_text(delimiter.join(["ФИО", "Фото", "Ещё"]) + "\n" + delimiter.join(["Иванова Анна", "901256", "901270"]) + "\n", encoding=encoding)
                table = read_csv_table(path)
                entries, unresolved = import_table(table, self.roster, "ФИО", ["Фото", "Ещё"], min_digits=6, max_digits=6, pad_to_digits=0)
                self.assertFalse(unresolved)
                self.assertEqual(entries[0].selected_numbers, ("901256", "901270"))
        personal = self.root / "Иванова Анна.csv"
        personal.write_text("901256\n901270\n", encoding="utf-8")
        self.assertEqual(import_personal_file(personal, self.roster, min_digits=6, max_digits=6).student_id, "A7K3-S001")

    def csv_dialog(self, content, roster=None):
        """Create the mapping dialog against a temporary CSV and a test roster."""
        path = self.root / "table.csv"
        path.write_text(content, encoding="utf-8")
        dialog = CsvMappingDialog(read_csv_table(path), roster or self.roster)
        self.addCleanup(dialog.close)
        return dialog

    def test_csv_multiline_numbers_keep_separate_values(self):
        for delimiter in (";", ",", "\t"):
            with self.subTest(delimiter=delimiter):
                header = delimiter.join(["Фамилия", "Имя", "@portrait"])
                row = delimiter.join(["Иванова", "Анна", '"901256\n001234"'])
                dialog = self.csv_dialog(f"{header}\n{row}\n")
                self.assertEqual(dialog.table.delimiter, delimiter)
                self.assertEqual(dialog.entries[0].selected_numbers, ("901256", "001234"))

    def test_csv_split_preview_auto_columns_and_live_changes(self):
        dialog = self.csv_dialog(
            "Имя;Отчество;Фамилия;@group_photo_01;@portrait;Цитата;Номер заказа\n"
            "Анна;;Иванова;901256;901270;123456;789123\n"
            "Анна;;Иванова;901256;001234;;\n"
        )
        self.assertEqual(dialog.mode.currentData(), "parts")
        self.assertEqual(dialog.example.text(), "Иванова Анна")
        self.assertEqual(len(dialog.entries), 1)
        self.assertEqual(dialog.entries[0].selected_numbers, ("901256", "901270", "001234"))
        self.assertTrue(dialog.import_button.isEnabled())
        checks = dialog.number_checks
        self.assertTrue(checks["Имя"].isHidden())
        checks["@portrait"].click()
        self.assertEqual(dialog.entries[0].selected_numbers, ("901256",))
        name = dialog.fields["name"]
        name.setCurrentIndex(name.findData("Фамилия"))
        self.assertFalse(dialog.import_button.isEnabled())
        self.assertIn("разные столбцы", dialog.preview.toPlainText())
        name.setCurrentIndex(name.findData("Имя"))
        checks["@group_photo_01"].click()
        self.assertFalse(dialog.import_button.isEnabled())
        self.assertEqual(dialog.entries, [])

    def test_csv_photo_checkboxes_follow_theme_and_keep_header_text(self):
        dialog = self.csv_dialog("ФИО;@A&B;@portrait\nИванова Анна;901256;901270\n")
        dialog.show()
        check = dialog.number_checks["@A&B"]
        for color in ("#b5227a", "#22aaee"):
            dialog.setStyleSheet(
                f"QCheckBox::indicator:checked {{ background: {color}; width: 16px; height: 16px; }}"
            )
            self.app.processEvents()
            image = check.grab().toImage()
            scale = image.devicePixelRatio()
            self.assertEqual(image.pixelColor(round(4 * scale), image.height() // 2 - round(4 * scale)).name(), color)
            self.assertTrue(any(
                image.pixelColor(x, y).name() == "#ffffff"
                for x in range(round(4 * scale), round(12 * scale))
                for y in range(image.height() // 2, image.height() // 2 + round(5 * scale))
            ), "Не видна галочка выбранного столбца")
        QTest.mouseClick(check, Qt.MouseButton.LeftButton, pos=QPoint(8, check.height() // 2))
        self.assertEqual(dialog.entries[0].selected_numbers, ("901270",))
        QTest.keyClick(check, Qt.Key.Key_Space)
        self.assertEqual(dialog.entries[0].selected_numbers, ("901256", "901270"))

    def test_csv_split_namesakes_patronymic_and_incomplete_fields(self):
        roster = StudentRoster(self.root / "sample.list", "A7K3", [
            StudentRecord("A7K3-S001", "Семёнов", "Пётр", "Иванович"),
            StudentRecord("A7K3-S002", "Семенов", "Петр", "Петрович"),
            StudentRecord("A7K3-S003", "Семёнов", "Иван", "Петрович"),
        ])
        dialog = self.csv_dialog(
            "Фамилия;Имя;Отчество;Фото\n"
            "СЕМЕНОВ; пётр ;Иванович;901256\n"
            "Семенов;Петр;;901270\n"
            "Семенов;Иван;Иванович;901280\n"
            "Семенов;;;901281\n"
            "Иван;Семенов;;901282\n"
            "Семенов;Иван;;901283\n"
            ";;;901284\n", roster)
        self.assertEqual([entry.student_id for entry in dialog.entries], ["A7K3-S001", "A7K3-S003"])
        self.assertEqual([item["row"] for item in dialog.unresolved], [3, 4, 5, 6, 8])
        self.assertEqual(dialog.unresolved[0]["candidates"], ["A7K3-S001", "A7K3-S002"])
        self.assertIn("Отчество не совпадает", dialog.preview.toPlainText())
        self.assertIn("Не заполнена фамилия или имя", dialog.preview.toPlainText())
        dialog.fields["patronymic"].setCurrentIndex(0)
        self.assertEqual(len(dialog.entries), 1)
        self.assertEqual(dialog.entries[0].student_id, "A7K3-S003")
        self.assertEqual(dialog.entries[0].selected_numbers, ("901280", "901283"))

    def test_csv_strict_id_full_name_and_manual_mapping(self):
        dialog = self.csv_dialog("student_id;ФИО;Фото\nИванова Анна;Анна Иванова;901256\n")
        self.assertEqual(dialog.mode.currentData(), "id")
        self.assertFalse(dialog.import_button.isEnabled())
        self.assertIn("student_id не найден", dialog.preview.toPlainText())
        dialog.mode.setCurrentIndex(dialog.mode.findData("full"))
        self.assertEqual(dialog.entries[0].student_id, "A7K3-S001")
        self.assertTrue(dialog.import_button.isEnabled())
        dialog = self.csv_dialog("Код;Кадры\nA7K3-S002;901270\n")
        dialog.mode.setCurrentIndex(dialog.mode.findData("id"))
        field = dialog.fields["id"]
        field.setCurrentIndex(field.findData("Код"))
        self.assertEqual(dialog.entries[0].student_id, "A7K3-S002")

    def test_csv_duplicate_headers_and_overlapping_fields(self):
        with self.assertRaisesRegex(ValueError, "повторяется заголовок"):
            self.csv_dialog("Имя;Имя;Фото\nАнна;Иванова;901256\n")
        dialog = self.csv_dialog("ФИО;Фото\nИванова Анна;\n")
        self.assertEqual(dialog.mode.currentData(), "full")
        self.assertIn("Пустых ответов", dialog.preview.toPlainText())
        with self.assertRaisesRegex(ValueError, "нельзя использовать"):
            import_table(dialog.table, self.roster, CsvIdentity("full", "ФИО"), ["ФИО"],
                         min_digits=6, max_digits=6)

    def test_csv_preview_and_confirmation_do_not_write_selection(self):
        from PySide6.QtWidgets import QFileDialog

        self.document.apply("A7K3-S002", ["901270"], source="manual")
        save_document(self.selection, self.document)
        before = self.selection.read_bytes()
        window = self.open_window(ImportWindow)
        path = self.root / "table.csv"
        path.write_text("Фамилия;Имя;@portrait\nИванова;Анна;901270\nПетров;;901256\n", encoding="utf-8")
        students = window.document.students
        original = {key: list(record.selected_numbers) for key, record in students.items()}

        def close_mapping():
            dialog = QApplication.activeModalWidget()
            if isinstance(dialog, CsvMappingDialog) and dialog.import_button.isEnabled():
                dialog.import_button.click()
            elif dialog:
                dialog.reject()

        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Cancel) as confirm:
            QTimer.singleShot(0, lambda: QApplication.activeModalWidget().reject())
            window.import_csv()
            confirm.assert_not_called()
            QTimer.singleShot(0, close_mapping)
            window.import_csv()
            confirm.assert_called_once()
            self.assertEqual({key: record.selected_numbers for key, record in students.items()}, original)
            confirm.return_value = QMessageBox.StandardButton.Yes
            QTimer.singleShot(0, close_mapping)
            window.import_csv()
        self.assertEqual(students["A7K3-S001"].selected_numbers, ["901270"])
        self.assertEqual(students["A7K3-S002"].selected_numbers, original["A7K3-S002"])
        self.assertEqual(self.selection.read_bytes(), before)

    def test_selection_import_russian_dialogs_are_scoped_to_the_stage(self):
        from PySide6.QtWidgets import QDialogButtonBox, QFileDialog
        from pysm_lib.gui.ai.manual_json_dialog import AiJsonDialog

        def labels(widget):
            return {button.text().replace("&", "") for button in widget.buttons()}

        def check_dialogs(window_type, config):
            window = self.open_window(window_type, config)
            questions = []

            def cancel_import():
                dialog = self.app.activeModalWidget()
                questions.append(labels(dialog))
                dialog.button(QMessageBox.StandardButton.Cancel).click()

            QTimer.singleShot(10, cancel_import)
            window._apply_entries([ImportEntry("A7K3-S001", ("901270",))], "csv")
            self.assertEqual(questions, [{"Да", "Нет", "Отмена"}])
            self.assertEqual(window.document.students["A7K3-S001"].selected_numbers, ["901256"])
            editor = import_app.SelectedNumbersDialog("Иванова Анна", "", window)
            self.assertEqual(labels(editor.findChild(QDialogButtonBox)), {"ОК", "Отмена"})
            ai = AiJsonDialog(import_app.create_ai_import_request(window.roster), window)
            self.assertEqual(labels(ai.findChild(QDialogButtonBox)), {"Закрыть"})
            files = QFileDialog(window)
            files.setOption(QFileDialog.Option.DontUseNativeDialog)
            self.assertEqual(labels(files.findChild(QDialogButtonBox)), {"Открыть", "Отмена"})
            return 0

        before = self.app.translate("QPlatformTheme", "Cancel")
        with patch.object(import_app, "run_window", side_effect=check_dialogs):
            self.assertEqual(import_app.run_application(self.config()), 0)
        self.assertEqual(self.app.translate("QPlatformTheme", "Cancel"), before)

    def test_csv_ui_import_and_repeated_entries(self):
        window = self.open_window(ImportWindow)
        path = self.root / "Иванова Анна.csv"
        path.write_text("901256\n901270\n", encoding="utf-8")
        from PySide6.QtWidgets import QFileDialog
        with patch.object(QFileDialog, "getOpenFileNames", return_value=([str(path)], "")), \
             patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window.import_personal_csv()
        self.assertEqual(window.document.students["A7K3-S001"].selected_numbers, ["901256", "901270"])
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.No):
            window._apply_entries([ImportEntry("A7K3-S001", ("901270",)), ImportEntry("A7K3-S001", ("001234",))], "csv")
        self.assertEqual(window.document.students["A7K3-S001"].selected_numbers, ["901256", "901270", "001234"])

    def test_import_warns_without_blocking_missing_or_unrecognized_numbers(self):
        before = self.selection.read_bytes()
        self.info["IMG_901280.jpg"] = {"filename": "IMG_901280.jpg", "faces": []}
        self.info["IMG_901256_variant.jpg"] = {
            "filename": "IMG_901256_variant.jpg", "faces": [{"student_id": "A7K3-S002"}]}
        write_json(self.analysis / "info_faces.json", self.info)
        window = self.open_window(ImportWindow)
        entries = [ImportEntry("A7K3-S001", ("901256", "901270", "901280", "001234")),
                   ImportEntry("A7K3-S002", ("901256", "901270"))]
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window._apply_entries(entries, "csv")
        self.assertEqual(self.selection.read_bytes(), before)
        self.click(window, "Сохранить")
        saved = json.loads(self.selection.read_text(encoding="utf-8"))["students"]
        self.assertEqual(saved["A7K3-S001"]["selected_numbers"], list(entries[0].selected_numbers))
        self.assertEqual(saved["A7K3-S002"]["selected_numbers"], list(entries[1].selected_numbers))
        cell = window.table.item(0, 2)
        self.assertIn("901280", cell.toolTip())
        self.assertIn("Иванова Анна", cell.toolTip())
        self.assertNotIn("A7K3-S001", cell.toolTip())
        self.assertIn("001234", cell.toolTip())
        self.assertNotIn("901256", cell.toolTip())
        self.assertNotIn("901270", cell.toolTip())
        self.assertNotEqual(cell.background().style(), Qt.BrushStyle.NoBrush)
        self.app.processEvents()
        image = window.table.viewport().grab(window.table.visualItemRect(cell)).toImage()
        color = cell.foreground().color().name()
        self.assertTrue(any(image.pixelColor(x, y).name() == color
                            for y in range(image.height()) for x in range(image.width())))
        self.assertEqual(window.table.item(1, 2).toolTip(), "")
        report = window.import_result.toPlainText()
        self.assertIn("901280", report)
        self.assertIn("001234", report)
        window._show_student_report(0)
        self.assertIn("не найден на фотографии", window.import_result.toPlainText())
        self.assertIn("Иванова Анна не найден", window.import_result.toPlainText())
        self.assertIn(cell.foreground().color().name(), window.import_result.toHtml())
        self.assertIn("отсутствует в info_faces.json", window.import_result.toPlainText())
        self.info["IMG_901280.jpg"]["faces"] = [{"student_id": "A7K3-S001"}]
        write_json(self.analysis / "info_faces.json", self.info)
        window._refresh_table()
        self.assertNotIn("901280", window.table.item(0, 2).toolTip())

    def test_import_unavailable_analysis_is_nonblocking_and_not_misreported(self):
        path = self.analysis / "info_faces.json"
        for content in (None, "{broken"):
            with self.subTest(content=content):
                if content is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_text(content, encoding="utf-8")
                window = self.open_window(ImportWindow)
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    window._apply_entries([ImportEntry("A7K3-S001", ("001234",))], "csv")
                self.click(window, "Сохранить")
                self.assertEqual(json.loads(self.selection.read_text())["students"]["A7K3-S001"]["selected_numbers"], ["001234"])
                self.assertIn("Проверка по info_faces.json недоступна", window.import_result.toPlainText())
                self.assertNotIn("номер отсутствует", window.import_result.toPlainText())
                self.assertEqual(window.table.item(0, 2).toolTip(), "")

    def test_import_portrait_bounds_use_only_own_portrait_records(self):
        def record(number, location, *people):
            return {"filename": f"IMG_{number}.jpg", "location_name": location,
                    "faces": [{"student_id": sid} for sid in people]}
        first, second = "A7K3-S001", "A7K3-S002"
        info = {
            "last": record("000080", "PORTRAIT_1", first),
            "first": record("000020", "portrait", first),
            "middle": record("000040", "portrait_0", first),
            "group": record("999999", "group_photo_01", first),
            "other": record("000001", "portrait", second),
            "variant": record("000001", "group_photo_01", first),
            "not_a_portrait": record("000002", "portrait_backup", first),
            "wrong": record("900000", "portrait", second),
        }
        write_json(self.analysis / "info_faces.json", info)
        analysis = SelectionAnalysis(self.analysis / "info_faces.json")
        self.assertEqual(analysis.portrait_hint(first, ["900000"]),
                         "Портретные фотографии ученика: с 000020 по 000080.")
        self.assertEqual(analysis.portrait_hint(first, ["000001"]), "",
                         "The existing union-of-variants validation must remain unchanged")
        self.assertEqual(analysis.portrait_hint(first, ["888888"]), "")

    def test_import_portrait_hint_precedes_error_in_student_and_import_reports(self):
        self.info["IMG_901280.jpg"] = {"location_name": "portrait", "faces": []}
        write_json(self.analysis / "info_faces.json", self.info)
        window = self.open_window(ImportWindow)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            window._apply_entries([ImportEntry("A7K3-S001", ("901280",))], "csv")
        hint = "Портретные фотографии ученика: с 901256 по 901256."
        error = "901280: ученик Иванова Анна не найден на фотографии."
        text = window.import_result.toPlainText()
        self.assertLess(text.index(hint), text.index(error))
        window.table.setCurrentCell(1, 1)
        QTest.mouseClick(window.table.viewport(), Qt.MouseButton.LeftButton,
                         pos=window.table.visualItemRect(window.table.item(0, 1)).center())
        self.app.processEvents()
        text = window.import_result.toPlainText()
        self.assertLess(text.index("ПРОВЕРКА ВЫБРАННЫХ НОМЕРОВ"), text.index(hint))
        self.assertLess(text.index(hint), text.index(error))
        self.click(window, "Сохранить")
        self.assertEqual(json.loads(self.selection.read_text())["students"]["A7K3-S001"]["selected_numbers"], ["901280"])

    def test_import_summary_covers_all_students_and_does_not_repeat_on_navigation(self):
        self.document.apply("A7K3-S001", ["888888"], source="manual")
        self.document.apply("A7K3-S002", ["901256", "777777"], source="manual")
        save_document(self.selection, self.document)
        window = self.open_window(ImportWindow)
        self.validation_logs.assert_not_called()
        html = window._completion_log_html()
        for value in ("Иванова Анна", "Петров Иван", "A7K3-S001", "A7K3-S002",
                      "888888", "901256", "777777", "Ошибок: <b>3</b>",
                      "Портретные фотографии ученика в info_faces.json не найдены."):
            self.assertIn(value, html)
        self.assertNotIn("Инструкция оператора", html)
        for row in (1, 0, 1):
            window.table.setCurrentCell(row, 1)
            self.app.processEvents()
        window._refresh_table()
        self.validation_logs.assert_not_called()
        window.document.students.clear()
        window._refresh_table()
        self.validation_logs.assert_not_called()
        self.assertIn("Ошибок: <b>3</b>", window._completion_log_html())
        self.click(window, "Сохранить")
        self.validation_logs.assert_not_called()
        self.assertTrue(window.close())
        self.validation_logs.assert_called_once()
        self.assertIn("Замечаний по выбранным номерам нет", self.validation_logs.call_args.args[0])

    def test_import_summary_refreshes_portrait_range_when_analysis_changes(self):
        self.document.apply("A7K3-S002", ["901256"], source="manual")
        save_document(self.selection, self.document)
        window = self.open_window(ImportWindow)
        self.assertIn("Портретные фотографии ученика в info_faces.json не найдены", window._completion_log_html())
        self.info["IMG_901280.jpg"] = {"location_name": "portrait", "faces": [{"student_id": "A7K3-S002"}]}
        write_json(self.analysis / "info_faces.json", self.info)
        window._refresh_table()
        self.validation_logs.assert_not_called()
        self.assertTrue(window.close())
        self.validation_logs.assert_called_once()
        self.assertIn("с 901280 по 901280", self.validation_logs.call_args.args[0])

    def test_import_summary_escapes_html_and_reports_unavailable_analysis(self):
        roster = json.loads(self.list_file.read_text(encoding="utf-8"))
        roster["students"][0]["name"] = "Анна <А&Б>"
        write_json(self.list_file, roster)
        self.document.apply("A7K3-S001", ["888888"], source="manual")
        save_document(self.selection, self.document)
        window = self.open_window(ImportWindow)
        html = window._completion_log_html()
        self.assertIn("&lt;А&amp;Б&gt;", html)
        self.assertNotIn("<А&Б>", html)
        (self.analysis / "info_faces.json").write_text("{broken", encoding="utf-8")
        window._refresh_table()
        self.validation_logs.assert_not_called()
        self.assertTrue(window.close())
        html = self.validation_logs.call_args.args[0]
        self.assertIn("Проверка по info_faces.json недоступна", html)
        self.assertNotIn("номер отсутствует", html)
        self.assertNotIn("Портретные фотографии", html)

    def test_ai_validation_and_empty_response(self):
        payload = {"matched": [{"student_id": "A7K3-S001", "source_person": "Анна", "selected_numbers": []}], "unresolved": []}
        entries, unresolved = validate_ai_response(payload, self.roster, min_digits=6, max_digits=6)
        self.assertEqual(entries[0].selected_numbers, ())
        self.assertTrue(entries[0].responded)
        payload["matched"][0]["student_id"] = "A7K3-S999"
        with self.assertRaises(ValueError):
            validate_ai_response(payload, self.roster, min_digits=6, max_digits=6)

    def test_foreign_session_is_rejected(self):
        with self.assertRaises(ValueError):
            load_document(self.selection, self.roster, "Другой класс", "SCHOOL")
        with self.assertRaises(ValueError):
            ImportWindow(self.config(photo_session="STREET"))

    def test_parallel_import_does_not_overwrite_external_selection(self):
        first = self.open_window(ImportWindow)
        second = self.open_window(ImportWindow)
        first.document.apply("A7K3-S001", ["901270"], source="manual")
        self.assertTrue(first.save())
        before = self.selection.read_bytes()
        second.document.apply("A7K3-S001", ["001234"], source="manual")
        self.assertFalse(second.save())
        self.assertEqual(self.selection.read_bytes(), before)
        self.assertIn("другим окном", self.messages[-1])

    def test_import_close_dialog_save_discard_and_cancel(self):
        """Exercise the real closing dialog after an import, including its default."""
        for choice in (QMessageBox.StandardButton.Save, QMessageBox.StandardButton.Discard,
                       QMessageBox.StandardButton.Cancel):
            with self.subTest(choice=choice):
                self.validation_logs.reset_mock()
                save_document(self.selection, self.document)
                before = self.selection.read_bytes()
                window = self.open_window(ImportWindow)
                with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
                    window._apply_entries([ImportEntry("A7K3-S001", ("888888",))], "csv")
                self.assertEqual(self.selection.read_bytes(), before)
                self.assertIn("888888", window.import_result.toPlainText())
                self.validation_logs.assert_not_called()
                dialogs = []

                def answer_close():
                    dialog = self.app.activeModalWidget()
                    self.assertIsInstance(dialog, QMessageBox)
                    dialogs.append(dialog.text())
                    self.assertEqual(dialog.button(QMessageBox.StandardButton.Save).text(), "Сохранить")
                    self.assertEqual(dialog.button(QMessageBox.StandardButton.Discard).text(), "Не сохранять")
                    self.assertEqual(dialog.button(QMessageBox.StandardButton.Cancel).text(), "Отмена")
                    self.assertIs(dialog.defaultButton(), dialog.button(QMessageBox.StandardButton.Cancel))
                    QTest.mouseClick(dialog.button(choice), Qt.MouseButton.LeftButton)

                QTimer.singleShot(20, answer_close)
                closed = window.close()
                self.app.processEvents()
                self.assertEqual(dialogs, ["Сохранить изменения перед закрытием?"])
                if choice == QMessageBox.StandardButton.Save:
                    self.assertTrue(closed)
                    self.assertEqual(json.loads(self.selection.read_text())["students"]["A7K3-S001"]["selected_numbers"], ["888888"])
                    self.validation_logs.assert_called_once()
                    self.assertIn("888888", self.validation_logs.call_args.args[0])
                else:
                    self.assertEqual(self.selection.read_bytes(), before)
                    self.assertEqual(closed, choice == QMessageBox.StandardButton.Discard)
                    self.assertEqual(window.isVisible(), choice == QMessageBox.StandardButton.Cancel)
                    if choice == QMessageBox.StandardButton.Cancel:
                        self.validation_logs.assert_not_called()
                    else:
                        self.validation_logs.assert_called_once()
                        html = self.validation_logs.call_args.args[0]
                        self.assertIn("Изменения отменены", html)
                        self.assertIn("Замечаний по выбранным номерам нет", html)
                        self.assertNotIn("888888", html)
                        self.assertNotIn("Выбор не сохранён", html)

    def test_import_first_empty_selection_requires_save_decision(self):
        """An untouched new selection must not bypass Save/Discard/Cancel."""
        for choice in (QMessageBox.StandardButton.Discard, QMessageBox.StandardButton.Cancel,
                       QMessageBox.StandardButton.Save):
            with self.subTest(choice=choice):
                self.selection.unlink(missing_ok=True)
                self.validation_logs.reset_mock()
                window = self.open_window(ImportWindow)
                self.assertFalse(self.selection.exists())
                self.assertEqual(window.document.students, {})
                with patch.object(window, "_confirm_close", return_value=choice) as confirm:
                    closed = window.close()
                confirm.assert_called_once()
                self.assertEqual(closed, choice != QMessageBox.StandardButton.Cancel)
                if choice == QMessageBox.StandardButton.Save:
                    saved = json.loads(self.selection.read_text(encoding="utf-8"))
                    self.assertEqual(saved["students"], {})
                    self.assertEqual(saved["list_id"], self.roster.list_id)
                    reopened = self.open_window(ImportWindow)
                    with patch.object(reopened, "_confirm_close") as confirm_again:
                        self.assertTrue(reopened.close())
                    confirm_again.assert_not_called()
                else:
                    self.assertFalse(self.selection.exists())
                    if choice == QMessageBox.StandardButton.Cancel:
                        self.assertTrue(window.isVisible())
                        self.validation_logs.assert_not_called()
                    else:
                        self.validation_logs.assert_called_once()
                        self.assertIn("Сохранённого выбора нет", self.validation_logs.call_args.args[0])

    def test_import_explicit_empty_save_closes_without_second_prompt(self):
        """The Save button resolves the first-save decision for an empty choice."""
        self.selection.unlink()
        window = self.open_window(ImportWindow)
        self.click(window, "Сохранить")
        self.assertTrue(self.selection.is_file())
        with patch.object(window, "_confirm_close") as confirm:
            self.assertTrue(window.close())
        confirm.assert_not_called()

    def test_import_close_after_write_failure_preserves_file_and_window(self):
        before = self.selection.read_bytes()
        window = self.open_window(ImportWindow)
        window.document.apply("A7K3-S001", ["901270"], source="manual")
        with patch.object(window, "_confirm_close", return_value=QMessageBox.StandardButton.Save), \
             patch("photo_selection2.selection_import._lib.app.save_document", side_effect=OSError("Нет доступа")):
            self.assertFalse(window.close())
        self.assertTrue(window.isVisible())
        self.assertEqual(self.selection.read_bytes(), before)
        self.assertIn("Нет доступа", self.messages[-1])
        self.validation_logs.assert_not_called()

    def test_import_manual_error_then_discard_never_logs_draft(self):
        before = self.selection.read_bytes()
        window = self.open_window(ImportWindow)

        def edit_number():
            dialog = self.app.activeModalWidget()
            dialog.findChild(QPlainTextEdit).setPlainText("270001")
            dialog.accept()

        QTimer.singleShot(20, edit_number)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            self.click(window, "Изменить выбранные номера")
        self.assertIn("270001: номер отсутствует", window.import_result.toPlainText())
        self.validation_logs.assert_not_called()

        def discard():
            dialog = self.app.activeModalWidget()
            QTest.mouseClick(dialog.button(QMessageBox.StandardButton.Discard), Qt.MouseButton.LeftButton)

        QTimer.singleShot(20, discard)
        self.assertTrue(window.close())
        self.validation_logs.assert_called_once()
        html = self.validation_logs.call_args.args[0]
        self.assertIn("Файл выбора не перезаписан", html)
        self.assertIn("Замечаний по выбранным номерам нет", html)
        self.assertNotIn("270001", html)
        self.assertEqual(self.selection.read_bytes(), before)

    def test_import_discard_reports_last_explicit_save_not_later_draft(self):
        window = self.open_window(ImportWindow)
        window.document.apply("A7K3-S001", ["888888"], source="manual")
        self.click(window, "Сохранить")
        before = self.selection.read_bytes()
        window.document.apply("A7K3-S001", ["777777"], source="manual")
        window._refresh_table()
        self.validation_logs.assert_not_called()
        with patch.object(window, "_confirm_close", return_value=QMessageBox.StandardButton.Discard):
            self.assertTrue(window.close())
        self.validation_logs.assert_called_once()
        html = self.validation_logs.call_args.args[0]
        self.assertIn("888888", html)
        self.assertNotIn("777777", html)
        self.assertEqual(self.selection.read_bytes(), before)

    def test_import_discard_without_saved_file_does_not_report_draft_errors(self):
        self.selection.unlink()
        window = self.open_window(ImportWindow)
        window.document.apply("A7K3-S001", ["888888"], source="manual")
        window._refresh_table()
        with patch.object(window, "_confirm_close", return_value=QMessageBox.StandardButton.Discard):
            self.assertTrue(window.close())
        self.validation_logs.assert_called_once()
        html = self.validation_logs.call_args.args[0]
        self.assertIn("Сохранённого выбора нет", html)
        self.assertNotIn("888888", html)
        self.assertNotIn("СВОДНАЯ ПРОВЕРКА", html)
        self.assertFalse(self.selection.exists())

    def test_import_completion_reads_actual_file_after_external_change(self):
        window = self.open_window(ImportWindow)
        self.document.apply("A7K3-S002", ["777777"], source="manual")
        save_document(self.selection, self.document)
        self.assertTrue(window.close())
        self.assertIn("777777", self.validation_logs.call_args.args[0])
        self.assertIn("A7K3-S002", self.validation_logs.call_args.args[0])

    def test_import_close_unchanged_saved_or_reverted_does_not_prompt(self):
        for mode in ("unchanged", "saved", "reverted"):
            with self.subTest(mode=mode):
                save_document(self.selection, self.document)
                window = self.open_window(ImportWindow)
                if mode != "unchanged":
                    window.document.apply("A7K3-S001", ["901270"], source="manual")
                if mode == "saved":
                    self.click(window, "Сохранить")
                elif mode == "reverted":
                    window.document.apply("A7K3-S001", ["901256"], source="manual")
                with patch.object(window, "_confirm_close") as question:
                    self.assertTrue(window.close())
                question.assert_not_called()

    def test_copy_ignores_cached_album_previews(self):
        relative = ".thumbnails/album-v1/00/IMG_901256.jpg"
        self.file(relative)
        self.image(self.dest / relative)
        record = copy_runner._calculate(self.copy_config()).records["901256"]
        self.assertFalse(record.source_files)
        self.assertFalse(record.destination_files)

    def test_copy_matches_original_with_raw_sidecars_and_photographer(self):
        for name in ["IMG_901256.CR3", "IMG_901256.xmp", "CaptureOne/Settings/IMG_901256.CR3.cos", "IMG_901256.jpg", "ph_IMG_901270.psd", "Masks/IMG_901256.png", "nested/Masks/IMG_901270.jpg"]:
            self.file(name)
        new_result = self.build_plan()
        old_result = original_core.build_assignments(**self.inputs())
        self.assertEqual(new_result.assignments, {"A7K3-S001": ["901256"]})
        self.assertIn("selected_file_missing", {i.code for i in new_result.issues})
        self.assertFalse(new_result.records["901270"].photographer_selected)
        other_dest = self.root / "old-dest"
        old_summary = original_copy.copy_selected_files(old_result, self.source, other_dest)
        copy_result = copy_runner._calculate(self.copy_config())
        self.assertFalse(copy_result.has_errors)
        self.assertEqual(copy_result.assignments, {})
        new_summary = copy_service.copy_selected_files(copy_result, self.source, self.dest, layout="by_location")
        self.assertEqual((new_summary.copied, new_summary.skipped), (old_summary.copied, old_summary.skipped))
        self.assertEqual(snapshot(self.dest), snapshot(other_dest))
        self.assertTrue((self.dest / "portrait/CaptureOne/Settings/IMG_901256.CR3.cos").is_file())
        self.assertFalse((self.dest / "portrait/portrait").exists())
        self.assertFalse(any("Masks" in path for path in snapshot(self.dest)))

    def test_copy_worker_does_not_modify_either_json(self):
        self.file("IMG_901256.CR3")
        write_json(self.assignment, {"sentinel": "preserve"})
        before = [(p.read_bytes(), file_signature(p)) for p in (self.selection, self.assignment)]
        outcome = self.worker("copy")
        self.assertEqual(outcome.copy_summary.copied, 1)
        self.assertFalse(outcome.assignment_saved)
        self.assertEqual(before, [(p.read_bytes(), file_signature(p)) for p in (self.selection, self.assignment)])

    def test_capture_one_uuid_sidecar_copy_move_and_assignment_scan(self):
        """The reported UUID collision must follow the RAW frame, not UUID digits."""
        raw_name = "ШколаТур_9_271787.cr3"
        sidecar_name = raw_name + ".[cc5f63dc-cd60-416e-9c7f-271955d3cadf].cot"
        self.info = {
            "IMG_271787.jpg": {"filename": "IMG_271787.jpg", "location_name": "portrait",
                               "faces": [{"student_id": "A7K3-S001"}]},
            "IMG_271955.jpg": {"filename": "IMG_271955.jpg", "location_name": "group_photo_01"},
        }
        write_json(self.analysis / "info_faces.json", self.info)
        self.document.apply("A7K3-S001", ["271787"], source="manual")
        save_document(self.selection, self.document)
        raw = self.file(raw_name, b"raw")
        sidecar = self.file("CaptureOne/Cache/Thumbnails/" + sidecar_name, b"thumbnail")
        other = self.file("IMG_271955.cr3", b"not selected")
        before = snapshot(self.analysis)
        for mode, conflict in (("copy", "skip"), ("copy", "rename"), ("move", "overwrite")):
            with self.subTest(mode=mode, conflict=conflict):
                result, _ = self.copy_subprocess("--mode", mode, "--on_conflict", conflict)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                target = self.dest / "CaptureOne/Cache/Thumbnails" / sidecar_name
                self.assertEqual(target.read_bytes(), b"thumbnail")
                if conflict == "rename":
                    self.assertEqual(target.with_name(target.stem + " (1).cot").read_bytes(), b"thumbnail")
                self.assertEqual(raw.exists(), mode == "copy")
                self.assertEqual(sidecar.exists(), mode == "copy")
                self.assertTrue(other.exists())
                plan = self.build_plan()
                self.assertFalse(plan.has_errors, plan.issues)
                self.assertNotIn(target, plan.records["271787"].destination_files)
                self.assertNotIn(self.dest / raw_name, plan.records["271787"].destination_files)
                self.assertEqual(plan.records["271955"].destination_files, [])
                self.assertEqual(plan.assignments["A7K3-S001"], ["271787"])
                self.assertEqual(snapshot(self.analysis), before)

    def test_capture_one_uuid_alone_does_not_select_unrelated_file(self):
        """Even a sole known number in a UUID is not a photo number."""
        source = self.file("IMG_999999.cr3.[CC5F63DC-CD60-416E-9C7F-901256D3CADF].cot")
        self.copy_now()
        self.assertTrue(source.exists())
        self.assertEqual(snapshot(self.dest), {})

    def test_capture_one_uuid_keeps_real_filename_ambiguity(self):
        """Only complete UUID suffixes are ignored, not arbitrary bracketed numbers."""
        names = (
            "IMG_901256_901270.cr3.[cc5f63dc-cd60-416e-9c7f-271955d3cadf].cot",
            "IMG_901256.cr3.[901270].cot",
        )
        for name in names:
            with self.subTest(name=name):
                source = self.file(name)
                result = copy_runner._calculate(self.copy_config())
                self.assertIn("ambiguous_filename", {issue.code for issue in result.issues})
                source.unlink()

    def test_copy_idempotence_conflict_and_same_source(self):
        source = self.file("IMG_901256.CR3")
        self.assertEqual(self.worker("copy").copy_summary.copied, 1)
        self.assertEqual(self.worker("copy").copy_summary.skipped, 1)
        source.write_bytes(b"different raw")
        outcome = self.worker("copy")
        self.assertFalse(outcome.result.has_errors)
        self.assertEqual(outcome.copy_summary.skipped, 1)
        self.assertEqual((self.dest / "IMG_901256.CR3").read_bytes(), b"raw")
        same = self.worker("copy", source_dir=self.dest, dest_dir=self.dest)
        self.assertEqual(same.copy_summary.skipped, 1)

    def test_ph_prefix_already_in_destination_marks_source_frame(self):
        self.file("IMG_901270.psd")
        self.image(self.dest / "PH_IMG_901270.jpg")
        self.copy_now()
        self.assertTrue((self.dest / "IMG_901270.psd").is_file())
        outcome = self.worker("copy")
        self.assertTrue((self.dest / "IMG_901270.psd").is_file())
        self.assertEqual(self.build_plan().assignments["A7K3-S002"], ["901270"])

    def test_unknown_location_and_unsafe_location(self):
        self.info["IMG_901256.jpg"].pop("location_name")
        write_json(self.analysis / "info_faces.json", self.info)
        self.file("IMG_901256.CR3")
        self.worker("copy")
        self.assertTrue((self.dest / "IMG_901256.CR3").exists())
        self.info["IMG_901256.jpg"]["location_name"] = "../outside"
        write_json(self.analysis / "info_faces.json", self.info)
        before = snapshot(self.dest)
        outcome = self.worker("copy")
        self.assertTrue(outcome.result.has_errors)
        self.assertIsNone(outcome.copy_summary)
        self.assertEqual(snapshot(self.dest), before)

    def test_ambiguous_number_blocks_copy(self):
        self.file("IMG_901256_901270.jpg")
        outcome = self.worker("copy")
        self.assertIn("ambiguous_filename", {i.code for i in outcome.result.issues})
        self.assertIsNone(outcome.copy_summary)

    def test_build_requires_destination_image_and_preserves_old_plan(self):
        self.file("IMG_901256.CR3")
        self.worker("copy")
        write_json(self.assignment, {"sentinel": 1})
        before = self.assignment.read_bytes()
        outcome = self.worker("build")
        self.assertFalse(outcome.assignment_saved)
        self.assertEqual(before, self.assignment.read_bytes())
        self.assertIn("assignment_layout_file_missing", {i.code for i in outcome.result.issues})

    def test_build_does_not_copy_or_edit_selection(self):
        self.image(self.dest / "IMG_901256.jpg")
        before = (self.selection.read_bytes(), file_signature(self.selection))
        with patch.object(workers, "copy_selected_files", side_effect=AssertionError("Build copied files")):
            outcome = self.worker("build")
        self.assertTrue(outcome.assignment_saved)
        self.assertEqual(before, (self.selection.read_bytes(), file_signature(self.selection)))
        self.assertEqual(json.loads(self.assignment.read_text()), {"schema_version": 2, "list_id": "A7K3", "assignments": {"A7K3-S001": {"portrait": ["901256"]}}})

    def test_worker_drops_selection_changed_during_scan(self):
        self.image(self.dest / "IMG_901256.jpg")
        original = workers.PhotoSelectionOperationWorker._build

        def mutate(worker):
            result = original(worker)
            self.document.apply("A7K3-S002", ["901270"], source="manual")
            save_document(self.selection, self.document)
            return result

        with patch.object(workers.PhotoSelectionOperationWorker, "_build", mutate):
            outcome = self.worker("build")
        self.assertFalse(outcome.assignment_saved)
        self.assertFalse(self.assignment.exists())

    def test_atomic_assignment_failure_preserves_previous_json(self):
        self.image(self.dest / "IMG_901256.jpg")
        result = self.build_plan()
        self.assignment.write_bytes(b"old json")
        with patch.object(core.os, "replace", side_effect=OSError("test failure")):
            with self.assertRaises(OSError):
                core.save_assignments(self.assignment, result)
        self.assertEqual(self.assignment.read_bytes(), b"old json")
        self.assertFalse(list(self.analysis.glob("*.tmp")))

    def test_gui_raw_copy_then_export_copy_and_plan(self):
        self.file("IMG_901256.CR3")
        before_selection = (self.selection.read_bytes(), file_signature(self.selection))
        report = self.copy_now()
        self.assertIn("Скопировано: 1", report)
        self.assertIn("Копирование завершено", report)
        self.assertNotIn("НЕ ГОТОВО К ВЕРСТКЕ", report)
        self.assertFalse(self.assignment.exists())

        export = self.root / "Output/Альбом/Фото/SCHOOL"
        album = self.root / "Альбом/Фото/SCHOOL"
        self.image(export / "IMG_901256.jpg")
        self.image(export / "group_photo_01/PH_IMG_901270.jpg", "tan")
        self.image(self.analysis / "JPG/IMG_901256.jpg")
        self.copy_now(self.config(source_dir=str(export), dest_dir=str(album)))
        plan = self.open_window(AssignmentsWindow, self.config(source_dir=str(export), dest_dir=str(album)))
        self.click(plan, "Создать план вёрстки")
        self.assertEqual(json.loads((album / "photo_assignments.json").read_text())["assignments"], {
            "A7K3-S001": {"portrait": ["901256"], "group_photo_01": ["901270"]}, "A7K3-S002": {"group_photo_01": ["901270"]}})
        self.assertTrue(plan._album_readiness(plan.state.build_result)["ready"])
        self.assertEqual(before_selection, (self.selection.read_bytes(), file_signature(self.selection)))
        self.assertEqual(plan.view_tabs.count(), 2)
        for window in (plan,):
            self.assertFalse(hasattr(window, "edit_selected_numbers"))
            self.assertFalse(hasattr(window, "_save_document"))
            menu = window._assignment_context_menu(window.student_location_table, window.student_location_table.item(0, 0))
            self.assertFalse(any("Изменить" in a.text() or "Очистить" in a.text() for a in menu.actions()))
            menu.deleteLater()
        with self.assertRaises(ValueError):
            plan._start_operation("copy")
        # The generator reads the published location-based schema.
        generator = ROOT / "scripts/Workflow2/InDesign/idsgn_spread_generator"
        sys.path.insert(0, str(generator))
        from common.data import load_children_data
        children = load_children_data(self.list_file, album / "photo_assignments.json")
        self.assertTrue(children)

    def virtual_window(self):
        self.image(self.dest / "IMG_901256.jpg")
        self.image(self.dest / "PH_IMG_901270.jpg")
        plan = self.open_window(AssignmentsWindow)
        plan.view_tabs.setCurrentIndex(1)
        plan.student_location_table.restore_selection(("A7K3-S001", "group_photo_01", "901270"))
        plan._on_personal_selection()
        return plan

    def test_personal_preview_header_follows_student_and_virtual_placement(self):
        self.image(self.analysis / "JPG/IMG_901270.jpeg")
        window = self.virtual_window()
        table = window.student_location_table
        header = window.placement
        self.app.processEvents()
        self.assertTrue(header.isVisible())
        self.assertLess(header.geometry().bottom(), window.preview.geometry().top())
        self.assertEqual(header.student_name.text(), "Иванова Анна")
        self.assertEqual(header.student_name.toolTip(), "Иванова Анна")
        self.assertEqual(header.filename.text(), "PH_IMG_901270.jpg")
        choose = "Двойной щелчок — выбрать виртуальный кластер"
        restore = "Двойной щелчок — вернуть в исходный кластер"
        self.assertEqual(header.virtual.value.accessibleName(), "Не назначен")
        self.assertEqual(header.virtual.toolTip(), choose)
        self.assertEqual(header.real.toolTip(), choose)

        window._move_current("spread_01")
        self.assertEqual(header.real.value.accessibleName(), "group_photo_01")
        self.assertEqual(header.virtual.value.accessibleName(), "virt_spread_01")
        self.assertEqual(header.real.toolTip(), choose)
        self.assertEqual(header.virtual.toolTip(), restore)
        for card in (header.real, header.virtual):
            self.assertFalse(card.caption.toolTip())
            self.assertFalse(card.value.toolTip())
        table.setCurrentCell(1, 1)
        self.assertEqual(table.selected_number(), "901270")
        self.assertEqual(header.student_name.text(), "Петров Иван")
        self.assertEqual(header.virtual.toolTip(), choose)
        table.setCurrentCell(0, table.columnCount() - 1)
        self.assertEqual(header.virtual.toolTip(), restore)
        window._move_current(None)
        self.assertEqual(header.virtual.toolTip(), choose)
        table.setCurrentCell(0, 0)
        self.assertFalse(header.cards.isVisible())
        self.assertTrue(header.message.isVisible())
        window.view_tabs.setCurrentIndex(0)
        self.assertFalse(header.isVisible())

    def test_cluster_card_hover_covers_labels_and_resets_on_leave(self):
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtGui import QEnterEvent

        window = self.virtual_window()
        header = window.placement
        self.app.processEvents()

        def background(card):
            return card.grab().toImage().pixelColor(4, 10)

        for card in (header.real, header.virtual):
            # Send enter/leave directly so other offscreen windows cannot grab the cursor.
            self.app.sendEvent(card, QEvent(QEvent.Type.Leave))
            normal = background(card)
            for label in (card.caption, card.value):
                point = label.rect().center()
                self.assertIs(header.childAt(label.mapTo(header, point)), card)
                self.app.sendEvent(card, QEnterEvent(
                    QPointF(label.mapTo(card, point)), QPointF(label.mapTo(window, point)),
                    QPointF(label.mapToGlobal(point)),
                ))
                self.assertNotEqual(background(card), normal)
                self.app.sendEvent(card, QEvent(QEvent.Type.Leave))
                self.assertEqual(background(card), normal)

    def test_cluster_card_double_click_uses_personal_preview_actions(self):
        from photo_selection2._common.virtual_editor import LocationDialog

        window = self.virtual_window()
        header = window.placement
        table = window.student_location_table
        left = Qt.MouseButton.LeftButton
        initial = table.selection_key()
        self.app.processEvents()
        with patch.object(LocationDialog, "exec", return_value=0) as dialog:
            QTest.mouseClick(header.virtual.caption, left)
            QTest.mouseDClick(header.virtual.value, Qt.MouseButton.RightButton)
            window._set_busy(True)
            QTest.mouseDClick(header.real, left)
            QTest.mouseDClick(header.virtual, left)
            window._set_busy(False)
            dialog.assert_not_called()
            QTest.mouseDClick(header.real.caption, left)
            dialog.assert_called_once()
        self.assertEqual(table.selection_key(), initial)
        self.assertFalse(window.manual_dirty)

        def choose(widget, name):
            def accept():
                dialog = self.app.activeModalWidget()
                dialog.combo.setEditText(name)
                dialog.accept()
            QTimer.singleShot(20, accept)
            QTest.mouseDClick(widget, left)
            self.assertEqual(table.selection_key(), ("A7K3-S001", name, "901270"))

        choose(header.virtual.value, "virt_spread_01")
        choose(header.real, "virt_spread_02")
        with patch.object(LocationDialog, "exec", return_value=0) as dialog:
            QTest.mouseDClick(header.virtual.caption, left)
            dialog.assert_not_called()
        self.assertEqual(table.selection_key(), initial)
        self.assertFalse(window.state.build_result.virtual.moves)
        self.assertFalse(self.assignment.exists())

    def test_virtual_personal_move_refresh_reopen_and_return(self):
        from PySide6.QtWidgets import QFileDialog

        window = self.virtual_window()
        table = window.student_location_table
        original = snapshot(self.dest), snapshot(self.analysis)
        def choose():
            dialog = self.app.activeModalWidget()
            dialog.accept()
        QTimer.singleShot(20, choose)
        self.click(window, "Переместить")
        self.assertEqual(table.selection_key(), ("A7K3-S001", "virt_spread_01", "901270"))
        self.assertTrue(window.manual_dirty)
        self.assertTrue(window.return_button.isEnabled())
        self.assertIn("virt_spread_01", window._student_location_html())
        output = self.root / "virtual.csv"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
            window._save_student_location_csv()
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream, delimiter=";"))
        self.assertIn("901270", rows[0]["@virt_spread_01"])
        self.assertEqual(rows[0]["@group_photo_01"], "")
        self.assertIn("901270", rows[1]["@group_photo_01"])
        self.assertEqual(rows[1]["@virt_spread_01"], "")
        window.photo_table.sortByColumn(1, Qt.SortOrder.DescendingOrder)
        self.click(window, "Обновить список")
        self.assertEqual(window.photo_table.sortColumn(), 1)
        self.assertEqual(window.photo_table.header().sortIndicatorOrder(), Qt.SortOrder.DescendingOrder)
        self.assertTrue(window.manual_dirty)
        self.assertEqual(original, (snapshot(self.dest), snapshot(self.analysis)))
        self.click(window, "Создать план вёрстки")
        saved = self.assignment.read_bytes()
        entries = json.loads(saved)["assignments"]
        self.assertEqual(entries["A7K3-S001"], {"portrait": ["901256"], "virt_spread_01": ["901270"]})
        self.assertEqual(entries["A7K3-S002"], {"group_photo_01": ["901270"]})
        self.assertFalse(window.manual_dirty)
        reopened = self.open_window(AssignmentsWindow)
        reopened.view_tabs.setCurrentIndex(1)
        reopened.student_location_table.restore_selection(table.selection_key())
        reopened._on_personal_selection()
        reopened._move_current("friends")
        reopened._edit_column("virt_friends", "virt_new")
        self.assertEqual(reopened.student_location_table.selection_key()[1], "virt_new")
        self.click(reopened, "Вернуть в исходный")
        self.assertEqual(reopened.student_location_table.selection_key()[1], "group_photo_01")
        reopened._edit_column("virt_new", None)
        self.click(reopened, "Создать план вёрстки")
        self.assertEqual(self.assignment.with_suffix(".json.bak").read_bytes(), saved)
        self.assertEqual(json.loads(self.assignment.read_bytes())["virtual_locations"], ["virt_spread_01"])
        self.assertEqual(self.photo_snapshot(), original[0])
        for name, digest in original[1].items():
            self.assertEqual(hashlib.sha256((self.analysis / name).read_bytes()).hexdigest(), digest)

    def test_virtual_order_names_and_real_return_after_reanalysis(self):
        window = self.virtual_window()
        window._move_current("spread_01")
        window.student_location_table.restore_selection(("A7K3-S001", "portrait", "901256"))
        window._move_current("virt_spread_01")
        draft = window.state.build_result.virtual
        self.assertEqual(draft.next_name([]), "virt_spread_02")
        for invalid in ("virt_", "x/y", "x.", "SPREAD_01", "friends"):
            with self.assertRaises(ValueError):
                draft.check_name(invalid, ["virt_FRIENDS"])
        self.click(window, "Создать план вёрстки")
        self.info["IMG_901270.jpg"]["location_name"] = "garden"
        write_json(self.analysis / "info_faces.json", self.info)
        reopened = self.open_window(AssignmentsWindow)
        self.assertEqual(reopened.state.build_result.grouped_numbers()["A7K3-S001"]["virt_spread_01"],
                         ["901270", "901256"])
        reopened._edit_column("virt_spread_01", None)
        self.assertEqual(reopened.state.build_result.grouped_numbers()["A7K3-S001"]["garden"], ["901270"])

    def test_virtual_save_conflict_cancel_and_discard(self):
        first = self.virtual_window()
        second = self.open_window(AssignmentsWindow)
        first._move_current("only_first")
        self.click(second, "Создать план вёрстки")
        before = self.assignment.read_bytes()
        self.click(first, "Создать план вёрстки")
        self.assertTrue(first.manual_dirty)
        self.assertIn("другим окном", self.messages[-1])
        with patch.object(first, "_confirm_close", return_value=QMessageBox.StandardButton.Cancel):
            self.assertFalse(first.close())
        with patch.object(first, "_confirm_close", return_value=QMessageBox.StandardButton.Discard):
            first.close()
        self.assertEqual(self.assignment.read_bytes(), before)
        self.assertNotIn("virt_only_first", self.validation_logs.call_args.args[0])

    def test_virtual_external_invalid_encoding_preserves_draft_and_file(self):
        window = self.virtual_window()
        self.click(window, "Создать план вёрстки")
        self.assignment.write_bytes(b"\xff\xfe")
        window._move_current("friends")
        self.assertEqual(window.student_location_table.selection_key()[1], "virt_friends")
        self.click(window, "Создать план вёрстки")
        self.assertIn("другим окном", self.messages[-1])
        self.assertTrue(window.manual_dirty)
        self.assertEqual(self.assignment.read_bytes(), b"\xff\xfe")
        self.assertFalse(self.assignment.with_suffix(".json.bak").exists())

    def test_virtual_stale_requires_confirmation_and_backup(self):
        window = self.virtual_window()
        window._move_current("additional")
        self.click(window, "Создать план вёрстки")
        before = self.assignment.read_bytes()
        self.info["IMG_901270.jpg"]["faces"].pop(0)
        write_json(self.analysis / "info_faces.json", self.info)
        with patch.object(window, "_confirm_action", return_value=False) as ask:
            self.click(window, "Создать план вёрстки")
            self.assertIn("901270", ask.call_args.args[0])
        self.assertEqual(self.assignment.read_bytes(), before)
        with patch.object(window, "_confirm_action", return_value=True):
            self.click(window, "Создать план вёрстки")
        self.assertFalse(window.state.build_result.virtual.moves)
        self.assertEqual(self.assignment.with_suffix(".json.bak").read_bytes(), before)

    def test_virtual_rename_and_save_on_close_use_only_plan(self):
        window = self.virtual_window()
        window._move_current("friends")
        with patch.object(window_base, "IS_MANAGED_RUN", True):
            self.click(window, "Создать план вёрстки")
            saved = json.loads(self.assignment.read_bytes())
            self.assertEqual(saved["virtual_locations"], ["virt_friends"])
            self.log_context.set_structured.assert_not_called()
            window._edit_column("virt_friends", "new")
            with patch.object(window, "_confirm_close", return_value=QMessageBox.StandardButton.Save):
                window.close()
                self.wait(lambda: window._worker is None and not window.isVisible())
        saved = json.loads(self.assignment.read_bytes())
        self.assertEqual(saved["virtual_locations"], ["virt_new"])
        self.assertEqual(saved["assignments"]["A7K3-S001"]["virt_new"], ["901270"])

    def test_virtual_resave_and_removal_are_independent_of_jpg_and_context(self):
        window = self.virtual_window()
        window._move_current("spread_01")
        window.student_location_table.restore_selection(("A7K3-S001", "portrait", "901256"))
        window._move_current("virt_spread_01")
        self.click(window, "Создать план вёрстки")
        original = self.assignment.read_bytes()
        self.image(self.analysis / "JPG/IMG_901270.jpg")
        with patch.object(window_base, "IS_MANAGED_RUN", True):
            self.click(window, "Создать план вёрстки")
            self.assertEqual(self.assignment.read_bytes(), original)
            window._edit_column("virt_spread_01", None)
            self.click(window, "Создать план вёрстки")
            self.log_context.get_structured.assert_not_called()
            self.log_context.set_structured.assert_not_called()
        saved = json.loads(self.assignment.read_bytes())
        self.assertNotIn("virtual_locations", saved)
        self.assertNotIn("virt_spread_01", saved["assignments"]["A7K3-S001"])

    def test_virtual_invalid_plan_never_overwrites_and_refresh_recovers(self):
        self.image(self.dest / "IMG_901256.jpg")
        self.assignment.write_bytes(b"{invalid")
        window = AssignmentsWindow(self.config())
        self.windows.append(window)
        window.show()
        self.wait(lambda: bool(self.messages) and window._worker is None)
        self.assertFalse(window.publish_button.isEnabled())
        self.assertEqual(self.assignment.read_bytes(), b"{invalid")
        write_json(self.assignment, {"schema_version": 2, "list_id": "OTHER", "assignments": {}})
        self.click(window, "Обновить список")
        self.assertFalse(window.publish_button.isEnabled())
        write_json(self.assignment, {"schema_version": 2, "list_id": "A7K3",
                                     "virtual_locations": ["virt_friends"],
                                     "assignments": {" A7K3-S001": {"virt_friends": ["901256"]}}})
        self.click(window, "Обновить список")
        self.assertFalse(window.publish_button.isEnabled())
        self.assertIn("student_id", self.messages[-1])
        write_json(self.assignment, {"schema_version": 2, "list_id": "A7K3", "virtual_locations": [],
                                     "assignments": {"A7K3-S001": {"portrait": ["901256"]}}})
        self.click(window, "Обновить список")
        self.assertTrue(window._album_readiness(window.state.build_result)["ready"])
        self.assertTrue(window.publish_button.isEnabled())

    def test_virtual_real_name_conflict_blocks_save_until_renamed(self):
        window = self.virtual_window()
        window._move_current("friends")
        self.click(window, "Создать план вёрстки")
        saved = self.assignment.read_bytes()
        self.info["IMG_901256.jpg"]["location_name"] = "virt_Friends"
        write_json(self.analysis / "info_faces.json", self.info)
        self.click(window, "Создать план вёрстки")
        self.assertEqual(self.assignment.read_bytes(), saved)
        self.assertFalse(window.move_button.isEnabled())
        table = window.student_location_table
        self.assertEqual(table.item(0, table.columnCount() - 1).text().splitlines(), ["901256", "901270"])
        window._edit_column("virt_friends", "spread_01")
        self.click(window, "Создать план вёрстки")
        assignments = json.loads(self.assignment.read_bytes())["assignments"]
        self.assertEqual(assignments["A7K3-S001"], {"virt_Friends": ["901256"], "virt_spread_01": ["901270"]})

    def test_virtual_failed_backup_keeps_editor_and_draft(self):
        window = self.virtual_window()
        self.click(window, "Создать план вёрстки")
        saved = self.assignment.read_bytes()
        window._move_current("friends")
        with patch.object(workers, "backup_plan", side_effect=OSError("Нет доступа")), \
             patch.object(window, "_confirm_close", return_value=QMessageBox.StandardButton.Save):
            window.close()
            self.wait(lambda: window._worker is None)
        self.assertTrue(window.isVisible())
        self.assertTrue(window.manual_dirty)
        self.assertEqual(self.assignment.read_bytes(), saved)
        self.assertTrue(window.move_button.isEnabled())
        self.assertIn("Нет доступа", self.messages[-1])

    def test_background_previews_do_not_block_save_or_resize(self):
        from pysm_lib.pysm_image_cache import AlbumPreviewCache

        self.image(self.dest / "IMG_901256.jpg")
        self.image(self.dest / "PH_IMG_901270.jpeg")
        expected = self.build_plan().assignment_payload()
        gate = threading.Event()
        decode = AlbumPreviewCache._decode_source

        def blocked(cache, request):
            gate.wait(5)
            return decode(cache, request)

        with patch.object(AlbumPreviewCache, "_decode_source", blocked):
            try:
                plan = self.open_window(AssignmentsWindow)
                self.wait(lambda: plan.progress_bar.isVisible())
                self.assertIn("Формирование превью", plan.progress_label.text())
                self.assertEqual(plan.progress_bar.maximum(), 2)
                self.assertTrue(plan.publish_button.isEnabled())
                self.click(plan, "Создать план вёрстки")
                self.assertEqual(json.loads(self.assignment.read_text(encoding="utf-8")), expected)
                self.assertTrue(plan.progress_bar.isVisible())
            finally:
                gate.set()
            self.wait(lambda: plan._image_pipeline.queue.is_idle)
        self.assertFalse(plan.progress_bar.isVisible())
        self.assertFalse((self.analysis / ".thumbnails").exists())
        self.assertEqual(len(list((self.dest / ".thumbnails/album-v1").rglob("*.jpg"))), 2)
        plan.photo_table.setCurrentItem(plan.photo_table.topLevelItem(0))
        self.wait(lambda: not plan.preview.pixmap().isNull())
        submitted = plan._image_pipeline.loader.stats.submitted
        plan.resize(1450, 930)
        plan.main_splitter.setSizes([660, 700])
        QTest.qWait(130)
        self.assertEqual(plan._image_pipeline.loader.stats.submitted, submitted)
        self.assertEqual(plan._image_pipeline.cache.stats.source_decodes, 2)
        self.assertEqual(self.build_plan().assignment_payload(), expected)

    def test_close_while_checking_previews_cancels_pending_work(self):
        from pysm_lib.pysm_image_cache import AlbumPreviewCache

        self.image(self.dest / "IMG_901256.jpg")
        gate, entered = threading.Event(), threading.Event()

        def wait_for_release(cache, path):
            entered.set()
            gate.wait(5)
            return True

        with patch.object(AlbumPreviewCache, "needs_preview", wait_for_release):
            try:
                plan = self.open_window(AssignmentsWindow)
                self.wait(entered.is_set)
                plan.close()
                self.assertFalse(plan._image_pipeline.is_closed)
            finally:
                gate.set()
            self.wait(lambda: plan._image_pipeline.is_closed)
            self.assertEqual(plan._image_pipeline.cache.stats.source_decodes, 0)
            self.assertFalse(self.assignment.exists())

    def test_virtual_progress_appears_only_for_slow_operation_and_recovers(self):
        window = self.virtual_window()
        self.assertTrue(window.progress_bar.isHidden())
        release = threading.Event()
        def slow_build(worker):
            worker.stageChanged.emit("Долгая операция")
            worker.progressChanged.emit(5, 10)
            release.wait(5)
            raise OSError("Сбой проверки")
        with patch.object(workers.PhotoSelectionOperationWorker, "_build", slow_build):
            window.refresh_async()
            try:
                self.assertFalse(window.progress_bar.isVisible())
                self.wait(lambda: window.progress_bar.isVisible())
                self.assertFalse(window.move_button.isEnabled())
                self.assertEqual(window.progress_bar.value(), 5)
                self.assertEqual(window.progress_bar.maximum(), 10)
                self.assertEqual(window.progress_label.text(), "Долгая операция")
            finally:
                release.set()
            self.wait(lambda: window._worker is None)
        self.assertTrue(window.progress_bar.isHidden())
        self.assertTrue(window.progress_label.isHidden())
        self.assertTrue(window.move_button.isEnabled())

    def test_assignment_gui_refresh_and_publication_never_move_flat_photos(self):
        photo = self.dest / "IMG_901256.jpg"
        self.image(photo)
        files_before = snapshot(self.dest)
        selection_before = self.selection.read_bytes()
        plan = self.open_window(AssignmentsWindow)
        buttons = {button.text() for button in plan.assignment_buttons.findChildren(QPushButton)}
        self.assertEqual(buttons, {"Обновить список", "Создать план вёрстки"})
        self.assertTrue(plan.left_panel.isAncestorOf(plan.view_tabs))
        self.assertTrue(plan.left_panel.isAncestorOf(plan.personal_legend))
        for widget in (plan.report, plan.preview, plan.assignment_buttons):
            self.assertTrue(plan.right_panel.isAncestorOf(widget))
        for button in plan.assignment_buttons.findChildren(QPushButton):
            self.assertFalse(button.icon().isNull())
        self.assertIsInstance(plan.assignment_buttons.layout(), QHBoxLayout)
        plan.photo_table.setCurrentItem(plan.photo_table.topLevelItem(0))
        selected = plan._selection_key(plan.photo_table.currentItem())

        self.info["IMG_901256.jpg"]["location_name"] = "new_location"
        write_json(self.analysis / "info_faces.json", self.info)
        self.click(plan, "Обновить список")
        self.assertEqual(plan._selection_key(plan.photo_table.currentItem()), selected)
        self.click(plan, "Создать план вёрстки")

        self.assertEqual(json.loads(self.assignment.read_text(encoding="utf-8"))["assignments"],
                         {"A7K3-S001": {"new_location": ["901256"]}})
        self.assertEqual(self.photo_snapshot(), files_before)
        self.assertEqual(self.selection.read_bytes(), selection_before)

    def test_gui_jpg_refresh_after_reimport_and_report_export(self):
        self.image(self.source / "IMG_901256.jpg")
        self.image(self.source / "IMG_901270.jpg")
        self.image(self.analysis / "JPG/IMG_901256.jpg")
        self.image(self.analysis / "JPG/IMG_901270.jpg", "tan")
        self.copy_now()
        plan = self.open_window(AssignmentsWindow)
        self.click(plan, "Создать план вёрстки")
        importer = self.open_window(ImportWindow)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.StandardButton.Yes):
            importer._apply_entries([ImportEntry("A7K3-S001", ("901256", "901270"))], "manual")
        self.assertEqual(importer.table.item(0, 2).text(), "901256, 901270")
        self.click(importer, "Сохранить")
        self.click(plan, "Обновить список")
        self.assertFalse(plan._album_readiness(plan.state.build_result)["ready"])
        self.copy_now()
        self.click(plan, "Создать план вёрстки")
        self.assertTrue(plan._album_readiness(plan.state.build_result)["ready"])
        from PySide6.QtWidgets import QFileDialog
        for extension, action in [("html", plan._save_student_location_html), ("csv", plan._save_student_location_csv)]:
            output = self.root / f"report.{extension}"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
                action()
            self.assertIn("901270", output.read_text(encoding="utf-8-sig"))
        self.assertNotIn("Инструкция оператора", plan._completion_log_html())
        item = plan.photo_table.topLevelItem(0)
        plan.photo_table.setCurrentItem(item)
        self.wait(lambda: plan.preview.pixmap() is not None and not plan.preview.pixmap().isNull())
        artifacts = os.environ.get("PHOTO_SELECTION04_SCREENSHOTS")
        if artifacts:
            folder = Path(artifacts)
            folder.mkdir(parents=True, exist_ok=True)
            for name, window in [("import", importer), ("assignments", plan)]:
                window.raise_()
                QTest.qWait(150)
                self.assertTrue(window.grab().save(str(folder / f"{name}.png")))
        QTest.mouseClick(plan.view_tabs.tabBar(), Qt.MouseButton.LeftButton,
                         pos=plan.view_tabs.tabBar().tabRect(1).center())
        self.assertEqual(plan.view_tabs.currentIndex(), 1)
        menu = plan._assignment_context_menu(plan.student_location_table, None)
        self.assertTrue(any(action.text() == "Сохранить как HTML" for action in menu.actions()))
        student = plan.student_location_table.item(0, 0)
        self.assertEqual(plan.student_location_table.rowCount(), len(self.roster.students))
        plan.student_location_table.setCurrentItem(student)
        self.wait(lambda: plan.preview.pixmap() is not None and not plan.preview.pixmap().isNull())
        if artifacts:
            self.assertTrue(plan.grab().save(str(folder / "assignments_students.png")))
        menu.deleteLater()

    def personal_matrix(self):
        """Create two photos in one location plus photographer and missing-file cases."""
        self.info["IMG_901257.jpg"] = dict(self.info["IMG_901256.jpg"], filename="IMG_901257.jpg")
        write_json(self.analysis / "info_faces.json", self.info)
        self.document.apply("A7K3-S001", ["901256", "901257", "901270"], source="manual")
        save_document(self.selection, self.document)
        self.image(self.source / "IMG_901256.jpg")
        self.image(self.dest / "IMG_901256.jpg")
        self.image(self.dest / "PH_IMG_901270.jpg")
        for number in ("901256", "901257", "901270"):
            self.image(self.analysis / f"JPG/IMG_{number}.jpg")
        window = self.open_window(AssignmentsWindow)
        window.view_tabs.setCurrentIndex(1)
        return window

    def test_personal_matrix_rows_locations_icons_and_missing_choices(self):
        window = self.personal_matrix()
        table = window.student_location_table
        self.assertIsInstance(table, StudentLocationTable)
        self.assertEqual(table.rowCount(), 2)
        self.assertEqual([table.horizontalHeaderItem(i).text() for i in range(table.columnCount())],
                         ["ФИО ученика", "group_photo_01", "portrait"])
        self.assertEqual(table.item(0, 2).text(), "901256\n901257")
        entries = table.item(0, 2).data(PHOTOS_ROLE)
        self.assertEqual(entries[0].icon_names, ("PHOTO_PORTRAIT", "FOLDER_VIRTUAL"))
        self.assertEqual(entries[1].icon_names, ("PHOTO_PORTRAIT", "WARNING"))
        group = table.item(0, 1).data(PHOTOS_ROLE)[0]
        self.assertEqual(group.icon_names, ("PHOTO_PORTRAIT", "CAMERA", "FOLDER_VIRTUAL"))
        self.assertIn(str(self.dest / "IMG_901256.jpg"), entries[0].tooltip)
        self.assertEqual(table.item(1, 2).text(), "—")
        self.assertIn("Выбор отсутствует", table.item(1, 2).toolTip())
        self.assertIn("2/2", table.item(0, 0).toolTip())
        from pysm_lib.pysm_icons import SVG_PATHS, icons
        for name in {name for item in entries for name in item.icon_names} | set(group.icon_names):
            self.assertIn(name, SVG_PATHS)
            self.assertFalse(icons.get_qicon(name, 18).isNull())

    def test_personal_matrix_individual_photo_click_keyboard_and_preview(self):
        window = self.personal_matrix()
        table = window.student_location_table
        item = table.item(0, 2)
        rect = table.visualItemRect(item)
        line_height = table.itemDelegate().line_height()
        point = QPoint(rect.left() + 95, rect.top() + 5 + line_height + line_height // 2)
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=point)
        self.assertEqual(table.selected_number(), "901257")
        self.assertIsNone(window.preview.image_path)
        QTest.keyClick(table, Qt.Key.Key_Up)
        self.assertEqual(table.selected_number(), "901256")
        QTest.keyClick(table, Qt.Key.Key_Down)
        self.assertEqual(table.selected_number(), "901257")
        self.assertIn("IMG_901257.jpg", window.report.toPlainText())

    def test_personal_matrix_student_and_empty_location_details(self):
        window = self.personal_matrix()
        table = window.student_location_table
        table.setCurrentItem(table.item(0, 0))
        self.assertIn("Фотографии ученика", window.report.toPlainText())
        self.assertEqual(window.preview.image_path, self.dest / "IMG_901256.jpg")
        table.setCurrentItem(table.item(1, 2))
        self.assertIn("Фотографии отсутствуют", window.report.toPlainText())
        self.assertIsNone(window.preview.image_path)

    def test_personal_matrix_auto_widths_sort_refresh_and_height(self):
        window = self.personal_matrix()
        table = window.student_location_table
        table.setCurrentItem(table.item(0, 2))
        QTest.keyClick(table, Qt.Key.Key_Down)
        key = table.selection_key()
        self.assertEqual(table.horizontalHeader().sectionResizeMode(0), QHeaderView.ResizeMode.Stretch)
        for column in range(1, table.columnCount()):
            self.assertEqual(table.horizontalHeader().sectionResizeMode(column), QHeaderView.ResizeMode.ResizeToContents)
        location_widths = [table.columnWidth(column) for column in range(1, table.columnCount())]
        name_width = table.columnWidth(0)
        window.resize(window.width() + 300, window.height())
        self.app.processEvents()
        self.assertGreater(table.columnWidth(0), name_width)
        self.assertEqual([table.columnWidth(column) for column in range(1, table.columnCount())], location_widths)
        table.sortItems(0, Qt.SortOrder.DescendingOrder)
        self.app.processEvents()
        self.assertEqual(table.selection_key(), key)
        self.assertGreaterEqual(table.rowHeight(table.currentRow()), 2 * table.itemDelegate().line_height() + 10)
        self.click(window, "Обновить список")
        self.assertEqual(table.selection_key(), key)
        self.assertEqual([table.columnWidth(column) for column in range(1, table.columnCount())], location_widths)
        self.assertIsNone(window.preview.image_path)

    def test_personal_matrix_keeps_full_names_when_locations_overflow(self):
        table = StudentLocationTable()
        self.windows.append(table)
        names = ["Антонов Алексей", "Александрова-Красноярская Анастасия"]
        rows = [(str(i), name, {}) for i, name in enumerate(names)]
        locations = [f"group_photo_{i:02}" for i in range(1, 9)]
        table.resize(640, 320)
        table.populate(locations, rows)
        table.show()
        self.wait(lambda: table.horizontalScrollBar().isVisible())
        required = max(table.horizontalHeader().sectionSizeHint(0), table.sizeHintForColumn(0))
        self.assertGreaterEqual(table.columnWidth(0), required)

        table.populate([*locations, "virt_spread_01"], rows)
        self.app.processEvents()
        self.assertGreaterEqual(table.columnWidth(0), required)
        table.resize(table.horizontalHeader().length() + 200, 320)
        self.wait(lambda: table.columnWidth(0) > required and not table.horizontalScrollBar().isVisible())
        table.resize(640, 320)
        self.wait(lambda: table.horizontalScrollBar().isVisible() and table.columnWidth(0) == required)
        self.assertGreaterEqual(table.columnWidth(0), table.fontMetrics().horizontalAdvance(names[1]))

    def test_personal_matrix_context_menu_keeps_all_physical_variants(self):
        window = self.personal_matrix()
        table = window.student_location_table
        table.setCurrentItem(table.item(0, 2))
        menu = window._assignment_context_menu(table, table.currentItem())
        names = {action.text() for action in menu.actions()}
        self.assertTrue({"Сохранить как HTML", "Сохранить как CSV", "Открыть файл",
                         "Открыть папку с файлом", "Сведения об ученике", "Сведения о локации"} <= names)
        files = next(action.menu() for action in menu.actions() if action.text() == "Все файлы кадра")
        self.assertEqual({action.text() for action in files.actions()},
                         {str(self.dest / "IMG_901256.jpg")})
        with patch.object(window, "_reveal_file") as reveal:
            next(action for action in menu.actions() if action.text() == "Открыть папку с файлом").trigger()
            reveal.assert_called_once_with(self.dest / "IMG_901256.jpg")
        next(action for action in menu.actions() if action.text() == "Сведения о локации").trigger()
        self.assertIn("Фотографии ученика", window.report.toPlainText())
        menu.deleteLater()

    def test_unknown_selection_warning_links_each_destination_file_and_folder(self):
        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.urls = []

            def handle_starttag(self, tag, attrs):
                href = dict(attrs).get("href", "")
                if tag == "a" and href.startswith("pysm:"):
                    self.urls.append(href)

        files = [self.dest / "IMG_901270.psd", self.dest / "Вариант & 901270.jpg"]
        for path in files:
            path.write_bytes(b"test")
        window = self.open_window(AssignmentsWindow)
        result = window.state.build_result
        self.assertTrue(any(issue.code == "unknown_selection_source" and issue.photo_number == "901270"
                            for issue in result.issues))
        parser = Links()
        parser.feed(window._issues_html(result))
        self.assertEqual(len(parser.urls), 4)
        with patch.object(window, "_reveal_file") as reveal, \
             patch.object(window_base.QDesktopServices, "openUrl") as open_url:
            for url in parser.urls:
                window._open_report_link(QUrl(url))
        self.assertCountEqual([call.args[0] for call in reveal.call_args_list], files)
        self.assertCountEqual([Path(call.args[0].toLocalFile()) for call in open_url.call_args_list], files)

    def test_readiness_report_counts_assigned_numbers_and_extra_physical_images(self):
        for name in ("IMG_901256.jpg", "IMG_901256.psd", "IMG_901270.jpg",
                     "unknown_123456.jpeg", "без номера.JPG", "IMG_901256.xmp"):
            (self.dest / name).write_bytes(b"test")
        window = self.open_window(AssignmentsWindow)
        self.click(window, "Создать план вёрстки")
        result = window.state.build_result
        self.assertTrue(window._album_readiness(result)["ready"])
        self.assertEqual({path.name for path in window._extra_destination_files(result)},
                         {"IMG_901270.jpg", "unknown_123456.jpeg", "без номера.JPG"})
        html = window._completion_report_html(result)
        for text in ("Назначено уникальных номеров:</b> 1", "в целевой папке:</b> 1",
                     "Всего файлов JPG/JPEG/PSD в целевой папке:</b> 5",
                     "Дополнительных файлов без назначения:</b> 3",
                     "unknown_123456.jpeg", "без номера.JPG"):
            self.assertIn(text, html)
        self.assertNotIn("Количество отобранных фотографий совпадает", html)
        (self.dest / "IMG_901256.jpg").unlink()
        (self.dest / "IMG_901256.psd").unlink()
        self.click(window, "Обновить список")
        readiness = window._album_readiness(window.state.build_result)
        self.assertFalse(readiness["ready"])
        self.assertEqual(readiness["missing_numbers"], ["901256"])

    def test_personal_context_menu_uses_active_theme_including_submenus(self):
        from pysm_lib.theme_manager import ThemeManager

        window = self.personal_matrix()
        table = window.student_location_table
        table.setCurrentItem(table.item(0, 2))
        original_style = self.app.styleSheet()
        try:
            manager = ThemeManager()
            for theme, background, foreground in (
                ("default", "#ffffff", "#000000"),
                ("dark", "#252526", "#d4d4d4"),
            ):
                with self.subTest(theme=theme):
                    manager.set_active_theme(theme)
                    self.app.setStyleSheet(manager.get_active_theme_qss())
                    menu = window._assignment_context_menu(table, table.currentItem())
                    submenu = next(action.menu() for action in menu.actions()
                                   if action.text() == "Все файлы кадра")
                    file_menu = submenu.actions()[0].menu()
                    for popup in (menu, submenu, file_menu):
                        popup.popup(window.mapToGlobal(QPoint(20, 20)))
                        self.app.processEvents()
                        self.assertEqual(popup.palette().color(popup.backgroundRole()).name(), background)
                        self.assertEqual(popup.palette().color(popup.foregroundRole()).name(), foreground)
                        image = popup.grab().toImage()
                        self.assertEqual(image.pixelColor(10, image.height() - 10).name(), background)
                        popup.close()
                    menu.deleteLater()
        finally:
            self.app.setStyleSheet(original_style)

    def test_personal_matrix_is_read_only_and_preserves_exports_and_assignments(self):
        window = self.personal_matrix()
        before = (snapshot(self.source), snapshot(self.dest), self.selection.read_bytes(),
                  (self.analysis / "info_faces.json").read_bytes(), window.state.build_result.assignment_payload(),
                  window._student_location_html(), window._layout_file_matrix())
        table = window.student_location_table
        table.setCurrentItem(table.item(0, 2))
        QTest.keyClick(table, Qt.Key.Key_F2)
        QTest.keyClicks(table, "123456")
        self.click(window, "Обновить список")
        after = (snapshot(self.source), snapshot(self.dest), self.selection.read_bytes(),
                 (self.analysis / "info_faces.json").read_bytes(), window.state.build_result.assignment_payload(),
                 window._student_location_html(), window._layout_file_matrix())
        self.assertEqual(before, after)
        self.assertFalse(self.assignment.exists())

    def test_csv_export_keeps_multiple_files_on_one_student_line(self):
        from PySide6.QtWidgets import QFileDialog

        window = self.personal_matrix()
        locations = ["portrait", "group"]
        students = [(window.roster.students[0], {"portrait": ["фото;1.psd", 'фото"2.psd'], "group": []}),
                    (window.roster.students[1], {"portrait": ["фото3.psd"], "group": ["группа.psd"]})]
        output = self.root / "photo.csv"
        with patch.object(window, "_layout_file_matrix", return_value=(locations, students)), \
             patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
            window._save_student_location_csv()
        raw = output.read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))
        text = raw.decode("utf-8-sig")
        self.assertEqual(len(text.splitlines()), 3)
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream, delimiter=";"))
        self.assertEqual(rows, [["Фамилия", "Имя", "Отчество", "@portrait", "@group"],
                                ["Иванова", "Анна", "", 'фото;1.psd, фото"2.psd', ""],
                                ["Петров", "Иван", "", "фото3.psd", "группа.psd"]])

    def test_csv_exports_student_info_for_duplicate_names_without_mixing_photos(self):
        from PySide6.QtWidgets import QFileDialog

        data = json.loads(self.list_file.read_text(encoding="utf-8"))
        first, second = data["students"]
        first.update(patronymic="Ивановна", info={"Цитата": "Привет;\nмир", "Хобби": "Музыка"})
        second.update(surname="Иванова", name="Анна", patronymic="Ивановна",
                      info={"Цитата": 'Текст "в кавычках"', "Другое": 0})
        write_json(self.list_file, data)
        self.image(self.dest / "IMG_901256.jpg")
        window = self.open_window(AssignmentsWindow)
        output = self.root / "photo.csv"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(output), "")):
            window._save_student_location_csv()
        with output.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=";")
            rows = list(reader)
        self.assertEqual(reader.fieldnames, ["Фамилия", "Имя", "Отчество", "@group_photo_01", "@portrait",
                                             "Цитата", "Хобби", "Другое"])
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["Цитата"] for row in rows], ["Привет;\nмир", 'Текст "в кавычках"'])
        self.assertEqual([row["Хобби"] for row in rows], ["Музыка", ""])
        self.assertEqual([row["Другое"] for row in rows], ["", "0"])
        self.assertEqual([row["Отчество"] for row in rows], ["Ивановна", "Ивановна"])
        self.assertEqual([row["@portrait"] for row in rows], ["IMG_901256.jpg", ""])

    def test_full_entrypoint_event_loops(self):
        before = (self.selection.read_bytes(), file_signature(self.selection))
        for stage in ("selection_import", "selection_assignments"):
            args = [sys.executable, str(SUITE / "_tests/entrypoint_probe.py"),
                    str(SUITE / stage / f"run_{stage}.py"),
                    "--student_list_file", str(self.list_file),
                    "--analysis_dir", str(self.analysis), "--session_name", "Класс",
                    "--photo_session", "SCHOOL"]
            if stage != "selection_import":
                args += ["--dest_dir", str(self.dest)]
            result = subprocess.run(args, cwd=self.root, capture_output=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            outcome = json.loads(result.stdout.splitlines()[-1])
            self.assertTrue(outcome["opened"])
            self.assertEqual(outcome["tabs"], 0 if stage == "selection_import" else 2)
        self.assertEqual(before, (self.selection.read_bytes(), file_signature(self.selection)))

    def test_each_window_persists_its_own_geometry(self):
        windows = [self.open_window(cls) for cls in (ImportWindow, AssignmentsWindow)]
        with patch.object(window_base, "IS_MANAGED_RUN", True), \
             patch.object(window_base, "pysm_context") as context:
            for window in windows:
                window._save_window_state()
        keys = [call.args[0] for call in context.set_structured.call_args_list]
        self.assertEqual(keys, ["win_state.photo_selection04_import", "win_state.photo_selection04_assignments"])
        states = [call.args[1] for call in context.set_structured.call_args_list]
        self.assertNotIn("active_tab", states[0])
        self.assertEqual(states[1]["active_tab"], windows[1].view_tabs.currentIndex())
        with patch.object(window_base, "IS_MANAGED_RUN", True), \
             patch.object(window_base, "pysm_context") as context, \
             patch.object(window_base.logger, "warning") as warning:
            context.get_structured.return_value = {**states[0], "active_tab": 0}
            windows[0]._restore_window_state()
            warning.assert_not_called()

    def test_stale_matches_cannot_restore_removed_or_reassigned_faces(self):
        self.image(self.dest / "IMG_901256.jpg")
        self.image(self.dest / "PH_IMG_901270.jpg")
        write_json(self.analysis / "matches_portrait_to_group.json", {
            "32": {"student_id": "A7K3-S001", "group_photos": [{"filename": "IMG_901270.jpg"}]},
        })
        group = self.info["IMG_901270.jpg"]
        group["faces"] = [{}]
        write_json(self.analysis / "info_faces.json", self.info)
        result = self.build_plan()
        self.assertEqual(result.assignments, {"A7K3-S001": ["901256"]})
        self.assertIn("photographer_photo_without_students", {i.code for i in result.issues})

        group["faces"] = [{"student_id": "A7K3-S002", "manual_person_cluster": True,
                           "matched_portrait_cluster_label": 32}]
        write_json(self.analysis / "info_faces.json", self.info)
        outcome = self.worker("build")
        self.assertTrue(outcome.assignment_saved)
        self.assertEqual(outcome.result.assignments, {
            "A7K3-S001": ["901256"], "A7K3-S002": ["901270"],
        })
        saved = json.loads(self.assignment.read_text(encoding="utf-8"))["assignments"]
        self.assertEqual(saved["A7K3-S001"], {"portrait": ["901256"]})
        self.assertEqual(saved["A7K3-S002"], {"group_photo_01": ["901270"]})

    def test_publication_ignores_damaged_and_changing_matches(self):
        self.image(self.dest / "IMG_901256.jpg")
        report = self.analysis / "matches_portrait_to_group.json"
        report.write_text("{", encoding="utf-8")
        original = workers.PhotoSelectionOperationWorker._build

        def replace_report(worker):
            result = original(worker)
            write_json(report, {"unrelated": {}})
            return result

        with patch.object(workers.PhotoSelectionOperationWorker, "_build", replace_report):
            outcome = self.worker("build")
        self.assertFalse(outcome.outdated)
        self.assertTrue(outcome.assignment_saved)

    def test_unrecognized_selection_is_independent_of_recognition(self):
        self.info["IMG_901256.jpg"]["faces"] = [{"student_id": "A7K3-S002"}]
        write_json(self.analysis / "info_faces.json", self.info)
        self.file("IMG_901256.jpg")
        result = self.build_plan()
        self.assertEqual(result.assignments["A7K3-S001"], ["901256"])
        self.assertIn("student_not_recognized", {i.code for i in result.issues})
        old = original_core.build_assignments(**self.inputs())
        self.assertEqual(result.assignments, old.assignments)
        self.assertEqual([vars(i) for i in result.issues if i.code != "selected_file_missing"], [vars(i) for i in old.issues])

    def test_partial_copy_failure_preserves_successes_and_cleans_temporary_file(self):
        self.file("IMG_901256.CR3")
        self.file("IMG_901256.xmp", b"xmp")
        result = copy_runner._calculate(self.copy_config())
        original = copy_service.shutil.copy2

        def fail_sidecar(source, target):
            if source.suffix == ".xmp":
                raise OSError("Synthetic sidecar failure")
            return original(source, target)

        with patch.object(copy_service.shutil, "copy2", side_effect=fail_sidecar):
            outcome = copy_service.copy_selected_files(result, self.source, self.dest)
        self.assertEqual(outcome.copied, 1)
        self.assertIn("copy_failed", {i.code for i in outcome.issues})
        self.assertTrue((self.dest / "IMG_901256.CR3").exists())
        self.assertFalse(list(self.dest.rglob("*.tmp")))

    def test_cli_passports_and_independent_entrypoints(self):
        from pysm_lib.script_scanner import read_script_passport, find_run_file
        for stage in ("selection_import", "selection_copy", "selection_assignments"):
            folder = SUITE / stage
            passport, error = read_script_passport(folder)
            self.assertFalse(error)
            self.assertIsNotNone(passport)
            entry = find_run_file(folder)
            self.assertTrue(entry.is_file())
            result = subprocess.run([sys.executable, str(entry), "--help"], cwd=self.root,
                                    capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 0, result.stderr)
            parser = make_parser(stage)
            self.assertEqual(set(passport["command_line_args_meta"]), {a.dest for a in parser._actions if a.dest != "help"})
            self.assertEqual(b"--source_dir" in result.stdout, stage == "selection_copy")
            self.assertNotIn(b"--operation", result.stdout)
            self.assertNotIn(b"<b>", result.stdout)

    def test_entrypoints_do_not_share_generic_lib_or_common_modules(self):
        """All stages can coexist with unrelated packages named _lib/_common."""
        with patch.dict(sys.modules, {"_lib": ModuleType("_lib"), "_common": ModuleType("_common")}):
            for stage in ("selection_import", "selection_copy", "selection_assignments"):
                entry = importlib.import_module(f"photo_selection2.{stage}.run_{stage}")
                app_module = importlib.import_module(
                    f"photo_selection2.{stage}._lib.{'runner' if stage == 'selection_copy' else 'app'}"
                )
                function = "run_copy" if stage == "selection_copy" else "run_application"
                with patch.object(entry, "get_config", return_value=Namespace()), \
                     patch.object(app_module, function, return_value=stage):
                    self.assertEqual(entry.main(), stage)

    def test_portable_suite_full_entrypoints_use_the_copied_modules(self):
        portable = self.root / "portable scripts/photo_selection2"
        shutil.copytree(SUITE, portable, ignore=shutil.ignore_patterns("__pycache__", "_tests"))
        self.file("IMG_901256.CR3")
        env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8")
        for key in ("PYSM_CONTEXT_FILE", "PYSM_CONTEXT_SHM_NAME", "PYSM_CONTEXT_MODE"):
            env.pop(key, None)
        for stage in ("selection_import", "selection_copy", "selection_assignments"):
            entry = portable / stage / f"run_{stage}.py"
            if stage == "selection_copy":
                args = [sys.executable, str(entry), "--analysis_dir", str(self.analysis),
                        "--source_dir", str(self.source), "--dest_dir", str(self.dest)]
            else:
                args = [sys.executable, str(SUITE / "_tests/entrypoint_probe.py"), str(entry),
                        "--student_list_file", str(self.list_file), "--analysis_dir", str(self.analysis),
                        "--session_name", "Класс", "--photo_session", "SCHOOL"]
                if stage == "selection_assignments":
                    args += ["--dest_dir", str(self.dest)]
            result = subprocess.run(args, cwd=self.root, env=env, capture_output=True,
                                    encoding="utf-8", timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            if stage != "selection_copy":
                outcome = json.loads(result.stdout.splitlines()[-1])
                self.assertTrue(Path(outcome["module_file"]).is_relative_to(portable))
                self.assertIn("</b>", result.stdout)
            else:
                self.assertIn("Скопировано: 1.", result.stdout)
                self.assertEqual((self.dest / "IMG_901256.CR3").read_bytes(), b"raw")

    def test_import_resource_report_is_returned_once_and_reports_unsaved_changes(self):
        window = self.open_window(ImportWindow)
        with patch.object(window_base, "pysm_context") as context:
            html = window._completion_log_html()
            self.assertIsInstance(html, str)
            self.assertIn(self.selection.resolve().as_uri(), html)
            self.assertIn("Рабочая<br>папка", html)
            context.log_html.assert_not_called()
            window._emit_final_log_once()
            window._emit_final_log_once()
            context.log_html.assert_called_once_with(html)
        window.document.apply("A7K3-S002", ["901270"], source="manual")
        self.assertEqual(html, window._completion_log_html(), "Draft changes must not affect the saved selection report")

    def test_copy_report_failure_does_not_fail_completed_move(self):
        source = self.file("IMG_901256.CR3")
        config = self.copy_config()
        config.mode = "move"
        output, errors = io.StringIO(), io.StringIO()
        with patch.object(copy_runner, "StandardTreeBuilder", side_effect=RuntimeError("Report failed")), \
             redirect_stdout(output), redirect_stderr(errors):
            self.assertEqual(copy_runner.run_copy(config), 0)
        self.assertFalse(source.exists())
        self.assertEqual((self.dest / "IMG_901256.CR3").read_bytes(), b"raw")
        self.assertIn("Перемещение завершено", output.getvalue())
        self.assertIn("Предупреждение", errors.getvalue())

    def test_copy_full_entrypoint_without_pysm_or_qt(self):
        self.file("IMG_901256.CR3")
        code = '''
import importlib.abc, runpy, sys
class NoPySM(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pysm_lib', 'PySide6'}:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, NoPySM())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
'''
        result = subprocess.run([
            sys.executable, "-c", code, str(SUITE / "selection_copy/run_selection_copy.py"),
            "--analysis_dir", str(self.analysis), "--source_dir", str(self.source),
            "--dest_dir", str(self.dest),
        ], cwd=self.root, env=dict(os.environ, PYTHONIOENCODING="utf-8"),
           capture_output=True, encoding="utf-8", timeout=20)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Скопировано: 1.", result.stdout)
        self.assertIn(str(self.dest), result.stdout)

    def copy_subprocess(self, *extra_args):
        """Use the real managed progress protocol, without a PySM context file."""
        env = dict(os.environ)
        for key in ("PYSM_CONTEXT_FILE", "PYSM_CONTEXT_SHM_NAME", "PYSM_CONTEXT_MODE"):
            env.pop(key, None)
        env.update(PY_SCRIPT_MANAGER_ACTIVE="1", PYTHONIOENCODING="utf-8")
        args = [sys.executable, str(SUITE / "_tests/copy_entrypoint_probe.py"),
                str(SUITE / "selection_copy/run_selection_copy.py"),
                "--analysis_dir", str(self.analysis), "--source_dir", str(self.source),
                "--dest_dir", str(self.dest), *extra_args]
        result = subprocess.run(args, cwd=self.root, env=env, capture_output=True,
                                encoding="utf-8", timeout=20)
        self.assertIn("COPY_PROBE_NO_GUI", result.stdout, result.stdout + result.stderr)
        progress = []
        for line in result.stderr.splitlines():
            try:
                payload = json.loads(line)
            except ValueError:
                continue
            if payload.get("type") == "progress":
                progress.append(payload)
        self.assertTrue(progress)
        self.assertEqual(progress[-1], {"type": "progress", "current": 0, "total": 0, "text": ""})
        return result, progress

    def test_headless_photographer_only_without_selection(self):
        """A photographer can transfer known frames before clients import choices."""
        self.selection.unlink()
        self.file("nested/ph_IMG_901270.jpg", b"photo")
        self.file("nested/IMG_901270.xmp", b"metadata")
        unselected = self.file("IMG_901256.jpg", b"not selected")
        excluded = self.file("Masks/PH_IMG_901256.png", b"mask")
        unknown = self.file("PH_IMG_901299.jpg", b"not analyzed")
        before = snapshot(self.analysis)
        for mode, conflict in (("copy", "skip"), ("move", "overwrite")):
            with self.subTest(mode=mode):
                result, progress = self.copy_subprocess("--mode", mode, "--on_conflict", conflict)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("photo_selection.json отсутствует", result.stdout)
                self.assertEqual({p["current"] for p in progress if p["total"] == 2}, {0, 1, 2})
                self.assertEqual(snapshot(self.dest), {
                    "ph_IMG_901270.jpg": hashlib.sha256(b"photo").hexdigest(),
                    "IMG_901270.xmp": hashlib.sha256(b"metadata").hexdigest(),
                })
                self.assertEqual((self.source / "nested/ph_IMG_901270.jpg").exists(), mode == "copy")
                self.assertEqual((self.source / "nested/IMG_901270.xmp").exists(), mode == "copy")
                self.assertTrue(all(path.exists() for path in (unselected, excluded, unknown)))
                self.assertEqual(snapshot(self.analysis), before)
                self.assertFalse(self.selection.exists())

    def test_headless_no_selection_and_no_photographer_is_noop(self):
        self.selection.unlink()
        source = self.file("IMG_901256.jpg")
        result, _ = self.copy_subprocess("--mode", "move")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Нет исходных файлов для перемещения", result.stdout)
        self.assertTrue(source.exists())
        self.assertEqual(snapshot(self.dest), {})
        self.assertFalse(self.selection.exists())

    def test_headless_missing_destination_created_without_selected_files(self):
        """An empty transfer still prepares the requested destination directory."""
        self.selection.unlink()
        source = self.file("IMG_901256.jpg")
        self.dest = self.root / "new album/photos/STREET"
        result, _ = self.copy_subprocess("--mode", "move")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.dest.is_dir())
        self.assertNotIn("Папка не найдена", result.stdout)
        self.assertTrue(source.exists())
        self.assertEqual(snapshot(self.dest), {})

    def test_headless_missing_destination_transfers_photographer_files(self):
        """Both modes create every missing parent and the location folder."""
        self.selection.unlink()
        source = self.file("PH_IMG_901270.psd", b"photo")
        for mode in ("copy", "move"):
            with self.subTest(mode=mode):
                self.dest = self.root / mode / "new album/photos/STREET"
                result, _ = self.copy_subprocess("--mode", mode)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual((self.dest / source.name).read_bytes(), b"photo")
                self.assertEqual(source.exists(), mode == "copy")
                self.assertNotIn("Папка не найдена", result.stdout)

    def test_headless_destination_creation_failure_prevents_transfer(self):
        self.selection.unlink()
        source = self.file("PH_IMG_901270.psd")
        self.dest = self.root / "blocked/photos"
        self.dest.parent.write_bytes(b"existing file")
        with patch.object(copy_runner, "copy_selected_files") as transfer, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(copy_runner.run_copy(self.copy_config()), 1)
        transfer.assert_not_called()
        self.assertIn("Не удалось создать целевую папку", errors.getvalue())
        self.assertTrue(source.exists())
        self.assertEqual(self.dest.parent.read_bytes(), b"existing file")

    def test_headless_invalid_input_does_not_create_destination(self):
        self.dest = self.root / "new album/photos/STREET"
        self.selection.write_text("{broken", encoding="utf-8")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(self.copy_config()), 1)
        self.assertFalse(self.dest.parent.exists())

    def test_headless_photographer_in_destination_without_selection(self):
        self.selection.unlink()
        self.file("IMG_901270.xmp", b"settings")
        target = self.dest / "PH_IMG_901270.jpg"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"existing photo")
        self.copy_now()
        self.assertEqual((target.parent / "IMG_901270.xmp").read_bytes(), b"settings")
        self.assertEqual(target.read_bytes(), b"existing photo")
        self.assertFalse(self.selection.exists())

    def test_headless_bad_selection_is_not_photographer_only(self):
        """Only absence is optional, not invalid JSON or a directory at its path."""
        source = self.file("PH_IMG_901270.jpg")
        self.selection.write_text("{broken", encoding="utf-8")
        for kind in ("invalid_json", "directory"):
            with self.subTest(kind=kind):
                if kind == "directory":
                    self.selection.unlink()
                    self.selection.mkdir()
                result, _ = self.copy_subprocess("--mode", "move")
                self.assertEqual(result.returncode, 1)
                self.assertTrue(source.exists())
                self.assertEqual(snapshot(self.dest), {})

    def test_headless_selection_created_during_scan_prevents_copy(self):
        """A first client save during scanning must invalidate the prepared list."""
        self.selection.unlink()
        self.file("PH_IMG_901270.jpg")
        calculate = copy_runner._calculate

        def create_selection(config):
            result = calculate(config)
            save_document(self.selection, self.document)
            return result

        with patch.object(copy_runner, "_calculate", side_effect=create_selection), \
             patch.object(copy_runner, "copy_selected_files") as copy, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(copy_runner.run_copy(self.copy_config()), 1)
        self.assertIn("Выбор изменён во время проверки", errors.getvalue())
        self.assertTrue(self.selection.is_file())
        copy.assert_not_called()

    def test_headless_copy_entrypoint_progress_and_json_preservation(self):
        self.file("IMG_901256.CR3")
        self.file("IMG_901256.xmp")
        write_json(self.assignment, {"sentinel": "unchanged"})
        before = [(p.read_bytes(), file_signature(p)) for p in (self.selection, self.assignment)]
        result, progress = self.copy_subprocess()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        frames = [p for p in progress if p["total"] == 2]
        self.assertEqual({p["current"] for p in frames}, {0, 1, 2})
        self.assertIn("Скопировано: 2. Пропущено: 0.", result.stdout)
        self.assertEqual(before, [(p.read_bytes(), file_signature(p)) for p in (self.selection, self.assignment)])
        result, _ = self.copy_subprocess()
        self.assertEqual(result.returncode, 0)
        self.assertIn("Скопировано: 0. Пропущено: 2.", result.stdout)

    def test_headless_default_skip_preserves_existing_file_and_closes_progress(self):
        self.file("IMG_901256.CR3")
        self.file("IMG_901256.xmp", b"sidecar")
        target = self.dest / "IMG_901256.CR3"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"RAW")
        result, _ = self.copy_subprocess()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Копирование завершено", result.stdout)
        self.assertEqual(target.read_bytes(), b"RAW")
        self.assertEqual((target.parent / "IMG_901256.xmp").read_bytes(), b"sidecar")
        self.assertIn("Скопировано: 1. Пропущено: 1.", result.stdout)

    def test_headless_overwrite_replaces_existing_bytes(self):
        self.file("IMG_901256.CR3", b"new")
        target = self.dest / "IMG_901256.CR3"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"old")
        before = snapshot(self.analysis)
        result, progress = self.copy_subprocess("--on_conflict", "overwrite")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(target.read_bytes(), b"new")
        self.assertIn("Скопировано: 1. Пропущено: 0.", result.stdout)
        self.assertTrue(any(p["current"] == p["total"] == 1 for p in progress))
        result, _ = self.copy_subprocess("--on_conflict", "overwrite")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Скопировано: 1. Пропущено: 0.", result.stdout)
        self.assertEqual(snapshot(self.analysis), before)
        self.assertFalse(list(self.dest.rglob("*.tmp")))

    def test_headless_rename_uses_first_available_suffix_and_repeats(self):
        self.file("IMG_901256.jpg", b"same")
        target = self.dest / "IMG_901256.jpg"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"same")
        target.with_name("IMG_901256 (1).jpg").write_bytes(b"keep one")
        target.with_name("IMG_901256 (3).jpg").write_bytes(b"keep three")
        before = snapshot(self.analysis)
        for suffix in (2, 4):
            result, _ = self.copy_subprocess("--on_conflict", "rename")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(target.with_name(f"IMG_901256 ({suffix}).jpg").read_bytes(), b"same")
            self.assertIn("Скопировано: 1. Пропущено: 0.", result.stdout)
        self.assertEqual(target.read_bytes(), b"same")
        self.assertEqual(target.with_name("IMG_901256 (1).jpg").read_bytes(), b"keep one")
        self.assertEqual(target.with_name("IMG_901256 (3).jpg").read_bytes(), b"keep three")
        self.assertEqual(snapshot(self.analysis), before)
        self.assertFalse(list(self.dest.rglob("*.tmp")))

    def test_overwrite_failure_preserves_old_file_and_other_copies(self):
        self.file("IMG_901256.CR3", b"new raw")
        self.file("IMG_901256.xmp", b"new xmp")
        target = self.dest / "IMG_901256.CR3"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"old raw")
        original_copy2 = copy_service.shutil.copy2

        def fail_raw(source, temporary):
            if source.suffix == ".CR3":
                temporary.write_bytes(b"partial")
                raise OSError("Synthetic partial write failure")
            return original_copy2(source, temporary)

        config = self.copy_config()
        config.on_conflict = "overwrite"
        with patch.object(copy_service.shutil, "copy2", side_effect=fail_raw), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(config), 1)
        self.assertEqual(target.read_bytes(), b"old raw")
        self.assertEqual(target.with_suffix(".xmp").read_bytes(), b"new xmp")
        self.assertFalse(list(self.dest.rglob("*.tmp")))

    def test_overwrite_publish_failure_preserves_old_file(self):
        self.file("IMG_901256.CR3", b"new")
        target = self.dest / "IMG_901256.CR3"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"old")
        config = self.copy_config()
        config.on_conflict = "overwrite"
        with patch.object(copy_service.os, "replace", side_effect=PermissionError("File locked")), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(config), 1)
        self.assertEqual(target.read_bytes(), b"old")
        self.assertFalse(list(self.dest.rglob("*.tmp")))

    def test_same_physical_file_is_skipped_in_every_mode(self):
        self.file("IMG_901256.CR3")
        for mode in ("copy", "move"):
            for conflict in ("skip", "overwrite", "rename"):
                config = self.copy_config()
                config.dest_dir = str(self.source)
                config.on_conflict = conflict
                config.mode = mode
                before = snapshot(self.source)
                report = self.copy_now(config)
                label = "Перемещено" if mode == "move" else "Скопировано"
                self.assertIn(f"{label}: 0. Пропущено: 1.", report)
                self.assertEqual(snapshot(self.source), before)

    def test_skip_and_rename_handle_destination_created_during_publish(self):
        self.file("IMG_901256.CR3", b"new")
        original_rename = copy_service.os.rename
        for mode in ("skip", "rename"):
            config = self.copy_config()
            config.dest_dir = str(self.root / f"race-{mode}")
            config.on_conflict = mode
            target = Path(config.dest_dir) / "IMG_901256.CR3"
            raced = False

            def publish_after_race(temporary, destination):
                nonlocal raced
                if not raced:
                    raced = True
                    destination.write_bytes(b"other process")
                    raise FileExistsError("Name claimed during publication")
                return original_rename(temporary, destination)

            with patch.object(copy_service.os, "rename", side_effect=publish_after_race):
                report = self.copy_now(config)
            self.assertTrue(raced)
            self.assertEqual(target.read_bytes(), b"other process")
            if mode == "rename":
                self.assertEqual(target.with_name("IMG_901256 (1).CR3").read_bytes(), b"new")
                self.assertIn("Скопировано: 1. Пропущено: 0.", report)
            else:
                self.assertIn("Скопировано: 0. Пропущено: 1.", report)
            self.assertFalse(list(Path(config.dest_dir).rglob("*.tmp")))

    def test_headless_copy_without_roster_matches_or_session_arguments(self):
        self.list_file.unlink()
        for filename in ("matches_portrait_to_group.json", "photo_assignments.json"):
            (self.analysis / filename).write_text("not JSON", encoding="utf-8")
        self.info["IMG_901270.jpg"]["faces"] = [{"student_id": "UNKNOWN"}]
        write_json(self.analysis / "info_faces.json", self.info)
        self.document.apply("A7K3-S002", ["901256", "001234"], source="manual")
        save_document(self.selection, self.document)
        self.file("IMG_901256.CR3")
        self.file("IMG_001234.CR3")
        self.file("nested/PH_IMG_901270.psd")
        before = snapshot(self.analysis)
        result, _ = self.copy_subprocess()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Скопировано: 3. Пропущено: 0.", result.stdout)
        self.assertTrue((self.dest / "IMG_901256.CR3").is_file())
        self.assertTrue((self.dest / "IMG_001234.CR3").is_file())
        self.assertTrue((self.dest / "PH_IMG_901270.psd").is_file())
        self.assertEqual(snapshot(self.analysis), before)

    def test_copy_cli_exposes_only_copy_inputs(self):
        config = self.copy_config()
        self.assertEqual(set(vars(config)), {"analysis_dir", "source_dir", "dest_dir", "exclude_dirs", "on_conflict", "mode", "layout"})
        self.assertEqual(config.exclude_dirs, "Masks")
        self.assertEqual(config.on_conflict, "skip")
        self.assertEqual(config.mode, "copy")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            make_parser("selection_copy").parse_args([
                "--analysis_dir", str(self.analysis), "--source_dir", str(self.source),
                "--dest_dir", str(self.dest), "--mode", "invalid",
            ])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            make_parser("selection_copy").parse_args([
                "--analysis_dir", str(self.analysis), "--source_dir", str(self.source),
                "--dest_dir", str(self.dest), "--on_conflict", "invalid",
            ])
        for name in ("student_list_file", "session_name", "photo_session"):
            with self.subTest(name=name), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                make_parser("selection_copy").parse_args([
                    "--analysis_dir", str(self.analysis), "--source_dir", str(self.source),
                    "--dest_dir", str(self.dest), f"--{name}", "unused",
                ])

    def test_headless_move_flattens_paths_and_preserves_json_and_excluded_files(self):
        names = ["IMG_901256.CR3", "CaptureOne/Settings/IMG_901256.CR3.cos",
                 "IMG_901256.xmp", "exports/PH_IMG_901270.jpg"]
        for name in names:
            self.file(name, name.encode())
        self.file("nested/Masks/IMG_901256.png", b"excluded")
        self.file("IMG_999999.jpg", b"unselected")
        before = snapshot(self.analysis)
        result, progress = self.copy_subprocess("--mode", "move")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Перемещено: 4. Пропущено: 0.", result.stdout)
        self.assertTrue(any(p["current"] == p["total"] == 4 for p in progress))
        for name in names:
            self.assertFalse((self.source / name).exists())
        for relative in ["IMG_901256.CR3", "CaptureOne/Settings/IMG_901256.CR3.cos",
                         "IMG_901256.xmp", "PH_IMG_901270.jpg"]:
            self.assertTrue((self.dest / relative).is_file())
        self.assertEqual((self.source / "nested/Masks/IMG_901256.png").read_bytes(), b"excluded")
        self.assertTrue((self.source / "IMG_999999.jpg").is_file())
        self.assertEqual(snapshot(self.analysis), before)
        result, _ = self.copy_subprocess("--mode", "move")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Нет исходных файлов для перемещения", result.stdout)

    def test_headless_move_conflict_policies(self):
        target = self.dest / "IMG_901256.CR3"
        target.parent.mkdir(exist_ok=True)
        for conflict in ("skip", "overwrite", "rename"):
            with self.subTest(conflict=conflict):
                source = self.file("IMG_901256.CR3", b"new")
                target.write_bytes(b"old")
                result, _ = self.copy_subprocess("--mode", "move", "--on_conflict", conflict)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                if conflict == "skip":
                    self.assertEqual(source.read_bytes(), b"new")
                    self.assertEqual(target.read_bytes(), b"old")
                    self.assertIn("Перемещено: 0. Пропущено: 1.", result.stdout)
                else:
                    self.assertFalse(source.exists())
                    self.assertIn("Перемещено: 1. Пропущено: 0.", result.stdout)
                    if conflict == "overwrite":
                        self.assertEqual(target.read_bytes(), b"new")
                    else:
                        self.assertEqual(target.read_bytes(), b"old")
                        self.assertEqual(target.with_name("IMG_901256 (1).CR3").read_bytes(), b"new")

    def test_move_write_and_publish_failures_preserve_original(self):
        source = self.file("IMG_901256.CR3", b"new")
        target = self.dest / "IMG_901256.CR3"
        target.parent.mkdir(exist_ok=True)
        target.write_bytes(b"old")
        config = self.copy_config()
        config.mode, config.on_conflict = "move", "overwrite"
        for module, name in [(copy_service.shutil, "copy2"), (copy_service.os, "replace")]:
            with self.subTest(name=name), patch.object(module, name, side_effect=OSError("Synthetic failure")), \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(copy_runner.run_copy(config), 1)
            self.assertEqual(source.read_bytes(), b"new")
            self.assertEqual(target.read_bytes(), b"old")
            self.assertFalse(list(self.dest.rglob("*.tmp")))

    def test_move_failed_source_removal_keeps_copy_and_continues(self):
        source = self.file("IMG_901256.CR3", b"raw")
        sidecar = self.file("IMG_901256.xmp", b"xmp")
        original_unlink = Path.unlink

        def refuse_original(path, *args, **kwargs):
            if path == source:
                raise PermissionError("Original is locked")
            return original_unlink(path, *args, **kwargs)

        config = self.copy_config()
        config.mode = "move"
        output = io.StringIO()
        with patch.object(Path, "unlink", refuse_original), redirect_stdout(output), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(config), 1)
        self.assertEqual(source.read_bytes(), b"raw")
        self.assertEqual((self.dest / "IMG_901256.CR3").read_bytes(), b"raw")
        self.assertEqual((self.dest / "IMG_901256.xmp").read_bytes(), b"xmp")
        self.assertFalse(sidecar.exists())
        self.assertIn("Перемещено: 1. Пропущено: 0.", output.getvalue())
        self.assertIn("Скопировано без удаления оригинала: 1.", output.getvalue())
        self.assertFalse(list(self.dest.rglob("*.tmp")))

    def test_move_does_not_delete_source_changed_during_copy(self):
        source = self.file("IMG_901256.CR3", b"original")
        original_copy2 = copy_service.shutil.copy2

        def edit_after_copy(path, temporary):
            result = original_copy2(path, temporary)
            path.write_bytes(b"updated original")
            return result

        config = self.copy_config()
        config.mode = "move"
        with patch.object(copy_service.shutil, "copy2", side_effect=edit_after_copy), \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(config), 1)
        self.assertEqual(source.read_bytes(), b"updated original")
        self.assertEqual((self.dest / "IMG_901256.CR3").read_bytes(), b"original")

    def test_headless_invalid_selection_blocks_copy(self):
        self.file("IMG_901256.CR3")
        cases = [
            {"schema_version": 99, "students": {}},
            {"schema_version": 1, "students": []},
            {"schema_version": 1, "students": {"A7K3-S001": None}},
            {"schema_version": 1, "students": {"A7K3-S001": {"selected_numbers": "901256"}}},
            {"schema_version": 1, "students": {"A7K3-S001": {"selected_numbers": ["901256", "123"]}}},
        ]
        for selection in cases:
            with self.subTest(selection=selection):
                write_json(self.selection, selection)
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    self.assertEqual(copy_runner.run_copy(self.copy_config()), 1)
                self.assertEqual(snapshot(self.dest), {})

    def test_headless_unsafe_location_and_ambiguous_filename_block_copy(self):
        self.file("IMG_901256.CR3")
        self.info["IMG_901256.jpg"]["location_name"] = "../outside"
        write_json(self.analysis / "info_faces.json", self.info)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(self.copy_config()), 1)
        self.assertEqual(snapshot(self.dest), {})
        self.info["IMG_901256.jpg"]["location_name"] = "portrait"
        write_json(self.analysis / "info_faces.json", self.info)
        self.file("IMG_901256_901270.jpg")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(self.copy_config()), 1)
        self.assertEqual(snapshot(self.dest), {})

    def test_headless_missing_input_and_empty_source(self):
        result, _ = self.copy_subprocess()
        self.assertEqual(result.returncode, 0)
        self.assertIn("Нет исходных файлов для копирования", result.stdout)
        (self.analysis / "info_faces.json").unlink()
        result, _ = self.copy_subprocess()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Ошибка копирования", result.stderr)

    def test_headless_selection_change_during_scan_prevents_copy(self):
        self.file("IMG_901256.CR3")
        calculate = copy_runner._calculate

        def mutate(config):
            result = calculate(config)
            self.document.apply("A7K3-S002", ["901270"], source="manual")
            save_document(self.selection, self.document)
            return result

        with patch.object(copy_runner, "_calculate", side_effect=mutate), \
             patch.object(copy_runner, "copy_selected_files") as copy, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(copy_runner.run_copy(self.config()), 1)
        copy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
