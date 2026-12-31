"""Offscreen smoke tests for the shared GUI image pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QFrame, QLabel, QMessageBox, QSplitter, QWidget


SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_cluster_editor import MainWindow
from _lib.data_models import Face, ImageRecord
from _lib.editor_delegates import FACE_PIXMAP_ROLE
from _lib.editor_dialogs import EnhanceSettingsDialog, FaceSelectorDialog
from _lib.dialog_theme import emphasize, information_block
from _lib.editor_viewer import ImageViewer
from pysm_lib.pysm_image_cache import AsyncImageLoader, QtImageCache


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    app = QApplication.instance()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        app.processEvents()
        time.sleep(0.005)
    return bool(predicate())


class GuiImagePipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.context = mock.Mock()
        self.context.get_structured.return_value = None
        patcher = mock.patch('run_cluster_editor.pysm_context', self.context)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_main_panel_headers_and_tab_layout(self):
        class WindowWithoutLoader(MainWindow):
            def _start_initial_data_load(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            working = Path(tmp) / "Session" / "Output" / "Analysis_Test"
            working.mkdir(parents=True)
            roster = Path(tmp) / "class.list"
            roster.write_text(json.dumps({"list_id": "A7K3", "students": [
                {"student_id": "A7K3-S001", "surname": "Иванов", "name": "Иван"},
            ]}), encoding="utf-8")
            window = WindowWithoutLoader(working, None, "matches", 1, "", "", roster)
            try:
                dialog_header = information_block(window, "clusterSelectionHeader", "collection_info")
                dialog_title = QLabel("Выберите ученика", dialog_header)
                emphasize(dialog_title, 2)
                for name, text in (
                    ("clusterListHeader", "Test: Эталоны (Портреты)"),
                    ("galleryHeader", "Галерея"),
                    ("photoInfoHeader", "Информация о фото"),
                    ("photoFacesHeader", "Лица на фото"),
                    ("selectedFaceHeader", "Информация о выбранном лице"),
                ):
                    with self.subTest(header=name):
                        header = window.findChild(QFrame, name)
                        self.assertIsNotNone(header)
                        self.assertEqual(
                            header.styleSheet().replace(name, "clusterSelectionHeader"),
                            dialog_header.styleSheet(),
                        )
                        title = header.findChild(QLabel)
                        self.assertEqual(title.text(), text)
                        self.assertTrue(title.font().bold())
                        self.assertEqual(title.font().pointSize(), dialog_title.font().pointSize())
                self.assertIs(window.gallery_label.parentWidget(), window.findChild(QFrame, "galleryHeader"))
                info_margins = window.filter_tabs.widget(0).layout().getContentsMargins()
                self.assertEqual(info_margins, (6, 6, 6, 6))
                filter_layout = window.filter_tabs.widget(1).layout()
                self.assertEqual(filter_layout.getContentsMargins(), info_margins)
                button_item = filter_layout.itemAt(filter_layout.indexOf(window.btn_reset_filters))
                self.assertEqual(button_item.alignment(), Qt.AlignmentFlag.AlignLeft)

                faces_header = window.findChild(QFrame, "photoFacesHeader")
                hint = faces_header.findChild(QLabel, "photoFacesHeaderHint")
                self.assertIsNotNone(hint)
                self.assertEqual(
                    hint.text(),
                    "Для работы с неопознанными лицами используйте контекстное меню "
                    "или нажмите на клавиатуре клавишу 1",
                )
                self.assertTrue(hint.wordWrap())
                window.filter_tabs.setFixedWidth(342)
                window.show()
                self.app.processEvents()
                needed_height = hint.heightForWidth(hint.width())
                self.assertGreater(hint.y(), faces_header.layout().itemAt(0).widget().y())
                self.assertGreater(needed_height, hint.fontMetrics().height())
                self.assertGreaterEqual(hint.height(), needed_height)
            finally:
                window.close()
                self.app.processEvents()

            for mode in ("face", "location", "cleaning"):
                with self.subTest(mode=mode):
                    window = WindowWithoutLoader(working, None, mode, 1, "", "", roster)
                    try:
                        self.assertIsNone(window.findChild(QLabel, "photoFacesHeaderHint"))
                    finally:
                        window.close()
                        self.app.processEvents()

    def test_location_cover_follows_sorted_files_and_save_keeps_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            working = Path(tmp) / "Class" / "Output" / "Analysis_Test"
            images = working / "JPG"
            images.mkdir(parents=True)
            roster = Path(tmp) / "class.list"
            roster.write_text(json.dumps({"list_id": "A7K3", "students": [
                {"student_id": "A7K3-S001", "surname": "Иванов", "name": "Иван"},
            ]}), encoding="utf-8")
            data = {}
            for name in ("photo_000020.jpg", "photo_000010.jpg"):
                image = QImage(64, 64, QImage.Format.Format_RGB32)
                image.fill(QColor("steelblue"))
                self.assertTrue(image.save(str(images / name)))
                data[name] = {"original_shape": [64, 64], "face_count": 0, "faces": [],
                              "location_cluster": 1, "location_name": "yard"}
            info = working / "info_faces.json"
            info.write_text(json.dumps(data), encoding="utf-8")
            plan = working / "photo_assignments.json"
            plan.write_bytes(b"{}")
            window = MainWindow(working, None, "location", 1, "", "", roster)
            with mock.patch.object(window, "_request_cluster_cover") as request:
                try:
                    window.show()
                    self.assertTrue(_wait_until(lambda: window.data_load_thread is None and request.called))
                    self.assertEqual(request.call_args.args[-1]["full_path"].name, "photo_000010.jpg")
                    manager = window.data_manager
                    manager.move_images_to_cluster({}, "2", "park", ["photo_000010.jpg"])
                    manager.rename_cluster({}, "1", "school")
                    self.assertTrue(manager.has_changes())
                    request.reset_mock()
                    self.assertTrue(window._save_changes(silent=True))
                    self.assertFalse(manager.has_changes())
                    covers = {call.args[1]: call.args[2]["full_path"].name for call in request.call_args_list}
                    self.assertEqual(covers, {"1": "photo_000020.jpg", "2": "photo_000010.jpg"})
                    saved = json.loads(info.read_bytes())
                    self.assertEqual(saved["photo_000010.jpg"]["location_cluster"], 2)
                    self.assertEqual(saved["photo_000010.jpg"]["location_name"], "park")
                    self.assertEqual(saved["photo_000020.jpg"]["location_name"], "school")
                    self.assertEqual(plan.read_bytes(), b"{}")
                finally:
                    window.close()
                    self.app.processEvents()

    def test_restored_search_selects_visible_cluster_and_handles_no_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working = root / 'Session' / 'Output' / 'Analysis_Test'
            images = working / 'JPG'
            images.mkdir(parents=True)
            image = QImage(100, 100, QImage.Format.Format_RGB32)
            image.fill(QColor('steelblue'))
            data = {}
            for index, name in enumerate(('Альфа', 'Бета')):
                filename = f'photo_{index:06d}.jpg'
                self.assertTrue(image.save(str(images / filename)))
                data[filename] = {'face_count': 1, 'original_shape': [100, 100],
                                  'location_cluster': index, 'location_name': name,
                                  'faces': [{'bbox': [5, 5, 90, 90], 'face_index': 0}]}
            (working / 'info_faces.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            roster = root / 'class.list'
            roster.write_text(json.dumps({'list_id': 'A7K3', 'students': [
                {'student_id': 'A7K3-S001', 'surname': 'Иванов', 'name': 'Иван'}]}), encoding='utf-8')
            self.context.get_structured.return_value = {'search_bar': 'Бета'}
            window = MainWindow(working, None, 'location', 1, '', '', roster)
            window.show()
            self.context.get_structured.assert_any_call('sys_script_settings.cluster_editor.filters')
            self.assertTrue(_wait_until(lambda: window.data_load_thread is None and window.active_cluster_id is not None))
            self.assertEqual(window.cluster_list_widget.currentItem().data(Qt.ItemDataRole.UserRole)['name'], 'Бета')
            self.assertFalse(window.cluster_list_widget.currentItem().isHidden())
            window.search_bar.setText('Несуществующий')
            self.assertIsNone(window.cluster_list_widget.currentItem())
            self.assertIsNone(window.active_cluster_id)
            self.assertEqual(window.image_list_widget.count(), 0)
            self.assertEqual(window.gallery_label.text(), 'Нет подходящих кластеров')
            window._defer_initial_gallery = True
            window._refresh_left_panel()
            self.assertFalse(window._defer_initial_gallery)
            self.assertIsNone(window.active_cluster_id)
            window.search_bar.clear()
            self.assertIsNotNone(window.cluster_list_widget.currentItem())
            self.assertFalse(window.cluster_list_widget.currentItem().isHidden())
            window.close()
            self.assertTrue(window.image_loader.wait_for_done(2000))
            self.app.processEvents()

    def test_matches_startup_moves_initial_focus_from_search_to_gallery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working = root / "Session" / "Output" / "Analysis_Test"
            images = working / "JPG"
            images.mkdir(parents=True)
            filename = "photo_000001.jpg"
            image = QImage(100, 100, QImage.Format.Format_RGB32)
            image.fill(QColor("steelblue"))
            self.assertTrue(image.save(str(images / filename)))
            (working / "info_faces.json").write_text(json.dumps({
                filename: {
                    "image_type": "group", "face_count": 1, "original_shape": [100, 100],
                    "faces": [{"bbox": [5, 5, 90, 90], "face_index": 0}],
                },
            }), encoding="utf-8")
            roster = root / "class.list"
            roster.write_text(json.dumps({"list_id": "A7K3", "students": [
                {"student_id": "A7K3-S001", "surname": "Иванов", "name": "Иван"},
            ]}), encoding="utf-8")

            window = MainWindow(working, None, "matches", 1, "", "", roster)
            window.menu_manager.assign_face_to_cluster = mock.Mock()
            window.menu_manager._create_cluster_for_face = mock.Mock()
            try:
                window.show()
                window.activateWindow()
                # Имитируем фокус, выбранный Qt при показе окна до стартового таймера.
                window.search_bar.setFocus()
                self.assertTrue(_wait_until(
                    lambda: window.data_load_thread is None
                    and window.face_details_widget.currentItem() is not None
                ))
                focused = QApplication.focusWidget()
                self.assertIs(focused, window.image_list_widget)
                QTest.keyClick(focused, Qt.Key.Key_1)
                QTest.keyClick(focused, Qt.Key.Key_0)
                face = window.data_manager.records[filename].faces[0]
                window.menu_manager.assign_face_to_cluster.assert_called_once_with(filename, 0, face)
                window.menu_manager._create_cluster_for_face.assert_called_once_with(filename, 0, face)
                self.assertEqual(window.search_bar.text(), "")

                window.search_bar.setFocus()
                QTest.keyClicks(window.search_bar, "10")
                self.assertEqual(window.search_bar.text(), "10")
                self.assertEqual(window.menu_manager.assign_face_to_cluster.call_count, 1)
                self.assertEqual(window.menu_manager._create_cluster_for_face.call_count, 1)
            finally:
                window.close()
                self.assertTrue(window.image_loader.wait_for_done(2000))
                self.app.processEvents()

    def test_startup_and_face_panel_use_async_shared_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working = root / "Session" / "Output" / "Analysis_Test"
            images = working / "JPG"
            images.mkdir(parents=True)
            source = images / "photo_000001.jpg"
            image = QImage(100, 100, QImage.Format.Format_RGB32)
            image.fill(QColor("steelblue"))
            self.assertTrue(image.save(str(source)))

            roster = root / "class.list"
            roster.write_text(json.dumps({
                "list_id": "A7K3",
                "students": [{
                    "student_id": "A7K3-S001",
                    "surname": "Иванов",
                    "name": "Иван",
                }],
            }, ensure_ascii=False), encoding="utf-8")
            (working / "info_faces.json").write_text(json.dumps({
                source.name: {
                    "face_count": 2,
                    "original_shape": [100, 100],
                    "location_cluster": 1,
                    "location_name": "Класс",
                    "faces": [
                        {
                            "bbox": [5, 20, 45, 80],
                            "face_index": 0,
                            "cluster_label": None,
                            "student_id": None,
                        },
                        {
                            "bbox": [55, 20, 95, 80],
                            "face_index": 1,
                            "cluster_label": None,
                            "student_id": None,
                        },
                    ],
                },
            }), encoding="utf-8")

            window = MainWindow(
                working,
                None,
                "location",
                2,
                "",
                "",
                roster,
            )
            window.show()
            self.assertTrue(_wait_until(lambda: window.data_load_thread is None))
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            self.assertTrue(_wait_until(lambda: not window._gallery_thumbnail_channels))
            self.assertTrue(_wait_until(lambda: not window._face_panel_channels))

            self.assertEqual(window.filter_tabs.tabText(0), "Информация")
            self.assertEqual(window.filter_tabs.tabText(1), "Фильтры")
            window.filter_tabs.setCurrentIndex(1)
            self.app.processEvents()
            for left, right in (
                (window.filter_count_min, window.filter_count_max),
                (window.filter_beauty_min, window.filter_beauty_max),
            ):
                gap = right.x() - (left.x() + left.width())
                self.assertGreaterEqual(gap, 0)
                self.assertLessEqual(gap, 40)
            with mock.patch.object(QMessageBox, "warning") as warning:
                window.btn_filter_album_photos.setChecked(True)
                warning.assert_called_once()
            self.assertFalse(window.btn_filter_album_photos.isChecked())
            window.filter_photo_type.setCurrentIndex(window.filter_photo_type.findData("portrait"))
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 0))
            window.btn_reset_filters.click()
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            window.filter_tabs.setCurrentIndex(0)

            (working / "photo_selection.json").write_text(json.dumps({
                "students": {"A7K3-S001": {"selected_numbers": ["000001"]}},
            }), encoding="utf-8")
            window.source_photos_dir = working.parent.parent / "Альбом" / "Фото"
            album = window.source_photos_dir / window.photo_session
            album.mkdir(parents=True)
            (album / "photo_assignments.json").write_text(json.dumps({
                "schema_version": 2, "assignments": {"A7K3-S001": {"portrait": ["000002"]}},
            }), encoding="utf-8")
            window.btn_filter_selected_photos.setChecked(True)
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            window.btn_filter_album_photos.setChecked(True)
            self.assertFalse(window.btn_filter_selected_photos.isChecked())
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 0))
            window.btn_filter_album_photos.setChecked(False)
            (album / "photo_assignments.json").write_text(json.dumps({
                "schema_version": 2, "assignments": {"A7K3-S001": {"portrait": ["000001"]}},
            }), encoding="utf-8")
            window.btn_filter_album_photos.setChecked(True)
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            window.btn_filter_selected_photos.setChecked(True)
            self.assertFalse(window.btn_filter_album_photos.isChecked())
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            window.btn_filter_selected_photos.setChecked(False)
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            self.assertTrue(_wait_until(lambda: not window._gallery_thumbnail_channels))
            self.assertTrue(_wait_until(lambda: not window._face_panel_channels))

            gallery_item = window.image_list_widget.item(0)
            gallery_pixmap = gallery_item.data(Qt.ItemDataRole.DecorationRole)
            self.assertFalse(gallery_pixmap.isNull())
            self.assertEqual(window.face_details_widget.count(), 2)
            self.assertIsInstance(
                window.face_details_widget.item(0).data(FACE_PIXMAP_ROLE),
                QPixmap,
            )
            self.assertIsInstance(
                window.face_details_widget.item(1).data(FACE_PIXMAP_ROLE),
                QPixmap,
            )
            self.assertGreaterEqual(window.image_cache.stats.source_decodes, 1)

            # Rebuild the panel while thumbnail delivery is paused. Both rows
            # must reserve their final icon geometry before async results.
            with mock.patch.object(window.image_loader, "request", return_value=1):
                window._update_face_panel(gallery_item)
            self.app.processEvents()

            first_item = window.face_details_widget.item(0)
            second_item = window.face_details_widget.item(1)
            first_rect = window.face_details_widget.visualItemRect(first_item)
            second_rect = window.face_details_widget.visualItemRect(second_item)
            icon_height = window.face_details_widget.iconSize().height()
            self.assertGreaterEqual(first_rect.height(), icon_height)
            self.assertGreaterEqual(second_rect.height(), icon_height)
            self.assertLess(first_rect.right(), second_rect.left())
            self.assertIs(
                window.face_details_widget.itemAt(second_rect.center()),
                second_item,
            )

            panel = window.face_details_widget
            panel.setFocus()
            self.app.processEvents()
            self.assertRegex(window.face_info_viewer.toPlainText(), r"Внутренний номер лица:\s*0")
            QTest.keyClick(panel, Qt.Key.Key_Right)
            self.app.processEvents()
            self.assertIs(panel.currentItem(), second_item)
            self.assertRegex(window.face_info_viewer.toPlainText(), r"Внутренний номер лица:\s*1")
            QTest.mouseClick(panel.viewport(), Qt.MouseButton.LeftButton, pos=first_rect.center())
            self.app.processEvents()
            self.assertIs(panel.currentItem(), first_item)
            self.assertRegex(window.face_info_viewer.toPlainText(), r"Внутренний номер лица:\s*0")

            second_working = root / "Session" / "Output" / "Analysis_Second"
            second_images = second_working / "JPG"
            second_images.mkdir(parents=True)
            second_source = second_images / "other_000002.jpg"
            self.assertTrue(image.save(str(second_source)))
            second_json = second_working / "info_faces.json"
            second_json.write_text(json.dumps({
                second_source.name: {
                    "face_count": 1,
                    "original_shape": [100, 100],
                    "location_cluster": 1,
                    "location_name": "Класс",
                    "faces": [{
                        "bbox": [20, 20, 80, 80],
                        "face_index": 0,
                        "cluster_label": 0,
                        "student_id": "A7K3-S001",
                    }],
                },
            }), encoding="utf-8")
            second_album = window.source_photos_dir / second_working.name.removeprefix("Analysis_")
            second_album.mkdir()
            (second_album / "photo_assignments.json").write_text(json.dumps({
                "schema_version": 2, "assignments": {"A7K3-S001": {"portrait": ["000002"]}},
            }), encoding="utf-8")
            window.btn_filter_album_photos.setChecked(True)
            self.assertEqual(window.album_photo_numbers, {"000001"})
            success, message = window.begin_working_session_switch(second_json)
            self.assertTrue(success, message)
            self.assertTrue(_wait_until(lambda: window.data_load_thread is None))
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            self.assertEqual(
                window.image_list_widget.item(0).data(Qt.ItemDataRole.UserRole)["filename"],
                second_source.name,
            )
            self.assertEqual(window.working_dir, second_working)
            self.assertTrue(window.btn_filter_album_photos.isChecked())
            self.assertEqual(window.album_photo_numbers, {"000002"})
            self.assertTrue(
                _wait_until(lambda: not window.image_pipeline._retired),
                "old image pipeline was not released after the session switch",
            )

            window.close()
            self.assertTrue(window.image_loader.wait_for_done(2000))
            self.app.processEvents()

    def test_cleaning_keeps_filters_and_disables_information_tab(self):
        with tempfile.TemporaryDirectory() as tmp:
            working = Path(tmp) / "Session" / "Output" / "Analysis_Test"
            images = working / "JPG"
            images.mkdir(parents=True)
            image = QImage(100, 100, QImage.Format.Format_RGB32)
            image.fill(QColor("steelblue"))
            self.assertTrue(image.save(str(images / "photo_000001.jpg")))
            (working / "info_faces.json").write_text(json.dumps({
                "photo_000001.jpg": {
                    "face_count": 1, "original_shape": [100, 100],
                    "faces": [{"bbox": [5, 5, 90, 90], "face_index": 0, "temp_cluster_label": 0}],
                },
            }), encoding="utf-8")
            window = MainWindow(working, None, "cleaning", 1, "", "")
            window.show()
            self.assertTrue(_wait_until(lambda: window.data_load_thread is None))
            self.assertFalse(window.filter_tabs.isTabEnabled(0))
            self.assertTrue(window.filter_tabs.isTabEnabled(1))
            self.assertEqual(window.filter_tabs.currentIndex(), 1)
            self.assertTrue(window.filter_tabs.isVisible())
            self.assertGreaterEqual(window.filter_tabs.width(), 240)
            self.assertFalse(window.main_splitter.isCollapsible(2))
            legacy = QSplitter()
            legacy.addWidget(QWidget())
            legacy.addWidget(QWidget())
            legacy.resize(1000, 400)
            legacy.show()
            self.app.processEvents()
            self.assertTrue(window.main_splitter.restoreState(legacy.saveState()))
            self.app.processEvents()
            self.assertGreaterEqual(window.filter_tabs.width(), 240)
            legacy.close()
            self.assertEqual(window.filter_face_scope.findData("cluster"), -1)
            window.close()
            self.assertTrue(window.image_loader.wait_for_done(2000))
            self.app.processEvents()

    def test_all_clusters_filter_combines_photos_and_disables_drag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            working = root / "Session" / "Output" / "Analysis_Test"
            images = working / "JPG"
            images.mkdir(parents=True)
            image = QImage(100, 100, QImage.Format.Format_RGB32)
            image.fill(QColor("steelblue"))
            data = {}
            for index in range(2):
                name = f"photo_{index + 1:06d}.jpg"
                self.assertTrue(image.save(str(images / name)))
                data[name] = {
                    "face_count": 1, "original_shape": [100, 100],
                    "location_cluster": index, "location_name": f"location_{index}",
                    "faces": [{"bbox": [5, 5, 90, 90], "face_index": 0}],
                }
            (working / "info_faces.json").write_text(json.dumps(data), encoding="utf-8")
            roster = root / "class.list"
            roster.write_text(json.dumps({"list_id": "A7K3", "students": [
                {"student_id": "A7K3-S001", "surname": "Иванов", "name": "Иван"},
            ]}), encoding="utf-8")
            window = MainWindow(working, None, "location", 1, "", "", roster)
            window.show()
            self.assertTrue(_wait_until(lambda: window.data_load_thread is None))
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            window.filter_cluster_scope.setCurrentIndex(window.filter_cluster_scope.findData("all"))
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 2))
            self.assertFalse(window.image_list_widget.dragEnabled())
            self.assertEqual(
                {window.image_list_widget.item(i).data(Qt.ItemDataRole.UserRole)["filename"] for i in range(2)},
                set(data),
            )
            window.cluster_list_widget.setCurrentRow(1)
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 2))
            window.filter_filename.setText("000002")
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            self.assertEqual(window.image_list_widget.item(0).data(Qt.ItemDataRole.UserRole)["filename"], "photo_000002.jpg")
            window.search_bar.setText("нет такого кластера")
            self.assertIsNone(window.active_cluster_id)
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            window.filter_filename.clear()
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 2))
            window.btn_reset_filters.click()
            self.assertEqual(window.filter_cluster_scope.currentData(), "current")
            self.assertEqual(window.image_list_widget.count(), 0)
            self.assertEqual(window.gallery_label.text(), "Нет подходящих кластеров")
            window.filter_cluster_scope.setCurrentIndex(window.filter_cluster_scope.findData("all"))
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 2))
            self.assertIsNone(window.cluster_list_widget.currentItem())
            window.btn_reset_filters.click()
            window.search_bar.clear()
            self.assertTrue(_wait_until(lambda: window.image_list_widget.count() == 1))
            self.assertTrue(window.image_list_widget.dragEnabled())
            window.close()
            self.assertTrue(window.image_loader.wait_for_done(2000))
            self.app.processEvents()

    def test_dialogs_and_viewer_use_shared_async_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "JPG"
            images.mkdir()
            source = images / "photo.jpg"
            image = QImage(120, 80, QImage.Format.Format_RGB32)
            image.fill(QColor("darkcyan"))
            self.assertTrue(image.save(str(source)))

            cache = QtImageCache(root / "cache", memory_limit_bytes=16_000_000)
            loader = AsyncImageLoader(cache, max_threads=2)
            face = Face([20, 10, 80, 70], face_index=0)

            selector = FaceSelectorDialog(
                source,
                [face],
                image_cache=cache,
                image_loader=loader,
            )
            selector.show()
            self.assertIsNotNone(selector.findChild(QFrame, 'faceSelectorHeader'))
            self.assertIsNotNone(selector.findChild(QFrame, 'faceSelectorInstruction'))
            buttons = selector.findChild(QDialogButtonBox)
            self.assertEqual(buttons.button(QDialogButtonBox.Ok).text(), 'Назначить')
            self.assertEqual(buttons.button(QDialogButtonBox.Cancel).text(), 'Отмена')
            self.assertEqual(buttons.button(QDialogButtonBox.Ok).property('class'), 'primary')
            self.assertTrue(_wait_until(lambda: not selector._image_channels))
            pixmap = selector.list_widget.item(0).data(FACE_PIXMAP_ROLE)
            self.assertIsInstance(pixmap, QPixmap)
            self.assertFalse(pixmap.isNull())
            selector.reject()

            record = ImageRecord(
                source.name,
                [face],
                (80, 120),
                face_count=1,
            )
            manager = SimpleNamespace(
                records={source.name: record},
                working_dir=root,
                student_label=lambda _student_id: "",
            )
            viewer = ImageViewer(
                manager,
                source.name,
                image_cache=cache,
                image_loader=loader,
            )
            viewer.show()
            self.assertTrue(
                _wait_until(lambda: not viewer.pixmap_item.pixmap().isNull())
            )
            viewer.reject()

            enhance = EnhanceSettingsDialog(
                source,
                [face.bbox],
                image_cache=cache,
                image_loader=loader,
            )
            enhance.show()
            self.assertTrue(
                _wait_until(lambda: not enhance.pixmap_item.pixmap().isNull())
            )
            enhance.reject()
            self.assertTrue(loader.wait_for_done(2000))


if __name__ == "__main__":
    unittest.main()
