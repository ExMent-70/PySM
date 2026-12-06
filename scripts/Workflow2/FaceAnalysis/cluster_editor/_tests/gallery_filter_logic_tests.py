"""Проверки условий для отдельных лиц и групповых фотографий."""

import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtWidgets import QApplication, QLineEdit, QListWidget, QTabWidget, QWidget

from _lib.data_models import Face, ImageRecord
from _lib.editor_filters import GalleryFilterManager
from _lib.filter_panel import build_filter_panel


def choose(widget, value):
    widget.setCurrentIndex(widget.findData(value))


class GalleryFilterLogicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.w = QWidget()
        self.w.mode = "matches"
        self.w.active_cluster_id = None
        self.w.search_bar = QLineEdit(self.w)
        self.w.image_list_widget = QListWidget(self.w)
        self.w._on_selected_photos_toggled = lambda checked: None
        self.w._on_album_photos_toggled = lambda checked: None
        self.w._reload_selected_photo_numbers = lambda checked: None
        self.w._reload_album_photo_numbers = lambda checked: None
        self.w._render_gallery = lambda *args, **kwargs: None
        panel = build_filter_panel(self.w)
        self.w.filter_tabs = QTabWidget(self.w)
        self.w.filter_tabs.addTab(QWidget(), "Информация")
        self.w.filter_tabs.addTab(panel, "Фильтры")
        self.manager = GalleryFilterManager(self.w)
        self.manager.bind_ui()
        first = Face([0, 0, 1, 1], extra_data={
            "gender_faceonnx": "Female", "eye_left_state": "Open", "eye_right_state": "Open",
            "keypoint_analysis": {"mouth_state": "closed"}, "beauty_faceonnx": 40,
            "matched_portrait_cluster_label": 2,
        })
        second = Face([0, 0, 1, 1], extra_data={
            "gender_faceonnx": "Male", "eye_left_state": "Closed", "eye_right_state": "Open",
            "keypoint_analysis": {"mouth_state": "slightly_open"}, "beauty_faceonnx": 70,
            "matched_portrait_cluster_label": 3,
        })
        self.record = ImageRecord("photo_000001.jpg", [first, second], (100, 100), face_count=2, image_type="group")

    def test_one_face_manual_group_is_filtered_as_group(self):
        self.record.faces = self.record.faces[:1]
        self.record.face_count = 1
        choose(self.w.filter_photo_type, "group")
        self.assertTrue(self.manager.passes(self.record, self.record.filename, "2"))
        choose(self.w.filter_photo_type, "portrait")
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "2"))

    def test_settings_round_trip_and_invalid_values(self):
        choose(self.w.filter_cluster_scope, 'all')
        choose(self.w.filter_photo_type, 'group')
        choose(self.w.filter_gender, 'female')
        choose(self.w.filter_beauty_mode, 'range')
        self.w.filter_count_min.setValue(2)
        self.w.filter_count_max.setValue(5)
        self.w.filter_beauty_min.setValue(20)
        self.w.filter_beauty_max.setValue(80)
        self.w.filter_filename.setText('270001')
        self.w.search_bar.setText('Иванов')
        self.w.spin_similarity_distance.setValue(0.24)
        self.w.btn_filter_album_photos.setChecked(True)
        expected = self.manager.capture_settings()
        self.manager.reset()
        self.w.search_bar.clear()
        self.w.spin_similarity_distance.setValue(0.3)
        self.manager.restore_settings(expected)
        self.assertEqual(self.manager.capture_settings(), expected)
        self.assertFalse(self.w.image_list_widget.dragEnabled())
        self.manager.restore_settings({'filter_gender': 'invalid', 'filter_count_min': -99,
                                       'filter_filename': None, 'similarity_distance': float('nan')})
        self.assertEqual(self.manager.capture_settings(), expected)

    def test_restore_loads_only_selected_source(self):
        calls = []
        self.w._reload_selected_photo_numbers = lambda checked: calls.append(('selected', checked))
        self.w._reload_album_photo_numbers = lambda checked: calls.append(('album', checked))
        self.manager.restore_settings({'photo_source': 'selected'})
        self.assertTrue(self.w.btn_filter_selected_photos.isChecked())
        self.assertFalse(self.w.btn_filter_album_photos.isChecked())
        self.assertEqual(calls, [('selected', True), ('album', False)])

    def test_unrecognized_requires_matching_unrecognized_face(self):
        choose(self.w.filter_face_scope, 'unrecognized')
        self.assertTrue(self.manager.has_active_filters())
        self.assertFalse(self.manager.passes(self.record, self.record.filename, '2'))
        unknown = Face([0, 0, 1, 1], extra_data={'gender_faceonnx': 'Male'})
        self.record.faces.append(unknown)
        self.assertTrue(self.manager.passes(self.record, self.record.filename, '2'))
        choose(self.w.filter_gender, 'female')
        self.assertFalse(self.manager.passes(self.record, self.record.filename, '2'))
        choose(self.w.filter_gender, 'male')
        self.assertTrue(self.manager.passes(self.record, self.record.filename, '2'))
        unknown.quality_status = 'trash'
        self.assertFalse(self.manager.passes(self.record, self.record.filename, '2'))

    def test_unrecognized_filter_available_in_all_modes_and_checks_portraits(self):
        for mode in ('face', 'location', 'cleaning', 'matches'):
            with self.subTest(mode=mode):
                self.w.mode = mode
                panel = build_filter_panel(self.w)
                self.assertGreaterEqual(self.w.filter_face_scope.findData('unrecognized'), 0)
                choose(self.w.filter_face_scope, 'unrecognized')
                portrait = ImageRecord('a.jpg', [Face([0, 0, 1, 1])], (100, 100),
                                       face_count=1, image_type='portrait')
                self.assertTrue(self.manager.passes(portrait, 'a.jpg', '0'))
                portrait.faces[0].student_id = 'A7K3-S001'
                self.assertFalse(self.manager.passes(portrait, 'a.jpg', '0'))
                panel.deleteLater()

    def test_unavailable_cluster_scope_survives_other_mode_and_explicit_reset(self):
        self.w.mode = 'cleaning'
        panel = build_filter_panel(self.w)
        manager = GalleryFilterManager(self.w)
        manager.bind_ui()
        manager.restore_settings({'filter_face_scope': 'cluster'})
        self.assertEqual(self.w.filter_face_scope.currentData(), 'any')
        self.assertEqual(manager.capture_settings()['filter_face_scope'], 'cluster')
        saved = manager.capture_settings()
        self.w.mode = 'matches'
        restored_panel = build_filter_panel(self.w)
        restored_manager = GalleryFilterManager(self.w)
        restored_manager.bind_ui()
        restored_manager.restore_settings(saved)
        self.assertEqual(self.w.filter_face_scope.currentData(), 'cluster')
        self.w.mode = 'cleaning'
        panel = build_filter_panel(self.w)
        manager = GalleryFilterManager(self.w)
        manager.bind_ui()
        manager.restore_settings(saved)
        self.w.filter_face_scope.activated.emit(self.w.filter_face_scope.currentIndex())
        self.assertEqual(manager.capture_settings()['filter_face_scope'], 'any')
        manager.restore_settings({'filter_face_scope': 'cluster'})
        manager.reset()
        self.assertEqual(manager.capture_settings()['filter_face_scope'], 'any')
        panel.deleteLater()
        restored_panel.deleteLater()

    def test_current_cluster_filter_matches_portrait_identity(self):
        self.record.faces = self.record.faces[:1]
        self.record.faces[0].cluster_label = 2
        self.record.faces[0].extra_data.pop("matched_portrait_cluster_label")
        self.record.face_count = 1
        self.record.image_type = "portrait"
        choose(self.w.filter_face_scope, "cluster")
        choose(self.w.filter_gender, "female")
        self.assertTrue(self.manager.passes(self.record, self.record.filename, "2"))
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "3"))

    def test_cluster_face_filter_requires_active_cluster_even_without_extra_conditions(self):
        choose(self.w.filter_cluster_scope, "all")
        choose(self.w.filter_face_scope, "cluster")
        self.assertTrue(self.manager.has_active_filters())
        self.assertFalse(self.manager.passes(self.record, self.record.filename, None))
        self.assertIn("Выберите кластер ученика", self.w.filter_scope_status.text())

    def test_conditions_must_match_same_face_and_scope(self):
        choose(self.w.filter_gender, "female")
        choose(self.w.filter_eyes, "closed")
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "2"))
        choose(self.w.filter_gender, "male")
        self.assertTrue(self.manager.passes(self.record, self.record.filename, "2"))
        choose(self.w.filter_face_scope, "all")
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "2"))
        choose(self.w.filter_face_scope, "cluster")
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "2"))
        self.assertTrue(self.manager.passes(self.record, self.record.filename, "3"))
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "error_matches"))

    def test_missing_values_ranges_and_empty_faces(self):
        missing = Face([0, 0, 1, 1])
        self.record.faces.append(missing)
        choose(self.w.filter_gender, "unknown")
        choose(self.w.filter_eyes, "unknown")
        choose(self.w.filter_mouth, "unknown")
        choose(self.w.filter_beauty_mode, "unknown")
        self.assertTrue(self.manager.passes(self.record, self.record.filename, "2"))
        self.manager.reset()
        choose(self.w.filter_beauty_mode, "range")
        self.w.filter_beauty_min.setValue(40)
        self.w.filter_beauty_max.setValue(40)
        self.assertTrue(self.manager.passes(self.record, self.record.filename, "2"))
        self.w.filter_beauty_min.setValue(41)
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "2"))
        self.record.faces.clear()
        self.assertFalse(self.manager.passes(self.record, self.record.filename, "2"))

    def test_photo_conditions_and_reset(self):
        choose(self.w.filter_photo_type, "group")
        self.w.filter_count_min.setValue(2)
        self.w.filter_count_max.setValue(2)
        self.w.filter_filename.setText("000001")
        self.assertTrue(self.manager.passes(self.record, self.record.filename, "2"))
        self.assertFalse(self.manager.passes(self.record, "other.jpg", "2"))
        self.assertEqual(self.manager.active_count(), 3)
        self.manager.reset()
        self.assertFalse(self.manager.has_active_filters())
        self.assertEqual(self.manager.active_count(), 0)
        self.assertEqual(self.w.filter_tabs.tabText(1), "Фильтры")
