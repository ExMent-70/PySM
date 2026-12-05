"""Проверки условий для отдельных лиц и групповых фотографий."""

import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtWidgets import QApplication, QListWidget, QTabWidget, QWidget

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
        self.record = ImageRecord("photo_000001.jpg", [first, second], (100, 100), face_count=2)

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
