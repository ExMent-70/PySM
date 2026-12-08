"""Проверки клавиш ручного назначения лиц в главном окне."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialog, QLineEdit, QListWidget, QListWidgetItem, QMenu, QSpinBox, QVBoxLayout, QWidget,
)

from _lib.data_models import Face, ImageRecord
from _lib.editor_menus import EditorMenuManager


class FaceShortcutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def open_window(self, mode="matches"):
        window = QWidget()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.mode = mode
        window.similar_faces_controller = SimpleNamespace(busy=False)
        unknown = Face([10, 10, 20, 20])
        known = Face([0, 0, 10, 10], extra_data={"matched_portrait_cluster_label": 0})
        record = ImageRecord("photo.jpg", [known, unknown], (100, 100), image_type="group")
        window.data_manager = SimpleNamespace(records={"photo.jpg": record})

        layout = QVBoxLayout(window)
        window.image_list_widget = QListWidget()
        photo = QListWidgetItem("Фото", window.image_list_widget)
        photo.setData(Qt.ItemDataRole.UserRole, {"filename": "photo.jpg"})
        window.image_list_widget.setCurrentItem(photo)
        window.face_details_widget = QListWidget()
        for title, index in (("Неопознанное", 1), ("Опознанное", 0)):
            item = QListWidgetItem(title, window.face_details_widget)
            item.setData(Qt.ItemDataRole.UserRole, index)
        window.face_details_widget.setCurrentRow(0)
        window.search = QLineEdit()
        window.spin = QSpinBox()
        for widget in (window.image_list_widget, window.face_details_widget, window.search, window.spin):
            layout.addWidget(widget)

        manager = EditorMenuManager(window)
        manager.assign_face_to_cluster = Mock()
        manager._create_cluster_for_face = Mock()
        manager.bind_face_shortcuts()
        window.show()
        window.activateWindow()
        window.image_list_widget.setFocus()
        self.app.processEvents()
        return window, manager, record, unknown

    def test_digit_keys_apply_to_selected_face_even_when_gallery_has_focus(self):
        window, manager, _, unknown = self.open_window()

        QTest.keyClick(window.image_list_widget, Qt.Key.Key_1)
        QTest.keyClick(window.image_list_widget, Qt.Key.Key_0, Qt.KeyboardModifier.KeypadModifier)

        manager.assign_face_to_cluster.assert_called_once_with("photo.jpg", 1, unknown)
        manager._create_cluster_for_face.assert_called_once_with("photo.jpg", 1, unknown)
        self.assertEqual([action.shortcut().toString() for action in manager._face_assignment_actions], ["1", "0"])

    def test_no_command_for_recognized_unselected_or_unavailable_face(self):
        window, manager, record, unknown = self.open_window()
        window.face_details_widget.setCurrentRow(1)
        QTest.keyClick(window.image_list_widget, Qt.Key.Key_1)
        window.face_details_widget.setCurrentRow(0)
        window.face_details_widget.clearSelection()
        QTest.keyClick(window.image_list_widget, Qt.Key.Key_0)
        window.face_details_widget.item(0).setSelected(True)
        unknown.quality_status = "trash"
        QTest.keyClick(window.image_list_widget, Qt.Key.Key_1)
        unknown.quality_status = "ok"
        record.image_type = "portrait"
        QTest.keyClick(window.image_list_widget, Qt.Key.Key_0)
        record.image_type = "group"
        window.similar_faces_controller.busy = True
        QTest.keyClick(window.image_list_widget, Qt.Key.Key_1)
        manager.assign_face_to_cluster.assert_not_called()
        manager._create_cluster_for_face.assert_not_called()

    def test_digits_stay_in_editor_fields_and_modal_dialogs(self):
        window, manager, _, unknown = self.open_window()
        window.search.setFocus()
        QTest.keyClicks(window.search, "10")
        self.assertEqual(window.search.text(), "10")
        window.spin.setFocus()
        window.spin.selectAll()
        QTest.keyClicks(window.spin, "10")
        self.assertEqual(window.spin.value(), 10)

        dialog = QDialog(window)
        dialog.setModal(True)
        dialog.show()
        self.app.processEvents()
        QTest.keyClick(dialog, Qt.Key.Key_0)
        QTest.keyClick(dialog, Qt.Key.Key_1)
        dialog.reject()
        manager.assign_face_to_cluster.assert_not_called()
        manager._create_cluster_for_face.assert_not_called()

        window.activateWindow()
        window.face_details_widget.setFocus()
        self.app.processEvents()
        QTest.keyClick(window.face_details_widget, Qt.Key.Key_1)
        manager.assign_face_to_cluster.assert_called_once_with("photo.jpg", 1, unknown)

    def test_key_in_context_menu_applies_to_right_clicked_face(self):
        window, manager, _, unknown = self.open_window()
        faces = window.face_details_widget
        faces.setCurrentRow(1)
        pos = faces.visualItemRect(faces.item(0)).center()
        def press_in_menu():
            popup = window.findChild(QMenu)
            try:
                QTest.keyClick(popup, Qt.Key.Key_1)
            finally:
                popup.close()

        QTimer.singleShot(0, press_in_menu)
        manager.show_face_details_context_menu(pos)
        manager.assign_face_to_cluster.assert_called_once_with("photo.jpg", 1, unknown)

    def test_shortcuts_are_not_registered_in_other_modes(self):
        window, manager, _, _ = self.open_window(mode="face")
        self.assertEqual(manager._face_assignment_actions, [])
        QTest.keyClick(window.image_list_widget, Qt.Key.Key_1)
        manager.assign_face_to_cluster.assert_not_called()
