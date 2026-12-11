"""Проверки клавиш ручного назначения лиц в главном окне и диалогах."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QObject, QTimer, Qt, Signal
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication, QDialog, QLineEdit, QListWidget, QListWidgetItem, QMenu, QSpinBox, QVBoxLayout, QWidget,
)

from _lib.data_models import Face, ImageRecord
from _lib.editor_dialogs import CREATE_CLUSTER_RESULT, ClusterSelectionDialog
from _lib.editor_menus import EditorMenuManager
from _lib.editor_viewer import ImageViewer
from _lib.similar_faces import FaceAddress, SimilarFace
from _lib.similar_faces_dialog import SimilarFacesDialog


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

    def _open_image_viewer(self, window, manager, *, allow_face_assignment=True):
        window.menu_manager = manager
        window.data_manager.working_dir = Path(".")
        cache = Mock()
        cache.source_size.return_value = (100, 100)
        viewer = ImageViewer(
            window.data_manager, "photo.jpg", parent=window, target_face_index=0,
            allow_face_assignment=allow_face_assignment, image_cache=cache, image_loader=Mock(),
        )
        self.addCleanup(viewer.reject)
        viewer.setModal(True)
        viewer.show()
        viewer.activateWindow()
        viewer.view.setFocus()
        self.app.processEvents()
        return viewer

    def test_viewer_one_opens_assignment_for_first_available_face(self):
        window, manager, record, first = self.open_window()
        trash = Face([30, 30, 45, 45], quality_status="trash")
        second = Face([50, 50, 70, 70])
        record.faces.extend([trash, second])
        viewer = self._open_image_viewer(window, manager)

        QTest.keyClick(viewer.view, Qt.Key.Key_1)
        manager.assign_face_to_cluster.assert_called_once_with("photo.jpg", 1, first, parent=viewer)
        first.extra_data["matched_portrait_cluster_label"] = 1
        QTest.keyClick(viewer.view, Qt.Key.Key_1, Qt.KeyboardModifier.KeypadModifier)
        self.assertEqual(manager.assign_face_to_cluster.call_args.args, ("photo.jpg", 3, second))
        self.assertEqual(manager.assign_face_to_cluster.call_args.kwargs, {"parent": viewer})
        second.extra_data["matched_portrait_cluster_label"] = 2
        QTest.keyClick(viewer.view, Qt.Key.Key_1)
        self.assertEqual(manager.assign_face_to_cluster.call_count, 2)

    def test_viewer_one_opens_cluster_selection_dialog_directly(self):
        window, manager, record, unknown = self.open_window()
        record.faces.append(Face([50, 50, 70, 70]))
        manager.assign_face_to_cluster = EditorMenuManager.assign_face_to_cluster.__get__(manager)
        viewer = self._open_image_viewer(window, manager)

        with patch("_lib.editor_menus.ClusterSelectionDialog") as chooser:
            chooser.return_value.exec.return_value = QDialog.DialogCode.Rejected
            QTest.keyClick(viewer.view, Qt.Key.Key_1)
        chooser.assert_called_once_with(window, viewer, source_face=("photo.jpg", tuple(unknown.bbox)))
        self.assertIsNone(unknown.extra_data.get("matched_portrait_cluster_label"))

    def test_viewer_one_is_disabled_in_other_modes_and_read_only_preview(self):
        for mode, allow in (("face", True), ("matches", False)):
            with self.subTest(mode=mode, allow=allow):
                window, manager, _, _ = self.open_window(mode=mode)
                viewer = self._open_image_viewer(window, manager, allow_face_assignment=allow)
                QTest.keyClick(viewer.view, Qt.Key.Key_1)
                manager.assign_face_to_cluster.assert_not_called()
                viewer.reject()


class ShortcutTestLoader(QObject):
    imageReady = Signal(object)

    def __init__(self, parent):
        super().__init__(parent)
        self.request = Mock()
        self.cancel = Mock()


class FaceDialogShortcutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        context_patch = patch("_lib.editor_dialogs.IS_MANAGED_RUN", False)
        context_patch.start()
        self.addCleanup(context_patch.stop)

    def show_dialog(self, dialog):
        self.addCleanup(dialog.deleteLater)
        self.addCleanup(dialog.close)
        dialog.show()
        dialog.activateWindow()
        self.app.processEvents()
        return dialog

    def open_cluster_dialog(self, *, candidate=True, occupied=False):
        window = QWidget()
        self.addCleanup(window.deleteLater)
        window.image_loader = ShortcutTestLoader(window)
        window.cluster_list_widget = QListWidget(window)
        window.data_manager = SimpleNamespace(get_clusters=lambda: {"2": [Face([])]})
        item = QListWidgetItem(window.cluster_list_widget)
        item.setData(Qt.ItemDataRole.UserRole, {
            "id": "2", "name": "Иванов Иван", "student_id": "AB01-S002",
        })
        return self.show_dialog(ClusterSelectionDialog(
            window, candidate={"cluster_label": 2, "student_id": "AB01-S002", "distance": 0.15} if candidate else None,
            candidate_occupied=occupied,
        ))

    def test_cluster_digits_type_in_search_then_zero_uses_create_action(self):
        dialog = self.open_cluster_dialog()
        dialog.search.setFocus()
        QTest.keyClicks(dialog.search, "10")
        self.assertEqual(dialog.search.text(), "10")
        self.assertTrue(dialog.isVisible())

        dialog.list_widget.setFocus()
        QTest.keyClick(dialog.list_widget, Qt.Key.Key_0, Qt.KeyboardModifier.KeypadModifier)
        self.assertEqual(dialog.result(), CREATE_CLUSTER_RESULT)
        self.assertFalse(dialog.isVisible())

    def test_cluster_one_confirms_candidate_even_if_hidden_by_search(self):
        dialog = self.open_cluster_dialog()
        dialog.search.setText("Петров")
        self.assertTrue(dialog.list_widget.item(0).isHidden())
        dialog.list_widget.setFocus()
        QTest.keyClick(dialog.list_widget, Qt.Key.Key_1)
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(dialog.selected_cluster()["id"], "2")

    def test_cluster_one_does_not_confirm_when_candidate_is_unavailable(self):
        for candidate, occupied in ((False, False), (True, True)):
            with self.subTest(candidate=candidate, occupied=occupied):
                dialog = self.open_cluster_dialog(candidate=candidate, occupied=occupied)
                dialog.list_widget.setFocus()
                QTest.keyClick(dialog.list_widget, Qt.Key.Key_1)
                self.assertTrue(dialog.isVisible())
                self.assertEqual(dialog.result(), QDialog.DialogCode.Rejected)
                dialog.reject()

    def test_similar_faces_focus_and_shortcut_wait_for_available_selection(self):
        window = QWidget()
        self.addCleanup(window.deleteLater)
        loader = ShortcutTestLoader(window)
        hits = [SimilarFace(FaceAddress(name, 0, 0), 0.1) for name in ("a.jpg", "b.jpg")]
        entries = [(hit, Face([10, 10, 40, 40]), Path(hit.address.filename), (100, 100)) for hit in hits]
        dialog = self.show_dialog(SimilarFacesDialog(
            entries, "Иванов Иван", window, image_cache=object(), image_loader=loader,
        ))
        self.assertFalse(dialog.accept_button.isEnabled())
        QTest.keyClick(dialog, Qt.Key.Key_1)
        self.assertTrue(dialog.isVisible())
        for call in loader.request.call_args_list:
            qimage = QImage(30, 30, QImage.Format.Format_RGB32)
            qimage.fill(Qt.GlobalColor.gray)
            loader.imageReady.emit(SimpleNamespace(channel=call.kwargs["channel"], image=qimage))
        self.assertTrue(dialog.accept_button.hasFocus())
        self.assertEqual(dialog.selected_hits(), hits)

        dialog.clear_selection()
        dialog.list_widget.setFocus()
        QTest.keyClick(dialog.list_widget, Qt.Key.Key_1)
        self.assertTrue(dialog.isVisible())
        dialog.list_widget.item(1).setCheckState(Qt.CheckState.Checked)
        QTest.keyClick(dialog.list_widget, Qt.Key.Key_1, Qt.KeyboardModifier.KeypadModifier)
        self.assertEqual(dialog.result(), QDialog.DialogCode.Accepted)
        self.assertEqual(dialog.selected_hits(), [hits[1]])
