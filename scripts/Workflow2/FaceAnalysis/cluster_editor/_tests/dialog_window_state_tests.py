"""Проверка структурированного сохранения окон редактора."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QRect
from PySide6.QtWidgets import QApplication, QDialog, QWidget

from _lib.dialog_window_state import bind_dialog_state
from _lib.editor_viewer import ImageViewer


class DialogWindowStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_nested_dialog_saves_and_restores_at_separate_key(self):
        root = QWidget()
        passport = Path(__file__).resolve().parents[1] / 'script_passport.json'
        root.win_state_var_name = json.loads(passport.read_text(encoding='utf-8'))[
            'command_line_args_meta']['ce_win_state_var_name']['default']
        viewer = QDialog(root)
        context = mock.Mock()
        context.get_structured.return_value = {'geometry': 'previous'}
        with mock.patch('_lib.dialog_window_state.pysm_context', context), \
             mock.patch('_lib.dialog_window_state.WindowStateManager') as manager:
            manager.save_state.return_value = {'geometry': 'new', 'window_mode': 'normal'}
            dialog = QDialog(viewer)
            bind_dialog_state(dialog, 'similar_faces')
            context.get_structured.assert_called_once_with(
                'win_state.cluster_editor.dialogs.similar_faces', {})
            manager.restore_state.assert_called_once_with(dialog, {'geometry': 'previous'})
            dialog.reject()
            context.set_structured.assert_called_once_with(
                'win_state.cluster_editor.dialogs.similar_faces',
                {'geometry': 'new', 'window_mode': 'normal'})
        root.close()

    def test_no_configured_root_leaves_context_untouched(self):
        root = QWidget()
        with mock.patch('_lib.dialog_window_state.pysm_context') as context:
            dialog = QDialog(root)
            bind_dialog_state(dialog, 'cluster_selection')
            dialog.reject()
            context.get_structured.assert_not_called()
            context.set_structured.assert_not_called()
        root.close()

    def test_image_viewer_restores_size_and_position_from_configured_key(self):
        root = QWidget()
        root.win_state_var_name = "win_state.custom_editor"
        self.addCleanup(root.close)
        parent = QDialog(root)
        data = SimpleNamespace(records={}, working_dir=Path("."))
        cache = mock.Mock()
        cache.source_size.return_value = (100, 100)
        loader = mock.Mock()
        state = {}
        context = mock.Mock()
        context.get_structured.side_effect = state.get
        context.set_structured.side_effect = state.__setitem__
        key = "win_state.custom_editor.dialogs.image_viewer"

        # Виртуальный экран offscreen может быть уже минимального размера просмотрщика.
        class OffscreenViewer(ImageViewer):
            def _init_ui(self, navigate_unrecognized):
                super()._init_ui(navigate_unrecognized)
                self.setMinimumSize(420, 300)

        with mock.patch("_lib.dialog_window_state.pysm_context", context):
            first = OffscreenViewer(data, "photo.jpg", parent=parent, image_cache=cache, image_loader=loader)
            first.show()
            first.setGeometry(QRect(55, 65, 605, 515))
            self.app.processEvents()
            expected_geometry = first.geometry()
            self.assertTrue(first.close())
            self.assertEqual(set(state), {key})
            self.assertTrue(state[key]["geometry"])

            reopened = OffscreenViewer(data, "photo.jpg", parent=root, image_cache=cache, image_loader=loader)
            reopened.show()
            self.app.processEvents()
            self.assertEqual(reopened.geometry(), expected_geometry)
            reopened.close()

        self.assertEqual(context.get_structured.call_args_list, [mock.call(key, {}), mock.call(key, {})])
