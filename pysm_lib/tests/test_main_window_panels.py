"""Видимость доступных скриптов и консоли в главном окне PySM."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QApplication

from pysm_lib.app_controller import AppController
from pysm_lib.app_enums import AppState
from pysm_lib.gui.main_window import MainWindow
from pysm_lib.locale_manager import LocaleManager
from pysm_lib.models import ScriptInfoModel


class MainWindowPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # Оставляем настоящие сигналы Qt без чтения настроек и сканирования диска.
        ctrl = AppController.__new__(AppController)
        QObject.__init__(ctrl)
        ctrl._app_state = AppState.IDLE
        ctrl.current_collection_file_path = None
        ctrl.selected_set_node_id = ctrl.selected_set_node_model = None
        ctrl.theme_manager = SimpleNamespace(get_active_theme_dynamic_styles=dict)
        ctrl.set_manager = SimpleNamespace(
            is_dirty=False, current_collection_model=SimpleNamespace(collection_name="Test")
        )
        ctrl.config_manager = Mock()
        ctrl.refresh_available_scripts_list = Mock()
        self.controller = ctrl
        self.window = self.open_window()
        self.scripts = self.window.toolbar.widgetForAction(self.window.action_toggle_scripts_toolbar)
        self.console = self.window.toolbar.widgetForAction(self.window.action_toggle_console_toolbar)

    def open_window(self):
        window = MainWindow(self.controller, LocaleManager())
        self.addCleanup(window.close)
        window.show()
        self.app.processEvents()
        return window

    def test_startup_and_independent_toolbar_buttons(self):
        window = self.window
        self.assertFalse(self.scripts.isChecked())
        self.assertFalse(window.scripts_widget.isVisible())
        self.assertFalse(window.scripts_widget.btn_add_to_set.isVisible())
        self.assertTrue(window.console_widget.isVisible())
        self.assertEqual(window.collection_widget.height(), window.left_panel_splitter.height())
        self.assertFalse(self.scripts.icon().isNull())
        self.assertEqual(self.scripts.toolTip(), "Показать/скрыть доступные скрипты")

        self.console.click()
        self.app.processEvents()
        self.assertEqual(window.collection_widget.size(), window.main_splitter.size())
        self.scripts.click()
        self.app.processEvents()
        self.assertTrue(window.scripts_widget.btn_add_to_set.isVisible())
        self.assertFalse(window.console_widget.isVisible())
        self.console.click()
        self.app.processEvents()
        self.assertTrue(window.console_widget.isVisible())
        self.assertTrue(window.scripts_widget.isVisible())
        window.close()
        reopened = self.open_window()
        self.assertFalse(reopened.action_toggle_scripts_toolbar.isChecked())
        self.assertFalse(reopened.scripts_widget.isVisible())

    def test_hidden_tree_updates_and_keeps_selection_and_splitter_sizes(self):
        widget = self.window.scripts_widget
        splitter = self.window.left_panel_splitter
        script = ScriptInfoModel(id="demo", name="Demo", folder_abs_path="demo", passport_valid=True)
        self.controller.available_scripts_updated.emit([script])
        self.assertFalse(widget.isVisible())
        self.scripts.click()
        self.app.processEvents()
        widget.tree_available_scripts.setCurrentIndex(widget.scripts_model.index(0, 0))
        self.assertEqual(widget.get_selected_script_model().id, "demo")
        splitter.setSizes([260, 520])
        original_sizes = splitter.sizes()
        self.scripts.click()
        self.app.processEvents()
        self.assertEqual(splitter.sizes()[0], 0)
        self.scripts.click()
        self.app.processEvents()
        self.assertEqual(splitter.sizes(), original_sizes)
        self.assertEqual(widget.get_selected_script_model().id, "demo")
        splitter.setSizes([0, 800])
        self.assertGreater(splitter.sizes()[0], 0)
        self.controller.refresh_available_scripts_list.assert_not_called()


if __name__ == "__main__":
    unittest.main()
