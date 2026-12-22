"""Визуальная вложенность экземпляров в линейном пакете PySM."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QObject, QPoint, Qt
from PySide6.QtGui import QIcon
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from pysm_lib.app_controller import AppController
from pysm_lib.app_enums import AppState, SetRunMode
from pysm_lib.gui.script_collection_widget import ScriptCollectionWidget
from pysm_lib.locale_manager import LocaleManager
from pysm_lib.models import ScriptSetEntryModel
from pysm_lib.set_manager import SetManager
from pysm_lib.set_runner_orchestrator import SetRunnerOrchestrator


class WorkflowIndentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.pysmc"
        self.manager = SetManager(self.path.parent)
        self.node = self.manager.add_set_node("RAW")
        # Одинаковый базовый скрипт у всех строк, разные instance_id.
        self.node.script_entries = [
            ScriptSetEntryModel(id="script", instance_id=name, name=name)
            for name in "ABCDEFG"
        ]
        self.manager._set_dirty(False)

    def build_tree(self, levels):
        for entry, level in zip(self.node.script_entries, levels, strict=True):
            entry.indent_level = level
        icons = patch("pysm_lib.gui.script_collection_widget.icons.get_qicon", return_value=QIcon())
        icons.start()
        self.addCleanup(icons.stop)
        # Используем обычные сигналы контроллера без загрузки настроек и сканирования диска.
        ctrl = AppController.__new__(AppController)
        QObject.__init__(ctrl)
        ctrl.config_manager = SimpleNamespace(last_used_script_set="")
        ctrl.locale_manager = LocaleManager()
        ctrl.set_manager = self.manager
        ctrl.selected_set_node_id = ctrl.selected_set_node_model = None
        ctrl.current_collection_file_path = self.path
        ctrl._app_state = AppState.IDLE
        ctrl._scripts_by_id_cache = {}
        ctrl.script_run_statuses = {}
        self.ctrl = ctrl
        theme = SimpleNamespace(get_active_theme_dynamic_styles=dict)
        self.widget = ScriptCollectionWidget(ctrl, theme, ctrl.locale_manager)
        self.addCleanup(self.widget.close)
        self.tree = self.widget.collection_tree_view
        ctrl.current_collection_updated.connect(self.widget.on_collection_updated)
        self.widget.resize(700, 550)
        self.widget.show()
        ctrl._emit_collection_updated("A")
        self.tree.setFocus()
        self.app.processEvents()

    def item(self, name):
        return self.widget._items_by_instance_id[name]

    def test_branch_limits_round_trip_and_import(self):
        change = self.manager.change_instance_indent
        self.assertFalse(change(self.node.id, "A", 1))
        self.assertFalse(change(self.node.id, "B", -1))
        self.assertFalse(self.manager.is_dirty)
        self.assertNotIn("indent_level", self.node.script_entries[0].model_dump())
        for name in "BC":
            self.assertTrue(change(self.node.id, name, 1))
        self.assertTrue(change(self.node.id, "C", 1))
        self.assertFalse(change(self.node.id, "C", 1))
        self.assertTrue(change(self.node.id, "B", -1))
        self.assertEqual([e.indent_level for e in self.node.script_entries], [0, 0, 1, 0, 0, 0, 0])
        self.assertTrue(change(self.node.id, "B", 1))
        self.assertTrue(self.manager.is_dirty)
        self.assertTrue(self.manager.save_collection_to_file(self.path))
        self.assertTrue(self.manager.load_collection_from_file(self.path))
        loaded = self.manager.get_set_node_by_id(self.node.id)
        self.assertEqual(loaded, self.node)
        imported = self.manager.import_set_node(
            self.manager.export_set_node(loaded.id), self.manager.get_main_root_folder().id
        )
        self.assertEqual([e.indent_level for e in imported.script_entries], [0, 1, 2, 0, 0, 0, 0])

    def test_tab_and_menu_preserve_selection_and_package(self):
        self.build_tree([0] * 7)
        self.widget._select_item_by_id("B")
        QTest.keyClick(self.tree, Qt.Key.Key_Tab)
        self.app.processEvents()
        self.assertEqual(self.item("B").parent(), self.item("A"))
        self.assertEqual(self.tree.currentIndex(), self.item("B").index())
        self.assertTrue(self.tree.isExpanded(self.item("A").index()))
        self.assertTrue(self.manager.is_dirty)
        QTest.keyClick(self.tree, Qt.Key.Key_Tab, Qt.KeyboardModifier.ShiftModifier)
        self.app.processEvents()
        self.assertEqual(self.item("B").parent(), self.item("A").parent())

        class TestMenu(QMenu):
            def exec(menu, pos):
                actions = {a.text(): a for a in menu.actions()}
                self.assertFalse(actions["Уменьшить уровень вложенности\tShift+Tab"].isEnabled())
                actions["Увеличить уровень вложенности\tTab"].trigger()

        with patch("pysm_lib.gui.script_collection_widget.QMenu", TestMenu):
            self.widget._show_context_menu(self.tree.visualRect(self.item("B").index()).center())
        self.app.processEvents()
        self.assertEqual(self.item("B").parent(), self.item("A"))
        self.assertEqual(self.ctrl.selected_set_node_id, self.node.id)
        with patch.object(self.ctrl, "run_script_set") as run:
            self.widget._start_run(SetRunMode.SINGLE_FROM_SET)
            run.assert_called_once_with(self.node.id, SetRunMode.SINGLE_FROM_SET, "B", False)

    def test_collapse_refresh_locate_and_run_queue(self):
        self.build_tree([0, 1, 2, 2, 2, 3, 1])
        for name, parent in zip("BCDEFG", "ABBBEA"):
            self.assertEqual(self.item(name).parent(), self.item(parent))
        self.tree.collapse(self.item("B").index())
        self.ctrl._emit_collection_updated()
        self.assertFalse(self.tree.isExpanded(self.item("B").index()))
        self.assertTrue(self.tree.isExpanded(self.item("A").index()))
        self.assertTrue(self.tree.visualRect(self.item("F").index()).isEmpty())
        self.assertFalse(self.tree.visualRect(self.item("G").index()).isEmpty())
        self.assertFalse(self.manager.is_dirty)

        runner = SetRunnerOrchestrator(
            set_node=self.node, run_mode=SetRunMode.CONDITIONAL_FULL, continue_on_error=False,
            get_script_info_func=lambda _: SimpleNamespace(passport_valid=True),
            config_manager=self.ctrl.config_manager, theme_manager=self.widget.theme_manager,
            locale_manager=self.ctrl.locale_manager, context_file_path=self.path.with_suffix(".context.json"),
        )
        with patch.object(runner, "_prepare_context_runtime_store"), patch.object(
            runner, "_log_set_start_info"
        ), patch.object(runner, "_process_next_script"):
            runner.start()
        self.assertEqual([e.instance_id for e in runner.call_stack[0]["queue"]], list("ABCDEFG"))
        self.widget._select_item_by_id("F")
        self.assertTrue(self.tree.isExpanded(self.item("B").index()))
        self.assertFalse(self.tree.visualRect(self.item("F").index()).isEmpty())
        self.assertEqual(self.ctrl.selected_set_node_id, self.node.id)

    def test_collapsing_selected_descendant_keeps_branch_closed_after_refresh(self):
        self.build_tree([0, 1, 2, 2, 2, 3, 1])
        self.widget._select_item_by_id("F")
        rect = self.tree.visualRect(self.item("B").index())
        arrow = QPoint(rect.left() - self.tree.indentation() // 2, rect.center().y())
        QTest.mouseClick(self.tree.viewport(), Qt.MouseButton.LeftButton, pos=arrow)
        self.assertEqual(self.tree.currentIndex(), self.item("B").index())
        self.ctrl._emit_collection_updated()
        self.assertFalse(self.tree.isExpanded(self.item("B").index()))
        self.assertFalse(self.manager.is_dirty)
        QTest.mouseClick(self.tree.viewport(), Qt.MouseButton.LeftButton, pos=arrow)
        self.assertTrue(self.tree.isExpanded(self.item("B").index()))

    def test_delete_parent_promotes_all_children_without_merging_adjacent_branches(self):
        self.build_tree([0, 1, 1, 2, 2, 3, 1])
        self.assertTrue(self.manager.remove_script_entry_from_set(self.node.id, "C"))
        self.ctrl._emit_collection_updated()
        self.assertEqual([e.instance_id for e in self.node.script_entries], list("ABDEFG"))
        for name in "BDEG":
            self.assertEqual(self.item(name).parent(), self.item("A"))
        self.assertEqual(self.item("F").parent(), self.item("E"))
        self.assertTrue(self.manager.remove_script_entry_from_set(self.node.id, "A"))
        self.assertEqual([e.indent_level for e in self.node.script_entries], [0, 0, 0, 1, 0])

    def test_moving_parent_to_end_preserves_relative_levels_of_remaining_children(self):
        self.build_tree([0, 1, 2, 2, 2, 3, 1])
        self.assertTrue(self.manager.reorder_script_entries_in_set(self.node.id, list("ACDEFGB")))
        self.ctrl._emit_collection_updated()
        for name in "CDEGB":
            self.assertEqual(self.item(name).parent(), self.item("A"))
        self.assertEqual(self.item("F").parent(), self.item("E"))

    def test_nested_drop_uses_flat_position_and_stays_in_package(self):
        other = self.manager.add_set_node("Other")
        self.build_tree([0, 1, 2, 2, 2, 3, 1])
        self.widget._select_item_by_id("C")
        model = self.tree.model()
        mime = QMimeData()
        action = Qt.DropAction.MoveAction
        other_index = self.widget._find_item_recursive(model.invisibleRootItem(), other.id)
        self.assertFalse(model.canDropMimeData(mime, action, 0, 0, other_index))
        self.assertTrue(model.dropMimeData(mime, action, 3, 0, self.item("B").index()))
        self.app.processEvents()
        self.assertEqual([e.instance_id for e in self.node.script_entries], list("ABDEFCG"))
        self.assertEqual(self.item("C").parent(), self.item("B"))
        self.assertTrue(self.manager.remove_script_entry_from_set(self.node.id, "A"))
        self.assertEqual(self.node.script_entries[0].indent_level, 0)


if __name__ == "__main__":
    unittest.main()
