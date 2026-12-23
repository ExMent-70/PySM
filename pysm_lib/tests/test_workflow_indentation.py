"""Визуальная вложенность экземпляров в линейном пакете PySM."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QMimeData, QObject, QPoint, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMenu

from pysm_lib.app_controller import AppController
from pysm_lib.app_enums import AppState, SetRunMode
from pysm_lib.gui.dialogs.route_confirmation_dialog import RouteConfirmationDialog
from pysm_lib.gui.script_collection_widget import ScriptCollectionWidget
from pysm_lib.locale_manager import LocaleManager
from pysm_lib.models import ContextVariableModel, ScriptSetEntryModel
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
        ctrl._copied_script_entries = []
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

    def menu_action(self, item, command=None):
        """Проверяет доступность команд настоящего меню без ожидания ввода."""
        states = {}

        class TestMenu(QMenu):
            def exec(menu, pos):
                actions = {a.text(): a for a in menu.actions()}
                states.update({name: action.isEnabled() for name, action in actions.items()})
                if command:
                    self.assertTrue(states[command])
                    actions[command].trigger()

        with patch("pysm_lib.gui.script_collection_widget.QMenu", TestMenu):
            self.widget._show_context_menu(self.tree.visualRect(item.index()).center())
        self.app.processEvents()
        return states

    def test_copy_collapsed_branch_paste_after_subtree_and_reuse_snapshot(self):
        other = self.manager.add_set_node("Other")
        self.manager._set_dirty(False)
        self.build_tree([0, 1, 2, 3, 1, 2, 0])
        self.tree.collapse(self.item("B").index())
        self.assertFalse(self.menu_action(self.item("G"))["Вставить после"])
        actions = self.menu_action(self.item("B"), "Копировать ветку")
        self.assertIn("Копировать экземпляр", actions)
        self.assertIn("Дублировать ветку", actions)
        self.assertFalse(self.manager.is_dirty)
        self.node.script_entries[2].name = "Changed"
        self.menu_action(self.item("E"), "Вставить после")
        entries = self.node.script_entries
        self.assertEqual([e.name for e in entries], ["A", "B", "Changed", "D", *"EFBCDG"])
        self.assertEqual([e.indent_level for e in entries], [0, 1, 2, 3, 1, 2, 1, 2, 3, 0])
        self.assertTrue(self.manager.is_dirty)
        self.assertEqual(self.item("F").parent(), self.item("E"))
        self.assertEqual(self.tree.currentIndex(), self.item(entries[6].instance_id).index())
        model = self.tree.model()
        index = self.widget._find_item_recursive(model.invisibleRootItem(), other.id)
        self.menu_action(model.itemFromIndex(index), "Вставить ветку")
        self.assertEqual([e.name for e in other.script_entries], list("BCD"))
        self.assertEqual([e.indent_level for e in other.script_entries], [0, 1, 2])
        self.assertEqual(len({e.instance_id for e in entries + other.script_entries}), 13)
        self.assertEqual(self.ctrl.selected_set_node_id, other.id)

    def test_duplicate_branch_remaps_internal_links_and_preserves_external_targets(self):
        root, child = self.node.script_entries[1:3]
        root.description, root.icon_name, root.silent_mode = "Notes", "STAR", True
        root.command_line_args = {
            "single": {"value": "C", "enabled": True},
            "macro": {"value": "B, C ,G,C", "enabled": True},
            "list": {"value": ["D", "A", "B"]},
        }
        child.command_line_args = {"back": {"value": "B", "enabled": True}}
        self.manager.toggle_favorite("C")
        self.build_tree([0, 1, 2, 3, 1, 2, 0])
        self.menu_action(self.item("G"), "Копировать экземпляр")
        self.menu_action(self.item("B"), "Дублировать ветку")
        entries = self.node.script_entries
        self.assertEqual([e.name for e in entries], list("ABCDBCDEFG"))
        self.assertEqual([e.indent_level for e in entries], [0, 1, 2, 3, 1, 2, 3, 1, 2, 0])
        b, c, d = (e.instance_id for e in entries[4:7])
        self.assertEqual(len({e.instance_id for e in entries}), 10)
        copied = entries[4]
        self.assertEqual((copied.description, copied.icon_name, copied.silent_mode), ("Notes", "STAR", True))
        self.assertEqual(copied.command_line_args["single"].value, c)
        self.assertEqual(copied.command_line_args["macro"].value, f"{b}, {c} ,G,{c}")
        self.assertEqual(copied.command_line_args["list"].value, [d, "A", b])
        self.assertFalse(copied.command_line_args["list"].enabled)
        self.assertEqual(entries[5].command_line_args["back"].value, b)
        self.assertEqual(root.command_line_args["macro"].value, "B, C ,G,C")
        self.assertEqual([fav.instance_id for fav in self.manager.get_all_favorites()], ["C"])
        self.menu_action(self.item("B"), "Вставить после")
        self.assertEqual((entries[4].name, entries[4].indent_level), ("G", 1))

    def test_repeated_paste_remaps_spaced_list_targets_for_each_copy(self):
        other = self.manager.add_set_node("Other")
        original = self.node.script_entries[1]
        targets = [" C ", "G", "B", "C"]
        original.command_line_args = {"goto": {"value": targets, "enabled": True}}
        self.build_tree([0, 1, 2, 0, 0, 0, 0])
        self.ctrl.copy_script_instance_to_buffer(self.node.id, "B", include_children=True)
        for _ in range(2):
            self.ctrl.paste_script_instance_from_buffer(other.id)
            self.app.processEvents()
        self.assertEqual(len({e.instance_id for e in other.script_entries}), 4)
        for index in (0, 2):
            root, child = other.script_entries[index:index + 2]
            self.assertEqual(
                root.command_line_args["goto"].value,
                [f" {child.instance_id} ", "G", root.instance_id, child.instance_id],
            )
        self.assertEqual(original.command_line_args["goto"].value, targets)

    def test_single_copy_and_duplicate_exclude_descendants_and_keep_self_reference(self):
        self.node.script_entries[1].command_line_args = {"self": {"value": "B"}}
        self.build_tree([0, 1, 2, 2, 0, 0, 0])
        actions = self.menu_action(self.item("G"))
        self.assertNotIn("Копировать ветку", actions)
        self.assertNotIn("Дублировать ветку", actions)
        self.menu_action(self.item("B"), "Дублировать экземпляр")
        self.menu_action(self.item("B"), "Копировать экземпляр")
        self.menu_action(self.item("G"), "Вставить после")
        self.assertEqual([e.name for e in self.node.script_entries], list("ABCDEFGBB"))
        for entry in self.node.script_entries[-2:]:
            self.assertNotEqual(entry.instance_id, "B")
            self.assertEqual(entry.command_line_args["self"].value, entry.instance_id)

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

    def delete_via_menu(self, name, command, *, confirm):
        """Открывает диалог Qt и выбирает удаление или отмену клавишей Escape."""
        dialogs = []

        class TestWarning(RouteConfirmationDialog):
            def exec(box):
                dialogs.append((box.summary.text(), box.issues.toPlainText(), box.question.text()))
                self.assertTrue(box.cancel_button.isDefault())
                self.assertEqual(box.cancel_button.text(), "Отмена")
                self.assertEqual(box.action_button.text(), command)
                if confirm:
                    QTimer.singleShot(0, box.action_button.click)
                else:
                    QTimer.singleShot(0, lambda: QTest.keyClick(box, Qt.Key.Key_Escape))
                return super().exec()

        with patch("pysm_lib.app_controller.RouteConfirmationDialog", TestWarning):
            self.menu_action(self.item(name), command)
        self.assertEqual(len(dialogs), 1)
        self.assertEqual(dialogs[0][2], command + "?")
        return dialogs[0]

    def test_delete_collapsed_branch_checks_other_folders_and_cancel_is_lossless(self):
        folder = self.manager.add_folder_node("Outer")
        other = self.manager.add_set_node("Other", folder.id)
        external = ScriptSetEntryModel(id="script", instance_id="X", name="External")
        other.script_entries.append(external)
        a, b, c, d, e, f, g = self.node.script_entries
        b.name = "Choose folder"
        a.command_line_args = {"goto": {"value": "B", "enabled": True}}
        b.command_line_args = {"self": {"value": "B", "enabled": True}}
        c.command_line_args = {"internal": {"value": "D", "enabled": True}}
        e.command_line_args = {"macro": {"value": "C, F, D, C", "enabled": True}}
        f.command_line_args = {"off": {"value": "B", "enabled": False}}
        g.command_line_args = {"safe": {"value": "A", "enabled": True}}
        external.command_line_args = {"list": {"value": [" D ", "B", "A"], "enabled": True}}
        for entry in (a, b, c, d, external):
            self.manager.toggle_favorite(entry.instance_id)
        self.manager._set_dirty(False)
        self.build_tree([0, 1, 2, 3, 1, 2, 0])
        self.widget._select_item_by_id("B")
        self.tree.collapse(self.item("B").index())
        before = self.manager.current_collection_model.model_dump()
        messages, dirty = [], []
        self.ctrl.log_message_to_console.connect(lambda kind, text: messages.append(text))
        self.ctrl.collection_dirty_state_changed.connect(dirty.append)
        text, warning, _ = self.delete_via_menu("B", "Удалить ветку", confirm=False)
        self.assertIn("Choose folder", text)
        self.assertIn("RAW", text)
        self.assertIn("экземпляров — 3", text)
        self.assertIn("«--goto» скрипта «A» из пакета «RAW» указан переход к скрипту «Choose folder»", warning)
        self.assertEqual(warning.count("«--macro» скрипта «E»"), 2)
        self.assertEqual(warning.count("«--list» скрипта «External» из пакета «Other»"), 2)
        self.assertEqual(warning.count("этот переход перестанет работать"), 5)
        self.assertNotIn("GOTO", warning)
        self.assertEqual(self.manager.current_collection_model.model_dump(), before)
        self.assertFalse(self.manager.is_dirty)
        self.assertFalse(dirty or messages)
        self.assertEqual(self.tree.currentIndex(), self.item("B").index())
        self.assertFalse(self.tree.isExpanded(self.item("B").index()))

        self.delete_via_menu("B", "Удалить ветку", confirm=True)
        self.assert_order_and_levels("AEFG", [0, 1, 2, 0])
        self.assertEqual(self.item("F").parent(), self.item("E"))
        self.assertEqual([fav.instance_id for fav in self.manager.get_all_favorites()], ["A", "X"])
        self.assertEqual(self.widget.favorites_layout.count(), 2)
        self.assertEqual(a.command_line_args["goto"].value, "B")
        self.assertEqual(e.command_line_args["macro"].value, "C, F, D, C")
        self.assertEqual(external.command_line_args["list"].value, [" D ", "B", "A"])
        self.assertTrue(self.manager.is_dirty)
        self.assertEqual(dirty, [True])
        self.assertEqual(len(messages), 1)
        self.assertIn("Choose folder", messages[0])
        self.assertTrue(self.manager.save_collection_to_file(self.path))
        self.assertTrue(self.manager.load_collection_from_file(self.path))
        self.assertEqual(self.manager.get_set_node_by_id(self.node.id), self.node)
        self.assertEqual(self.manager.get_set_node_by_id(other.id), other)

    def test_delete_only_parent_warns_about_surviving_children_and_promotes_them(self):
        self.node.script_entries[2].command_line_args = {
            "back": {"value": "{target}", "enabled": True},
            "nested": {"value": "D", "enabled": True},
        }
        self.manager.current_collection_model.context_data["target"] = ContextVariableModel(value="B")
        self.manager.toggle_favorite("B")
        self.manager.toggle_favorite("C")
        self.build_tree([0, 1, 2, 3, 2, 1, 0])
        text, warning, _ = self.delete_via_menu("B", "Удалить экземпляр", confirm=True)
        self.assertIn("экземпляров — 1", text)
        self.assertIn("поднимутся на один уровень", text)
        self.assertIn("«--back» скрипта «C» из пакета «RAW» указан переход к скрипту «B»", warning)
        self.assertNotIn("--nested", warning)
        self.assert_order_and_levels("ACDEFG", [0, 1, 2, 1, 1, 0])
        self.assertEqual(self.item("D").parent(), self.item("C"))
        self.assertEqual([fav.instance_id for fav in self.manager.get_all_favorites()], ["C"])
        self.assertEqual(self.node.script_entries[1].command_line_args["back"].value, "{target}")

    def test_leaf_menu_and_delete_without_incoming_links(self):
        self.build_tree([0, 1, 2, 0, 0, 0, 0])
        self.assertNotIn("Удалить ветку", self.menu_action(self.item("C")))
        self.assertIn("Удалить ветку", self.menu_action(self.item("B")))
        with patch.object(self.ctrl, "_confirm_script_deletion") as confirm:
            self.assertFalse(self.ctrl.remove_script_from_active_set_node("C", True))
            self.assertFalse(self.ctrl.remove_script_from_active_set_node("missing"))
            with patch.object(self.ctrl, "_app_state", AppState.SET_RUNNING_AUTO):
                self.assertFalse(self.ctrl.remove_script_from_active_set_node("B", True))
            confirm.assert_not_called()
        text, warning, _ = self.delete_via_menu("C", "Удалить экземпляр", confirm=True)
        self.assertNotIn("поднимутся", text)
        self.assertEqual(warning, "")
        self.assert_order_and_levels("ABDEFG", [0, 1, 0, 0, 0, 0])

    def test_delete_warning_lists_all_routes_and_skips_plain_text(self):
        self.build_tree([0, 1, 2, 0, 0, 0, 0])
        args = {f"jump{i}": {"value": "C", "enabled": True} for i in range(7)}
        args["dynamic"] = {"value": "B, {missing}", "enabled": True}
        args["message"] = {"value": "C", "enabled": True}
        self.node.script_entries[0].command_line_args = args
        self.ctrl._scripts_by_id_cache["script"] = SimpleNamespace(command_line_args_meta={
            name: SimpleNamespace(type="string" if name == "message" else "instance")
            for name in args
        })
        _, warning, _ = self.delete_via_menu("B", "Удалить ветку", confirm=False)
        for i in range(7):
            self.assertIn(f"{i + 1}. В параметре «--jump{i}»", warning)
        self.assertIn("«--dynamic» скрипта «A» из пакета «RAW» указан переход к скрипту «B»", warning)
        self.assertIn("{missing}", warning)
        self.assertNotIn("--message", warning)
        self.assertFalse(self.manager.is_dirty)

    def test_delete_warning_distinguishes_same_named_sources_and_targets(self):
        first, second, root, child = self.node.script_entries[:4]
        first.name = second.name = "Start"
        root.name = child.name = "Step"
        first.command_line_args = {"goto": {"value": "C", "enabled": True}}
        second.command_line_args = {"goto": {"value": "D", "enabled": True}}
        self.build_tree([0, 0, 0, 1, 0, 0, 0])
        _, warning, _ = self.delete_via_menu("C", "Удалить ветку", confirm=False)
        self.assertIn("«Start (A)» из пакета «RAW» указан переход к скрипту «Step (C)»", warning)
        self.assertIn("«Start (B)» из пакета «RAW» указан переход к скрипту «Step (D)»", warning)
        self.assertFalse(self.manager.is_dirty)

    def test_long_warning_scrolls_above_question_and_cancel_button(self):
        issues = [f"Script <{i}> (--instance-id-yes)" for i in range(100)]
        box = RouteConfirmationDialog(
            None, title="Move", summary="Move from A to B", issues=issues,
            question="Move scripts?", action="Move", cancel="Cancel",
        )
        self.addCleanup(box.close)
        box.show()
        self.app.processEvents()
        self.assertTrue(box.issues.toPlainText().endswith("100. " + issues[-1]))
        self.assertGreater(box.issues.verticalScrollBar().maximum(), 0)
        self.assertLess(box.issues.geometry().bottom(), box.question.geometry().top())
        self.assertLess(box.question.geometry().bottom(), box.cancel_button.mapTo(box, QPoint()).y())
        self.assertLessEqual(box.height(), box.screen().availableGeometry().height())
        self.assertTrue(box.cancel_button.isDefault())

    def test_long_unbroken_package_name_fits_screen_and_keeps_full_text(self):
        package = "RAW_" * 150
        box = RouteConfirmationDialog(
            None, title="Move", summary=f"Move from {package} to B", issues=["First jump"],
            question="Move scripts?", action="Move", cancel="Cancel",
        )
        self.addCleanup(box.close)
        box.show()
        self.app.processEvents()
        screen = box.screen().availableGeometry()
        self.assertLessEqual(box.width(), screen.width())
        self.assertLessEqual(box.height(), screen.height())
        self.assertIn(package, box.issues.toPlainText())
        self.assertIn("1. First jump", box.issues.toPlainText())
        self.assertEqual(box.issues.horizontalScrollBar().maximum(), 0)
        self.assertLess(box.issues.geometry().bottom(), box.question.geometry().top())

    def test_delete_entire_package_contents_ignores_internal_routes(self):
        self.node.script_entries[0].command_line_args = {"goto": {"value": "G", "enabled": True}}
        self.node.script_entries[-1].command_line_args = {"back": {"value": "A", "enabled": True}}
        self.build_tree([0, 1, 2, 3, 2, 1, 2])
        text, warning, _ = self.delete_via_menu("A", "Удалить ветку", confirm=True)
        self.assertIn("экземпляров — 7", text)
        self.assertEqual(warning, "")
        self.assertEqual(self.node.script_entries, [])
        self.assertEqual(self.ctrl.selected_set_node_id, self.node.id)
        self.assertEqual(self.tree.currentIndex().data(Qt.ItemDataRole.UserRole).id, self.node.id)

    def drop_branch(self, name, parent, row):
        """Передаёт модели Qt позицию вставки в дереве до перемещения."""
        self.widget._select_item_by_id(name)
        target = self.item(parent) if parent else self.widget.collection_model.item(0).child(0)
        accepted = self.tree.model().dropMimeData(
            QMimeData(), Qt.DropAction.MoveAction, row, 0, target.index()
        )
        self.app.processEvents()
        return accepted

    def assert_order_and_levels(self, order, levels):
        entries = self.node.script_entries
        self.assertEqual([e.instance_id for e in entries], list(order))
        self.assertEqual([e.indent_level for e in entries], levels)

    def test_move_expanded_branch_down_and_back_between_siblings(self):
        # C — выбор папки, D и E — копирование и повторный запрос, F — переименование.
        self.build_tree([0, 1, 1, 2, 2, 1, 1])
        original = list(self.node.script_entries)
        self.assertTrue(self.drop_branch("C", "A", 3))
        self.assert_order_and_levels("ABFCDEG", [0, 1, 1, 1, 2, 2, 1])
        self.assertTrue(self.manager.is_dirty)
        self.assertEqual(self.tree.currentIndex(), self.item("C").index())
        self.assertTrue(self.tree.isExpanded(self.item("C").index()))
        for child in "DE":
            self.assertEqual(self.item(child).parent(), self.item("C"))
        self.assertFalse(self.item("B").hasChildren())
        self.assertTrue(self.drop_branch("C", "A", 1))
        self.assert_order_and_levels("ABCDEFG", [0, 1, 1, 2, 2, 1, 1])
        for before, after in zip(original, self.node.script_entries):
            self.assertIs(before, after)

    def test_move_collapsed_branch_with_grandchildren_and_save(self):
        self.build_tree([0, 1, 2, 2, 2, 3, 1])
        self.tree.collapse(self.item("B").index())
        self.assertTrue(self.drop_branch("B", "A", -1))
        self.assert_order_and_levels("AGBCDEF", [0, 1, 1, 2, 2, 2, 3])
        self.assertFalse(self.tree.isExpanded(self.item("B").index()))
        self.assertEqual(self.tree.currentIndex(), self.item("B").index())
        self.assertEqual(self.item("F").parent(), self.item("E"))
        self.assertTrue(self.manager.save_collection_to_file(self.path))
        self.assertTrue(self.manager.load_collection_from_file(self.path))
        self.assertEqual(self.manager.get_set_node_by_id(self.node.id), self.node)

    def test_move_branch_between_levels_even_when_flat_order_is_unchanged(self):
        self.build_tree([0, 1, 2, 3, 1, 2, 0])
        self.assertTrue(self.drop_branch("B", "E", 0))
        self.assert_order_and_levels("AEBCDFG", [0, 1, 2, 3, 4, 2, 0])
        self.assertEqual(self.item("B").parent(), self.item("E"))
        self.assertEqual(self.item("F").parent(), self.item("E"))
        self.assertTrue(self.drop_branch("B", None, 1))
        self.assert_order_and_levels("AEFBCDG", [0, 1, 2, 0, 1, 2, 0])
        self.assertTrue(self.drop_branch("B", "F", -1))
        self.assert_order_and_levels("AEFBCDG", [0, 1, 2, 3, 4, 5, 0])
        self.assertEqual(self.item("B").parent(), self.item("F"))
        self.assertEqual(self.item("D").parent(), self.item("C"))

    def test_reject_drop_inside_branch_or_at_unchanged_position(self):
        self.build_tree([0, 1, 2, 2, 2, 3, 1])
        for parent in "BCEF":
            with self.subTest(parent=parent):
                self.assertFalse(self.drop_branch("B", parent, -1))
                self.assertFalse(self.manager.move_script_branch(self.node.id, "B", parent, 0))
        for row in (0, 1, 3):
            self.assertFalse(self.drop_branch("B", "A", row))
        self.assertFalse(self.manager.is_dirty)
        self.assert_order_and_levels("ABCDEFG", [0, 1, 2, 2, 2, 3, 1])

    def test_invalid_destination_and_busy_state_leave_both_sets_intact(self):
        other = self.manager.add_set_node("Other")
        self.manager._set_dirty(False)
        self.build_tree([0, 1, 2, 3, 1, 1, 1])
        before = self.manager.current_collection_model.model_dump()
        self.ctrl.copy_script_instance_to_buffer(self.node.id, "B", include_children=True)
        self.ctrl.paste_script_instance_from_buffer(other.id, after_id="A")
        move = self.ctrl.move_script_branch_in_active_set
        self.assertFalse(move("B", "A", -1, other.id))
        self.assertFalse(move("B", None, 1, other.id))
        self.assertFalse(move("B", None, -1, "missing"))
        self.ctrl._app_state = AppState.SET_RUNNING_AUTO
        self.assertFalse(move("B", None, -1, other.id))
        self.ctrl.paste_script_instance_from_buffer(other.id)
        self.ctrl.duplicate_script_instance(self.node.id, "B", include_children=True)
        self.assertEqual(self.manager.current_collection_model.model_dump(), before)
        self.assertFalse(self.manager.is_dirty)

    def test_move_to_empty_set_preserves_collapsed_branch_ids_and_favorites(self):
        other = self.manager.add_set_node("Other")
        self.manager.toggle_favorite("D")
        self.build_tree([0, 1, 2, 3, 1, 1, 1])
        self.tree.collapse(self.item("B").index())
        self.widget._select_item_by_id("B")
        model = self.tree.model()
        index = self.widget._find_item_recursive(model.invisibleRootItem(), other.id)
        with patch.object(self.ctrl, "_confirm_branch_move") as confirm:
            self.assertFalse(model.canDropMimeData(QMimeData(), Qt.DropAction.MoveAction, 0, 0, index.parent()))
            self.assertTrue(model.dropMimeData(QMimeData(), Qt.DropAction.MoveAction, -1, 0, index))
            self.app.processEvents()
            confirm.assert_not_called()
        self.assert_order_and_levels("AEFG", [0, 1, 1, 1])
        self.assertEqual([e.instance_id for e in other.script_entries], list("BCD"))
        self.assertEqual([e.indent_level for e in other.script_entries], [0, 1, 2])
        self.assertEqual(self.item("B").parent().data(Qt.ItemDataRole.UserRole).id, other.id)
        self.assertEqual(self.ctrl.selected_set_node_id, other.id)
        self.assertEqual(self.tree.currentIndex(), self.item("B").index())
        self.assertFalse(self.tree.isExpanded(self.item("B").index()))
        self.assertTrue(self.manager.is_favorite("D"))
        self.assertTrue(self.manager.save_collection_to_file(self.path))
        self.assertTrue(self.manager.load_collection_from_file(self.path))
        self.assertEqual(self.manager.get_set_node_by_id(other.id), other)

    def test_cross_set_drop_warns_before_changing_incoming_and_outgoing_routes(self):
        other = self.manager.add_set_node("Other")
        other.script_entries = [
            ScriptSetEntryModel(id="script", instance_id=name, name=name, indent_level=level)
            for name, level in zip("XYZ", [0, 1, 2])
        ]
        entries = {e.instance_id: e for e in self.node.script_entries + other.script_entries}
        for name, target in dict(A="B", B="A", C="X", X="D", D="B", E="B,D", Y="Y").items():
            entries[name].command_line_args = {"goto": {"value": target, "enabled": True}}
        entries["G"].command_line_args = {"disabled": {"value": "B", "enabled": False}}
        self.manager._set_dirty(False)
        self.build_tree([0, 1, 2, 3, 1, 1, 1])
        before = self.manager.current_collection_model.model_dump()
        dialogs = []

        class TestWarning(RouteConfirmationDialog):
            def exec(box):
                dialogs.append((box.summary.text(), box.issues.toPlainText(), box.question.text()))
                self.assertTrue(box.cancel_button.isDefault())
                self.assertEqual(box.action_button.text(), "Переместить")
                if len(dialogs) == 1:
                    QTimer.singleShot(0, lambda: QTest.keyClick(box, Qt.Key.Key_Return))
                else:
                    QTimer.singleShot(0, box.action_button.click)
                return super().exec()

        messages = []
        self.ctrl.log_message_to_console.connect(lambda kind, text: messages.append(text))
        with patch("pysm_lib.app_controller.RouteConfirmationDialog", TestWarning):
            self.assertFalse(self.drop_branch("B", "X", 1))
            self.assertEqual(messages, [])
            self.assertEqual(self.manager.current_collection_model.model_dump(), before)
            self.assertFalse(self.manager.is_dirty)
            self.assertEqual(self.ctrl.selected_set_node_id, self.node.id)
            self.assertEqual(self.tree.currentIndex(), self.item("B").index())
            self.assertTrue(self.drop_branch("B", "X", 1))
        self.assertEqual(len(messages), 1)
        self.assertIn("RAW", messages[0])
        self.assertIn("Other", messages[0])
        self.assertEqual(len(dialogs), 2)
        title, details, question = dialogs[0]
        self.assertIn("RAW", title)
        self.assertIn("Other", title)
        self.assertEqual(question, "Переместить скрипты с учётом этих изменений?")
        self.assertNotIn("GOTO", title + details)
        self.assertNotIn("GOSUB", title + details)
        first, second, third, fourth = details.split("\n\n")
        self.assertIn("Скрипт «A» останется в пакете «RAW»", first)
        self.assertIn("скрипт «B», который переместится в пакет «Other»", first)
        self.assertIn("Скрипт «B» в параметре «--goto» ссылается на скрипт «A»", second)
        self.assertIn("останется в пакете «RAW»", second)
        self.assertIn("скрипта «C» указан переход к скрипту «X»", third)
        self.assertIn("скрипта «X» указан переход к скрипту «D»", fourth)
        self.assertEqual(details.count("оба скрипта окажутся в пакете «Other»"), 2)
        self.assertTrue(self.manager.is_dirty)
        self.assert_order_and_levels("AEFG", [0, 1, 1, 1])
        self.assertEqual([e.instance_id for e in other.script_entries], list("XYZBCD"))
        self.assertEqual([e.indent_level for e in other.script_entries], [0, 1, 2, 1, 2, 3])
        self.assertEqual(self.item("B").parent(), self.item("X"))
        self.assertEqual(self.tree.currentIndex(), self.item("B").index())
        self.assertEqual(self.ctrl.selected_set_node_id, other.id)

    def test_move_lists_each_script_pointing_to_the_same_remaining_target(self):
        other = self.manager.add_set_node("Other")
        self.build_tree([0, 1, 2, 2, 1, 1, 0])
        for entry in self.node.script_entries[:3]:
            entry.name = "Проверка"
            entry.command_line_args = {"instance-id-no": {"value": "G", "enabled": True}}
        self.node.script_entries[-1].name = "Завершить"
        branch = self.manager.get_script_branch(self.node.id, "A")
        changes = self.ctrl._branch_routing_changes(self.node, other, branch)
        self.assertEqual(len(changes), 3)
        for instance_id, text in zip("ABC", changes, strict=True):
            self.assertIn(f"Проверка ({instance_id})", text)
            self.assertIn("«--instance-id-no»", text)
            self.assertIn("«Завершить», который останется в пакете «RAW»", text)

    def test_route_detection_uses_argument_types_and_current_context(self):
        other = self.manager.add_set_node("Other")
        self.build_tree([0, 1, 2, 0, 0, 0, 0])
        self.manager.current_collection_model.context_data["target"] = ContextVariableModel(value="A")
        self.ctrl._scripts_by_id_cache["script"] = SimpleNamespace(command_line_args_meta={
            "goto": SimpleNamespace(type="instance"),
            "text": SimpleNamespace(type="string"),
        })
        b = self.node.script_entries[1]
        b.command_line_args = {
            "goto": {"value": "{target}", "enabled": True},
            "text": {"value": "A", "enabled": True},
        }
        branch = self.manager.get_script_branch(self.node.id, "B")
        changes = self.ctrl._branch_routing_changes(self.node, other, branch)
        self.assertEqual(len(changes), 1)
        self.assertIn("«--goto» ссылается на скрипт «A»", changes[0])
        b.command_line_args["goto"].value = "{missing}"
        changes = self.ctrl._branch_routing_changes(self.node, other, branch)
        self.assertIn("{missing}", changes[0])
        b.command_line_args["goto"].value = "C"
        b.command_line_args["text"].value = "C"
        self.assertFalse(self.ctrl._branch_routing_changes(self.node, other, branch))
        copies = self.manager.clone_script_entries(branch, self.ctrl._is_instance_argument)
        self.assertEqual(copies[0].command_line_args["text"].value, "C")
        self.assertEqual(copies[0].command_line_args["goto"].value, copies[1].instance_id)

    def test_nested_drop_uses_flat_position_and_accepts_other_packages(self):
        other = self.manager.add_set_node("Other")
        self.build_tree([0, 1, 2, 2, 2, 3, 1])
        self.widget._select_item_by_id("C")
        model = self.tree.model()
        mime = QMimeData()
        action = Qt.DropAction.MoveAction
        other_index = self.widget._find_item_recursive(model.invisibleRootItem(), other.id)
        self.assertTrue(model.canDropMimeData(mime, action, 0, 0, other_index))
        self.assertTrue(model.dropMimeData(mime, action, 3, 0, self.item("B").index()))
        self.app.processEvents()
        self.assertEqual([e.instance_id for e in self.node.script_entries], list("ABDEFCG"))
        self.assertEqual(self.item("C").parent(), self.item("B"))
        self.assertTrue(self.manager.remove_script_entry_from_set(self.node.id, "A"))
        self.assertEqual(self.node.script_entries[0].indent_level, 0)


if __name__ == "__main__":
    unittest.main()
