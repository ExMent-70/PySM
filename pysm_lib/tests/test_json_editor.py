"""Contract tests for the public visual JSON editor API."""

from __future__ import annotations

import os
import unittest
import copy
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from typing import Any, Dict, Optional

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit, QMenu, QMessageBox, QPushButton, QStyleOptionViewItem, QWidget

from pysm_lib.pysm_context import PySMContext
from pysm_lib.pysm_json_editor import (
    JsonEditor,
    JsonEditorStatus,
    create_json_editor,
    edit_json_variable,
    load_schema,
    validate_variable,
)


class InMemoryContext(PySMContext):
    """PySM context test double that never reads argv or writes files."""

    def __init__(self, data: Optional[Dict[str, Any]] = None):
        self._context_file_path = None
        self._raw_context_data_cache = data or {}
        self._is_dirty = False

    def _initialize(self):
        return None

    def _send_ipc_update(self, action: str, **kwargs):
        return None

    def commit(self) -> None:
        self._is_dirty = False


def make_context() -> InMemoryContext:
    return InMemoryContext(
        {
            "project": {
                "type": "json",
                "value": {
                    "settings": {"quality": 90, "watermark": False},
                    "name": "Album",
                },
                "description": "Project settings",
                "read_only": False,
                "choices": None,
            },
            "project__schema": {
                "type": "json",
                "value": {
                    "version": 1,
                    "fields": {
                        "name": {
                            "label": "Название",
                            "widget": "string",
                        }
                    },
                },
                "description": "",
                "read_only": False,
                "choices": None,
            },
        }
    )


class JsonEditorApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def tearDown(self) -> None:
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, JsonEditor):
                widget.force_close = True
                widget.close()
        self.app.processEvents()

    def test_validation_warnings_belong_to_the_editor_on_both_tabs(self) -> None:
        editor = create_json_editor("project", context=make_context())
        model = editor.model
        settings = model.root.children[0]
        quality = settings.children[0]
        before = copy.deepcopy(editor.current_data())
        editor.refresh_schema_view()
        schema = editor.schema_model
        field = schema.field_nodes["name"]

        with patch.object(QMessageBox, "warning") as warning:
            self.assertFalse(model.rename_key(settings, "name"))
            self.assertFalse(model.insert_child(model.root, "name", "duplicate"))
            self.assertFalse(model.setData(model.index_for_node(quality, 1), "invalid"))
            self.assertFalse(schema.insert_child(field, "label", "duplicate"))

        self.assertEqual(warning.call_count, 4)
        for call in warning.call_args_list:
            self.assertIs(call.args[0], editor)
        self.assertEqual(editor.current_data(), before)

    def test_open_collapses_all_levels_on_both_tabs(self) -> None:
        context = make_context()
        context.set("project", {"cluster_face": {"face_mode": [{"min_cluster_size": 10}]}})
        editor = create_json_editor("project", context=context)
        editor.show()
        for view in (editor.view, editor.schema_view):
            editor.tabs.setCurrentWidget(view)
            self.app.processEvents()
            self.assertIs(editor.tabs.currentWidget(), view)
            model = view.model()
            pending = [model.index(row, 0) for row in range(model.rowCount())]
            self.assertTrue(pending)
            while pending:
                index = pending.pop()
                self.assertFalse(view.isExpanded(index))
                pending.extend(model.index(row, 0, index) for row in range(model.rowCount(index)))
            view.expandAll()
            self.app.processEvents()
            self.assertTrue(view.isExpanded(model.index(0, 0)))
            self.assertGreaterEqual(view.columnWidth(0), view.sizeHintForColumn(0))

    def test_validation_supports_top_level_and_dotted_json_values(self) -> None:
        context = make_context()

        top_metadata, top_value = validate_variable("project", context)
        nested_metadata, nested_value = validate_variable("project.settings", context)

        self.assertEqual(top_metadata["type"], "json")
        self.assertEqual(top_value["name"], "Album")
        self.assertEqual(nested_metadata["type"], "json")
        self.assertEqual(nested_value, {"quality": 90, "watermark": False})

    def test_schema_is_loaded_for_target_variable(self) -> None:
        schema = load_schema("project", make_context())

        self.assertIsNotNone(schema)
        self.assertEqual(schema["fields"]["name"]["label"], "Название")

    def test_export_and_import_use_drafts_and_preserve_schema(self) -> None:
        context = make_context()
        before = copy.deepcopy(context._raw_context_data_cache)
        editor = create_json_editor("project", context=context)
        name = next(n for n in editor.model.root.children if n.key == "name")
        name.value = "Черновик"
        with tempfile.TemporaryDirectory() as directory:
            with patch("pysm_lib.gui.json_editor.window.QFileDialog.getExistingDirectory", return_value=directory), patch.object(QMessageBox, "information"):
                editor.export_variable()
            variable_path = Path(directory) / "project.var"
            schema_path = Path(directory) / "project.sxema"
            self.assertEqual(json.loads(variable_path.read_text(encoding="utf-8"))["name"], "Черновик")
            self.assertIn("name", json.loads(schema_path.read_text(encoding="utf-8"))["fields"])
            other = create_json_editor("project", context=context)
            with patch("pysm_lib.gui.json_editor.window.QFileDialog.getOpenFileName", return_value=(str(variable_path), "")):
                other.import_variable()
            self.assertEqual(other.current_data()["name"], "Черновик")
            self.assertIsNotNone(other.schema_data)
            self.assertEqual(context._raw_context_data_cache, before)
            other.save()
            self.assertEqual(context.get("project")["name"], "Черновик")

    def test_import_without_schema_removes_it_only_on_save(self) -> None:
        context = make_context()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.var"
            path.write_text('{"new": 1}', encoding="utf-8")
            editor = create_json_editor("project", context=context)
            with patch("pysm_lib.gui.json_editor.window.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                editor.import_variable()
            self.assertIsNone(editor.schema_data)
            self.assertEqual(editor.tabs.count(), 1)
            self.assertTrue(context.exists("project__schema"))
            with patch.object(QMessageBox, "exec", return_value=QMessageBox.Yes):
                editor.cancel()
            self.assertTrue(context.exists("project__schema"))
            self.assertEqual(context.get("project")["name"], "Album")
            editor = create_json_editor("project", context=context)
            with patch("pysm_lib.gui.json_editor.window.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                editor.import_variable()
            editor.save()
            self.assertEqual(context.get("project"), {"new": 1})
            self.assertFalse(context.exists("project__schema"))

    def test_import_resizes_key_column_for_nested_names(self) -> None:
        context = make_context()
        context.set("project", {})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.show()
        self.app.processEvents()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.var"
            data = {"claster_face": {"face_mode": {"min_claster_size": 10, "sim_threshold": 0.4}}}
            path.write_text(json.dumps(data), encoding="utf-8")
            with patch("pysm_lib.gui.json_editor.window.QFileDialog.getOpenFileName", return_value=(str(path), "")):
                editor.import_variable()
            self.app.processEvents()
        self.assertEqual(editor.current_data(), data)
        self.assertGreaterEqual(editor.view.columnWidth(0), editor.view.sizeHintForColumn(0))

    def test_invalid_import_does_not_change_draft(self) -> None:
        editor = create_json_editor("project", context=make_context())
        before = copy.deepcopy(editor.current_data()), copy.deepcopy(editor.schema_data)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.var"
            path.write_text('{"new": 1}', encoding="utf-8")
            path.with_suffix(".sxema").write_text('{broken', encoding="utf-8")
            with patch("pysm_lib.gui.json_editor.window.QFileDialog.getOpenFileName", return_value=(str(path), "")), patch.object(QMessageBox, "critical") as error:
                editor.import_variable()
            error.assert_called_once()
        self.assertEqual((editor.current_data(), editor.schema_data), before)

    def test_context_menu_available_on_empty_table(self) -> None:
        context = make_context()
        context.set("project", {})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        menu = QMenu(editor)
        editor.add_variable_actions(menu)
        labels = [action.text() for action in menu.actions()]
        self.assertTrue(all(not action.icon().isNull() for action in menu.actions()))
        self.assertIn("Экспортировать переменную...", labels)
        self.assertIn("Импортировать переменную...", labels)
        self.assertIn("Создать схему", labels)
        editor.create_default_schema()
        menu = QMenu(editor)
        editor.add_variable_actions(menu)
        labels = [action.text() for action in menu.actions()]
        self.assertIn("Удалить схему", labels)
        self.assertFalse(menu.actions()[-1].icon().isNull())

    def test_schema_navigation_uses_exact_path_in_draft(self) -> None:
        context = make_context()
        context.set("project", {"first": {"name": "A"}, "second": {"name": "B"}})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        editor.tabs.setCurrentWidget(editor.view)
        before = copy.deepcopy(editor.current_data()), copy.deepcopy(editor.schema_data)

        menu = QMenu(editor)
        editor.add_schema_navigation_action(menu, "second.name")
        action = menu.actions()[-1]
        self.assertTrue(action.isEnabled())
        action.trigger()

        self.assertIs(editor.tabs.currentWidget(), editor.schema_view)
        self.assertEqual(editor.schema_view.currentIndex().internalPointer().schema_path, "second.name")
        self.assertTrue(editor.schema_view.isExpanded(editor.schema_view.currentIndex()))
        self.assertEqual((editor.current_data(), editor.schema_data), before)
        self.assertFalse(context.exists("project__schema"))

    def test_variable_navigation_from_schema_field_and_property(self) -> None:
        context = make_context()
        context.set("project", {"first": {"name": "A"}, "second": {"name": "B"}})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        model = editor.schema_model
        field = model.field_nodes["second.name"]
        prop = next(child for child in field.children if child.key == "description")
        before = copy.deepcopy(editor.current_data()), copy.deepcopy(editor.schema_data)
        self.assertIs(editor.schema_field_for_node(field), field)
        self.assertIs(editor.schema_field_for_node(prop), field)

        editor.view.collapseAll()
        menu = QMenu(editor.schema_view)
        editor.add_variable_navigation_action(menu, field.schema_path)
        self.assertTrue(menu.actions()[-1].isEnabled())
        menu.actions()[-1].trigger()
        self.assertIs(editor.tabs.currentWidget(), editor.view)
        self.assertEqual(editor.view.currentIndex().internalPointer().path, "second.name")
        self.assertTrue(editor.view.isExpanded(editor.view.currentIndex().parent()))
        self.assertEqual((editor.current_data(), editor.schema_data), before)
        self.assertFalse(context.exists("project__schema"))

        missing = QMenu(editor.schema_view)
        editor.add_variable_navigation_action(missing, "missing.path")
        self.assertFalse(missing.actions()[-1].isEnabled())

    def test_variable_shortcut_from_schema_property_and_editing(self) -> None:
        editor = create_json_editor("project", context=make_context())
        editor.show()
        self.app.processEvents()
        field = editor.schema_model.field_nodes["settings.quality"]
        prop = next(child for child in field.children if child.key == "description")
        editor.tabs.setCurrentWidget(editor.schema_view)
        editor.schema_view.setCurrentIndex(editor.schema_model.index_for_node(prop))
        editor.schema_view.setFocus()
        QTest.keyClick(editor.schema_view, Qt.Key_1)
        self.assertIs(editor.tabs.currentWidget(), editor.view)
        self.assertEqual(editor.view.currentIndex().internalPointer().path, "settings.quality")

        editor.tabs.setCurrentWidget(editor.schema_view)
        prop_index = editor.schema_model.index_for_node(prop, 1)
        editor.schema_view.setCurrentIndex(prop_index)
        editor.schema_view.edit(prop_index)
        self.app.processEvents()
        line_edit = editor.schema_view.findChild(QLineEdit)
        self.assertIsNotNone(line_edit)
        line_edit.clear()
        QTest.keyClicks(line_edit, "1")
        self.assertEqual(line_edit.text(), "1")
        self.assertIs(editor.tabs.currentWidget(), editor.schema_view)

    def test_variable_context_menu_shortcut_uses_clicked_path(self) -> None:
        editor = create_json_editor("project", context=make_context())
        editor.show()
        editor.tabs.setCurrentWidget(editor.schema_view)
        self.app.processEvents()
        menu = QMenu(editor.schema_view)
        editor.add_variable_navigation_action(menu, "settings.watermark")
        menu.popup(editor.schema_view.mapToGlobal(editor.schema_view.rect().center()))
        self.app.processEvents()
        QTest.keyClick(menu, Qt.Key_1)
        self.app.processEvents()
        self.assertIs(editor.tabs.currentWidget(), editor.view)
        self.assertEqual(editor.view.currentIndex().internalPointer().path, "settings.watermark")
        menu.close()

    def test_schema_property_context_menu_navigates_to_owner(self) -> None:
        editor = create_json_editor("project", context=make_context())
        editor.show()
        editor.tabs.setCurrentWidget(editor.schema_view)
        model = editor.schema_model
        field = model.field_nodes["settings.quality"]
        prop = next(child for child in field.children if child.key == "description")
        prop_index = model.index_for_node(prop)
        editor.schema_view.scrollTo(prop_index)
        self.app.processEvents()
        position = editor.schema_view.visualRect(prop_index).center()
        self.assertEqual(editor.schema_view.indexAt(position).internalPointer(), prop)
        found = []

        def activate_menu_action():
            popup = QApplication.activePopupWidget()
            if popup is not None:
                action = next((item for item in popup.actions() if item.text().startswith("Перейти к элементу переменной")), None)
                found.append(action is not None and action.isEnabled())
                if action is not None:
                    action.trigger()
                popup.close()

        QTimer.singleShot(0, activate_menu_action)
        editor.open_schema_menu(position)
        self.assertEqual(found, [True])
        self.assertEqual(editor.view.currentIndex().internalPointer().path, "settings.quality")

    def test_schema_shortcut_navigates_and_does_not_interrupt_editing(self) -> None:
        context = make_context()
        editor = create_json_editor("project", context=context)
        editor.show()
        self.app.processEvents()
        node = next(child for child in editor.model.root.children if child.key == "name")
        index = editor.model.index_for_node(node)
        editor.view.setCurrentIndex(index)
        editor.view.setFocus()
        QTest.keyClick(editor.view, Qt.Key_1)
        self.assertIs(editor.tabs.currentWidget(), editor.schema_view)
        self.assertEqual(editor.schema_view.currentIndex().internalPointer().schema_path, "name")

        editor.tabs.setCurrentWidget(editor.view)
        value_index = editor.model.index_for_node(node, 1)
        editor.view.setCurrentIndex(value_index)
        editor.view.edit(value_index)
        self.app.processEvents()
        line_edit = editor.view.findChild(QLineEdit)
        self.assertIsNotNone(line_edit)
        line_edit.clear()
        QTest.keyClicks(line_edit, "1")
        self.assertEqual(line_edit.text(), "1")
        self.assertIs(editor.tabs.currentWidget(), editor.view)

    def test_schema_context_menu_shortcut_uses_menu_item_path(self) -> None:
        context = make_context()
        editor = create_json_editor("project", context=context)
        editor.show()
        self.app.processEvents()
        menu = QMenu(editor.view)
        editor.add_schema_navigation_action(menu, "settings.quality")
        self.assertIn("&1", menu.actions()[-1].text())
        menu.popup(editor.view.mapToGlobal(editor.view.rect().center()))
        self.app.processEvents()
        QTest.keyClick(menu, Qt.Key_1)
        self.app.processEvents()
        self.assertIs(editor.tabs.currentWidget(), editor.schema_view)
        self.assertEqual(editor.schema_view.currentIndex().internalPointer().schema_path, "settings.quality")
        menu.close()

    def test_schema_tree_preserves_hierarchy_and_flat_storage(self) -> None:
        context = make_context()
        context.set("project", {"settings": {"label": {"child": 1}}, "items": [{"name": "A"}]})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        model = editor.schema_model
        nodes = model.field_nodes
        self.assertIs(nodes["settings.label"].parent, nodes["settings"])
        self.assertIs(nodes["settings.label.child"].parent, nodes["settings.label"])
        self.assertIs(nodes["items.0.name"].parent, nodes["items.0"])
        self.assertIs(nodes["items.0"].parent, nodes["items"])
        self.assertFalse(nodes["items.0"].has_schema_properties)

        settings = nodes["settings"]
        label_property = next(child for child in settings.children if child.key == "label" and not model.is_field_node(child))
        label_key = next(child for child in settings.children if child.key == "label" and model.is_field_node(child))
        self.assertIs(label_key, nodes["settings.label"])
        self.assertTrue(model.setData(model.index_for_node(label_property, 1), "Настройки"))
        self.assertEqual(editor.schema_data["fields"]["settings"]["label"], "Настройки")
        self.assertIn("settings.label.child", editor.schema_data["fields"])

        editor.schema_view.collapseAll()
        editor.go_to_schema("items.0.name")
        self.assertTrue(editor.schema_view.isExpanded(model.index_for_node(nodes["items"])))
        self.assertTrue(editor.schema_view.isExpanded(model.index_for_node(nodes["items.0"])))
        self.assertEqual(editor.schema_view.currentIndex().internalPointer().schema_path, "items.0.name")
        editor.save()
        fields = context.get("project__schema")["fields"]
        self.assertEqual(fields["settings"]["label"], "Настройки")
        self.assertIn("items.0.name", fields)
        self.assertNotIn("items.0", fields)

    def test_parent_names_are_bold_and_update_when_children_change(self) -> None:
        context = make_context()
        context.set("project", {"group": {}, "leaf": "value"})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        group, leaf = editor.model.root.children
        group_index = editor.model.index_for_node(group)
        leaf_index = editor.model.index_for_node(leaf)
        self.assertIsNone(editor.model.data(group_index, Qt.FontRole))
        self.assertIsNone(editor.model.data(leaf_index, Qt.FontRole))

        self.assertTrue(editor.model.insert_child(group, "child", 1))
        self.assertTrue(editor.model.data(group_index, Qt.FontRole).bold())
        editor.create_default_schema()
        field_index = editor.schema_index_for_path("group.child")
        self.assertTrue(editor.schema_model.data(field_index, Qt.FontRole).bold())
        field = field_index.internalPointer()
        label = next(child for child in field.children if child.key == "label")
        self.assertIsNone(editor.schema_model.data(editor.schema_model.index_for_node(label), Qt.FontRole))

        self.assertTrue(editor.model.remove_node(group.children[0]))
        self.assertIsNone(editor.model.data(group_index, Qt.FontRole))

    def test_font_update_does_not_rebuild_schema_twice(self) -> None:
        context = make_context()
        context.set("project", {"group": {}})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        group = editor.model.root.children[0]
        with patch.object(editor, "refresh_schema_view", wraps=editor.refresh_schema_view) as refresh:
            editor.model.insert_child(group, "child", 1)
            self.assertEqual(refresh.call_count, 1)
            editor.model.remove_node(group.children[0])
            self.assertEqual(refresh.call_count, 2)

    def test_schema_navigation_disabled_without_matching_schema_row(self) -> None:
        context = make_context()
        context.set("project", {"items": ["value"]})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        menu = QMenu(editor)
        editor.add_schema_navigation_action(menu, "items")
        self.assertFalse(menu.actions()[-1].isEnabled())

        editor.create_default_schema()
        menu = QMenu(editor)
        editor.add_schema_navigation_action(menu, "items.0")
        self.assertFalse(menu.actions()[-1].isEnabled())
        array_element = editor.schema_model.field_nodes["items.0"]
        self.assertIs(editor.schema_field_for_node(array_element), array_element)
        menu = QMenu(editor.schema_view)
        editor.add_variable_navigation_action(menu, "items.0")
        self.assertTrue(menu.actions()[-1].isEnabled())
        menu.actions()[-1].trigger()
        self.assertEqual(editor.view.currentIndex().internalPointer().path, "items.0")

    def test_export_without_schema_does_not_leave_stale_schema(self) -> None:
        context = make_context()
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        with tempfile.TemporaryDirectory() as directory:
            schema_path = Path(directory) / "project.sxema"
            schema_path.write_text("{}", encoding="utf-8")
            with patch("pysm_lib.gui.json_editor.window.QFileDialog.getExistingDirectory", return_value=directory), patch.object(QMessageBox, "critical") as error:
                editor.export_variable()
            error.assert_called_once()
            self.assertFalse((Path(directory) / "project.var").exists())
            self.assertEqual(schema_path.read_text(encoding="utf-8"), "{}")

    def test_export_restores_existing_files_if_second_write_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            variable = Path(directory) / "project.var"
            schema = Path(directory) / "project.sxema"
            variable.write_text("old variable", encoding="utf-8")
            schema.write_text("old schema", encoding="utf-8")
            replace = Path.replace

            def fail_second(source, target):
                if source.name == "new-1":
                    raise OSError("simulated failure")
                return replace(source, target)

            with patch.object(Path, "replace", fail_second):
                with self.assertRaisesRegex(OSError, "simulated failure"):
                    JsonEditor.write_export_files({variable: "new variable", schema: "new schema"})
            self.assertEqual(variable.read_text(encoding="utf-8"), "old variable")
            self.assertEqual(schema.read_text(encoding="utf-8"), "old schema")

    def test_description_link_copies_full_variable_path(self) -> None:
        editor = create_json_editor("project.settings", context=make_context())
        node = next(n for n in editor.model.root.children if n.key == "quality")
        index = editor.model.index_for_node(node)
        editor.update_description_panel(index, index)
        clipboard = QApplication.clipboard()
        previous = clipboard.text()
        try:
            editor.description_label.linkActivated.emit("copy-path")
            self.assertEqual(clipboard.text(), "{project.settings.quality}")
        finally:
            clipboard.setText(previous)

    def test_create_editor_saves_through_supplied_context(self) -> None:
        context = make_context()
        editor = create_json_editor("project", context=context, title="Test")
        results = []
        editor.finished.connect(results.append)

        name_node = next(child for child in editor.model.root.children if child.key == "name")
        name_node.value = "Updated"
        editor.save()

        self.assertEqual(context.get("project")["name"], "Updated")
        self.assertEqual(results[0].status, JsonEditorStatus.SAVED)
        self.assertTrue(results[0].changed)
        results[0].value["name"] = "Caller mutation"
        self.assertEqual(context.get("project")["name"], "Updated")

    def test_create_editor_saves_dotted_json_value(self) -> None:
        context = make_context()
        editor = create_json_editor("project.settings", context=context)

        quality_node = next(
            child for child in editor.model.root.children if child.key == "quality"
        )
        quality_node.value = 95
        editor.save()

        self.assertEqual(context.get_structured("project.settings.quality"), 95)
        self.assertEqual(editor.result.status, JsonEditorStatus.SAVED)

    def test_read_only_json_value_is_rejected(self) -> None:
        context = make_context()
        context._raw_context_data_cache["project"]["read_only"] = True

        with self.assertRaisesRegex(ValueError, "защищена от записи"):
            create_json_editor("project", context=context)

    def test_missing_variable_created_only_on_save_even_when_empty(self) -> None:
        context = make_context()
        editor = create_json_editor("new_variable", context=context)
        self.assertEqual(editor.current_data(), {})
        self.assertFalse(context.exists("new_variable"))
        editor.cancel()
        self.assertFalse(context.exists("new_variable"))
        editor = create_json_editor("new_variable", context=context)
        editor.save()
        self.assertEqual(context.get("new_variable"), {})
        self.assertEqual(context.get_variable("new_variable")["type"], "json")
        self.assertEqual(editor.result.status, JsonEditorStatus.SAVED)

    def test_missing_variable_and_schema_are_saved_together(self) -> None:
        context = make_context()
        editor = create_json_editor("new_variable", context=context)
        editor.model.insert_child(editor.model.root, "name", "Album")
        editor.create_default_schema()
        self.assertFalse(context.exists("new_variable"))
        self.assertFalse(context.exists("new_variable__schema"))
        editor.save()
        self.assertEqual(context.get("new_variable"), {"name": "Album"})
        self.assertIn("name", context.get("new_variable__schema")["fields"])

    def test_missing_nested_path_creation_and_invalid_paths(self) -> None:
        context = make_context()
        editor = create_json_editor("project.settings.new", context=context)
        editor.save()
        self.assertEqual(context.get_structured("project.settings.new"), {})
        editor = create_json_editor("new_base.child", context=context)
        editor.save()
        self.assertEqual(context.get_structured("new_base.child"), {})
        with self.assertRaises(ValueError):
            create_json_editor("project.name.child", context=context)
        context.set("items", {"values": []})
        with self.assertRaises(ValueError):
            create_json_editor("items.values.0", context=context)
        context.get_variable("project")["read_only"] = True
        with self.assertRaisesRegex(ValueError, "защищена от записи"):
            create_json_editor("project.missing", context=context)

    def test_blocking_api_uses_local_event_loop_and_returns_cancel(self) -> None:
        context = make_context()

        def cancel_open_editor() -> None:
            editor = next(
                widget
                for widget in QApplication.topLevelWidgets()
                if isinstance(widget, JsonEditor) and widget.isVisible()
            )
            editor.cancel()

        QTimer.singleShot(0, cancel_open_editor)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            result = edit_json_variable("project", context=context, apply_theme=False)

        self.assertEqual(result.status, JsonEditorStatus.CANCELLED)
        self.assertFalse(result.saved)
        self.assertEqual(context.get("project")["name"], "Album")

    def test_discard_confirmation_has_russian_buttons(self) -> None:
        editor = create_json_editor("project", context=make_context())
        editor.model.insert_child(editor.model.root, "new", "value")
        labels = []

        def choose_no():
            dialog = QApplication.activeModalWidget()
            labels.extend([dialog.button(QMessageBox.Yes).text(), dialog.button(QMessageBox.No).text()])
            dialog.button(QMessageBox.No).click()

        QTimer.singleShot(0, choose_no)
        self.assertFalse(editor.confirm_discard())
        self.assertEqual(labels, ["Да", "Нет"])

    def test_schema_creation_and_cancel_do_not_write_context(self) -> None:
        context = make_context()
        context.remove("project__schema")
        before = copy.deepcopy(context._raw_context_data_cache)
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        self.assertEqual(editor.tabs.count(), 2)
        self.assertEqual(context._raw_context_data_cache, before)
        with patch.object(QMessageBox, "exec", return_value=QMessageBox.Yes):
            editor.cancel()
        self.assertEqual(context._raw_context_data_cache, before)

    def test_schema_creation_and_deletion_are_saved_only_on_save(self) -> None:
        context = make_context()
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        editor.save()
        self.assertTrue(context.exists("project__schema"))
        editor = create_json_editor("project", context=context)
        with patch.object(QMessageBox, "exec", return_value=QMessageBox.Yes):
            editor.toggle_schema()
            self.assertTrue(context.exists("project__schema"))
            editor.cancel()
        self.assertTrue(context.exists("project__schema"))
        editor = create_json_editor("project", context=context)
        with patch.object(QMessageBox, "exec", return_value=QMessageBox.Yes):
            editor.toggle_schema()
        editor.save()
        self.assertFalse(context.exists("project__schema"))

    def test_schema_tracks_rename_delete_and_array_reindex(self) -> None:
        context = make_context()
        context.set("project", {"group": {"name": "A"}, "items": [{"x": 1}, {"x": 2}]})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        editor.schema_data["fields"]["items.1.x"]["description"] = "second"
        group, items = editor.model.root.children
        editor.model.rename_key(group, "renamed")
        self.assertIn("renamed.name", editor.schema_data["fields"])
        self.assertNotIn("group.name", editor.schema_data["fields"])
        editor.model.remove_node(items.children[0])
        self.assertEqual(editor.schema_data["fields"]["items.0.x"]["description"], "second")
        self.assertNotIn("items.1.x", editor.schema_data["fields"])
        editor.model.insert_child(group, "new", "value")
        self.assertIn("renamed.new", editor.schema_data["fields"])
        editor.save()
        self.assertIn("renamed.new", context.get("project__schema")["fields"])

    def test_schema_property_edit_saves_without_variable_changes(self) -> None:
        context = make_context()
        editor = create_json_editor("project", context=context)
        field = next(n for n in editor.schema_model.root.children if n.key == "name")
        label = next(n for n in field.children if n.key == "label")
        self.assertFalse(editor.schema_model.flags(editor.schema_model.index_for_node(field, 1)) & Qt.ItemIsEditable)
        editor.schema_model.setData(editor.schema_model.index_for_node(label, 1), "Новое имя")
        editor.save()
        self.assertEqual(context.get("project__schema")["fields"]["name"]["label"], "Новое имя")
        self.assertEqual(editor.result.status, JsonEditorStatus.SAVED)

    def test_required_schema_properties_are_added_and_cannot_be_removed(self) -> None:
        context = make_context()
        editor = create_json_editor("project", context=context)
        field = next(n for n in editor.schema_model.root.children if n.key == "name")
        self.assertTrue({"label", "description", "widget", "icon"} <= set(field.value))
        for name in ("label", "description", "widget", "icon"):
            node = next(child for child in field.children if child.key == name)
            self.assertFalse(editor.schema_model.remove_node(node))
        editor.save()
        self.assertIn("description", context.get("project__schema")["fields"]["name"])

    def test_defaults_use_value_type_and_reset_in_editor(self) -> None:
        context = make_context()
        context.set("project", {"count": 0, "active": False, "text": "initial", "empty": None})
        context.remove("project__schema")
        editor = create_json_editor("project", context=context)
        editor.create_default_schema()
        for node in editor.model.root.children:
            field = next(n for n in editor.schema_model.root.children if n.key == node.path)
            default = editor.default_schema_property_value(field, "default")
            self.assertEqual(default, node.value)
            editor.schema_model.insert_child(field, "default", default)
        original = {node.key: node.value for node in editor.model.root.children}
        for node in editor.model.root.children:
            if node.value is not None:
                node.value = {"count": 5, "active": True, "text": "changed"}[node.key]
            index = editor.model.index_for_node(node, 1)
            delegate = editor.view.itemDelegateForColumn(1)
            parent = QWidget()
            widget = delegate.createEditor(parent, QStyleOptionViewItem(), index)
            delegate.setEditorData(widget, index)
            self.assertTrue(hasattr(widget, "value_editor"))
            def commit_reset(active_editor):
                delegate.setModelData(active_editor, editor.model, index)
            delegate.commitData.connect(commit_reset)
            widget.findChild(QPushButton).click()
            delegate.commitData.disconnect(commit_reset)
            self.assertEqual(node.value, original[node.key])
        editor.save()
        fields = context.get("project__schema")["fields"]
        self.assertIs(fields["active"]["default"], False)
        self.assertEqual(fields["count"]["default"], 0)
        self.assertIsNone(fields["empty"]["default"])


if __name__ == "__main__":
    unittest.main()
