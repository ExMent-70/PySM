"""Регрессионные проверки редактора переменных контекста."""

from __future__ import annotations

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QInputDialog, QMessageBox, QPushButton

from pysm_lib.gui.dialogs.collection_passport_dialog import CollectionPassportDialog
from pysm_lib.gui.widgets.parameter_editor_widget import ParamTableColumn
from pysm_lib.models import ContextVariableModel, ScriptSetsCollectionModel
from pysm_lib.pysm_json_editor import JsonEditor, build_default_schema


class _LocaleStub:
    def get(self, key: str, **_kwargs) -> str:
        return key


class CollectionPassportDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def make_dialog(self, variables):
        dialog = CollectionPassportDialog(
            controller=SimpleNamespace(
                current_collection_file_path=None,
                get_known_args_with_details=lambda: {},
            ),
            collection_model=ScriptSetsCollectionModel(
                collection_name="Workflow",
                context_data=variables,
            ),
            locale_manager=_LocaleStub(),
            theme_manager=object(),
            script_entries=[],
            get_script_name_func=lambda _instance_id: None,
        )
        self.addCleanup(dialog.close)
        return dialog

    def test_description_edit_enables_ok_and_updates_dialog_data(self) -> None:
        dialog = self.make_dialog({
            "wf_photo_session": ContextVariableModel(value="SCHOOL", description="Old description")
        })
        self.assertFalse(dialog.ok_button.isEnabled())

        description_item = dialog.context_editor.editor.table.item(
            0,
            ParamTableColumn.CONTEXT_DESCRIPTION,
        )
        description_item.setText("Updated description")

        self.assertTrue(dialog.ok_button.isEnabled())
        dialog.accept()
        self.assertEqual(
            dialog.get_data()["context_data"]["wf_photo_session"].description,
            "Updated description",
        )
        dialog.close()

    def open_json(self, dialog, name, action, *, double_click=False):
        """Открыть настоящий модальный редактор и передать ошибки из цикла Qt в тест."""
        table = dialog.context_editor.editor.table
        row = next(i for i in range(table.rowCount()) if table.item(i, 0).text() == name)
        col = ParamTableColumn.CONTEXT_VALUE
        calls = []
        errors = []

        def edit():
            window = self.app.activeModalWidget()
            calls.append(window)
            try:
                self.assertIsInstance(window, JsonEditor)
                self.assertIs(window.parent(), dialog)
                self.assertEqual(window.windowModality(), Qt.WindowModal)
                action(window)
            except Exception as exc:
                errors.append(exc)
            finally:
                if isinstance(window, JsonEditor) and window.result is None:
                    window.cancel()

        with patch.object(QMessageBox, "exec", return_value=QMessageBox.Yes), \
                patch.object(QMessageBox, "information"), \
                patch("pysm_lib.gui.json_editor.dialogs.confirm", return_value=False):
            QTimer.singleShot(0, edit)
            if double_click:
                QTest.mouseDClick(table.cellWidget(row, col).line_edit, Qt.LeftButton)
            else:
                table.cellWidget(row, col).findChild(QPushButton).click()
        if errors:
            raise errors[0]
        self.assertEqual(len(calls), 1)

    def test_json_save_updates_pair_and_preserves_draft_across_row_changes(self):
        dialog = self.make_dialog({
            "sys_script_run": ContextVariableModel(type="json", value={"size": 10}),
            "other": ContextVariableModel(value="unrelated"),
        })
        dialog.show()
        widget = dialog.context_editor
        table = widget.editor.table
        table.item(1, ParamTableColumn.CONTEXT_DESCRIPTION).setText("Описание")
        widget.search_bar.setText("sys_script")

        def save(window):
            self.assertEqual(window.tabs.count(), 1)
            window.model.setData(window.model.index(0, 1), 12)
            window.create_default_schema()
            window.save()

        self.open_json(dialog, "sys_script_run", save)
        self.assertTrue(table.isRowHidden(0))
        self.assertEqual(table.rowCount(), 3)
        self.assertIn("12", table.cellWidget(1, ParamTableColumn.CONTEXT_VALUE).line_edit.text())
        with patch.object(QInputDialog, "getText", return_value=("extra", True)):
            widget.btn_create_var.click()
        widget.search_bar.clear()
        table.selectRow(0)
        widget.remove_btn.click()
        self.assertEqual(dialog.collection_model.context_data["sys_script_run"].value, {"size": 10})
        self.assertNotIn("sys_script_run__schema", dialog.collection_model.context_data)
        dialog.accept()
        data = dialog.get_data()["context_data"]
        self.assertEqual(data["sys_script_run"].value, {"size": 12})
        self.assertEqual(data["sys_script_run"].description, "Описание")
        self.assertIn("size", data["sys_script_run__schema"].value["fields"])
        self.assertNotIn("extra", data)

    def test_schema_row_edits_owner_and_outer_cancel_discards_deletion(self):
        schema = build_default_schema("settings", {"key": 1})
        dialog = self.make_dialog({
            "settings": ContextVariableModel(type="json", value={"key": 1}),
            "settings__schema": ContextVariableModel(type="json", value=schema, description="Schema"),
        })
        dialog.show()

        def change_label(window):
            self.assertEqual(window.var_name, "settings")
            self.assertIs(window.tabs.currentWidget(), window.schema_view)
            model = window.schema_model
            label = next(n for n in model.field_nodes["key"].children if n.key == "label")
            model.setData(model.index_for_node(label, 1), "Метка")
            window.save()

        self.open_json(dialog, "settings__schema", change_label, double_click=True)
        self.assertTrue(dialog.ok_button.isEnabled())
        updated = dialog.context_editor.get_data()["settings__schema"]
        self.assertEqual(updated.value["fields"]["key"]["label"], "Метка")
        self.assertEqual(updated.description, "Schema")

        def delete(window):
            with patch("pysm_lib.gui.json_editor.dialogs.confirm", return_value=True):
                window.toggle_schema()
            window.save()

        self.open_json(dialog, "settings", delete)
        self.assertNotIn("settings__schema", dialog.context_editor.get_data())
        dialog.reject()
        self.assertIsNone(dialog.get_data())
        self.assertEqual(dialog.collection_model.context_data["settings__schema"].value, schema)

    def test_new_json_cancel_and_save_empty_object(self):
        dialog = self.make_dialog({"new_var": ContextVariableModel(type="json")})
        dialog.show()

        def cancel(window):
            window.create_default_schema()
            window.cancel()

        self.open_json(dialog, "new_var", cancel)
        self.assertFalse(dialog.ok_button.isEnabled())
        self.assertIsNone(dialog.context_editor.get_data()["new_var"].value)
        self.assertNotIn("new_var__schema", dialog.context_editor.get_data())
        self.open_json(dialog, "new_var", lambda window: window.save())
        self.assertTrue(dialog.ok_button.isEnabled())
        self.assertEqual(dialog.context_editor.get_data()["new_var"].value, {})

    def test_json_array_round_trip(self):
        dialog = self.make_dialog({"items": ContextVariableModel(type="json", value=[1, {"a": True}])})
        dialog.show()

        def save(window):
            window.model.setData(window.model.index(0, 1), 3)
            window.save()

        self.open_json(dialog, "items", save)
        dialog.accept()
        item = dialog.get_data()["context_data"]["items"]
        restored = ContextVariableModel.model_validate_json(item.model_dump_json())
        self.assertEqual(restored.value, [3, {"a": True}])

    def test_read_only_json_stays_unchanged(self):
        for value in ({}, [], "text", 0, False, None):
            with self.subTest(value=value):
                locked = ContextVariableModel(type="json", value=value, read_only=True)
                dialog = self.make_dialog({"locked": locked})
                cell = dialog.context_editor.editor.table.cellWidget(0, ParamTableColumn.CONTEXT_VALUE)
                with patch.object(QMessageBox, "warning") as warning, patch.object(
                    cell, "_handle_button_dialogs", return_value=("changed", True)
                ) as text_editor:
                    cell.findChild(QPushButton).click()
                text_editor.assert_not_called()
                self.assertIn("locked", warning.call_args.args[2])
                self.assertFalse(dialog.ok_button.isEnabled())
                self.assertEqual(dialog.context_editor.get_data()["locked"], locked)

    def test_writable_scalar_can_be_replaced_with_an_object(self):
        dialog = self.make_dialog({"value": ContextVariableModel(type="json", value=0)})
        dialog.show()
        cell = dialog.context_editor.editor.table.cellWidget(0, ParamTableColumn.CONTEXT_VALUE)
        with patch.object(cell, "_handle_button_dialogs", return_value=({"size": 1}, True)):
            cell.findChild(QPushButton).click()
        self.open_json(dialog, "value", lambda window: window.cancel())
        self.assertEqual(dialog.context_editor.get_data()["value"].value, {"size": 1})


if __name__ == "__main__":
    unittest.main()
