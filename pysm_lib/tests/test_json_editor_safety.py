"""Isolated regression scenarios for v1 schemas, editor drafts and storage failures."""

import json
import os
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QStyleOptionViewItem, QWidget
from PySide6.QtCore import QCoreApplication, QEvent
from pysm_lib.context_shared_memory import SharedMemoryContextStore, make_context_shm_name
from pysm_lib.context_store import FileContextStore
from pysm_lib.gui.json_editor import dialogs
from pysm_lib.gui.json_editor.conflicts import Changed, same
from pysm_lib.gui.json_editor.editor_session import save_draft
from pysm_lib.gui.json_editor.schema_validation import State, inspect_schema
from pysm_lib.pysm_json_editor import create_json_editor, load_schema
from pysm_lib.tests.test_json_editor import make_context


class EditorSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.c = make_context()

    def open(self, name="project"):
        editor = create_json_editor(name, context=self.c)
        editor.force_close = True
        self.addCleanup(QCoreApplication.sendPostedEvents, editor, QEvent.DeferredDelete)
        self.addCleanup(editor.deleteLater)
        self.addCleanup(editor.close)
        return editor

    def test_number_roundtrip_and_reset(self):
        values = [1500000000, -2500000000, 10**40, 1.23456789, 1e-18, 1.2e90]
        self.c.set("project", values)
        self.c.set("project__schema", {"fields": {"3": {"default": 0.123456789, "decimals": 2}}})
        e = self.open()
        delegate = e.view.itemDelegateForColumn(1)
        parent = QWidget()
        for node in e.model.root.children:
            index = e.model.index_for_node(node, 1)
            widget = delegate.createEditor(parent, QStyleOptionViewItem(), index)
            delegate.setEditorData(widget, index)
            delegate.setModelData(widget, e.model, index)
            if node.key == 3:
                reset = widget, index
        self.assertTrue(same(values, e.current_data()))
        self.assertFalse(e.dirty)
        delegate.reset_to_default(reset[0])
        delegate.setModelData(reset[0], e.model, reset[1])
        self.assertEqual(e.current_data()[3], 0.123456789)

    def test_generated_fields_do_not_become_legacy_aliases(self):
        for data in ({"x": True, "parent": {"x": 42}}, {"parent": {"x": 42}, "x": True}):
            fields = inspect_schema(data, {"fields": {}}).draft["fields"]
            self.assertEqual(fields["x"]["widget"], "bool")
            self.assertEqual(fields["parent.x"]["widget"], "int")
            self.assertEqual(fields["parent.x"]["icon"], "SLIDERS")

    def test_legacy_alias_and_extensions(self):
        self.c.set("project__schema", {"custom": 8, "fields": {
            "quality": {"widget": "custom", "help": "JPEG", "extension": [1, True]},
            "obsolete": {"x": None}}})
        e = self.open()
        self.assertFalse(e.has_changes())
        e.save()
        schema = self.c.get("project__schema")
        self.assertNotIn("version", schema)
        self.assertEqual(schema["custom"], 8)
        self.assertEqual(schema["fields"]["obsolete"], {"x": None})
        field = schema["fields"]["settings.quality"]
        self.assertEqual((field["widget"], field["help"], field["extension"]), ("custom", "JPEG", [1, True]))

    def test_unsupported_and_ambiguous_paths(self):
        data = {"root": {"x": 1}, "a.b": 2, "a": {"b": 3}}
        self.c.set("project", data)
        original = deepcopy(self.c.get("project__schema"))
        e = self.open()
        self.assertTrue(e.keep_original_schema)
        root, literal, nested = e.model.root.children
        self.assertEqual(root.children[0].path, "root.x")
        self.assertNotEqual(literal.parts, nested.children[0].parts)
        e.view.setCurrentIndex(e.model.index_for_node(literal))
        self.assertEqual(e.description_path, "")
        e.model.setData(e.model.index_for_node(literal, 1), 7)
        e.save()
        self.assertEqual(self.c.get("project")["a.b"], 7)
        self.assertEqual(self.c.get("project__schema"), original)
        self.assertIs(inspect_schema({}, {"version": 3}).state, State.UNSUPPORTED)

    def test_wrong_type_repair_and_cancel(self):
        self.c.set("project__schema", json.dumps({"fields": {}, "custom": 5}), var_type="string")
        before = deepcopy(self.c.get_variable("project__schema"))
        with patch.object(dialogs, "diagnose", return_value="Исправить автоматически"):
            e = self.open()
            e.check_schema()
            self.assertTrue(e.has_changes())
            self.assertEqual(self.c.get_variable("project__schema"), before)
            e.close()
            e = self.open()
            e.check_schema()
            e.save()
        self.assertEqual(load_schema("project", self.c)["custom"], 5)
        self.assertIsNotNone(self.open().schema_model)

    def test_array_properties_follow_nodes(self):
        self.c.set("project", [0, 1, {"items": [False, True]}])
        self.c.remove("project__schema")
        e = self.open()
        e.create_default_schema()
        root = e.model.root
        e.array_properties(root.children, False)
        e.array_properties(root.children[2].children[0].children, False)
        fields = e.schema_data["fields"]
        fields["1"]["default"] = 3
        fields["2.items.1"]["default"] = False
        e.model.remove_node(root.children[0])
        self.assertEqual(fields["0"]["default"], 3)
        self.assertIs(fields["1.items.1"]["default"], False)
        with patch.object(dialogs, "confirm", return_value=True):
            e.array_properties(root.children, True)
        self.assertNotIn("1", fields)
        self.assertIn("1.items.1", fields)

    def test_view_state_and_modified_indicators(self):
        e = self.open()
        e.schema_view.collapseAll()
        node = e.model.root.children[0]
        child = node.children[0]
        idx = e.model.index_for_node(child, 1)
        e.model.setData(idx, 88)
        self.assertTrue(e.windowTitle().endswith("*"))
        self.assertFalse(e.schema_view.isExpanded(e.schema_index_for_path("settings")))
        e.model.setData(idx, 90)
        self.assertFalse(e.windowTitle().endswith("*"))
        e.model.rename_key(node, "other")
        self.assertFalse(e.schema_view.isExpanded(e.schema_index_for_path("other")))

    def test_disjoint_concurrent_changes(self):
        first, second = self.open(), self.open()
        first.model.root.children[1].value = "other"
        second.model.root.children[0].children[0].value = 88
        first.save()
        second.save()
        self.assertEqual(self.c.get("project")["name"], "other")
        self.assertEqual(self.c.get("project")["settings"]["quality"], 88)

    def test_choice_rechecked_after_another_change(self):
        e = self.open()
        data = e.current_data()
        data["name"] = "local"
        self.c.set_structured("project.name", "external")
        with self.assertRaises(Changed) as caught:
            save_draft(e, data)
        choice = {("project", "name"): False}
        self.c.set_structured("project.name", "external 2")
        with self.assertRaises(Changed) as again:
            save_draft(e, data, (caught.exception.snapshot, choice))
        save_draft(e, data, (again.exception.snapshot, choice))
        self.assertEqual(self.c.get("project")["name"], "local")

    def test_mixed_types_are_real_changes(self):
        self.assertFalse(same({"v": [True]}, {"v": [1]}))
        self.assertFalse(same({"v": [1]}, {"v": [1.0]}))
        self.assertIs(inspect_schema({}, {"fields": {"k": 2}}).state, State.INVALID)

    def test_console_copy_preserves_json_strings_and_indentation(self):
        from PySide6.QtGui import QTextDocument
        from pysm_lib.gui.gui_utils import _resolve_placeholders_in_text
        from pysm_lib.pysm_json_editor import JsonEditorResult, JsonEditorStatus
        from scripts_utility.GUI.gui_json_editor.run_gui_json_editor import _format_result

        value = {"group": {"label": '<i>текст</i> & "abc" {theme.script_stdout}\u00a0\u2028\u2029'}}
        result = JsonEditorResult(JsonEditorStatus.SAVED, "project", value, True)
        html = _format_result("project", result).replace("\n", "<br>")
        document = QTextDocument()
        document.setHtml(_resolve_placeholders_in_text(html, {}))
        plain = document.toPlainText().strip()
        body = plain[plain.index("{"):]
        self.assertIn('\n        "label"', body)
        self.assertEqual(json.loads(body), value)

    def test_structural_conflict_keeps_array_and_metadata_together(self):
        self.c.set("project", [1, 2])
        self.c.set("project__schema", {"fields": {"1": {"label": "Second"}}})
        e = self.open()
        e.model.remove_node(e.model.root.children[0])
        self.c.set("project", [1, 5])
        with self.assertRaises(Changed) as caught:
            save_draft(e, e.current_data())
        self.assertEqual([row.path for row in caught.exception.rows], [()])
        save_draft(e, e.current_data(), (caught.exception.snapshot, {(): True}))
        self.assertEqual(self.c.get("project"), [1, 5])
        self.assertIn("1", self.c.get("project__schema")["fields"])

    def test_locked_schema_does_not_prevent_editing_values(self):
        self.c.get_variable("project__schema")["read_only"] = True
        original = deepcopy(self.c.get_variable("project__schema"))
        e = self.open()
        e.model.root.children[1].value = "new"
        e.save()
        self.assertEqual(self.c.get("project")["name"], "new")
        self.assertEqual(self.c.get_variable("project__schema"), original)

    def test_new_write_protection_discards_staged_changes(self):
        e = self.open()
        e.model.root.children[1].value = "changed"
        self.c.get_variable("project__schema")["read_only"] = True
        before = deepcopy(self.c._raw_context_data_cache)
        with patch.object(dialogs, "confirm", return_value=False):
            e.save()
        self.assertIsNone(e.result)
        self.assertEqual(self.c._raw_context_data_cache, before)
        self.assertEqual(e.current_data()["name"], "changed")

    def test_file_failure_and_retry(self):
        with tempfile.TemporaryDirectory() as folder:
            store = FileContextStore(Path(folder) / "test.json")
            before = deepcopy(self.c._raw_context_data_cache)
            store.save(before)
            self.c._context_store = store
            e = self.open()
            e.model.root.children[1].value = "local"
            with patch.object(dialogs, "confirm", return_value=False), patch.object(
                store, "save", side_effect=OSError("disk full")
            ), patch.object(self.c, "_send_ipc_update") as send:
                e.save()
                send.assert_not_called()
            self.assertIsNone(e.result)
            self.assertEqual(self.c._raw_context_data_cache, before)
            self.assertEqual(store.load(), before)
            store.path.write_text("{", encoding="utf-8")
            with self.assertRaises(ValueError):
                save_draft(e, e.current_data())
            self.assertEqual(store.path.read_text(), "{")
            before["extra"] = {"value": 1, "type": "int"}
            store.save(before)
            e.save()
            self.assertTrue(e.saved)
            self.assertEqual(store.load()["extra"]["value"], 1)

    def test_shared_memory_one_publication_and_overflow(self):
        store = SharedMemoryContextStore.create(make_context_shm_name(), 65536, {})
        try:
            self.c._context_store = store
            self.c._context_store_generation = -1
            baseline = store.generation
            e = self.open("new")
            e.model.insert_child(e.model.root, "text", "hello")
            e.create_default_schema()
            e.save()
            self.assertEqual(store.generation, baseline + 1)
            self.assertEqual(set(store.load()), {"new", "new__schema"})
            e = self.open("new")
            e.model.root.children[0].value = "x" * 70000
            with patch.object(dialogs, "confirm", return_value=False):
                e.save()
            self.assertFalse(e.saved)
            self.assertEqual(store.generation, baseline + 1)
            self.assertEqual(self.c.get("new")["text"], "hello")
        finally:
            store.unlink()
            store.close()
