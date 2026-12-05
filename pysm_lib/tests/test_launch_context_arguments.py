"""Проверяет подстановку контекста до разбора аргументов скрипта."""

import argparse
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pysm_lib.gui.widgets.editor_factory import EditorFactory
from pysm_lib.set_runner_orchestrator import SetRunnerOrchestrator


class LaunchContextArgumentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_launch_uses_fresh_snapshot_and_keeps_original_arguments(self):
        argument = SimpleNamespace(value="{var_size}", enabled=True)
        entry = SimpleNamespace(id="script", instance_id="instance", silent_mode=True,
                                command_line_args={"a_clear_min_claster_size": argument})
        frame = {"queue": [entry], "idx": 0}
        controller = SimpleNamespace(
            _stop_requested=False, app_state_changed=Mock(),
            _determine_next_script=Mock(return_value=frame),
            get_script_info_by_id=lambda _: SimpleNamespace(specific_python_interpreter=None),
            config_manager=SimpleNamespace(python_interpreter="python", additional_env_paths=[],
                                           python_paths=[], environment_variables={}),
            _context_snapshot_cache={}, _context_shm_name=None, _context_backend="file",
            uses_runtime_context=False, context_file_path="context.json", active_runners={},
            _handle_script_start=Mock(), _handle_script_output=Mock(),
            _handle_script_complete=Mock(), _handle_script_error=Mock(),
            progress_updated=Mock(), _handle_script_routing=Mock(),
            _handle_context_update=Mock(), _log_script_start_info_silent=Mock(),
            _resolve_launch_argument=None,
        )
        controller._resolve_launch_argument = lambda value: (
            SetRunnerOrchestrator._resolve_launch_argument(controller, value)
        )
        controller._prepare_context_runtime_store = lambda: setattr(
            controller, "_context_snapshot_cache", {"var_size": {"value": 5}}
        )
        with patch("pysm_lib.set_runner_orchestrator.ScriptRunner") as runner:
            SetRunnerOrchestrator._process_next_script(controller)
        args = runner.call_args.kwargs["custom_command_args_dict"]
        parser = argparse.ArgumentParser()
        parser.add_argument("--a_clear_min_claster_size", type=int)
        parsed = parser.parse_args(["--a_clear_min_claster_size", args["a_clear_min_claster_size"]])
        self.assertEqual(parsed.a_clear_min_claster_size, 5)
        self.assertEqual(argument.value, "{var_size}")

    def test_nested_missing_and_list_values(self):
        obj = SimpleNamespace(_context_snapshot_cache={
            "root": {"value": {"x": 7}}, "key": {"value": "x"},
        })
        obj._resolve_launch_argument = lambda value: SetRunnerOrchestrator._resolve_launch_argument(obj, value)
        self.assertEqual(obj._resolve_launch_argument(["{root.{key}}", "{missing}", 3]), ["7", "{missing}", 3])

    def test_numeric_instance_editor_accepts_template_typing(self):
        for kind in ("int", "float"):
            with self.subTest(kind=kind):
                editor = EditorFactory.create_editor(kind, "", None, {"allow_context_template": True})
                editor.show()
                QTest.keyClicks(editor.line_edit, "{var_size}")
                self.assertEqual(editor.line_edit.text(), "{var_size}")
                editor.close()


if __name__ == "__main__":
    unittest.main()
