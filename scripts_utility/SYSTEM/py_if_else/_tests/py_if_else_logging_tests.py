"""Тесты подробного и сокращённого логирования py_if_else."""

import importlib.util
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "run_py_if_else.py"
SPEC = importlib.util.spec_from_file_location("run_py_if_else", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"Не удалось загрузить тестируемый модуль: {SCRIPT_PATH}")

module = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = module
SPEC.loader.exec_module(module)


class CompactLoggingTests(unittest.TestCase):
    def test_comparison_report_is_one_line_and_html_safe(self) -> None:
        result = module.ConditionResult(is_true=True)

        with (
            patch.object(module, "icon_ok", "<PYSM_OK>"),
            self.assertLogs(module.logger, level="INFO") as captured,
        ):
            module.log_compact_condition(
                variable_name="workflow.<choice>",
                actual_value="yes",
                operator=module.OP_EQ,
                comparison_value="yes",
                result=result,
            )

        self.assertEqual(len(captured.output), 2)
        self.assertIn("ПРОВЕРКА УСЛОВИЯ", captured.output[0])
        output = captured.output[1]
        self.assertIn("<PYSM_OK> Условие:", output)
        self.assertIn("workflow.&lt;choice&gt;", output)
        self.assertIn("[<i>yes</i>] <b>равно</b> [<i>yes</i>]", output)
        self.assertNotIn("TRUE", output)
        self.assertNotIn("THEN", output)
        self.assertNotIn("instance_id", output)

    def test_exists_report_does_not_add_empty_comparison_value(self) -> None:
        result = module.ConditionResult(is_true=False)

        with (
            patch.object(module, "icon_error", "<PYSM_ERROR>"),
            self.assertLogs(module.logger, level="INFO") as captured,
        ):
            module.log_compact_condition(
                variable_name="workflow.choice",
                actual_value=None,
                operator=module.OP_EXISTS,
                comparison_value="",
                result=result,
            )

        self.assertEqual(len(captured.output), 2)
        self.assertIn("ПРОВЕРКА УСЛОВИЯ", captured.output[0])
        self.assertIn(
            "<PYSM_ERROR> Условие: <b>workflow.choice</b> <b>существует</b>",
            captured.output[1],
        )
        self.assertNotIn("[]", captured.output[1])

    def test_main_compact_mode_suppresses_routing_and_cleanup_messages(self) -> None:
        config = Namespace(
            if_variable_name="workflow.choice",
            if_operator=module.OP_EQ,
            if_comparison_value="yes",
            if_value_type=module.VALUE_TYPE_AUTO,
            instance_id_then="then-id",
            instance_id_else="else-id",
            clear_variable=True,
            log_format=module.LOG_FORMAT_COMPACT,
        )
        routed_targets = []
        removed_names = []

        class FakeContext:
            @staticmethod
            def get(_key, default=None):
                return default

            @staticmethod
            def get_structured(_key):
                return "yes"

            @staticmethod
            def set_next_script(target_id):
                routed_targets.append(target_id)

        with (
            patch.object(module, "get_config", return_value=config),
            patch.object(module, "pysm_context", FakeContext()),
            patch.object(module, "context_value_exists", return_value=True),
            patch.object(
                module,
                "remove_context_value",
                side_effect=lambda _context, name: removed_names.append(name),
            ),
            patch.object(module, "icon_ok", "<PYSM_OK>"),
            self.assertLogs(module.logger, level="INFO") as captured,
            self.assertRaises(SystemExit) as exit_context,
        ):
            module.main()

        self.assertEqual(exit_context.exception.code, 0)
        self.assertEqual(routed_targets, ["then-id"])
        self.assertEqual(removed_names, ["workflow.choice"])
        self.assertEqual(len(captured.output), 2)
        output = "\n".join(captured.output)
        self.assertIn("ПРОВЕРКА УСЛОВИЯ", captured.output[0])
        self.assertIn("<PYSM_OK> Условие:", captured.output[1])
        self.assertNotIn("Порядок выполнения", output)
        self.assertNotIn("Очистка переменной", output)


class FullLoggingTests(unittest.TestCase):
    def test_full_report_keeps_detailed_condition_fields(self) -> None:
        result = module.ConditionResult(is_true=True)

        with self.assertLogs(module.logger, level="INFO") as captured:
            module.log_condition_report(
                variable_name="workflow.choice",
                actual_value="yes",
                variable_exists=True,
                operator=module.OP_EQ,
                comparison_value="yes",
                value_type=module.VALUE_TYPE_AUTO,
                result=result,
                target_id="then-id",
            )

        output = "\n".join(captured.output)
        self.assertIn("Переменная:", output)
        self.assertIn("Результат условия: <b>TRUE</b>", output)
        self.assertIn("Выбранная ветка: <b>THEN</b>", output)
        self.assertIn("Целевой instance_id: <i>then-id</i>", output)


class ConfigurationTests(unittest.TestCase):
    def test_default_log_format_is_full(self) -> None:
        argv = [
            str(SCRIPT_PATH),
            "--if-variable-name",
            "workflow.choice",
            "--if-operator",
            module.OP_EQ,
            "--if-comparison-value",
            "yes",
            "--instance-id-then",
            "then-id",
        ]

        with patch.object(sys, "argv", argv):
            config = module.get_config()

        self.assertEqual(config.instance_id_then, "then-id")
        self.assertIsNone(config.instance_id_else)
        self.assertEqual(config.log_format, module.LOG_FORMAT_FULL)


if __name__ == "__main__":
    unittest.main()
