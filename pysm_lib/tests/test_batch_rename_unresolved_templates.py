"""Ensure an unresolved context variable cannot become a file name."""

import importlib.util
from argparse import Namespace
from pathlib import Path
import unittest
from unittest.mock import patch


SCRIPT = (Path(__file__).resolve().parents[2] / "scripts_utility" / "SYSTEM"
          / "batch_rename" / "run_batch_rename.py")
spec = importlib.util.spec_from_file_location("run_batch_rename_test", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class UnresolvedTemplateTests(unittest.TestCase):
    def test_unresolved_name_parameters_stop_before_file_operation(self):
        for name in ("br_template", "br_prefix", "br_suffix"):
            config = Namespace(
                br_source_dir="C:/unused", br_recursive=False, br_mode="rename",
                br_template="%prefix%%index%%ext%", br_prefix="", br_suffix="",
            )
            setattr(config, name, "{sys_session.{missing}.prefix}")
            with self.subTest(name=name), patch.object(module, "get_config", return_value=config), \
                 patch.object(module.pysm_operations, "perform_batch_rename_operation") as operation, \
                 patch.object(module.tqdm, "write"):
                with self.assertRaises(SystemExit) as result:
                    module.main()
                self.assertEqual(result.exception.code, 1)
                operation.assert_not_called()
