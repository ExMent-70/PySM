"""Tests for reporting executed ONNX providers."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _common.provider_profile import InferenceProfiler, log_active_providers


class ProviderProfileTests(unittest.TestCase):
    def test_only_executed_node_providers_are_collected(self):
        profiler = InferenceProfiler()
        path = Path(profiler._temp.name) / "trace.json"
        path.write_text(json.dumps([
            {"cat": "Node", "args": {"provider": "CUDAExecutionProvider"}},
            {"cat": "Node", "args": {"provider": "CPUExecutionProvider"}},
            {"cat": "Session", "args": {"provider": "TensorrtExecutionProvider"}},
        ]), encoding="utf-8")
        session = MagicMock()
        session.end_profiling.return_value = str(path)
        providers = profiler.finish(session)
        self.assertEqual(providers, {"CUDAExecutionProvider", "CPUExecutionProvider"})
        self.assertFalse(path.exists())

    def test_one_and_multiple_providers_are_reported_clearly(self):
        with self.assertLogs("_common.provider_profile", level="INFO") as logs:
            log_active_providers({"TensorrtExecutionProvider"})
            log_active_providers({"CUDAExecutionProvider", "CPUExecutionProvider"})
        self.assertIn("Активный провайдер: <b>TensorrtExecutionProvider</b>", logs.output[0])
        self.assertIn("Активные провайдеры:", logs.output[1])


if __name__ == "__main__":
    unittest.main()
