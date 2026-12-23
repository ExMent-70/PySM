import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _common import onnx_manager


class ProviderSelectionTests(unittest.TestCase):
    def test_cpu_session_receives_matching_provider_options(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            with patch.object(onnx_manager.ort, "get_available_providers", return_value=["CPUExecutionProvider"]), \
                 patch.object(onnx_manager.ort, "InferenceSession") as factory:
                factory.return_value.get_providers.return_value = ["CPUExecutionProvider"]
                manager = onnx_manager.ONNXModelManager({"provider_name": "CPUExecutionProvider"})
                self.assertIs(manager.get_session(model), factory.return_value)
                self.assertEqual(factory.call_args.kwargs["provider_options"], [{}])

    def test_auto_attempts_tensorrt_without_installer_marker(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True), patch.object(
            onnx_manager.ort, "get_available_providers",
            return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        ), self.assertLogs(onnx_manager.logger, level="INFO") as logs:
            name, _, _ = onnx_manager.get_best_provider({"tensorRT_cache_path": directory})
        self.assertEqual(name, "TensorrtExecutionProvider")
        self.assertTrue(any("Доступные провайдеры ONNX Runtime" in line and
                            "TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider" in line
                            for line in logs.output))

    def test_auto_rejects_empty_or_unsupported_provider_list(self):
        for available in ([], ["UnknownExecutionProvider"]):
            with self.subTest(available=available), patch.object(
                onnx_manager.ort, "get_available_providers", return_value=available
            ), self.assertRaisesRegex(RuntimeError, "поддерживаемого провайдера"):
                onnx_manager.get_best_provider({})

    def test_auto_uses_cuda_if_tensorrt_not_listed(self):
        with patch.object(onnx_manager.ort, "get_available_providers",
                          return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]):
            name, _, _ = onnx_manager.get_best_provider({})
        self.assertEqual(name, "CUDAExecutionProvider")

    def test_unwritable_tensorrt_cache_falls_back_only_for_automatic_selection(self):
        available = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        with patch.object(onnx_manager.ort, "get_available_providers", return_value=available), \
             patch.object(Path, "mkdir", side_effect=OSError("access denied")):
            name, options, _ = onnx_manager.get_best_provider({"device_id": 2})
            self.assertEqual((name, options), ("CUDAExecutionProvider", [{"device_id": "2"}]))
            with self.assertRaisesRegex(RuntimeError, "кэш TensorRT"):
                onnx_manager.get_best_provider({"provider_name": "TensorrtExecutionProvider"})

    def test_auto_accepts_successful_tensorrt_session(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            with patch.dict(os.environ, {}, clear=True), patch.object(
                onnx_manager.ort, "get_available_providers",
                return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"]
            ), patch.object(onnx_manager.ort, "InferenceSession") as factory:
                factory.return_value.get_providers.return_value = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
                manager = onnx_manager.ONNXModelManager({"tensorRT_cache_path": directory})
                self.assertIs(manager.get_session(model), factory.return_value)
                self.assertEqual(factory.call_args.kwargs["providers"], ["TensorrtExecutionProvider", "CUDAExecutionProvider"])

    def test_auto_priority_is_independent_of_list_order_and_redirected_output(self):
        available = ["CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider"]
        with tempfile.TemporaryDirectory() as directory, patch.object(
            onnx_manager.ort, "get_available_providers", return_value=available
        ), patch.object(onnx_manager.ort, "InferenceSession") as factory, patch.object(sys, "stdout", io.StringIO()):
            model = Path(directory) / "model.onnx"
            model.touch()
            factory.return_value.get_providers.return_value = ["TensorrtExecutionProvider"]
            manager = onnx_manager.ONNXModelManager({"tensorRT_cache_path": directory})
            self.assertIs(manager.get_session(model), factory.return_value)
            self.assertEqual(factory.call_args.kwargs["providers"][0], "TensorrtExecutionProvider")
            factory.assert_called_once()

    def test_explicit_tensorrt_does_not_silently_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            with patch.object(onnx_manager.ort, "get_available_providers",
                              return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"]), \
                 patch.object(onnx_manager.ort, "InferenceSession") as factory:
                factory.return_value.get_providers.return_value = ["CUDAExecutionProvider"]
                manager = onnx_manager.ONNXModelManager({"provider_name": "TensorrtExecutionProvider",
                                                        "tensorRT_cache_path": directory})
                self.assertIsNone(manager.get_session(model))

    def test_auto_uses_cpu_when_tensorrt_fails_and_cuda_is_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            with patch.object(onnx_manager.ort, "get_available_providers",
                              return_value=["TensorrtExecutionProvider", "CPUExecutionProvider"]), \
                 patch.object(onnx_manager.ort, "InferenceSession") as factory:
                factory.return_value.get_providers.return_value = ["CPUExecutionProvider"]
                manager = onnx_manager.ONNXModelManager({"tensorRT_cache_path": directory})
                self.assertIs(manager.get_session(model), factory.return_value)

    def test_auto_uses_cpu_after_tensorrt_and_cuda_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            with patch.object(onnx_manager.ort, "get_available_providers", return_value=[
                "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"
            ]), patch.object(onnx_manager.ort, "InferenceSession") as factory:
                cpu_session = unittest.mock.MagicMock()
                cpu_session.get_providers.return_value = ["CPUExecutionProvider"]
                factory.side_effect = [RuntimeError("TensorRT failed"), RuntimeError("CUDA failed"), cpu_session]
                manager = onnx_manager.ONNXModelManager({"tensorRT_cache_path": directory})
                self.assertIs(manager.get_session(model), cpu_session)
                self.assertEqual(
                    [call.kwargs["providers"][0] for call in factory.call_args_list],
                    ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
                )

    def test_auto_cuda_can_use_cpu_if_cuda_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            with patch.object(onnx_manager.ort, "get_available_providers", return_value=[
                "CUDAExecutionProvider", "CPUExecutionProvider"
            ]), patch.object(onnx_manager.ort, "InferenceSession") as factory:
                factory.return_value.get_providers.return_value = ["CPUExecutionProvider"]
                manager = onnx_manager.ONNXModelManager({})
                self.assertIs(manager.get_session(model), factory.return_value)

    def test_explicit_missing_tensorrt_raises(self):
        with patch.object(onnx_manager.ort, "get_available_providers", return_value=["CUDAExecutionProvider"]):
            with self.assertRaisesRegex(RuntimeError, "TensorrtExecutionProvider"):
                onnx_manager.get_best_provider({"provider_name": "TensorrtExecutionProvider"})

    def test_explicit_cuda_does_not_accept_cpu_session(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            with patch.object(onnx_manager.ort, "get_available_providers", return_value=["CUDAExecutionProvider"]), patch.object(
                onnx_manager.ort, "InferenceSession"
            ) as factory:
                factory.return_value.get_providers.return_value = ["CPUExecutionProvider"]
                manager = onnx_manager.ONNXModelManager({"provider_name": "CUDAExecutionProvider"})
                self.assertIsNone(manager.get_session(model))

    def test_auto_tensorrt_can_fall_back_to_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            available = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
            with patch.dict(os.environ, {"PYSM_TENSORRT_READY": "1"}), patch.object(
                onnx_manager.ort, "get_available_providers", return_value=available
            ), patch.object(onnx_manager.ort, "InferenceSession") as factory:
                factory.return_value.get_providers.return_value = ["CUDAExecutionProvider"]
                manager = onnx_manager.ONNXModelManager({"tensorRT_cache_path": directory})
                self.assertIs(manager.get_session(model), factory.return_value)
                self.assertEqual(factory.call_args.kwargs["providers"], available)

    def test_auto_tensorrt_cpu_fallback_retries_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            available = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            with patch.dict(os.environ, {"PYSM_TENSORRT_READY": "1"}), patch.object(
                onnx_manager.ort, "get_available_providers", return_value=available
            ), patch.object(onnx_manager.ort, "InferenceSession") as factory:
                first = factory.return_value
                second = unittest.mock.MagicMock()
                first.get_providers.return_value = ["CPUExecutionProvider"]
                second.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                factory.side_effect = [first, second]
                manager = onnx_manager.ONNXModelManager({"tensorRT_cache_path": directory, "device_id": 2})
                self.assertIs(manager.get_session(model), second)
                self.assertEqual(factory.call_args.kwargs["providers"], ["CUDAExecutionProvider"])
                self.assertEqual(factory.call_args.kwargs["provider_options"], [{"device_id": "2"}])

    def test_auto_tensorrt_exception_retries_cuda(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.onnx"
            model.touch()
            available = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
            with patch.dict(os.environ, {"PYSM_TENSORRT_READY": "1"}), patch.object(
                onnx_manager.ort, "get_available_providers", return_value=available
            ), patch.object(onnx_manager.ort, "InferenceSession") as factory:
                session = unittest.mock.MagicMock()
                session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                factory.side_effect = [RuntimeError("TensorRT failed"), session]
                manager = onnx_manager.ONNXModelManager({"tensorRT_cache_path": directory})
                self.assertIs(manager.get_session(model), session)
                self.assertEqual(factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
