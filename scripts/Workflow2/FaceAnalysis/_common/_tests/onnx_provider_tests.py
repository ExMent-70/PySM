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

    def test_auto_uses_cuda_when_tensorrt_is_not_activated(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(
            onnx_manager.ort, "get_available_providers",
            return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
        ):
            name, _, _ = onnx_manager.get_best_provider({})
        self.assertEqual(name, "CUDAExecutionProvider")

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
