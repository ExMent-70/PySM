"""Проверка провайдеров CLIP и SigLIP2 без фотосессий и загрузки моделей."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from _common import onnx_manager
from _lib.infrastructure import model_loader
from _lib.infrastructure.provider_profile import FirstInferenceProfiler
from _lib.infrastructure.models.clip.image_encoder import ImageEncoder
from _lib.infrastructure.models.siglip2_onnx import siglip2_onnx_model


class ProviderTests(unittest.TestCase):
    def create_model(self, backend, root, provider):
        path = root / "model.onnx"
        if backend == "clip":
            with patch.object(model_loader.ModelDownloader, "ensure"):
                return model_loader.ModelLoader(path, provider)
        with patch.object(siglip2_onnx_model.Siglip2OnnxDownloader, "ensure_vision_model"):
            return siglip2_onnx_model.Siglip2OnnxModel(root, path.name, provider)

    def test_auto_selects_cuda_and_reports_session_for_both_backends(self):
        for backend in ("clip", "siglip2"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "model.onnx").touch()
                session = MagicMock()
                session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                session.get_inputs.return_value = [SimpleNamespace(name="input")]
                session.get_outputs.return_value = [SimpleNamespace(name="last_hidden_state")]
                with patch.dict(os.environ, {}, clear=True), patch.object(
                    onnx_manager.ort, "get_available_providers",
                    return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]
                ), patch.object(onnx_manager.ort, "InferenceSession", return_value=session) as factory, \
                     self.assertLogs(model_loader.logger, level="DEBUG") as logs:
                    model = self.create_model(backend, root, {})
                self.assertEqual(factory.call_args.kwargs["providers"], ["CUDAExecutionProvider"])
                self.assertEqual(len(logs.output), 1)
                self.assertIn("CUDAExecutionProvider", logs.output[0])
                self.assertIn("первый по приоритету провайдер: <b>CUDAExecutionProvider</b>", logs.output[0])
                self.assertIn("остальные доступны при необходимости: CPUExecutionProvider", logs.output[0])
                model.shutdown()

    def test_tensorrt_fallback_is_visible_for_both_backends(self):
        for backend in ("clip", "siglip2"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "model.onnx").touch()
                session = MagicMock()
                session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                session.get_inputs.return_value = [SimpleNamespace(name="input")]
                session.get_outputs.return_value = [SimpleNamespace(name="last_hidden_state")]
                with patch.dict(os.environ, {}, clear=True), patch.object(
                    onnx_manager.ort, "get_available_providers",
                    return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"]
                ), patch.object(onnx_manager.ort, "InferenceSession", return_value=session), \
                     self.assertLogs(level="INFO") as logs:
                    model = self.create_model(backend, root, {"tensorRT_cache_path": temp})
                self.assertTrue(any("TensorRT не активировался" in line for line in logs.output))
                model.shutdown()

    def test_auto_uses_available_tensorrt_without_marker_for_both_backends(self):
        for backend in ("clip", "siglip2"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "model.onnx").touch()
                session = MagicMock()
                session.get_providers.return_value = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
                session.get_inputs.return_value = [SimpleNamespace(name="input")]
                session.get_outputs.return_value = [SimpleNamespace(name="last_hidden_state")]
                with patch.dict(os.environ, {}, clear=True), patch.object(
                    onnx_manager.ort, "get_available_providers",
                    return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"]
                ), patch.object(onnx_manager.ort, "InferenceSession", return_value=session) as factory:
                    model = self.create_model(backend, root, {"tensorRT_cache_path": temp})
                self.assertEqual(factory.call_args.kwargs["providers"],
                                 ["TensorrtExecutionProvider", "CUDAExecutionProvider"])
                model.shutdown()

    def test_tensorrt_priority_and_cuda_fallback_are_distinct(self):
        session = MagicMock()
        session.get_providers.return_value = [
            "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"
        ]
        with self.assertLogs(model_loader.logger, level="DEBUG") as logs:
            model_loader.report_session_providers(session)
        self.assertIn("первый по приоритету провайдер: <b>TensorrtExecutionProvider</b>", logs.output[0])
        self.assertIn("остальные доступны при необходимости: CUDAExecutionProvider, CPUExecutionProvider", logs.output[0])

    def test_cpu_fallback_rejected_when_cuda_requested(self):
        for backend in ("clip", "siglip2"):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "model.onnx").touch()
                session = MagicMock()
                session.get_providers.return_value = ["CPUExecutionProvider"]
                with patch.object(onnx_manager.ort, "get_available_providers", return_value=["CUDAExecutionProvider"]), \
                     patch.object(onnx_manager.ort, "InferenceSession", return_value=session), \
                     self.assertRaisesRegex(RuntimeError, "Не удалось создать ONNX-сессию"):
                    self.create_model(backend, root, {"provider_name": "CUDAExecutionProvider"})

    def test_explicit_cpu_is_reported(self):
        session = MagicMock()
        session.get_providers.return_value = ["CPUExecutionProvider"]
        with self.assertLogs(model_loader.logger, level="DEBUG") as logs:
            model_loader.report_session_providers(session)
        self.assertIn("CPUExecutionProvider", logs.output[0])

    def test_first_inference_reports_executed_providers_once(self):
        profiler = FirstInferenceProfiler()
        path = Path(profiler._temp.name) / "profile.json"
        path.write_text(json.dumps([
            {"cat": "Node", "args": {"provider": "CUDAExecutionProvider"}},
            {"cat": "Node", "args": {"provider": "CPUExecutionProvider"}},
            {"cat": "Session", "args": {"provider": "TensorrtExecutionProvider"}},
        ]), encoding="utf-8")
        session = MagicMock()
        session.end_profiling.return_value = str(path)
        with self.assertLogs("_lib.infrastructure.provider_profile", level="INFO") as logs:
            profiler.finish(session)
            profiler.finish(session)
        self.assertEqual(session.end_profiling.call_count, 1)
        self.assertIn("CUDAExecutionProvider", logs.output[0])
        self.assertIn("CPUExecutionProvider", logs.output[0])
        self.assertIn("Активные провайдеры", logs.output[0])
        self.assertNotIn("TensorrtExecutionProvider", logs.output[0])

    def test_clip_finishes_profile_after_inference(self):
        loader = MagicMock()
        loader.inputs = {"pixel": "image", "ids": "ids", "mask": "mask"}
        loader.outputs = {"image": "embedding"}
        loader.session.run.return_value = [np.ones((1, 2), dtype=np.float32)]
        encoder = ImageEncoder(loader, input_size=(4, 4))
        encoder.encode([np.zeros((4, 4, 3), dtype=np.uint8)])
        loader.profiler.finish.assert_called_once_with(loader.session)

    def test_siglip_finishes_profile_after_inference(self):
        model = siglip2_onnx_model.Siglip2OnnxModel.__new__(siglip2_onnx_model.Siglip2OnnxModel)
        model.input_size = (4, 4)
        model.input_name = "image"
        model.output_name = "embedding"
        model.spatial_strategy = "flatten"
        model.session = MagicMock()
        model.session.run.return_value = [np.ones((1, 2), dtype=np.float32)]
        model.profiler = MagicMock()
        model._closed = True
        with patch.object(siglip2_onnx_model, "suppress_output"):
            model.encode_images([np.zeros((4, 4, 3), dtype=np.uint8)])
        model.profiler.finish.assert_called_once_with(model.session)


if __name__ == "__main__":
    unittest.main()
