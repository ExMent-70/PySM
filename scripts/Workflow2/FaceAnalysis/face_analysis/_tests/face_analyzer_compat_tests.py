import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime as ort


FACE_ANALYSIS_DIR = Path(__file__).resolve().parents[1]
FACE_ANALYSIS_ROOT = FACE_ANALYSIS_DIR.parent
for path in (FACE_ANALYSIS_DIR, FACE_ANALYSIS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from face_lib import face_analyzer as face_analyzer_module
from face_lib.face_analyzer import FaceAnalyzer, FaceAnalyzerInitError


class _Config:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


class FaceAnalyzerCompatibilityTests(unittest.TestCase):
    def test_cpu_provider_is_allowed(self):
        analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
        analyzer.onnx_manager = SimpleNamespace(provider_name="CPUExecutionProvider")
        with self.assertLogs(face_analyzer_module.logger, level="WARNING") as logs:
            analyzer._validate_gpu_runtime()
        self.assertTrue(any("CPU" in line for line in logs.output))

    def test_automatic_fallback_to_cpu_when_gpu_is_not_active(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "models" / "buffalo_l").mkdir(parents=True)
            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(provider_name="CUDAExecutionProvider", provider_options=[{}])
            analyzer.config_manager = _Config({"paths.model_root": str(root), "model.name": "buffalo_l"})
            first, second = MagicMock(), MagicMock()
            for app in (first, second):
                app.models = {"detection": SimpleNamespace(session=MagicMock())}
                app.models["detection"].session.get_providers.return_value = ["CPUExecutionProvider"]
            with patch.object(face_analyzer_module, "FaceAnalysis", side_effect=[first, second]) as factory, patch.object(
                ort, "get_available_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]
            ), self.assertLogs(face_analyzer_module.logger, level="WARNING") as logs:
                result = analyzer._initialize_insightface()
            self.assertIs(result, second)
            self.assertEqual(factory.call_args.kwargs["providers"], ["CPUExecutionProvider"])
            self.assertEqual(second.prepare.call_args.kwargs["ctx_id"], -1)
            self.assertEqual(analyzer.onnx_manager.provider_name, "CPUExecutionProvider")
            self.assertTrue(any("используют CPU" in line for line in logs.output))

    def test_automatic_tensorrt_then_cuda_failure_uses_cpu(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "models" / "buffalo_l").mkdir(parents=True)
            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(provider_name="TensorrtExecutionProvider", provider_options=[{}])
            analyzer.config_manager = _Config({"paths.model_root": str(root), "model.name": "buffalo_l"})
            cpu = MagicMock()
            cpu.models = {"detection": SimpleNamespace(session=MagicMock())}
            cpu.models["detection"].session.get_providers.return_value = ["CPUExecutionProvider"]
            with patch.object(face_analyzer_module, "FaceAnalysis", side_effect=[RuntimeError("TRT"), RuntimeError("CUDA"), cpu]), patch.object(
                ort, "get_available_providers",
                return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            ), self.assertLogs(face_analyzer_module.logger, level="WARNING"):
                result = analyzer._initialize_insightface()
            self.assertIs(result, cpu)
            self.assertEqual(analyzer.onnx_manager.provider_name, "CPUExecutionProvider")

    def test_insightface_detector_size_stays_640(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            (model_root / "models" / "buffalo_l").mkdir(parents=True)

            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(
                provider_name="CUDAExecutionProvider",
                provider_options=[{"device_id": "0"}],
            )
            analyzer.config_manager = _Config({
                "paths.model_root": str(model_root),
                "model.name": "buffalo_l",
            })

            app = MagicMock()
            app.models = {"detection": SimpleNamespace(session=MagicMock())}
            app.models["detection"].session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            with patch.object(face_analyzer_module, "FaceAnalysis", return_value=app), patch.object(
                ort, "get_available_providers", return_value=["CUDAExecutionProvider"]
            ):
                result = analyzer._initialize_insightface()

        self.assertIs(result, app)
        app.prepare.assert_called_once_with(
            ctx_id=0,
            det_thresh=0.5,
            det_size=(640, 640),
        )

    def test_tensorrt_cpu_fallback_retries_cuda_and_reports_actual_session(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "models" / "buffalo_l").mkdir(parents=True)
            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(
                provider_name="TensorrtExecutionProvider", provider_options=[{"device_id": "2"}]
            )
            analyzer.config_manager = _Config({"paths.model_root": str(root), "model.name": "buffalo_l",
                                               "provider.device_id": 2})
            first, second = MagicMock(), MagicMock()
            first.models = {"detection": SimpleNamespace(session=MagicMock())}
            second.models = {"detection": SimpleNamespace(session=MagicMock())}
            first.models["detection"].session.get_providers.return_value = ["CPUExecutionProvider"]
            second.models["detection"].session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            with patch.object(face_analyzer_module, "FaceAnalysis", side_effect=[first, second]) as factory, patch.object(
                ort, "get_available_providers",
                return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            ), self.assertLogs(face_analyzer_module.logger, level="INFO") as logs:
                result = analyzer._initialize_insightface()
            self.assertIs(result, second)
            self.assertEqual(factory.call_args.kwargs["providers"], ["CUDAExecutionProvider"])
            self.assertEqual(factory.call_args.kwargs["provider_options"], [{"device_id": "2"}])
            self.assertEqual(analyzer.onnx_manager.provider_name, "CUDAExecutionProvider")
            self.assertEqual(analyzer.onnx_manager.provider_options, [{"device_id": "2"}])
            self.assertEqual(sum("TensorRT не активировался" in line for line in logs.output), 1)
            self.assertFalse(any("активные GPU-провайдеры сессий" in line for line in logs.output))
            self.assertFalse(any("CPUExecutionProvider" in line for line in logs.output))

    def test_mixed_providers_are_reported_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "models" / "buffalo_l").mkdir(parents=True)
            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(
                provider_name="TensorrtExecutionProvider", provider_options=[{"device_id": "0"}]
            )
            analyzer.config_manager = _Config({"paths.model_root": str(root), "model.name": "buffalo_l"})
            app = MagicMock()
            trt_session, cuda_session = MagicMock(), MagicMock()
            trt_session.get_providers.return_value = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            cuda_session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            app.models = {"detection": SimpleNamespace(session=trt_session), "recognition": SimpleNamespace(session=cuda_session)}
            with patch.object(face_analyzer_module, "FaceAnalysis", return_value=app), patch.object(
                ort, "get_available_providers",
                return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider"]
            ), self.assertLogs(face_analyzer_module.logger, level="INFO") as logs:
                analyzer._initialize_insightface()
            self.assertTrue(any("для 1 из 2 моделей" in line for line in logs.output))
            self.assertEqual(len(logs.output), 1)

    def test_cpu_session_is_rejected_when_cpu_was_not_listed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "models" / "buffalo_l").mkdir(parents=True)
            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(provider_name="CUDAExecutionProvider", provider_options=[{}])
            analyzer.config_manager = _Config({"paths.model_root": str(root), "model.name": "buffalo_l"})
            app = MagicMock()
            app.models = {"detection": SimpleNamespace(session=MagicMock())}
            app.models["detection"].session.get_providers.return_value = ["CPUExecutionProvider"]
            with patch.object(face_analyzer_module, "FaceAnalysis", return_value=app), patch.object(
                ort, "get_available_providers", return_value=["CUDAExecutionProvider"]
            ), self.assertRaisesRegex(FaceAnalyzerInitError, "не активировался"):
                analyzer._initialize_insightface()

    def test_explicit_tensorrt_requires_activation_even_if_cuda_is_registered(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "models" / "buffalo_l").mkdir(parents=True)
            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(
                provider_name="TensorrtExecutionProvider", provider_options=[{"device_id": "2"}]
            )
            analyzer.config_manager = _Config({
                "paths.model_root": str(root), "model.name": "buffalo_l",
                "provider.provider_name": "TensorrtExecutionProvider",
            })
            app = MagicMock()
            app.models = {"detection": SimpleNamespace(session=MagicMock())}
            app.models["detection"].session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            with patch.object(face_analyzer_module, "FaceAnalysis", return_value=app) as factory, patch.object(
                ort, "get_available_providers",
                return_value=["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
            ), self.assertRaisesRegex(FaceAnalyzerInitError, "не активировался"):
                analyzer._initialize_insightface()
            factory.assert_called_once()
            self.assertEqual(factory.call_args.kwargs["provider_options"][1], {"device_id": "2"})

    def test_explicit_cuda_does_not_fall_back_to_cpu(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "models" / "buffalo_l").mkdir(parents=True)
            analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
            analyzer.det_thresh = 0.5
            analyzer.onnx_manager = SimpleNamespace(provider_name="CUDAExecutionProvider", provider_options=[{}])
            analyzer.config_manager = _Config({"paths.model_root": str(root), "model.name": "buffalo_l",
                                               "provider.provider_name": "CUDAExecutionProvider"})
            app = MagicMock()
            app.models = {"detection": SimpleNamespace(session=MagicMock())}
            app.models["detection"].session.get_providers.return_value = ["CPUExecutionProvider"]
            with patch.object(face_analyzer_module, "FaceAnalysis", return_value=app) as factory, patch.object(
                ort, "get_available_providers",
                return_value=["CUDAExecutionProvider", "CPUExecutionProvider"]
            ), self.assertRaisesRegex(FaceAnalyzerInitError, "не активировался"):
                analyzer._initialize_insightface()
            self.assertEqual(factory.call_count, 1)

    def test_source_image_is_prepared_on_1280_canvas(self):
        analyzer = FaceAnalyzer.__new__(FaceAnalyzer)
        analyzer.source_canvas_size = (1280, 1280)
        analyzer.analyzer = MagicMock()
        analyzer.analyzer.get.return_value = []

        image = np.zeros((900, 1600, 3), dtype=np.uint8)
        faces, embeddings, original_shape = analyzer.analyze_image(image, "sample.jpg")

        self.assertIsNone(faces)
        self.assertIsNone(embeddings)
        self.assertEqual(original_shape, (900, 1600))
        detector_image = analyzer.analyzer.get.call_args.args[0]
        self.assertEqual(detector_image.shape, (1280, 1280, 3))


if __name__ == "__main__":
    unittest.main()
