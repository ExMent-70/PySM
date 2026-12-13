from pathlib import Path

import cv2
import numpy as np

from _common.onnx_manager import ONNXModelManager, suppress_output

from ...model_loader import report_session_providers
from ...provider_profile import FirstInferenceProfiler
from .siglip2_onnx_downloader import Siglip2OnnxDownloader


class Siglip2OnnxModel:
    def __init__(
        self,
        model_dir: Path,
        vision_model: str,
        provider: dict,
        input_size=(384, 384),
        image_output: str = "last_hidden_state",
        spatial_strategy: str = "flatten_axis1_norm",
    ):
        self.model_dir = model_dir
        self.vision_path = model_dir / vision_model
        self.input_size = tuple(input_size)
        self.image_output = image_output
        self.spatial_strategy = spatial_strategy
        self.provider = dict(provider)
        self.downloader = Siglip2OnnxDownloader()
        self.downloader.ensure_vision_model(self.model_dir, vision_model)
        self.manager = ONNXModelManager(provider)
        self.profiler = FirstInferenceProfiler()
        self.session = self.manager.get_session(self.vision_path, session_options=self.profiler.options)
        if self.session is None:
            self.profiler.discard()
            raise RuntimeError(f"Не удалось создать ONNX-сессию для {self.vision_path.name}; проверьте сообщение об ошибке выше.")
        report_session_providers(self.session)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self._resolve_output_name(image_output)
        self._closed = False

    def _resolve_output_name(self, requested: str) -> str:
        outputs = self.session.get_outputs()
        names = [output.name for output in outputs]
        if requested in names:
            return requested
        if requested == "last_hidden_state":
            return names[0]
        if requested == "pooler_output" and len(names) > 1:
            return names[1]
        raise RuntimeError(
            f"SigLIP2 ONNX output not found: {requested}; available outputs: {names}"
        )

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        image = cv2.resize(image, self.input_size, interpolation=cv2.INTER_CUBIC)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        return image.transpose(2, 0, 1)

    def _normalize_rows(self, matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        return matrix / norms

    def _grid_pool(self, output: np.ndarray, grid_size: int) -> np.ndarray:
        if output.ndim != 3:
            return output.reshape(output.shape[0], -1)

        batch, tokens, channels = output.shape
        side = int(np.sqrt(tokens))
        if side * side != tokens:
            return output.mean(axis=1)

        grid = output.reshape(batch, side, side, channels)
        edges = np.linspace(0, side, grid_size + 1, dtype=int)
        pooled = []
        for y0, y1 in zip(edges[:-1], edges[1:]):
            for x0, x1 in zip(edges[:-1], edges[1:]):
                patch = grid[:, y0:y1, x0:x1, :]
                pooled.append(patch.mean(axis=(1, 2)))
        return np.stack(pooled, axis=1).reshape(batch, -1)

    def _postprocess(self, output: np.ndarray) -> np.ndarray:
        if self.spatial_strategy == "flatten_axis1_norm":
            if output.ndim == 3:
                norms = np.linalg.norm(output, axis=1, keepdims=True)
                norms[norms == 0] = 1e-12
                output = output / norms
            output = output.reshape(output.shape[0], -1)
            return self._normalize_rows(output).astype(np.float32)

        if self.spatial_strategy == "flatten":
            output = output.reshape(output.shape[0], -1)
            return self._normalize_rows(output).astype(np.float32)

        if self.spatial_strategy == "pooler":
            if output.ndim > 2:
                output = output.mean(axis=1)
            return self._normalize_rows(output).astype(np.float32)

        if self.spatial_strategy == "mean_std":
            if output.ndim != 3:
                output = output.reshape(output.shape[0], -1)
            else:
                output = np.concatenate(
                    [output.mean(axis=1), output.std(axis=1)],
                    axis=1,
                )
            return self._normalize_rows(output).astype(np.float32)

        if self.spatial_strategy.startswith("grid_"):
            try:
                grid_token = self.spatial_strategy.split("_", 1)[1]
                parts = grid_token.split("x")
                grid_size = int(parts[0])
                if len(parts) > 1 and int(parts[1]) != grid_size:
                    raise ValueError(grid_token)
            except ValueError as e:
                raise RuntimeError(
                    f"Invalid grid spatial_strategy: {self.spatial_strategy}"
                ) from e
            output = self._grid_pool(output, grid_size)
            return self._normalize_rows(output).astype(np.float32)

        raise RuntimeError(f"Unsupported spatial_strategy: {self.spatial_strategy}")

    def encode_images(self, images: list[np.ndarray]) -> np.ndarray:
        batch = np.stack([self._preprocess(image) for image in images])
        with suppress_output():
            output = self.session.run([self.output_name], {self.input_name: batch})[0]
        self.profiler.finish(self.session)
        return self._postprocess(output)

    def shutdown(self):
        if self._closed:
            return
        self.profiler.finish(self.session, report=False)
        self.manager.shutdown()
        self._closed = True

    def __del__(self):
        try:
            self.shutdown()
        except Exception:
            pass
