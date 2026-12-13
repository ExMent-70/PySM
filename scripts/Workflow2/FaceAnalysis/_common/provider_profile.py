"""Read ONNX Runtime profiling data for one inference per model."""

import json
import logging
import tempfile
from pathlib import Path

import onnxruntime as ort

logger = logging.getLogger(__name__)


class InferenceProfiler:
    """Collect executed provider names from one temporary profiling trace."""

    def __init__(self):
        self._temp = tempfile.TemporaryDirectory(prefix="pysm-onnx-profile-")
        self.options = ort.SessionOptions()
        self.options.enable_profiling = True
        self.options.profile_file_prefix = str(Path(self._temp.name) / "profile")
        self._finished = False

    def finish(self, session):
        if self._finished:
            return set()
        self._finished = True
        try:
            path = session.end_profiling()
            with open(path, encoding="utf-8") as file:
                events = json.load(file)
            return {event.get("args", {}).get("provider") for event in events
                    if event.get("cat") == "Node" and event.get("args", {}).get("provider")}
        except Exception as exc:
            logger.warning("Не удалось определить провайдер выполненных операций ONNX: %s", exc)
            return set()
        finally:
            self._cleanup()

    def discard(self):
        if not self._finished:
            self._finished = True
            self._cleanup()

    def _cleanup(self):
        try:
            self._temp.cleanup()
        except OSError as exc:
            logger.warning("Не удалось удалить временный профиль ONNX: %s", exc)


def log_active_providers(providers):
    """Log only providers that actually executed profiled operations."""
    if not providers:
        logger.warning("Не удалось определить активный провайдер ONNX.")
        return
    priority = {"TensorrtExecutionProvider": 0, "CUDAExecutionProvider": 1, "CPUExecutionProvider": 2}
    names = ", ".join(sorted(providers, key=lambda name: (priority.get(name, 3), name)))
    label = "Активный провайдер" if len(providers) == 1 else "Активные провайдеры"
    logger.info("%s: <b>%s</b>", label, names)
