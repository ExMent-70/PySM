"""Report ONNX providers that executed operations in the first inference."""

import json
import logging
import tempfile
from collections import Counter
from pathlib import Path

import onnxruntime as ort


logger = logging.getLogger(__name__)


class FirstInferenceProfiler:
    """Collect one inference profile and remove its temporary trace."""

    def __init__(self):
        self._temp = tempfile.TemporaryDirectory(prefix="pysm-onnx-profile-")
        self.options = ort.SessionOptions()
        self.options.enable_profiling = True
        self.options.profile_file_prefix = str(Path(self._temp.name) / "profile")
        self._finished = False

    def finish(self, session, *, report: bool = True) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            profile_path = session.end_profiling()
            if not report:
                return
            with open(profile_path, encoding="utf-8") as file:
                events = json.load(file)
            providers = Counter(
                event.get("args", {}).get("provider")
                for event in events
                if event.get("cat") == "Node" and event.get("args", {}).get("provider")
            )
            if providers:
                priority = {"TensorrtExecutionProvider": 0, "CUDAExecutionProvider": 1, "CPUExecutionProvider": 2}
                names = ", ".join(sorted(providers, key=lambda name: (priority.get(name, 3), name)))
                label = "Активный провайдер" if len(providers) == 1 else "Активные провайдеры"
                logger.info("%s: <b>%s</b>", label, names)
                logger.debug("Количество выполненных операций ONNX: %s", dict(providers))
            else:
                logger.warning("Не удалось определить провайдеры выполненных операций ONNX.")
        except Exception as exc:
            logger.warning("Не удалось прочитать профиль первого пакета ONNX: %s", exc)
        finally:
            try:
                self._temp.cleanup()
            except OSError as exc:
                logger.warning("Не удалось удалить временный профиль ONNX: %s", exc)

    def discard(self):
        """Remove temporary files when a session could not be created."""
        if not self._finished:
            self._finished = True
            self._temp.cleanup()
