from pathlib import Path
import logging
import onnxruntime as ort

from _common.onnx_manager import ONNXModelManager
from .model_downloader import ModelDownloader
from .provider_profile import FirstInferenceProfiler

logger = logging.getLogger(__name__)


def report_session_providers(session: ort.InferenceSession) -> None:
    """Report providers actually registered on the ONNX session."""
    active = session.get_providers()
    if not active:
        logger.warning("Модель ONNX: активные провайдеры сессии не определены.")
        return
    primary = active[0]
    others = ", ".join(active[1:]) or "нет"
    message = "Модель ONNX: первый по приоритету провайдер: <b>%s</b>; остальные доступны при необходимости: %s"
    logger.debug(message, primary, others)


class ModelLoader:
    def __init__(self, model_path: Path, provider: dict):
        ModelDownloader().ensure(model_path)

        self.manager = ONNXModelManager(provider)
        self.profiler = FirstInferenceProfiler()
        try:
            self.session = self._init_session(model_path)
        except Exception:
            self.profiler.discard()
            raise

    def _init_session(self, path: Path) -> ort.InferenceSession:
        session = self.manager.get_session(path, session_options=self.profiler.options)

        if not session:
            raise RuntimeError(f"Не удалось создать ONNX-сессию для {path.name}; проверьте сообщение об ошибке выше.")

        report_session_providers(session)
        return session

    def shutdown(self):
        self.profiler.finish(self.session, report=False)
        self.manager.shutdown()
