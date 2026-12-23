"""Выбор провайдера и повторное использование ONNX-сессий моделей."""

import logging
import threading
import time
import sys
import os
import gc
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import onnxruntime as ort

from .status_icons import (
    icon_ok, 
    icon_warning, 
    icon_error, 
    icon_info,
    icon_save,
    icon_save_warning,
    icon_save_error
)

logger = logging.getLogger(__name__)

TRT = "TensorrtExecutionProvider"
CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
PROVIDER_PRIORITY = (TRT, CUDA, CPU)


@contextmanager
def suppress_output():
    """
    Контекстный менеджер для подавления вывода stdout и stderr.
    Глушит как Python print(), так и C++ printf() (важно для TensorRT/ONNX).
    """
    # Некоторые консоли перенаправляют вывод в поток без файлового дескриптора.
    try:
        old_stdout_fd = sys.stdout.fileno()
        old_stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):
        yield
        return
    with open(os.devnull, "w") as devnull:
        # Делаем дубликаты оригинальных дескрипторов, чтобы потом восстановить
        saved_stdout_fd = os.dup(old_stdout_fd)
        saved_stderr_fd = os.dup(old_stderr_fd)

        try:
            # Перенаправляем stdout/stderr в devnull
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(devnull.fileno(), old_stdout_fd)
            os.dup2(devnull.fileno(), old_stderr_fd)
            yield
        finally:
            # Восстанавливаем потоки
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_stdout_fd, old_stdout_fd)
            os.dup2(saved_stderr_fd, old_stderr_fd)
            os.close(saved_stdout_fd)
            os.close(saved_stderr_fd)


def get_best_provider(provider_config: Dict[str, Any]) -> Tuple[str, List[Dict], Optional[Path]]:
    """Выбирает первого кандидата. Активация проверяется при загрузке модели."""
    try:
        available = ort.get_available_providers()
    except Exception as exc:
        raise RuntimeError(f"Не удалось получить список провайдеров ONNX: {exc}") from exc

    logger.info("Доступные провайдеры ONNX Runtime: <b>%s</b>", ", ".join(available) or "нет")
    preferred = provider_config.get("provider_name")
    if preferred and preferred not in available:
        raise RuntimeError(f"Запрошенный провайдер ONNX {preferred} недоступен: {available}")

    candidates = [preferred] if preferred else [name for name in PROVIDER_PRIORITY if name in available]
    if not candidates:
        raise RuntimeError("ONNX Runtime не сообщил ни одного поддерживаемого провайдера.")

    device_id = str(provider_config.get("device_id", 0))
    if candidates[0] == TRT:
        cache = Path(provider_config.get("tensorRT_cache_path", "TensorRT_cache"))
        try:
            cache = cache.resolve()
            cache.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            if len(candidates) == 1:
                raise RuntimeError(f"Не удалось создать кэш TensorRT ({cache}): {exc}") from exc
            candidates.pop(0)
            logger.warning("Не удалось подготовить кэш TensorRT (%s). Пробуем %s.", exc, candidates[0])
        else:
            return TRT, [{
                "device_id": device_id,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": str(cache),
            }], cache

    options = {"device_id": device_id} if candidates[0] == CUDA else {}
    return candidates[0], [options], None


def provider_attempts(name: str, options: List[Dict], *, explicit: bool) -> List[Tuple[List[str], List[Dict]]]:
    """Составляет общий порядок попыток для ONNX Runtime и InsightFace."""
    available = ort.get_available_providers()
    cuda_options = {"device_id": options[0].get("device_id", "0")}
    attempts = [([name], list(options))]
    if name == TRT and CUDA in available:
        # CUDA обслуживает операции, которые TensorRT не поддерживает.
        attempts[0] = ([TRT, CUDA], [options[0], cuda_options])
        if not explicit:
            attempts.append(([CUDA], [cuda_options]))
    if not explicit and name != CPU and CPU in available:
        attempts.append(([CPU], [{}]))
    return attempts


class ONNXModelManager:
    """Загружает модель один раз и проверяет провайдеры созданной сессии."""

    def __init__(self, provider_config: Dict[str, Any]):
        self._sessions: Dict[Path, ort.InferenceSession] = {}
        self._lock = threading.Lock()
        self._explicit_provider = bool(provider_config.get("provider_name"))
        self.provider_name, self.provider_options, self.trt_cache_path = get_best_provider(provider_config)

    def check_trt_cache_status(self) -> str:
        """Проверяет, есть ли файлы в папке кеша."""
        if not self.trt_cache_path:
            return ""
        try:
            has_files = any(self.trt_cache_path.iterdir())
            if has_files:
                return "(Папка кеша содержит файлы)" 
            else:
                return f"{icon_warning} <b>Кеш не найден. Компиляция моделей займёт некоторое время...</b>"
        except Exception:
            return ""

    def get_session(self, model_path: Path, *, session_options=None) -> Optional[ort.InferenceSession]:
        """Возвращает проверенную сессию или None, если модель не удалось загрузить."""

        resolved_path = model_path.resolve()
        with self._lock:
            if resolved_path in self._sessions:
                return self._sessions[resolved_path]
            if not resolved_path.is_file():
                logger.error(f"Файл модели не найден: {resolved_path}")
                return None
            
            is_trt = self.provider_name == TRT
            logger.debug(f"Загрузка модели: <i>{resolved_path.name}</i> ({self.provider_name})")
            
            try:
                start_time = time.time()
                
                # Дополнительная настройка, чтобы сам ONNX Runtime молчал
                sess_options = session_options if session_options is not None else ort.SessionOptions()
                sess_options.log_severity_level = 3  # 0:Verbose, 1:Info, 2:Warning, 3:Error, 4:Fatal
                
                attempts = provider_attempts(self.provider_name, self.provider_options, explicit=self._explicit_provider)
                for index, (providers, options) in enumerate(attempts):
                    last_attempt = index == len(attempts) - 1
                    try:
                        # Скрываем длинный вывод ORT об отсутствующих DLL TensorRT.
                        with suppress_output() if providers[0] == TRT else nullcontext():
                            session = ort.InferenceSession(
                                str(resolved_path), sess_options=sess_options,
                                providers=providers, provider_options=options,
                            )
                    except Exception:
                        if last_attempt:
                            raise
                        logger.debug("Не удалось загрузить %s с %s.", resolved_path.name, providers[0], exc_info=True)
                        continue

                    active = session.get_providers()
                    acceptable = providers[:1] if self._explicit_provider else providers
                    if any(name in active for name in acceptable):
                        break
                    if last_attempt:
                        raise RuntimeError(f"Провайдер ONNX {providers[0]} не активировался. Провайдеры сессии: {active}.")
                    # ORT иногда сам переключается на CPU. Сначала даём шанс CUDA.
                    if CPU in active and attempts[index + 1][0] == [CPU]:
                        break
                    del session

                if self.provider_name not in active:
                    if CUDA in active:
                        logger.warning("TensorRT не активировался для %s. Модель загружена с CUDA.", resolved_path.name)
                    else:
                        logger.warning("GPU недоступен для %s. Модель загружена на CPU.", resolved_path.name)

                self._sessions[resolved_path] = session
                logger.debug("Модель %s: активные провайдеры сессии: %s", resolved_path.name, ", ".join(active))
                elapsed = time.time() - start_time
                if is_trt:
                    logger.debug(f" -> Модель загружена за {elapsed:.2f} сек.")
                else:
                    logger.debug(f" -> Загружено за {elapsed:.4f} сек.")
                return session
            except Exception as e:
                logger.error(f"{icon_error} Ошибка создания ONNX-сессии для <i>{resolved_path}</i>: {e}", exc_info=True)
                return None

    def shutdown(self):
        logger.debug(f"Завершение работы ONNXModelManager. Освобождение {len(self._sessions)} сессий...")
        sess_len = len(self._sessions)
        with self._lock:
            for model_path, session in self._sessions.items():
                try: del session
                except Exception: pass
            self._sessions.clear()
            gc.collect()
        logger.info(f" - сессии ONNX освобождены (<b>{sess_len}</b>)")
