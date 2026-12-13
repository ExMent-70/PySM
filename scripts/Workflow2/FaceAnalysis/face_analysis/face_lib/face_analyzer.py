# analize/analyze_faces/face_lib/face_analyzer.py

import logging
import gc
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import cv2
import numpy as np
import onnxruntime as face_analyzer_ort
#import datetime
from insightface.app import FaceAnalysis
from insightface.model_zoo import model_zoo
from insightface.utils.storage import ensure_available



from .config_loader import ConfigManager
from _common.onnx_manager import ONNXModelManager, suppress_output
from _common.provider_profile import InferenceProfiler, log_active_providers
from .attribute_analyzer import AttributeAnalyzer
from .coordinate_transformer import CoordinateTransformer
from .face_data_processor_interface import FaceDataProcessorInterface

logger = logging.getLogger(__name__)

from _common import (
    icon_ok, 
    icon_warning, 
    icon_error, 
    icon_info,
    icon_save,
    icon_save_warning,
    icon_save_error
)


class FaceAnalyzerInitError(RuntimeError):
    """Concise user-facing error for InsightFace initialization failures."""


class FaceAnalyzer:
    """
    Главный класс-оркестратор. Инициализирует все необходимые компоненты
    и выполняет анализ лиц на предоставленных изображениях.
    """

    INSIGHTFACE_DETECTOR_SIZE = (640, 640)

    def __init__(self, config_manager: ConfigManager, output_dir_override: Path):
        self.config_manager = config_manager
        self.output_dir = output_dir_override
        logger.debug("Инициализация FaceAnalyzer...")

        # Извлечение параметров
        self.det_thresh = self.config_manager.get('model.det_thresh', 0.25)
        self.source_canvas_size = tuple(self.config_manager.get('model.det_size', [1280, 1280]))
        self.save_debug_kps = self.config_manager.get('task_flags.save_debug_kps', False)
        self._insight_profiles = {}
        
        try:
            self.onnx_manager = ONNXModelManager(self.config_manager.get('provider', dict()))
        except RuntimeError as exc:
            raise FaceAnalyzerInitError(str(exc)) from exc
        self._validate_gpu_runtime()
        self.attribute_analyzer = AttributeAnalyzer(self.config_manager, self.onnx_manager)
        
        # Легкая инициализация (без прогрева)
        self.analyzer: FaceAnalysis = self._initialize_insightface()
        
        if self.save_debug_kps:
            logger.info("Сохранение отладочных изображений с ключевыми точками ВКЛЮЧЕНО.")

    def _validate_gpu_runtime(self) -> None:
        """Reject CPU-only or ambiguous ONNX Runtime installations."""
        provider_name = self.onnx_manager.provider_name
        gpu_providers = {"CUDAExecutionProvider", "TensorrtExecutionProvider"}

        try:
            gpu_runtime_version = metadata.version("onnxruntime-gpu")
        except metadata.PackageNotFoundError:
            raise FaceAnalyzerInitError(
                "Для анализа лиц требуется пакет onnxruntime-gpu. "
                "Установите GPU-версию ONNX Runtime и проверьте доступность CUDA."
            ) from None

        try:
            cpu_runtime_version = metadata.version("onnxruntime")
        except metadata.PackageNotFoundError:
            cpu_runtime_version = None

        if cpu_runtime_version is not None:
            raise FaceAnalyzerInitError(
                "Одновременно установлены onnxruntime и onnxruntime-gpu. "
                "Удалите CPU-пакет onnxruntime: совместная установка двух вариантов может "
                "подменить GPU-модули ONNX Runtime."
            )

        if provider_name not in gpu_providers:
            raise FaceAnalyzerInitError(
                "GPU-провайдер ONNX Runtime недоступен. "
                "Требуется CUDAExecutionProvider или TensorrtExecutionProvider; "
                f"выбран: {provider_name}."
            )

        logger.debug(
            "Проверен пакет ONNX Runtime "
            f"(onnxruntime-gpu {gpu_runtime_version}, выбранный провайдер: {provider_name}); "
            "активация проверяется при загрузке моделей."
        )

    def _initialize_insightface(self) -> FaceAnalysis:
        """
        Базовая загрузка объекта FaceAnalysis. 
        Тяжелая компиляция перенесена в prepare_models.
        """
        if not hasattr(self, "_insight_profiles"):
            self._insight_profiles = {}
        provider_name = self.onnx_manager.provider_name
        provider_options = self.onnx_manager.provider_options
        model_root = self.config_manager.get('paths.model_root')
        model_name = self.config_manager.get('model.name')

        # Проверка на необходимость скачивания
        root_path = Path(model_root)
        model_exists_locally = (root_path / "models" / model_name).exists() or (root_path / model_name).exists()
        if not model_exists_locally:
            logger.info(f"Модель <b>Insightface</b> не найдена локально и будет загружена с GitHub.")
            try:
                ensure_available('models', model_name, root=model_root)
            except Exception as e:
                message = (
                    f"Не удалось загрузить модель InsightFace '{model_name}'. "
                    f"Проверьте интернет-соединение или поместите модель в папку: {root_path}. "
                    f"Причина: {e}"
                )
                raise FaceAnalyzerInitError(message) from None

        try:
            explicit = bool(self.config_manager.get('provider.provider_name', ''))
            cuda_available = "CUDAExecutionProvider" in face_analyzer_ort.get_available_providers()
            can_retry_cuda = provider_name == "TensorrtExecutionProvider" and not explicit and cuda_available
            device_id = str(self.config_manager.get('provider.device_id', 0))

            def create_app(providers, options):
                original_session = model_zoo.PickableInferenceSession
                profiles = {}

                def profiled_session(path, **kwargs):
                    profiler = InferenceProfiler()
                    try:
                        session = original_session(path, sess_options=profiler.options, **kwargs)
                    except Exception:
                        profiler.discard()
                        raise
                    profiles[id(session)] = (session, profiler)
                    return session

                try:
                    with patch.object(model_zoo, "PickableInferenceSession", profiled_session), suppress_output():
                        instance = FaceAnalysis(name=model_name, root=model_root,
                                                providers=providers, provider_options=options)
                        instance.prepare(ctx_id=0, det_thresh=self.det_thresh,
                                         det_size=self.INSIGHTFACE_DETECTOR_SIZE)
                except Exception:
                    for session, profiler in profiles.values():
                        profiler.finish(session)
                    raise
                for session, profiler in self._insight_profiles.values():
                    profiler.finish(session)
                self._insight_profiles = profiles
                return instance

            providers = [provider_name]
            options = list(provider_options)
            if provider_name == "TensorrtExecutionProvider" and cuda_available:
                providers.append("CUDAExecutionProvider")
                options.append({"device_id": device_id})
            try:
                app = create_app(providers, options)
            except Exception:
                if not can_retry_cuda:
                    raise
                logger.debug("Не удалось создать сессии InsightFace с TensorRT; повторная попытка с CUDA.")
                app = create_app(["CUDAExecutionProvider"], [{"device_id": device_id}])

            def get_sessions(instance):
                if not instance.models:
                    raise FaceAnalyzerInitError("Модели InsightFace не загружены.")
                sessions = {}
                for name, model in instance.models.items():
                    session = getattr(model, "session", None)
                    if session is None:
                        raise FaceAnalyzerInitError(f"Невозможно проверить ONNX provider модели {name}.")
                    sessions[name] = session.get_providers()
                return sessions

            sessions = get_sessions(app)
            if can_retry_cuda and any(not ({"TensorrtExecutionProvider", "CUDAExecutionProvider"} & set(active))
                                      for active in sessions.values()):
                logger.debug("TensorRT и CUDA не активировались; повторная загрузка InsightFace с CUDA.")
                del app
                for old_session, profiler in self._insight_profiles.values():
                    profiler.finish(old_session)
                self._insight_profiles.clear()
                old_session = None
                gc.collect()
                app = create_app(["CUDAExecutionProvider"], [{"device_id": device_id}])
                sessions = get_sessions(app)

            fallback_names = []
            for name, active in sessions.items():
                if provider_name not in active:
                    if can_retry_cuda and "CUDAExecutionProvider" in active:
                        fallback_names.append(name)
                    else:
                        raise FaceAnalyzerInitError(f"ONNX provider {provider_name} не активировался для {name}; провайдеры сессии: {active}.")
                logger.debug("InsightFace %s: активные провайдеры сессии: %s", name, ", ".join(active))

            if can_retry_cuda and all("TensorrtExecutionProvider" not in active for active in sessions.values()):
                self.onnx_manager.provider_name = "CUDAExecutionProvider"
                self.onnx_manager.provider_options = [{"device_id": device_id}]
            if fallback_names:
                if len(fallback_names) == len(sessions):
                    logger.warning("TensorRT не активировался; модели InsightFace используют CUDA provider.")
                else:
                    logger.warning("TensorRT не активировался для %d из %d моделей InsightFace; для них активен CUDA provider.",
                                   len(fallback_names), len(sessions))
            logger.debug("InsightFace создан; провайдеры сессий проверены.")
            return app
        except Exception as e:
            message = f"Не удалось инициализировать модель InsightFace '{model_name}'. Причина: {e}"
            raise FaceAnalyzerInitError(message) from None

    def prepare_models(self):
            """
            Явный прогрев (Warmup) и компиляция всех моделей.
            """
            import time
            #print(f"{datetime.datetime.now()} - prepare_models: строка - Запуск компиляции и прогрева моделей AI")
            logger.info("<br><b>Подготовка подсистемы AI и загрузка моделей...</b>")

            if "Tensorrt" in self.onnx_manager.provider_name:
                status = self.onnx_manager.check_trt_cache_status()
                if "Кеш не найден" in status:
                     logger.warning(status)
            
            # 1. Прогрев Детектора (через штатный вызов get, чтобы учесть препроцессинг)
            target_w, target_h = self.INSIGHTFACE_DETECTOR_SIZE
            logger.info(f"<br><b><i>Загрузка детектора лиц (Input: {target_w}x{target_h})</i></b>")
           
            try:
                t0 = time.time()
                # Создаем картинку под размер детекции
                dummy_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
                self.analyzer.get(dummy_img)
                #logger.info(f"{icon_ok} Детектор лиц готов ({time.time()-t0:.2f} сек).")
                logger.info(f"{icon_ok} Детектор лиц готов")
            except Exception as e:
                logger.warning(f"{icon_warning} Ошибка загрузки детектора: {e}")

            # 2. Прогрев ОСТАЛЬНЫХ моделей InsightFace (Recognition, Landmarks, etc.)
            # Перебираем все загруженные модели внутри объекта analyzer
            if hasattr(self.analyzer, 'models') and isinstance(self.analyzer.models, dict):
                logger.info(f"<br><b><i>Загрузка вспомогательных моделей InsightFace...</i></b>")
                
                for name, model in self.analyzer.models.items():
                    if name == 'detection': continue # Детектор уже прогрели выше
                    
                    try:
                        if hasattr(model, 'session'):
                            t0 = time.time()
                            session = model.session
                            inputs = session.get_inputs()
                            
                            # Формируем dummy-вход на основе метаданных модели
                            feed_dict = {}
                            for inp in inputs:
                                shape = inp.shape
                                # Обработка динамических размеров (обычно batch_size)
                                safe_shape = []
                                for dim in shape:
                                    if isinstance(dim, str) or dim is None or dim < 1:
                                        safe_shape.append(1) # Заменяем динамику на 1
                                    else:
                                        safe_shape.append(dim)
                                
                                # Для ландмарков и рекогнишна входы обычно (1, 3, H, W)
                                # Если shape не определился корректно, берем стандартный 112x112 или 192x192
                                if len(safe_shape) == 4 and safe_shape[2] == 1 and safe_shape[3] == 1:
                                    # Иногда бывает shape [1, 3, -1, -1], ставим дефолт
                                    safe_shape = [1, 3, 112, 112]
                                    if 'landmark' in name: safe_shape = [1, 3, 192, 192]
                                
                                feed_dict[inp.name] = np.zeros(safe_shape, dtype=np.float32)
                            
                            # Запуск
                            session.run(None, feed_dict)
                            #logger.info(f"{icon_ok} модель '{name}' готова ({time.time()-t0:.2f} сек).")
                            logger.info(f"{icon_ok} модель <i>{name}</i> готова")
                    except Exception as e:
                        logger.warning(f"{icon_warning}️ не удалось прогреть модель '{name}': {e}")

            # 3. Прогрев наших кастомных атрибутов
            executed_providers = set()
            if self.attribute_analyzer.is_enabled:
                logger.info("<br><b><i>Загрузка моделей атрибутов...</i></b>")
                executed_providers.update(self.attribute_analyzer.preload_models())

            for session, profiler in self._insight_profiles.values():
                executed_providers.update(profiler.finish(session))
            self._insight_profiles.clear()
            log_active_providers(executed_providers)
            
            logger.info("<b>Все модели AI готовы к работе</b><br>")

    def analyze_image(self, image: np.ndarray, filename: str) -> Tuple[Optional[List[Dict]], Optional[List[np.ndarray]], Optional[Tuple[int, int]]]:
        """
        Выполняет полный цикл анализа.
        Использует Padding (Letterbox) для обеспечения фиксированного размера входа детектора.
        """
        original_shape: Optional[Tuple[int, int]] = None
        try:
            if image is None: return None, None, None
            original_shape = image.shape[:2]
            
            # --- ЛОГИКА РЕСАЙЗА С ПАДДИНГОМ ---
            # 1. Вычисляем масштаб
            target_h, target_w = self.source_canvas_size
            scale = min(target_h / original_shape[0], target_w / original_shape[1])
            
            if scale < 1.0:
                new_h = max(1, int(original_shape[0] * scale))
                new_w = max(1, int(original_shape[1] * scale))
                img_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                img_resized = image
                new_h, new_w = original_shape
                scale = 1.0

            # 2. Создаем жесткий холст фиксированного размера (черный квадрат)
            # Это критически важно для TensorRT, чтобы избежать перекомпиляции под разные Aspect Ratio
            det_img = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            
            # 3. Размещаем изображение в левом верхнем углу (0,0)
            # Это упрощает пересчет координат, так как оффсет равен 0
            det_img[:new_h, :new_w, :] = img_resized

            # --- АНАЛИЗ ---
            # 1280x1280 (или значение из конфигурации) — размер подготовленной
            # копии исходного кадра. Сам SCRFD работает на фиксированных 640x640.
            #print(f"{datetime.datetime.now()} - Анализ лица - face_analyzer.py/analyze_image/initial_faces = self.analyzer.get(img_resized)")

            initial_faces = self.analyzer.get(det_img)
            
            if not initial_faces:
                return None, None, original_shape
            
            initial_faces = [f for f in initial_faces if f.det_score >= self.det_thresh]
            if not initial_faces:
                return None, None, original_shape
                
            processed_face_data_list: List[Dict] = list()
            processed_face_embeddings_list: List[np.ndarray] = list()

            for idx, face_initial in enumerate(initial_faces):
                # Важно: CoordinateTransformer инициализируем размерами САМОЙ КАРТИНКИ (new_h, new_w),
                # а не всего черного квадрата. Так как лицо не может быть найдено в черной зоне,
                # координаты будут корректны относительно (0,0).
                result = self._process_single_face(
                    face_initial=face_initial,
                    full_image=image,
                    resized_shape_for_det=(new_h, new_w), 
                    filename=filename,
                    face_index=idx
                )
                if result:
                    face_data, face_embedding = result
                    
                    # face_index is local to the current image. The global embedding
                    # row is stored separately in _Embeddings/faces_index.json.
                    face_data['face_index'] = len(processed_face_data_list)
                    
                    processed_face_data_list.append(face_data)
                    processed_face_embeddings_list.append(face_embedding)
            
            if not processed_face_data_list:
                return None, None, original_shape
                
            return processed_face_data_list, processed_face_embeddings_list, original_shape

        except Exception as e:
            logger.error(f"Не удалось обработать изображение {filename}: {e}", exc_info=True)
            return None, None, original_shape



    def _process_single_face(self, face_initial: Any, full_image: np.ndarray, resized_shape_for_det: tuple, filename: str, face_index: int) -> Optional[Tuple[Dict, np.ndarray]]:
        # ... (Код метода _process_single_face БЕЗ ИЗМЕНЕНИЙ) ...
        try:
            transformer = CoordinateTransformer(full_image.shape[:2], resized_shape_for_det)
            original_bbox = transformer.recalculate_initial_bbox(face_initial.bbox)
            if original_bbox is None: return None

            x1, y1, x2, y2 = map(int, original_bbox)
            bbox_w, bbox_h = x2 - x1, y2 - y1
            padding_x, padding_y = int(bbox_w * 0.45), int(bbox_h * 0.45)
            
            crop_x1 = max(0, x1 - padding_x)
            crop_y1 = max(0, y1 - padding_y)
            crop_x2 = min(full_image.shape[1], x2 + padding_x)
            crop_y2 = min(full_image.shape[0], y2 + padding_y)

            cropped_face = full_image[crop_y1:crop_y2, crop_x1:crop_x2]
            if cropped_face.size == 0: return None
            
            original_crop_shape = cropped_face.shape[:2]
            target_size = (112, 112)
            orig_h, orig_w = original_crop_shape
            scale = min(target_size[0] / orig_h, target_size[1] / orig_w)
            new_h, new_w = int(orig_h * scale), int(orig_w * scale)
            
            resized_face = cv2.resize(cropped_face, (new_w, new_h), interpolation=cv2.INTER_AREA)
            padded_face_for_analysis = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
            y_offset, x_offset = (target_size[0] - new_h) // 2, (target_size[1] - new_w) // 2
            padded_face_for_analysis[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized_face
            
            transformer.store_final_analysis_params(target_size, (new_h, new_w), (crop_x1, crop_y1), original_crop_shape)

            final_faces = self.analyzer.get(padded_face_for_analysis)
            if not final_faces: return None
            final_face = final_faces[0]
            
            embedding = getattr(final_face, "embedding", None)
            if embedding is None: return None

            final_coords = transformer.recalculate_final_coords_to_original(final_face)
            face_data_dict = self._convert_face_to_dict(final_face, final_coords)
            
            # --- ИЗМЕНЕНИЕ: .astype(float) перед округлением для чистого JSON ---
            face_data_dict['original_bbox'] = np.round(original_bbox.astype(float), 4).tolist()

            if self.attribute_analyzer.is_enabled:
                face_data_bundle = {"full_image": full_image, "face_crop": cropped_face, "filename": filename, "face_index": face_index}
                self.attribute_analyzer.process_face_data(face_data_bundle, face_data_dict)

            if self.save_debug_kps:
                self._save_debug_image(full_image.copy(), face_data_dict, filename, face_index)
                
            return face_data_dict, embedding
        except Exception as e:
            logger.error(f"Ошибка при обработке лица #{face_index} на {filename}: {e}", exc_info=True)
            return None

    def _convert_face_to_dict(self, face: Any, final_coords: Dict[str, Optional[np.ndarray]]) -> Dict[str, Any]:
        # --- ИЗМЕНЕНИЕ: .astype(float) перед округлением для чистого JSON ---
        
        # Det Score
        score = float(face.det_score) if hasattr(face, "det_score") else 0.0
        score = round(score, 4)

        data = {
            "det_score": score,
            "gender_insight": int(face.gender) if hasattr(face, "gender") and face.gender is not None else None,
            "age_insight": int(face.age) if hasattr(face, "age") and face.age is not None else None,
            # Pose (Euler angles)
            "pose": np.round(face.pose.astype(float), 4).tolist() if hasattr(face, 'pose') and face.pose is not None else None,
        }
        
        # Coordinates (bbox, kps, landmarks) - rounding numpy arrays
        for key, value in final_coords.items():
            if value is not None:
                # Преобразование в float64 перед округлением
                data[key] = np.round(value.astype(float), 4).tolist()
            else:
                data[key] = None
            
        return data

    def _save_debug_image(self, image: np.ndarray, face_data: Dict, filename: str, face_index: int):
        # ... (Код БЕЗ ИЗМЕНЕНИЙ) ...
        try:
            landmarks = face_data.get("landmark_2d_106")
            if not landmarks: return
            for (x, y) in landmarks:
                if np.isfinite(x) and np.isfinite(y): cv2.circle(image, (int(x), int(y)), 2, (0, 255, 0), -1)
            debug_dir = self.output_dir / "debug_kps"
            debug_dir.mkdir(parents=True, exist_ok=True)
            output_path = debug_dir / f"{Path(filename).stem}_face{face_index}_kps.jpg"
            success, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if success:
                with open(output_path, "wb") as f: f.write(buffer)
        except Exception as e:
            logger.debug(f"Не удалось сохранить отладочное изображение: {e}")

    def shutdown(self):
        logger.info("<b>Освобождение ресурсов...</b>")
        
        # --- ИЗМЕНЕНИЕ: Генерируем статистику перед выгрузкой ---
        if hasattr(self, 'attribute_analyzer') and self.attribute_analyzer.is_enabled:
            self.attribute_analyzer.generate_recommendations(self.output_dir)
            
        if self.onnx_manager: self.onnx_manager.shutdown()
        if hasattr(self, 'analyzer'): del self.analyzer
        gc.collect()
        logger.info(" - ресурсы Insightface.FaceAnalysis освобождены.")
