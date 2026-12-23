# pysm_lib/app_controller.py

import logging
import pathlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple

from PySide6.QtCore import QObject, Signal, QTimer, Slot, QThread, Qt
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QDialog,
    QFileDialog,
    QMessageBox,
)

# 1. Блок: Измененные импорты
# ==============================================================================
from .gui.dialogs import SettingsDialog # <--- Добавляем импорт
from .gui.dialogs.route_confirmation_dialog import RouteConfirmationDialog
from .config_manager import ConfigManager, AppConfigModel
from .theme_manager import ThemeManager

from .script_scanner import ScriptScannerWorker
from .models import (
    ScriptInfoModel,
    CategoryNodeModel,
    ScanTreeNodeType,
    SetFolderNodeModel,
    ScriptSetNodeModel,
    SetHierarchyNodeType,
    ScriptSetEntryModel,
    ScriptSetEntryValueEnabled,
    ContextVariableModel,
    ScriptArgMetaDetailModel,
    ScriptSetsCollectionModel,
)
from .pysm_context import PySMContext
from .set_manager import SetManager
from .locale_manager import LocaleManager
from .set_runner_orchestrator import SetRunnerOrchestrator
from .app_enums import AppState, ScriptRunStatus
from .app_constants import APPLICATION_ROOT_DIR, COLLECTION_EXTENSION

logger = logging.getLogger(f"PyScriptManager.{__name__}")


@dataclass(frozen=True)
class _CollectionCopyRestorePoint:
    collection_model: ScriptSetsCollectionModel
    controller_file_path: Optional[pathlib.Path]
    manager_file_path: Optional[pathlib.Path]
    selected_set_node_id: Optional[str]
    is_dirty: bool


class AppController(QObject):
    available_scripts_updated = Signal(list)
    script_info_updated = Signal(ScriptInfoModel)
    current_collection_updated = Signal(list, object)
    script_instance_updated = Signal(str, ScriptSetEntryModel)
    active_set_node_changed = Signal(object)
    collection_dirty_state_changed = Signal(bool)
    log_message_to_console = Signal(str, str)
    script_instance_status_changed = Signal(str, object)
    set_run_started = Signal(str)
    set_run_completed = Signal(str, bool)
    set_run_stopped = Signal(str)
    status_message_updated = Signal(str)
    clear_console_request = Signal()
    script_progress_updated = Signal(str, int, int, object)
    app_busy_state_changed = Signal(bool)
    controller_state_updated = Signal()
    config_updated = Signal()
    scan_state_changed = Signal(bool)
    favorites_updated = Signal()


    def __init__(
        self,
        config_manager_instance: Optional[ConfigManager] = None,
        locale_manager: Optional[LocaleManager] = None,
    ):
        super().__init__()
        self.locale_manager = locale_manager or LocaleManager()
        logger.info(self.locale_manager.get("app_controller.log_info.init_start"))

        self.config_manager = config_manager_instance or ConfigManager()

        # Определяем и создаем директорию для сниппетов
        self.snippets_dir = APPLICATION_ROOT_DIR / "script_collections" / "script_sets"
        try:
            self.snippets_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            logger.error(
                f"Не удалось создать директорию для наборов скриптов '{self.snippets_dir}': {e}"
            )

        # --- ИЗМЕНЕНИЕ: Инициализация ThemeManager ---
        self.theme_manager = ThemeManager()
        self.theme_manager.set_active_theme(self.config_manager.config.general.active_theme_name)
        
        
        self.set_manager = SetManager()
        self.available_scripts: List[ScanTreeNodeType] = []
        self._scripts_by_id_cache: Dict[str, ScriptInfoModel] = {}

        self.current_collection_file_path: Optional[pathlib.Path] = None
        self.selected_set_node_id: Optional[str] = None
        self.selected_set_node_model: Optional[ScriptSetNodeModel] = None

        self.scanner_thread: Optional[QThread] = None
        self.scanner_worker: Optional[ScriptScannerWorker] = None
        self._node_id_to_select_after_scan: Optional[str] = None

        self._copied_script_entries: List[ScriptSetEntryModel] = []
        self.current_orchestrator: Optional[SetRunnerOrchestrator] = None

        self._app_state: AppState = AppState.IDLE
        self.script_run_statuses: Dict[str, ScriptRunStatus] = {}
        self.suggested_save_dir: Optional[pathlib.Path] = None

        self._apply_path_updates_to_current_process()
        QTimer.singleShot(0, self.load_initial_state)
        logger.info(self.locale_manager.get("app_controller.log_info.init_done"))




    # 3. Блок: Метод apply_application_theme (ПЕРЕРАБОТАН)
    # ==============================================================================
    def apply_application_theme(self):
        """
        Получает QSS-стиль из ThemeManager, применяет его к приложению,
        очищает консоль и обновляет все виджеты.
        """
        try:
            stylesheet = self.theme_manager.get_active_theme_qss()
            theme_name = self.theme_manager.get_active_theme_name()
            
            app_instance = QApplication.instance()
            if not app_instance:
                logger.error("Экземпляр QApplication не найден, тема не может быть применена.")
                return

            app_instance.setStyleSheet(stylesheet)
            logger.info(f"Тема '{theme_name}' успешно применена.")
            
            # Очищаем консоль и выводим приветственное сообщение в новом стиле
            self.clear_console_request.emit()
            self._log_welcome_message()
            
            # --- НАЧАЛО ИЗМЕНЕНИЙ ---
            # Запрашиваем полное обновление (перерисовку) дерева коллекции.
            # Это необходимо, чтобы обновились все цвета, иконки и, что важно,
            # всплывающие подсказки (tooltips), которые генерируются с учетом
            # стилей из theme.toml.
            self._request_collection_view_update()
            # --- КОНЕЦ ИЗМЕНЕНИЙ ---
            
            # Отправляем сигнал, чтобы остальные виджеты (например, AvailableScripts)
            # также могли обновить свои не-QSS стили (в основном, подсказки).
            self.config_updated.emit()
            
        except Exception as e:
            logger.error(f"Не удалось применить тему оформления: {e}", exc_info=True)

    @Slot(dict)
    def apply_new_config(self, settings_data: Dict[str, Any]):
        if not settings_data:
            return
        
        initial_language = self.config_manager.language
        initial_theme = self.config_manager.config.general.active_theme_name
        
        new_config_model = AppConfigModel(**settings_data)
        self.config_manager.config = new_config_model
        
        # --- НАЧАЛО ИЗМЕНЕНИЙ ---
        new_theme_name = self.config_manager.config.general.active_theme_name
        
        # Пытаемся установить новую тему. Метод вернет False, если произошел откат.
        success = self.theme_manager.set_active_theme(new_theme_name)
        
        # Применяем стили в любом случае (либо новой темы, либо 'default' после отката)
        self.apply_application_theme()

        # Если произошел откат, выводим сообщение и обновляем конфиг
        if not success:
            final_theme_name = self.theme_manager.get_active_theme_name()
            self.status_message_updated.emit(
                f"Ошибка загрузки темы '{new_theme_name}'. Выполнено переключение на '{final_theme_name}'."
            )
            # Обновляем модель конфигурации, чтобы при следующем запуске
            # открылась правильная (работающая) тема.
            self.config_manager.config.general.active_theme_name = final_theme_name
        # --- КОНЕЦ ИЗМЕНЕНИЙ ---

        if self.config_manager.save_config():
            self.log_message_to_console.emit(
                "runner_info", self.locale_manager.get("user_actions.config_saved")
            )
            
            self._apply_path_updates_to_current_process()

            if initial_language != self.config_manager.language:
                self.status_message_updated.emit(
                    self.locale_manager.get("main_window.status.settings_saved_restart_required")
                )
            # Если сообщение об ошибке темы не было показано, показываем стандартное
            elif success:
                self.status_message_updated.emit(
                    self.locale_manager.get("main_window.status.settings_saved")
                )
        else:
            self.log_message_to_console.emit(
                "script_error_block",
                self.locale_manager.get("user_actions.config_save_error"),
            )
            self.status_message_updated.emit(
                self.locale_manager.get("app_controller.status_config_save_error")
            )

    def _apply_path_updates_to_current_process(self):
        paths_to_add = []
        path_logger = logging.getLogger("PyScriptManager.PathUpdate")
        path_logger.info(
            self.locale_manager.get("app_controller.path_update.log_info.updating_path")
        )

        try:
            py_interpreter_path = self.config_manager.python_interpreter
            if py_interpreter_path and py_interpreter_path.is_file():
                interpreter_dir = str(py_interpreter_path.parent)
                if interpreter_dir not in paths_to_add:
                    paths_to_add.append(interpreter_dir)
        except Exception as e:
            path_logger.error(
                self.locale_manager.get(
                    "app_controller.path_update.log_error.get_interpreter_path_failed",
                    error=e,
                )
            )

        try:
            additional_paths_str = self.config_manager.additional_env_paths
            for path_str in additional_paths_str:
                p_obj = pathlib.Path(path_str)
                if p_obj.is_dir():
                    abs_path_str = str(p_obj.resolve())
                    if abs_path_str not in paths_to_add:
                        paths_to_add.append(abs_path_str)
        except Exception as e:
            path_logger.error(
                self.locale_manager.get(
                    "app_controller.path_update.log_error.get_additional_paths_failed",
                    error=e,
                )
            )

        if not paths_to_add:
            return
        current_path = os.environ.get("PATH", "")
        new_path_elements = paths_to_add + ([current_path] if current_path else [])
        unique_path_elements = list(dict.fromkeys(filter(None, new_path_elements)))
        os.environ["PATH"] = os.pathsep.join(unique_path_elements)
        path_logger.info(
            self.locale_manager.get("app_controller.path_update.log_info.path_updated")
        )

    def load_initial_state(self):
        logger.info(
            self.locale_manager.get("app_controller.log_info.loading_initial_state")
        )
        last_collection_path_str = self.config_manager.last_used_sets_collection_file
        last_active_set_id = self.config_manager.last_used_script_set
        if (
            last_collection_path_str
            and pathlib.Path(last_collection_path_str).is_file()
        ):
            self.open_collection_requested_by_gui(
                pathlib.Path(last_collection_path_str), last_active_set_id
            )
        else:
            self.new_collection_requested_by_gui()
        logger.info(
            self.locale_manager.get("app_controller.log_info.initial_state_loaded")
        )

    def _log_welcome_message(self):
        self.log_message_to_console.emit(
            "set_header",
            "Python Script Manager - автоматизация выполнения Python-скриптов",
        )
        self.log_message_to_console.emit(
            "runner_info",
            'Telegram-канал "Рабочий блокнот школьного фотографа | Андрей Пугачев"',
        )

        self.log_message_to_console.emit(
            "runner_info", "https://t.me/pugachev_fotodeti03"
        )
        self.log_message_to_console.emit("EMPTY_LINE", "")

    def open_collection_requested_by_gui(
        self, file_path: pathlib.Path, node_id_to_select: Optional[str] = None
    ):
        if self.set_manager.load_collection_from_file(file_path):
            self.current_collection_file_path = file_path.resolve()
            self.clear_console_request.emit()
            self._log_welcome_message()
            collection_model = self.set_manager.current_collection_model
            collection_name = collection_model.collection_name
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.collection_opened", name=collection_name
                ),
            )
            self._log_collection_properties()

            self.config_manager.last_used_sets_collection_file = str(
                self.current_collection_file_path
            )
            self._node_id_to_select_after_scan = node_id_to_select
            self.config_manager.save_config()
            self.refresh_available_scripts_list()
            self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)
            self.status_message_updated.emit(
                self.locale_manager.get(
                    "app_controller.status_collection_loaded", name=file_path.name
                )
            )
        else:
            self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)
            self.status_message_updated.emit(
                self.locale_manager.get(
                    "app_controller.status_collection_load_error", name=file_path.name
                )
            )

    def _log_collection_properties(self):
        model = self.set_manager.current_collection_model

        self.log_message_to_console.emit(
            "script_info",
            "</br>",
        )
        self.log_message_to_console.emit("EMPTY_LINE", "")
        self.log_message_to_console.emit(
            "script_header_block",
            self.locale_manager.get(
                "app_controller.console_log.collection_roots_header"
            ),
        )
        if model.script_roots:
            for root in model.script_roots:
                self.log_message_to_console.emit(
                    "script_info",
                    self.locale_manager.get(
                        "general.bullet_point_prefix", text=root.path
                    ),
                )
        else:
            self.log_message_to_console.emit(
                "script_info",
                self.locale_manager.get(
                    "general.bullet_point_prefix",
                    text=self.locale_manager.get("general.not_available_short"),
                ),
            )
        self.log_message_to_console.emit("EMPTY_LINE", "")
        self.log_message_to_console.emit("EMPTY_LINE", "")

        # --- НАЧАЛО ИЗМЕНЕНИЙ ---
        # КОММЕНТАРИЙ: Добавлен блок для вывода описания коллекции.
        # Если описание отсутствует или пустое, выводится "н/д"
        # --- 3. БЛОК: Логика вывода описания УПРОЩЕНА (ИЗМЕНЕН) ---
        description_raw = model.description or self.locale_manager.get(
            "general.not_available_short"
        )
        
        self.log_message_to_console.emit(
            "script_header_block",
            self.locale_manager.get(
                "app_controller.console_log.collection_description",
            ),
        )
        
        # Просто отправляем "сырой" HTML в консоль.
        # ConsoleWidget сам разберется с плейсхолдерами.
        self.log_message_to_console.emit(
            "html_block",
            description_raw
        )

        self.log_message_to_console.emit("EMPTY_LINE", "")

    @Slot(AppState)
    def _set_app_state(self, new_state: AppState):
        old_state = self._app_state
        if old_state == new_state:
            return

        logger.debug(
            self.locale_manager.get(
                "app_controller.log_debug.state_change",
                old=old_state.name,
                new=new_state.name,
            )
        )

        # --- ФИНАЛЬНОЕ ИСПРАВЛЕНИЕ ЛОГИКИ ---
        # "Занято" - это ЛЮБОЕ состояние, кроме IDLE.
        is_busy = new_state != AppState.IDLE
        was_busy = old_state != AppState.IDLE
        # --- КОНЕЦ ИСПРАВЛЕНИЯ ---

        self._app_state = new_state
        self.controller_state_updated.emit()

        if was_busy != is_busy:
            self.app_busy_state_changed.emit(is_busy)

    def refresh_available_scripts_list(self):
        if self.is_busy():
            return
        self._set_app_state(AppState.SCANNING_SCRIPTS)
        self.scan_state_changed.emit(True)
        script_roots = self.set_manager.current_collection_model.script_roots
        self.status_message_updated.emit(
            self.locale_manager.get(
                "app_controller.status_scanning", count=len(script_roots)
            )
        )
        self.scanner_thread = QThread()
        self.scanner_worker = ScriptScannerWorker()
        self.scanner_worker.moveToThread(self.scanner_thread)
        self.scanner_thread.started.connect(
            lambda: self.scanner_worker.run(script_roots)
        )
        self.scanner_worker.finished.connect(self._on_scan_finished)
        self.scanner_worker.error.connect(self._on_scan_error)
        self.scanner_worker.finished.connect(self.scanner_thread.quit)
        self.scanner_thread.finished.connect(self.scanner_thread.deleteLater)
        self.scanner_worker.finished.connect(self.scanner_worker.deleteLater)
        self.scanner_thread.start()

    @Slot(list)
    def _on_scan_finished(self, scanned_nodes: List[ScanTreeNodeType]):
        logger.debug(
            self.locale_manager.get("app_controller.log_debug.scan_finished_signal")
        )
        self.available_scripts = scanned_nodes
        self._rebuild_scripts_cache()
        self.available_scripts_updated.emit(self.available_scripts)
        self.status_message_updated.emit(
            self.locale_manager.get("app_controller.status_scan_complete")
        )
        self._request_collection_view_update(self._node_id_to_select_after_scan)
        self._node_id_to_select_after_scan = None
        self._set_app_state(AppState.IDLE)
        self.scan_state_changed.emit(False)

    @Slot(str)
    def _on_scan_error(self, error_message: str):
        logger.error(
            self.locale_manager.get(
                "app_controller.log_error.async_scan_error", error=error_message
            )
        )
        self.status_message_updated.emit(
            self.locale_manager.get("app_controller.status_scan_error")
        )
        self.available_scripts = []
        self._rebuild_scripts_cache()
        self.available_scripts_updated.emit(self.available_scripts)
        self._set_app_state(AppState.IDLE)
        self.scan_state_changed.emit(False)

    def _rebuild_scripts_cache(self):
        self._scripts_by_id_cache.clear()

        def _recursive_walk(nodes: List[ScanTreeNodeType]):
            for node in nodes:
                if isinstance(node, ScriptInfoModel):
                    self._scripts_by_id_cache[node.id] = node
                elif isinstance(node, CategoryNodeModel) and node.children:
                    _recursive_walk(node.children)

        _recursive_walk(self.available_scripts)
        logger.debug(
            self.locale_manager.get(
                "app_controller.log_debug.cache_rebuilt",
                count=len(self._scripts_by_id_cache),
            )
        )

    @Slot(str, ScriptInfoModel)
    def save_script_passport(self, script_id: str, updated_model: ScriptInfoModel):
        original_model = self.get_script_info_by_id(script_id)
        if not original_model:
            return
        folder_path = pathlib.Path(original_model.folder_abs_path)
        passport_file_path = folder_path / "script_passport.json"
        passport_data = updated_model.model_dump(
            mode="json",
            exclude={
                "id",
                "name",
                "folder_abs_path",
                "run_filename",
                "run_file_abs_path",
                "type",
                "passport_valid",
                "passport_error",
                "is_raw",
                "requirements",
            },
            exclude_none=True,
        )
        try:
            with open(passport_file_path, "w", encoding="utf-8") as f:
                json.dump(passport_data, f, indent=2, ensure_ascii=False)
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.passport_saved", name=original_model.name
                ),
            )
            original_model.description = updated_model.description
            original_model.author = updated_model.author
            original_model.version = updated_model.version
            original_model.command_line_args_meta = updated_model.command_line_args_meta
            original_model.specific_python_interpreter = (
                updated_model.specific_python_interpreter
            )
            original_model.script_specific_env_paths = (
                updated_model.script_specific_env_paths
            )
            original_model.passport_valid = True
            original_model.is_raw = False
            original_model.passport_error = None
            self.script_info_updated.emit(original_model)
        except Exception as e:
            logger.error(
                f"Ошибка при сохранении паспорта для скрипта '{script_id}': {e}",
                exc_info=True,
            )


# --- НАЧАЛО ИЗМЕНЕНИЙ ---
    def _update_suggested_save_dir(self):
        """Сохраняет родительскую директорию (на уровень выше) текущего проекта."""
        if self.current_collection_file_path:
            self.suggested_save_dir = self.current_collection_file_path.parent.parent
        elif self.config_manager.last_used_sets_collection_file:
            last_path = pathlib.Path(self.config_manager.last_used_sets_collection_file)
            if last_path.is_file():
                self.suggested_save_dir = last_path.parent.parent

    def new_collection_requested_by_gui(self):
        self._update_suggested_save_dir()
        self.set_manager.create_new_empty_collection()
        self.current_collection_file_path = None
        self.log_message_to_console.emit(
            "runner_info", self.locale_manager.get("user_actions.collection_new")
        )

        self.config_manager.last_used_sets_collection_file = ""
        self.set_active_script_set_node(None)
        self.config_manager.save_config()
        self.refresh_available_scripts_list()
        self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)
        self.status_message_updated.emit(
            self.locale_manager.get("app_controller.status_new_collection")
        )

    def _confirm_new_collection_save(self, warning_text: str) -> bool:
        """Запрашивает сохранение только что созданной копии рабочего процесса."""
        message_box = QMessageBox(self.get_main_window())
        message_box.setIcon(QMessageBox.Icon.Warning)
        message_box.setWindowTitle(
            self.locale_manager.get("dialogs.collection_copy_save.title")
        )
        message_box.setTextFormat(Qt.TextFormat.RichText)
        rich_warning = warning_text.replace("\n", "<br>")
        message_box.setText(
            f"{rich_warning}<br><br><br>"
            f"{self.locale_manager.get('dialogs.collection_copy_save.question')}"
        )

        save_button = message_box.addButton(
            self.locale_manager.get("dialogs.collection_copy_save.save_button"),
            QMessageBox.ButtonRole.AcceptRole,
        )
        message_box.addButton(
            self.locale_manager.get("dialogs.collection_copy_save.cancel_button"),
            QMessageBox.ButtonRole.RejectRole,
        )
        message_box.setDefaultButton(save_button)
        message_box.exec()
        return message_box.clickedButton() is save_button

    @staticmethod
    def _copy_project_paths(
        working_root: pathlib.Path,
        selected_file: pathlib.Path,
    ) -> Tuple[str, pathlib.Path, pathlib.Path]:
        """Строит пути проекта, разрешая только имя файла в корне рабочей папки."""
        resolved_root = working_root.resolve(strict=True)
        selected_parent = selected_file.parent.resolve(strict=False)
        if selected_parent != resolved_root:
            raise ValueError("outside_working_root")

        selected_name = selected_file.name.strip()
        if selected_name.lower().endswith(COLLECTION_EXTENSION.lower()):
            project_name = selected_name[: -len(COLLECTION_EXTENSION)].strip()
        else:
            project_name = selected_name
        if not project_name or project_name in {".", ".."}:
            raise ValueError("empty_project_name")

        project_dir = resolved_root / project_name
        # Существующая папка не должна перенаправлять сохранение через junction/symlink.
        if project_dir.resolve(strict=False) != project_dir:
            raise ValueError("outside_working_root")
        project_file = project_dir / f"{project_name}{COLLECTION_EXTENSION}"
        return project_name, project_dir, project_file

    def _show_collection_copy_save_error(self, text_key: str, **kwargs: Any) -> None:
        QMessageBox.warning(
            self.get_main_window(),
            self.locale_manager.get("general.error_title"),
            self.locale_manager.get(text_key, **kwargs),
        )

    def _select_new_collection_target(
        self,
        working_root: pathlib.Path,
    ) -> Optional[Tuple[str, pathlib.Path, pathlib.Path]]:
        """Запрашивает имя проекта и не принимает пути вне рабочей папки."""
        suggested_name = self.set_manager.current_collection_model.collection_name
        file_filter = self.locale_manager.get(
            "main_window.file_dialog.filter",
            extension=COLLECTION_EXTENSION,
        )

        while True:
            selected_file, _ = QFileDialog.getSaveFileName(
                self.get_main_window(),
                self.locale_manager.get(
                    "dialogs.collection_copy_save.file_dialog_title"
                ),
                str(working_root / f"{suggested_name}{COLLECTION_EXTENSION}"),
                file_filter,
            )
            if not selected_file:
                return None

            try:
                project_name, project_dir, project_file = self._copy_project_paths(
                    working_root,
                    pathlib.Path(selected_file),
                )
            except ValueError as error:
                error_key = (
                    "dialogs.collection_copy_save.outside_root_error"
                    if str(error) == "outside_working_root"
                    else "dialogs.collection_copy_save.empty_name_error"
                )
                self._show_collection_copy_save_error(error_key, path=working_root)
                continue

            if os.path.lexists(project_file):
                self._show_collection_copy_save_error(
                    "dialogs.collection_copy_save.project_exists_error",
                    path=project_file,
                )
                continue

            return project_name, project_dir, project_file

    def _save_new_collection_in_context_root(self) -> bool:
        """Сохраняет копию в новой подпапке `wf_psd_path`."""
        context_data = self.set_manager.current_collection_model.context_data
        root_variable = context_data.get("wf_psd_path")
        raw_root = root_variable.value if root_variable is not None else None
        if not isinstance(raw_root, str) or not raw_root.strip():
            self._show_collection_copy_save_error(
                "dialogs.collection_copy_save.missing_root_error"
            )
            return False

        try:
            working_root = pathlib.Path(raw_root).expanduser().resolve(strict=True)
        except (OSError, RuntimeError):
            self._show_collection_copy_save_error(
                "dialogs.collection_copy_save.invalid_root_error",
                path=raw_root,
            )
            return False
        if not working_root.is_dir():
            self._show_collection_copy_save_error(
                "dialogs.collection_copy_save.invalid_root_error",
                path=working_root,
            )
            return False

        target = self._select_new_collection_target(working_root)
        if target is None:
            return False
        project_name, project_dir, project_file = target

        if project_dir.resolve(strict=False) != project_dir:
            self._show_collection_copy_save_error(
                "dialogs.collection_copy_save.outside_root_error", path=working_root,
            )
            return False

        created_directory = False
        try:
            try:
                project_dir.mkdir(parents=False, exist_ok=False)
                created_directory = True
            except FileExistsError:
                if not project_dir.is_dir():
                    raise
        except OSError as error:
            self._show_collection_copy_save_error(
                "dialogs.collection_copy_save.create_folder_error",
                path=project_dir,
                error=error,
            )
            return False

        try:
            updated_context = {
                name: variable.model_copy(deep=True)
                for name, variable in context_data.items()
            }
            session_variable = updated_context.get("wf_session_name")
            if session_variable is None:
                updated_context["wf_session_name"] = ContextVariableModel(
                    type="string", value=project_name,
                )
            else:
                session_variable.value = project_name
            self.update_collection_context(updated_context)
            saved = self.save_current_collection_requested_by_gui(
                project_file, new_copy=True,
            )
        finally:
            # Удаляем только созданную этой командой папку и только если она пуста.
            if created_directory and self.set_manager.current_collection_file_path is None:
                try:
                    project_dir.rmdir()
                except OSError:
                    pass

        if not saved:
            self._show_collection_copy_save_error(
                "dialogs.collection_copy_save.save_error",
                path=project_file,
            )
            return False

        self.log_message_to_console.emit(
            "runner_info",
            self.locale_manager.get(
                "user_actions.collection_copy_saved",
                project_dir=project_dir,
                project_file=project_file,
            ),
        )
        return True

    def _restore_collection_after_copy_cancel(
        self,
        restore_point: _CollectionCopyRestorePoint,
    ) -> None:
        """Полностью возвращает состояние, существовавшее до создания копии."""
        self.set_manager.current_collection_model = (
            restore_point.collection_model.model_copy(deep=True)
        )
        self.set_manager.current_collection_file_path = (
            restore_point.manager_file_path
        )
        self.set_manager._rebuild_nodes_cache()
        self.set_manager._set_dirty(restore_point.is_dirty)
        self.current_collection_file_path = restore_point.controller_file_path

        self.selected_set_node_id = None
        self.selected_set_node_model = None
        self.set_active_script_set_node(restore_point.selected_set_node_id)

        self.config_manager.last_used_sets_collection_file = (
            str(restore_point.controller_file_path)
            if restore_point.controller_file_path
            else ""
        )
        self.config_manager.save_config()

        self.clear_console_request.emit()
        self._log_welcome_message()
        self.log_message_to_console.emit(
            "runner_info",
            self.locale_manager.get(
                "user_actions.collection_opened",
                name=self.set_manager.current_collection_model.collection_name,
            ),
        )
        self._log_collection_properties()

        self._node_id_to_select_after_scan = restore_point.selected_set_node_id
        self.refresh_available_scripts_list()
        self._request_collection_view_update(restore_point.selected_set_node_id)
        self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)
        restored_name = (
            restore_point.controller_file_path.name
            if restore_point.controller_file_path
            else self.set_manager.current_collection_model.collection_name
        )
        self.status_message_updated.emit(
            self.locale_manager.get(
                "app_controller.status_collection_loaded",
                name=restored_name,
            )
        )

    def new_collection_from_template_requested_by_gui(self):
        """Оставляет активной сохранённую копию либо восстанавливает исходный процесс."""
        restore_point = _CollectionCopyRestorePoint(
            collection_model=(
                self.set_manager.current_collection_model.model_copy(deep=True)
            ),
            controller_file_path=self.current_collection_file_path,
            manager_file_path=self.set_manager.current_collection_file_path,
            selected_set_node_id=self.selected_set_node_id,
            is_dirty=self.set_manager.is_dirty,
        )
        saved = False
        try:
            saved = self._create_and_save_collection_copy()
        except Exception:
            # Ошибка обновления интерфейса после записи не отменяет сохранённую копию.
            saved = (
                self.set_manager.current_collection_file_path is not None
                and self.set_manager.current_collection_file_path
                != restore_point.manager_file_path
                and not self.set_manager.is_dirty
            )
            logger.exception("Не удалось завершить создание копии рабочего процесса")
            if not saved:
                self._show_collection_copy_save_error(
                    "dialogs.collection_copy_save.save_error",
                    path=self.current_collection_file_path or "",
                )
        finally:
            if not saved:
                self._restore_collection_after_copy_cancel(restore_point)

    def _create_and_save_collection_copy(self) -> bool:
        """Создаёт копию и обязательно предлагает сохранить её, даже без сброса."""
        self._update_suggested_save_dir()
        self.config_manager.reload_workflow_copy_config()
        self.set_manager.create_collection_from_current(
            self.config_manager.config.workflow_copy.reset_context_variables
        )
        self.current_collection_file_path = None
        
        self.clear_console_request.emit()
        self._log_welcome_message()
        self.log_message_to_console.emit(
            "runner_info", self.locale_manager.get("user_actions.collection_new_from_template")
        )
        if self.set_manager.last_reset_context_variables:
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.context_variables_reset",
                    variables="\n".join(
                        f"• {name}"
                        for name in self.set_manager.last_reset_context_variables
                    ),
                ),
            )
            self.log_message_to_console.emit("EMPTY_LINE", "")

        context_snapshot = {
            name: variable.model_dump(mode="python")
            for name, variable in (
                self.set_manager.current_collection_model.context_data.items()
            )
        }
        save_warning = self.locale_manager.get(
            "user_actions.collection_copy_save_warning"
        )
        save_warning = PySMContext._resolve_template_from_snapshot(
            save_warning,
            context_snapshot,
        )
        self.log_message_to_console.emit(
            "runner_info",
            save_warning,
        )

        self.config_manager.last_used_sets_collection_file = ""
        self.set_active_script_set_node(None)
        self.config_manager.save_config()
        
        self._request_collection_view_update()
        self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)
        self.status_message_updated.emit(
            self.locale_manager.get("app_controller.status_new_collection")
        )
        if self._confirm_new_collection_save(save_warning):
            return self._save_new_collection_in_context_root()
        return False
    # --- КОНЕЦ ИЗМЕНЕНИЙ ---


    def save_current_collection_requested_by_gui(
        self, target_file_path: Optional[pathlib.Path], *, new_copy: bool = False
    ) -> bool:

        if self.current_orchestrator and getattr(
            self.current_orchestrator, "uses_runtime_context", False
        ):
            self.current_orchestrator.sync_runtime_context_for_save()

        if self.set_manager.save_collection_to_file(target_file_path, new_copy=new_copy):
            self.current_collection_file_path = (
                self.set_manager.current_collection_file_path
            )

            # --- НАЧАЛО ИЗМЕНЕНИЙ ВНУТРИ БЛОКА ---
            # Выводим в консоль сообщение об успешном сохранении
            self.clear_console_request.emit()
            self._log_welcome_message()
            
            # Добавляем вызов метода для логирования актуальных свойств коллекции
            self._log_collection_properties()

            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.collection_saved",
                    path=self.current_collection_file_path,
                ),
            )            
            # --- КОНЕЦ ИЗМЕНЕНИЙ ВНУТРИ БЛОКА ---

            self.config_manager.last_used_sets_collection_file = str(
                self.current_collection_file_path
            )
            self.config_manager.save_config()
            self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)
            self._request_collection_view_update()
            self.status_message_updated.emit(
                self.locale_manager.get(
                    "app_controller.status_collection_saved",
                    name=self.current_collection_file_path.name,
                )
            )
            return True
        return False

    def export_current_collection_requested_by_gui(
        self, target_file_path: pathlib.Path
    ) -> bool:
        """Экспортирует только .pysmc без изменения активного процесса."""
        if self._is_active_collection_file(target_file_path, context=False):
            self._show_active_file_export_error(target_file_path)
            return False
        if not self.set_manager.export_collection_to_file(target_file_path):
            QMessageBox.warning(
                self.get_main_window(),
                self.locale_manager.get("general.error_title"),
                self.locale_manager.get(
                    "main_window.file_dialog.export_error", path=target_file_path
                ),
            )
            return False
        self.log_message_to_console.emit(
            "runner_info",
            self.locale_manager.get(
                "user_actions.collection_file_exported", path=target_file_path
            ),
        )
        return True

    def export_current_context_requested_by_gui(
        self, target_file_path: pathlib.Path
    ) -> bool:
        """Экспортирует только .context.json без изменения активного процесса."""
        if self._is_active_collection_file(target_file_path, context=True):
            self._show_active_file_export_error(target_file_path)
            return False
        if not self.set_manager.export_context_to_file(target_file_path):
            QMessageBox.warning(
                self.get_main_window(),
                self.locale_manager.get("general.error_title"),
                self.locale_manager.get(
                    "main_window.file_dialog.export_error", path=target_file_path
                ),
            )
            return False
        self.log_message_to_console.emit(
            "runner_info",
            self.locale_manager.get(
                "user_actions.context_file_exported", path=target_file_path
            ),
        )
        return True

    def _is_active_collection_file(
        self, target_file_path: pathlib.Path, *, context: bool
    ) -> bool:
        """Проверяет, не указывает ли экспорт на один из файлов активного процесса."""
        active_path = self.current_collection_file_path
        if active_path is None:
            return False
        if context:
            active_path = self.set_manager._get_context_file_path(active_path)
        return target_file_path.resolve(strict=False) == active_path.resolve(strict=False)

    def _show_active_file_export_error(self, target_file_path: pathlib.Path) -> None:
        QMessageBox.warning(
            self.get_main_window(),
            self.locale_manager.get("general.error_title"),
            self.locale_manager.get(
                "main_window.file_dialog.export_active_file_error",
                path=target_file_path,
            ),
        )

    @Slot(str)
    def set_collection_run_mode(self, mode_id: str):
        # --- НАЧАЛО ИЗМЕНЕНИЙ ---
        # КОММЕНТАРИЙ: Обновляем режим запуска в главной модели коллекции.
        if self.set_manager.current_collection_model.execution_mode != mode_id:
            self.set_manager.current_collection_model.execution_mode = mode_id
            self.set_manager._set_dirty(True)
            self.collection_dirty_state_changed.emit(True)
        # --- КОНЕЦ ИЗМЕНЕНИЙ ---

    def _internal_set_and_emit_run_mode(self, mode_id: str):
        # --- НАЧАЛО ИЗМЕНЕНИЙ ---
        # КОММЕНТАРИЙ: Этот метод также должен обновлять свойство модели коллекции.
        self.set_manager.current_collection_model.execution_mode = mode_id
        # --- КОНЕЦ ИЗМЕНЕНИЙ ---
        self.run_mode_restored.emit(mode_id)

    def discard_changes_in_current_collection(self):
        if self.current_collection_file_path:
            self.open_collection_requested_by_gui(self.current_collection_file_path)
        else:
            self.new_collection_requested_by_gui()

    def update_collection_properties(self, name: str, description: Optional[str]):
        old_name = self.set_manager.current_collection_model.collection_name
        if old_name != name:
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.collection_renamed", old_name=old_name, new_name=name
                ),
            )
        self.log_message_to_console.emit(
            "runner_info",
            self.locale_manager.get("user_actions.collection_props_updated"),
        )
        self.set_manager.update_collection_properties(name, description)
        self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)

    def update_collection_context(self, new_context: Dict[str, ContextVariableModel]):
        self.set_manager.update_collection_context(new_context)
        if self.current_orchestrator and getattr(
            self.current_orchestrator, "uses_runtime_context", False
        ):
            self.current_orchestrator.refresh_runtime_context_from_set_manager()
        self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)

    def add_script_root_to_collection(self, path: str):
        if self.set_manager.add_script_root(path):
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get("user_actions.script_root_added", path=path),
            )
            self.refresh_available_scripts_list()
            self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)

    def remove_script_root_from_collection(self, root_id: str):
        if self.set_manager.remove_script_root(root_id):
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get("user_actions.script_root_removed"),
            )
            self.refresh_available_scripts_list()
            self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)

    def update_script_root_in_collection(self, root_id: str, new_path: str):
        if self.set_manager.update_script_root(root_id, new_path):
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get("user_actions.script_root_updated"),
            )
            self.refresh_available_scripts_list()
            self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)

    def _emit_collection_updated(self, node_id_to_select: Optional[str] = None):
        self.current_collection_updated.emit(
            self.set_manager.get_all_nodes_for_display(), node_id_to_select
        )
        self.favorites_updated.emit()

    def _request_collection_view_update(self, node_id_to_select: Optional[str] = None):
        QTimer.singleShot(0, lambda: self._emit_collection_updated(node_id_to_select))

    def create_folder_in_collection(self, name: str, parent_id: Optional[str]):
        new_node = self.set_manager.add_folder_node(
            name=name, parent_folder_id=parent_id
        )
        if new_node:
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get("user_actions.folder_created", name=name),
            )
            self._request_collection_view_update(new_node.id)
            self.collection_dirty_state_changed.emit(True)

    def create_set_in_collection(self, name: str, parent_id: Optional[str]):
        new_node = self.set_manager.add_set_node(name=name, parent_folder_id=parent_id)
        if new_node:
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get("user_actions.set_created", name=name),
            )
            self._request_collection_view_update(new_node.id)
            self.collection_dirty_state_changed.emit(True)

    def delete_node_from_collection(self, node_id: str):
        node = self.set_manager.get_node_by_id(node_id)
        if not node:
            return
        node_name = node.name
        if self.selected_set_node_id == node_id:
            self.set_active_script_set_node(None)
        if self.set_manager.delete_node(node_id):
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get("user_actions.node_deleted", name=node_name),
            )
            self._request_collection_view_update()
            self.collection_dirty_state_changed.emit(True)

    def rename_node_in_collection(self, node_id: str, new_name: str):
        node = self.set_manager.get_node_by_id(node_id)
        if not node:
            return
        old_name = node.name
        if self.set_manager.update_node_properties(node_id, new_name=new_name):
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.node_renamed", old_name=old_name, new_name=new_name
                ),
            )
            if self.selected_set_node_id == node_id and self.selected_set_node_model:
                self.selected_set_node_model.name = new_name
                self.active_set_node_changed.emit(self.selected_set_node_model)
            self._request_collection_view_update(node_id)
            self.collection_dirty_state_changed.emit(True)

    def move_node_in_collection(
        self, node_id: str, new_parent_id: Optional[str], target_index: int = -1
    ):
        node = self.set_manager.get_node_by_id(node_id)
        if not node:
            return
        node_name = node.name
        if self.set_manager.move_node(node_id, new_parent_id, target_index):
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get("user_actions.node_moved", name=node_name),
            )
            self._request_collection_view_update(node_id)
            self.collection_dirty_state_changed.emit(True)

    def set_active_script_set_node(self, node_id: Optional[str]):
        if self.is_busy():
            return
        new_active_set_id = ""
        node_model = None
        if node_id:
            node_model = self.set_manager.get_set_node_by_id(node_id)
            if node_model:
                new_active_set_id = node_model.id
        if self.selected_set_node_id == new_active_set_id:
            return
        self.selected_set_node_id = new_active_set_id if node_model else None
        self.selected_set_node_model = node_model
        if self.config_manager.last_used_script_set != (new_active_set_id or ""):
            self.config_manager.last_used_script_set = new_active_set_id or ""
        self.active_set_node_changed.emit(self.selected_set_node_model)

    @property
    def copied_script_count(self) -> int:
        return len(self._copied_script_entries)

    def _is_instance_argument(self, entry: ScriptSetEntryModel, name: str) -> bool:
        """При отсутствии паспорта допускаем точное совпадение ID, как при импорте."""
        info = self.get_script_info_by_id(entry.id)
        meta = (info.command_line_args_meta or {}).get(name) if info else None
        return meta is None or meta.type == "instance"

    def duplicate_script_instance(
        self, set_id: str, instance_id: str, include_children: bool = False
    ):
        """Дублирует экземпляр или всю ветку, не меняя содержимое буфера."""
        if self.is_busy():
            return
        entries = self.set_manager.get_script_branch(set_id, instance_id, include_children)
        if not entries:
            return
        copies = self.set_manager.clone_script_entries(entries, self._is_instance_argument)
        if include_children:
            inserted = self.set_manager.insert_script_branch(set_id, copies, after_id=instance_id)
        else:
            inserted = self.set_manager.add_script_entry_model_to_set(set_id, copies[0])
        if inserted:
            self._request_collection_view_update(copies[0].instance_id)
            self.collection_dirty_state_changed.emit(True)

    def copy_script_instance_to_buffer(
        self, set_id: str, instance_id: str, include_children: bool = False
    ):
        """Фиксирует содержимое на момент копирования, включая свёрнутые строки."""
        entries = self.set_manager.get_script_branch(set_id, instance_id, include_children)
        if entries:
            self._copied_script_entries = [entry.model_copy(deep=True) for entry in entries]
            self.controller_state_updated.emit()

    def paste_script_instance_from_buffer(
        self, target_set_id: str, after_id: Optional[str] = None
    ):
        """Вставляет независимую копию, оставляя исходный снимок в буфере."""
        if self.is_busy() or not self._copied_script_entries:
            return
        copies = self.set_manager.clone_script_entries(
            self._copied_script_entries, self._is_instance_argument
        )
        if self.set_manager.insert_script_branch(target_set_id, copies, after_id):
            self.set_active_script_set_node(target_set_id)
            self._request_collection_view_update(copies[0].instance_id)
            self.collection_dirty_state_changed.emit(True)

    def add_script_to_active_set_node(self, script_id: str):
        if not self.selected_set_node_id:
            return
        script_info = self.get_script_info_by_id(script_id)
        set_info = self.set_manager.get_set_node_by_id(self.selected_set_node_id)
        if not script_info or not script_info.passport_valid or not set_info:
            return
        initial_args: Dict[str, ScriptSetEntryValueEnabled] = {}
        if script_info.command_line_args_meta:
            for name, meta in script_info.command_line_args_meta.items():
                is_enabled_by_default = meta.required or meta.default is not None
                initial_args[name] = ScriptSetEntryValueEnabled(
                    value=meta.default, enabled=is_enabled_by_default
                )
        entry_model = ScriptSetEntryModel(
            id=script_id, name=script_info.name, command_line_args=initial_args
        )
        if self.set_manager.add_script_entry_model_to_set(
            self.selected_set_node_id, entry_model
        ):
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.script_added_to_set",
                    script_name=script_info.name,
                    set_name=set_info.name,
                ),
            )
            self._request_collection_view_update(entry_model.instance_id)
            self.collection_dirty_state_changed.emit(True)

    def _instance_display_name(self, entry: ScriptSetEntryModel) -> str:
        if entry.name:
            return entry.name
        info = self.get_script_info_by_id(entry.id)
        return info.name if info else entry.id

    def _route_display_names(self, sets: Iterable[ScriptSetNodeModel]) -> Dict[str, str]:
        """Добавляет ID к совпадающим названиям экземпляров в одноимённых пакетах."""
        labels = {
            entry.instance_id: (node.name, self._instance_display_name(entry))
            for node in sets for entry in node.script_entries
        }
        counts = Counter(labels.values())
        return {
            instance_id: f"{name} ({instance_id})" if counts[package, name] > 1 else name
            for instance_id, (package, name) in labels.items()
        }

    def _deletion_routing_warnings(
        self, removed: List[ScriptSetEntryModel]
    ) -> List[str]:
        """Проверяет входящие ссылки из остающихся экземпляров во всех пакетах."""
        sets = self.set_manager.get_all_script_sets()
        labels = self._route_display_names(sets)
        removed_ids = {entry.instance_id for entry in removed}
        remaining = (
            (entry, node)
            for node in sets
            for entry in node.script_entries if entry.instance_id not in removed_ids
        )
        warnings = []
        for entry, node, arg_name, targets, unresolved in self._routing_arguments(remaining):
            for target_id in dict.fromkeys(targets):
                if target_id in removed_ids:
                    warnings.append(self.locale_manager.get(
                        "collection_widget.delete_entry.broken_link", package=node.name,
                        script=labels[entry.instance_id], arg=f"--{arg_name}", target=labels[target_id],
                    ))
            if unresolved:
                warnings.append(self.locale_manager.get(
                    "collection_widget.unresolved_transition", package=node.name,
                    script=labels[entry.instance_id], arg=f"--{arg_name}", value=unresolved,
                ))
        return warnings

    def _confirm_script_deletion(
        self, node: ScriptSetNodeModel, removed: List[ScriptSetEntryModel], has_children: bool
    ) -> bool:
        """Показывает состав удаления и последствия для переходов до изменения модели."""
        key = "collection_widget.delete_entry"
        branch = len(removed) > 1
        action = "delete_branch" if branch else "delete_from_set"
        title = "branch_title" if branch else "title"
        prompt = "branch_text" if branch else "text"
        summary = self.locale_manager.get(
            f"{key}.{prompt}", script_name=self._instance_display_name(removed[0]), set_name=node.name
        )
        summary += "\n" + self.locale_manager.get(f"{key}.count", count=len(removed))
        if has_children and not branch:
            summary += "\n" + self.locale_manager.get(f"{key}.promote")
        warnings = self._deletion_routing_warnings(removed)
        if warnings:
            summary += "\n\n" + self.locale_manager.get(f"{key}.warning")
        question = "branch_question" if branch else "question"
        dialog = RouteConfirmationDialog(
            self.get_main_window(), title=self.locale_manager.get(f"{key}.{title}"),
            summary=summary, issues=warnings, question=self.locale_manager.get(f"{key}.{question}"),
            action=self.locale_manager.get(f"collection_widget.context_menu.{action}"),
            cancel=self.locale_manager.get(f"{key}.cancel"), deleting=True,
        )
        return dialog.exec() == QDialog.DialogCode.Accepted

    def remove_script_from_active_set_node(
        self, instance_id: str, include_children: bool = False, set_id: Optional[str] = None
    ) -> bool:
        """Удаляет только те экземпляры, которые пользователь подтвердил в диалоге."""
        if self.is_busy():
            return False
        set_id = set_id or self.selected_set_node_id
        if not set_id:
            return False
        node = self.set_manager.get_set_node_by_id(set_id)
        if not node:
            return False
        branch = self.set_manager.get_script_branch(node.id, instance_id)
        if not branch or (include_children and len(branch) == 1):
            return False
        removed = branch if include_children else branch[:1]
        if not self._confirm_script_deletion(node, removed, has_children=len(branch) > 1):
            return False
        if self.is_busy() or self.set_manager.get_set_node_by_id(node.id) is not node:
            return False
        if self.set_manager.get_script_branch(node.id, instance_id, include_children) != removed:
            return False
        if not self.set_manager.remove_script_entry_from_set(node.id, instance_id, include_children):
            return False
        for entry in removed:
            self.script_run_statuses.pop(entry.instance_id, None)
        log_key = "script_branch_removed" if include_children else "script_removed_from_set"
        self.log_message_to_console.emit(
            "runner_info",
            self.locale_manager.get(
                f"user_actions.{log_key}", script_name=self._instance_display_name(removed[0]),
                set_name=node.name, count=len(removed),
            ),
        )
        self._request_collection_view_update(node.id)
        self.collection_dirty_state_changed.emit(True)
        return True

    def change_instance_indent(self, instance_id: str, delta: int):
        """Меняет только визуальную вложенность в активном наборе."""
        if self.is_busy() or not self.selected_set_node_id:
            return
        if self.set_manager.change_instance_indent(self.selected_set_node_id, instance_id, delta):
            self._request_collection_view_update(instance_id)
            self.collection_dirty_state_changed.emit(True)

    def _routing_arguments(
        self, entries: Iterable[Tuple[ScriptSetEntryModel, ScriptSetNodeModel]]
    ) -> Iterator[Tuple[ScriptSetEntryModel, ScriptSetNodeModel, str, List[str], str]]:
        """Разбирает активные цели переходов по текущему контексту без изменения аргументов."""
        snapshot = None
        for entry, node in entries:
            for name, arg in entry.command_line_args.items():
                if not arg.enabled or not self._is_instance_argument(entry, name):
                    continue
                value = ",".join(arg.value) if isinstance(arg.value, list) else arg.value
                if not isinstance(value, str) or not value:
                    continue
                if "{" in value:
                    if snapshot is None:
                        snapshot = {
                            key: var.model_dump(mode="python")
                            for key, var in self.set_manager.current_collection_model.context_data.items()
                        }
                    value = PySMContext._resolve_template_from_snapshot(value, snapshot)
                targets = [part.strip() for part in value.split(",") if part.strip()]
                unresolved = ""
                if "{" in value:
                    # Не считаем произвольный текст шаблоном перехода без подтверждения в паспорте.
                    info = self.get_script_info_by_id(entry.id)
                    if info and name in (info.command_line_args_meta or {}):
                        unresolved = value
                yield entry, node, name, targets, unresolved

    def _branch_routing_changes(
        self, source: ScriptSetNodeModel, destination: ScriptSetNodeModel,
        branch: List[ScriptSetEntryModel],
    ) -> List[str]:
        """Находит входящие и исходящие переходы, для которых меняется пакет цели."""
        moved = {entry.instance_id for entry in branch}
        # В третьих пакетах переходы к этим экземплярам остаются внешними.
        entries = {
            entry.instance_id: (entry, node)
            for node in (source, destination) for entry in node.script_entries
        }
        labels = self._route_display_names((source, destination))
        changes = []
        for entry, node, arg_name, targets, unresolved in self._routing_arguments(entries.values()):
            if unresolved:
                changes.append(self.locale_manager.get(
                    "collection_widget.unresolved_transition", package=node.name,
                    script=labels[entry.instance_id], arg=f"--{arg_name}", value=unresolved,
                ))
                continue
            # Как в SetRunnerOrchestrator, несколько целей всегда означают GOSUB.
            if len(targets) != 1 or targets[0] not in entries:
                continue
            target, target_set = entries[targets[0]]
            if (entry.instance_id in moved) == (target.instance_id in moved):
                continue
            if node.id != target_set.id:
                situation = "same_set"
            elif entry.instance_id in moved:
                situation = "target_stays"
            else:
                situation = "source_stays"
            changes.append(self.locale_manager.get(
                f"collection_widget.move_branch.{situation}",
                script=labels[entry.instance_id], arg=f"--{arg_name}", target=labels[target.instance_id],
                source=source.name, destination=destination.name,
            ))
        return changes

    def _confirm_branch_move(self, source: str, destination: str, changes: List[str]) -> bool:
        """Разрешает перенос только при явном подтверждении предупреждения."""
        key = "collection_widget.move_branch"
        dialog = RouteConfirmationDialog(
            self.get_main_window(), title=self.locale_manager.get(f"{key}.title"),
            summary=self.locale_manager.get(f"{key}.text", source=source, destination=destination),
            issues=changes, question=self.locale_manager.get(f"{key}.question"),
            action=self.locale_manager.get(f"{key}.move"), cancel=self.locale_manager.get(f"{key}.cancel"),
        )
        return dialog.exec() == QDialog.DialogCode.Accepted

    def move_script_branch_in_active_set(
        self, instance_id: str, parent_id: Optional[str], row: int,
        target_set_id: Optional[str] = None,
    ) -> bool:
        """Проверяет переходы до перемещения и восстанавливает выделение корня ветки."""
        if self.is_busy() or not self.selected_set_node_id:
            return False
        source = self.set_manager.get_set_node_by_id(self.selected_set_node_id)
        target = source if target_set_id is None else self.set_manager.get_set_node_by_id(target_set_id)
        if not source or not target:
            return False
        if source is not target:
            branch = self.set_manager.get_script_branch(source.id, instance_id)
            if not branch:
                return False
            changes = self._branch_routing_changes(source, target, branch)
            if changes and not self._confirm_branch_move(source.name, target.name, changes):
                return False
        if not self.set_manager.move_script_branch(source.id, instance_id, parent_id, row, target.id):
            return False
        self.set_active_script_set_node(target.id)
        if source is target:
            message = self.locale_manager.get("user_actions.script_reordered", set_name=target.name)
        else:
            message = self.locale_manager.get(
                "user_actions.script_branch_moved", source=source.name, destination=target.name
            )
        self.log_message_to_console.emit("runner_info", message)
        self._request_collection_view_update(instance_id)
        self.collection_dirty_state_changed.emit(True)
        return True

    def update_script_instance_in_active_set_node(
        self, updated_entry: ScriptSetEntryModel
    ):
        if not self.selected_set_node_id:
            return
        if self.set_manager.update_script_entry(
            self.selected_set_node_id, updated_entry
        ):
            script_info = self.get_script_info_by_id(updated_entry.id)
            script_name = updated_entry.name or (
                script_info.name if script_info else "..."
            )
            set_name = (
                self.selected_set_node_model.name
                if self.selected_set_node_model
                else "..."
            )
            self.log_message_to_console.emit(
                "runner_info",
                self.locale_manager.get(
                    "user_actions.script_params_updated",
                    script_name=script_name,
                    set_name=set_name,
                ),
            )
            self.script_instance_updated.emit(self.selected_set_node_id, updated_entry)
            self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)


    # 1. Блок: Новый метод show_settings_dialog
    # ==============================================================================
    @Slot()
    def show_settings_dialog(self):
        """
        Создает, настраивает и отображает модальный диалог настроек.
        """
        cfg = self.config_manager.config
        main_window = self.get_main_window() # Находим главное окно для родительства
        
        # Создаем диалог, передавая ему все необходимые зависимости
        dialog = SettingsDialog(
            config_model=cfg, 
            theme_manager=self.theme_manager,
            locale_manager=self.locale_manager, 
            parent=main_window
        )
        
        # Подключаемся к сигналу для live-preview смены темы
        dialog.theme_changed.connect(self._on_theme_changed_in_settings)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            settings_data = dialog.get_settings_data()
            if settings_data:
                self.apply_new_config(settings_data)

    # 2. Блок: Новый приватный слот для live-preview
    # ==============================================================================
    @Slot(str)
    def _on_theme_changed_in_settings(self, theme_name: str):
        """
        Слот для обработки смены темы в диалоге настроек в реальном времени.
        """
        if self.theme_manager.set_active_theme(theme_name):
            self.apply_application_theme()

    # 3. Блок: Новый вспомогательный метод для получения главного окна
    # ==============================================================================
    def get_main_window(self) -> Optional[QWidget]:
        """Находит и возвращает экземпляр MainWindow."""
        # QApplication.topLevelWidgets() возвращает все окна верхнего уровня
        for widget in QApplication.topLevelWidgets():
            if isinstance(widget, QMainWindow):
                return widget
        return None

    @Slot(dict)
    def _on_ipc_context_update(self, update_data: dict):
        """Мгновенно обновляет контекст в оперативной памяти PySM без пометки коллекции как грязной."""
        action = update_data.get("action")
        current_context = self.set_manager.current_collection_model.context_data
        is_changed = False

        if action == "set":
            key = update_data.get("key")
            val = update_data.get("value")
            var_type = update_data.get("var_type", "string")
            
            if key:
                if key in current_context:
                    current_context[key].value = val
                    current_context[key].type = var_type
                else:
                    from .models import ContextVariableModel
                    current_context[key] = ContextVariableModel(type=var_type, value=val)
                is_changed = True
                
        elif action == "remove":
            keys = update_data.get("keys",[])
            for k in keys:
                if k in current_context:
                    del current_context[k]
                    is_changed = True

        if is_changed and self.current_orchestrator:
            # Заставляем UI (ContextEditorWidget) обновить таблицу в реальном времени!
            self.current_orchestrator.context_reloaded.emit()


    def run_script_set(
        self,
        set_node_id: str,
        run_mode: str,
        selected_instance_id: Optional[str] = None,
        continue_on_error: bool = False,
    ):
        if self.is_busy():
            return

        set_node = self.set_manager.get_set_node_by_id(set_node_id)
        if not set_node:
            return

        collection_path = self.set_manager.current_collection_file_path
        if not collection_path:
            self.status_message_updated.emit(
                self.locale_manager.get("collection_widget.run_tooltip_save_first")
            )
            return
        
        # --- НАЧАЛО ИЗМЕНЕНИЙ ---
        # Вся логика подготовки контекста УДАЛЕНА отсюда.
        # Мы просто получаем путь к файлу контекста.
        try:
            context_file_path = self.set_manager._get_context_file_path(collection_path)
        except Exception as e:
            logger.error(f"Не удалось определить путь к файлу контекста: {e}", exc_info=True)
            return
        
        self.script_run_statuses.clear()


        # Создаем оркестратор, передавая ему все необходимые зависимости.
        self.current_orchestrator = SetRunnerOrchestrator(
            set_node=set_node,
            run_mode=run_mode,
            continue_on_error=continue_on_error,
            get_script_info_func=self.get_script_info_by_id,
            config_manager=self.config_manager,
            theme_manager=self.theme_manager,
            locale_manager=self.locale_manager,
            context_file_path=context_file_path,
            selected_instance_id=selected_instance_id,
            get_set_manager_func=lambda: self.set_manager, # <--- ДОБАВЛЕНО (Лямбда для доступа)
        )
        
        # Подключаем новый сигнал (уже был, но мы сменили его логику в оркестраторе)
        self.current_orchestrator.context_reloaded.connect(self._request_collection_view_update)

        # Подключение сигналов остается прежним
        self.current_orchestrator.log_message.connect(self.log_message_to_console)
        self.current_orchestrator.clear_console.connect(self.clear_console_request)
        self.current_orchestrator.run_started.connect(self.set_run_started)

        # Теперь используем наши новые слоты-перехватчики
        self.current_orchestrator.instance_status_changed.connect(
            self._on_orchestrator_instance_status_changed
        )
        self.current_orchestrator.context_reloaded.connect(
            self._on_orchestrator_context_reloaded
        )
        self.current_orchestrator.context_ipc_update_received.connect( # <--- ДОБАВЛЕНО
            self._on_ipc_context_update
        )
        
        self.current_orchestrator.progress_updated.connect(self.script_progress_updated)
        self.current_orchestrator.app_state_changed.connect(self._set_app_state)
        self.current_orchestrator.run_completed.connect(self._on_orchestrator_finished)
        self.current_orchestrator.run_stopped.connect(self._on_orchestrator_finished)

        # Запускаем оркестратор
        self.current_orchestrator.start()
        # --- КОНЕЦ ИЗМЕНЕНИЙ ---

    @Slot(str, bool)
    def _on_orchestrator_finished(self, set_name: str, success: Optional[bool] = None):
        # --- НАЧАЛО ИЗМЕНЕНИЙ ---
        # КОММЕНТАРИЙ: Перезагружаем контекст здесь, когда все операции завершены.
        uses_runtime_context = bool(
            self.current_orchestrator
            and getattr(self.current_orchestrator, "uses_runtime_context", False)
        )
        if self.set_manager.current_collection_file_path and not uses_runtime_context:
            self.set_manager.reload_context_from_file()
        # --- КОНЕЦ ИЗМЕНЕНИЙ ---
        if success is not None:
            self.set_run_completed.emit(set_name, success)
        else:
            self.set_run_stopped.emit(set_name)

        if self.current_orchestrator:
            self.current_orchestrator.deleteLater()
            self.current_orchestrator = None

        # ВАЖНО: Сбрасываем состояние в IDLE после завершения
        self._set_app_state(AppState.IDLE)

    @Slot(str, object)
    def _on_orchestrator_instance_status_changed(self, instance_id: str, status: Optional[ScriptRunStatus]):
        """Сохраняет статус в словарь контроллера перед отправкой в UI."""
        if status is None:
            self.script_run_statuses.pop(instance_id, None)
        else:
            self.script_run_statuses[instance_id] = status
        # Пробрасываем сигнал дальше в виджеты
        self.script_instance_status_changed.emit(instance_id, status)

    @Slot()
    def _on_orchestrator_context_reloaded(self):
        """Тихо обновляет контекст в памяти без перерисовки всего дерева UI."""
        uses_runtime_context = bool(
            self.current_orchestrator
            and getattr(self.current_orchestrator, "uses_runtime_context", False)
        )
        if self.set_manager.current_collection_file_path and not uses_runtime_context:
            self.set_manager.reload_context_from_file()


    def proceed_to_next_script_in_set_step(self):
        if self.current_orchestrator and self.is_waiting_for_next_step():
            self.current_orchestrator.proceed_to_next_step()

    def stop_current_set_run(self):
        if self.current_orchestrator:
            self.current_orchestrator.stop()

    def get_script_info_by_id(self, script_id: str) -> Optional[ScriptInfoModel]:
        return self._scripts_by_id_cache.get(script_id)

    def get_set_node_display_name_by_id(self, node_id: Optional[str]) -> str:
        if not node_id:
            return self.locale_manager.get("general.not_applicable")
        node = self.set_manager.get_node_by_id(node_id)
        return (
            node.name
            if node
            else self.locale_manager.get("general.id_format", id=node_id)
        )

    def get_known_args_with_details(
        self,
    ) -> Dict[str, List[tuple[str, ScriptArgMetaDetailModel]]]:
        unique_script_ids_in_collection = set()

        def find_script_entries(nodes: List[SetHierarchyNodeType]):
            for node in nodes:
                if isinstance(node, ScriptSetNodeModel):
                    for entry in node.script_entries:
                        unique_script_ids_in_collection.add(entry.id)
                elif isinstance(node, SetFolderNodeModel) and node.children:
                    find_script_entries(node.children)

        find_script_entries(self.set_manager.current_collection_model.root_nodes)
        args_meta_dict: Dict[str, List[tuple[str, ScriptArgMetaDetailModel]]] = {}
        for script_id in unique_script_ids_in_collection:
            script_info = self.get_script_info_by_id(script_id)
            if (
                script_info
                and script_info.passport_valid
                and script_info.command_line_args_meta
            ):
                for arg_name, meta in script_info.command_line_args_meta.items():
                    if arg_name.startswith("__"):
                        continue
                    if arg_name not in args_meta_dict:
                        args_meta_dict[arg_name] = []
                    args_meta_dict[arg_name].append((script_info.name, meta))
        return args_meta_dict

    def is_busy(self) -> bool:
        # Этот метод больше не нужен, т.к. мы управляем UI через смену состояний,
        # но оставим его для совместимости, если где-то используется.
        return self._app_state != AppState.IDLE

    def is_waiting_for_next_step(self) -> bool:
        return self._app_state == AppState.SET_RUNNING_STEP_WAIT

    # 1. БЛОК: Новый слот export_set_requested
    # ==============================================================================
    @Slot(str)
    def export_set_requested(self, node_id: str):
        """
        Обрабатывает запрос на экспорт набора скриптов.
        Открывает диалог сохранения файла и сохраняет набор в JSON.
        """
        set_node = self.set_manager.get_set_node_by_id(node_id)
        if not set_node:
            logger.warning(
                self.locale_manager.get(
                    "app_controller.log_warning.export_node_not_found", node_id=node_id
                )
            )
            return

        # --- НАЧАЛО ИЗМЕНЕНИЙ ВНУТРИ БЛОКА ---
        # Используем новое расширение .set и новую директорию по умолчанию
        suggested_filename = f"{set_node.name}.set"
        start_dir = self.snippets_dir

        file_path, _ = QFileDialog.getSaveFileName(
            self.get_main_window(),
            self.locale_manager.get("app_controller.file_dialog.export_set_title"),
            str(start_dir / suggested_filename),
            self.locale_manager.get("app_controller.file_dialog.snippet_filter"), # Используем новый фильтр
        )
        # --- КОНЕЦ ИЗМЕНЕНИЙ ВНУТРИ БЛОКА ---

        if not file_path:
            return

        json_data = self.set_manager.export_set_node(node_id)
        if json_data:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(json_data)
                self.log_message_to_console.emit(
                    "runner_info",
                    self.locale_manager.get(
                        "user_actions.set_exported", name=set_node.name, path=file_path
                    ),
                )
            except Exception as e:
                logger.error(
                    self.locale_manager.get(
                        "app_controller.log_error.export_save_failed", path=file_path, error=e
                    ), 
                    exc_info=True
                )
                QMessageBox.critical(
                    self.get_main_window(),
                    self.locale_manager.get("general.error_title"),
                    self.locale_manager.get(
                        "app_controller.message_box.export_save_failed", path=file_path, error=e
                    ),
                )
        else:
            QMessageBox.critical(
                self.get_main_window(),
                self.locale_manager.get("general.error_title"),
                self.locale_manager.get("app_controller.message_box.export_failed"),
            )

    # 3. БЛОК: Изменения в слоте import_set_requested
    # ==============================================================================
    @Slot(str)
    def import_set_requested(self, parent_folder_id: str):
        """
        Обрабатывает запрос на импорт набора скриптов.
        Открывает диалог выбора файла и импортирует набор.
        """
        # --- НАЧАЛО ИЗМЕНЕНИЙ ВНУТРИ БЛОКА ---
        # Используем новую директорию по умолчанию и новый фильтр
        start_dir = self.snippets_dir
        
        file_path, _ = QFileDialog.getOpenFileName(
            self.get_main_window(),
            self.locale_manager.get("app_controller.file_dialog.import_set_title"),
            str(start_dir),
            self.locale_manager.get("app_controller.file_dialog.snippet_filter"), # Используем новый фильтр
        )
        # --- КОНЕЦ ИЗМЕНЕНИЙ ВНУТРИ БЛОКА ---

        if not file_path:
            return

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                json_data = f.read()

            imported_node = self.set_manager.import_set_node(json_data, parent_folder_id)
            if imported_node:
                self.log_message_to_console.emit(
                    "runner_info",
                    self.locale_manager.get(
                        "user_actions.set_imported",
                        name=imported_node.name,
                        path=file_path,
                    ),
                )
                self._request_collection_view_update(imported_node.id)
                self.collection_dirty_state_changed.emit(self.set_manager.is_dirty)
            else:
                QMessageBox.critical(
                    self.get_main_window(),
                    self.locale_manager.get("general.error_title"),
                    self.locale_manager.get("app_controller.message_box.import_failed"),
                )

        except Exception as e:
            logger.error(
                self.locale_manager.get(
                    "app_controller.log_error.import_read_failed", path=file_path, error=e
                ), 
                exc_info=True
            )
            QMessageBox.critical(
                self.get_main_window(),
                self.locale_manager.get("general.error_title"),
                self.locale_manager.get(
                    "app_controller.message_box.import_read_failed", path=file_path, error=e
                ),
            )
            
    # ==============================================================================
    # БЛОК: Управление избранным (Quick Access)
    # ==============================================================================
    def toggle_script_favorite(self, instance_id: str, icon_name: str = "STAR", icon_color: Optional[str] = None):
        is_added = self.set_manager.toggle_favorite(instance_id, icon_name, icon_color)
        msg_key = "user_actions.favorite_added" if is_added else "user_actions.favorite_removed"
        self.log_message_to_console.emit("runner_info", self.locale_manager.get(msg_key))
        self.favorites_updated.emit()
        self.collection_dirty_state_changed.emit(True)

    def change_favorite_icon(self, instance_id: str, icon_name: str, icon_color: Optional[str] = None):
        if self.set_manager.update_favorite_icon(instance_id, icon_name, icon_color):
            self.favorites_updated.emit()
            self.collection_dirty_state_changed.emit(True)
