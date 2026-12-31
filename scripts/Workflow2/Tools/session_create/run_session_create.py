"""Создание рабочих папок фотосессии и альбома из шаблонов PySM."""

# --- Блок 1: Импорты ---
# ==============================================================================
import argparse
import os
import pathlib
import re
import shutil
import sys
import logging
from argparse import Namespace
from html import escape

try:
    from pysm_lib import pysm_context
    from pysm_lib.pysm_context import ConfigResolver
    from pysm_lib.pysm_report_api import ResourceNode, StandardTreeBuilder
    IS_MANAGED_RUN = True
except ImportError:
    IS_MANAGED_RUN = False
    pysm_context = None
    ConfigResolver = None


# --- Блок 2: Константы ---
# ==============================================================================
SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
TEMPLATE_BASE_DIR_NAME = "_TEMPLATE_"
TEMPLATE_SESSION_DIR_NAME = "_TEMPLATE_SESSION_"
TEMPLATE_ALBUM_DIR_NAME = "_TEMPLATE_ALBUM_"
TEMPLATE_SESSION_FILE_NAME_BASE = "_TEMPLATE_SESSION_"
COSESSIONDB_EXT = ".cosessiondb"

INVALID_FOLDER_NAME_CHARS = r'[\<\>\:\"\/\\\|\?\*]'
RESERVED_FOLDER_NAMES = {
    ".", "..", "con", "prn", "aux", "nul", 
    "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9", 
    "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9"
}

logging.basicConfig(
    level=logging.INFO,
    #format="[%(levelname)s] %(message)s",
    format="%(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# --- Блок 3: Вспомогательные функции ---
# ==============================================================================
def is_valid_foldername(name: str) -> tuple[bool, str]:
    """Проверяет корректность имени для создания папки."""
    if not isinstance(name, str) or not name.strip():
        return False, "Имя не может быть пустым."
    if re.search(INVALID_FOLDER_NAME_CHARS, name):
        return False, f"Имя содержит недопустимые символы: <>:\"/\\|?*"
    if name.strip().lower() in RESERVED_FOLDER_NAMES:
        return False, f"Имя '{name}' зарезервировано системой."
    return True, ""


def check_unresolved_macros(value: str, param_name: str) -> None:
    """Проверяет, остались ли неразрешенные макросы {имя_переменной} в строке."""
    if isinstance(value, str) and re.search(r'\{.*\}', value):
        logger.error(f"ОШИБКА: Параметр '{param_name}' содержит неразрешенный макрос: {value}")
        sys.exit(1)


def get_copy_function(overwrite: bool):
    """
    Возвращает функцию копирования файлов (callback для shutil.copytree),
    которая учитывает флаг перезаписи существующих файлов.
    """
    def _copy_func(src, dst, *, follow_symlinks=True):
        if not overwrite and os.path.exists(dst):
            logger.debug(f"    Пропуск существующего файла: <i>{os.path.basename(dst)}</i>")
            return dst
        return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
    return _copy_func


def copy_template_structure(
    template_src_dir: pathlib.Path,
    target_dir: pathlib.Path,
    overwrite_files: bool,
    template_name: str,
    existed_before: dict[pathlib.Path, bool],
) -> None:
    """
    Копирует шаблон структуры папок в целевую директорию.
    Безопасно обрабатывает слияние с существующей директорией.
    """
    if not template_src_dir.is_dir():
        logger.error(f"ОШИБКА: Папка шаблона {template_name} не найдена: {template_src_dir}")
        sys.exit(1)

    def record_folder(source: str, _names: list[str]) -> list[str]:
        """Запоминает состояние папки перед созданием, ничего не исключая из копирования."""
        destination = target_dir / pathlib.Path(source).relative_to(template_src_dir)
        # Оба шаблона могут создавать одну папку. Важно состояние до первого копирования.
        if destination not in existed_before:
            existed_before[destination] = os.path.isdir(destination)
        return []

    dir_already_existed = target_dir.exists()

    try:
        # dirs_exist_ok=True позволяет сливать содержимое папок, если они уже существуют (Python 3.8+)
        shutil.copytree(
            template_src_dir,
            target_dir,
            dirs_exist_ok=True,
            ignore=record_folder,
            copy_function=get_copy_function(overwrite_files)
        )
        logger.debug(f"  Структура папок {template_name} успешно скопирована в: {target_dir}")

    except Exception as e:
        logger.error(f"ОШИБКА при копировании структуры {template_name}: {e}")
        
        # Безопасный откат: удаляем только если мы сами создали папку на этом запуске
        if not dir_already_existed and target_dir.exists():
            logger.info(f"  Выполняется откат: удаление незавершенной папки {target_dir}", file=sys.stderr)
            shutil.rmtree(target_dir, ignore_errors=True)
        sys.exit(1)


def build_ui_report(
    session_dir: pathlib.Path,
    album_dir: pathlib.Path,
    existed_before: dict[pathlib.Path, bool],
    errors: int,
) -> None:
    """Показывает только папки из скопированных шаблонов, сохраняя их вложенность."""
    if session_dir == album_dir:
        labels = {session_dir: "Фотосессия<br>и альбом"}
    else:
        labels = {
            session_dir: "Папка<br>фотосессии",
            album_dir: "Папка<br>альбома",
        }

    nodes = {
        path: ResourceNode(
            labels.get(path, escape(path.name)), path, "folder",
            "Уже существовала" if existed else "Создана",
        )
        for path, existed in existed_before.items()
    }
    roots = []
    for path, node in nodes.items():
        if path.parent in nodes:
            nodes[path.parent].children.append(node)
        else:
            roots.append(node)
    for node in nodes.values():
        node.children.sort(key=lambda child: child.path.name.casefold())

    existing = sum(existed_before.values())
    builder = StandardTreeBuilder(icon_size=28)
    summary = (
        f'<div style="color: {builder.theme.text_main};">'
        f"Фотосессия: <b>{escape(session_dir.name)}</b><br>"
        f"Создано папок: <b>{len(nodes) - existing}</b>, уже существовало: <b>{existing}</b>, "
        f"ошибок: <b>{errors}</b>.</div>"
    )
    try:
        builder.add_section("<br>Рабочие папки и файлы", roots)
    except (OSError, RuntimeError) as error:
        pysm_context.log_html(f"{summary}Не удалось показать структуру папок: {escape(str(error))}")
        return
    pysm_context.log_html(summary + builder.get_html())


# --- Блок 4: Получение конфигурации ---
# ==============================================================================
def get_config() -> Namespace:
    """
    Определяет аргументы скрипта и получает их значения с помощью ConfigResolver.
    """
    parser = argparse.ArgumentParser(
        description="Создает структуру рабочих папок из шаблонов (C1 Session, Album PSD).",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--wf_session_name", type=str, default="{wf_session_name}", help="Имя для новой сессии (например, имя класса).")
    parser.add_argument("--wf_raw_path", type=str, default="{wf_raw_path}", help="Базовый путь к RAW (используется как default для psd).")
    parser.add_argument("--wf_session_path", type=str, default="{wf_session_path}", help="Папка, в которой будет создана сессия C1.")
    parser.add_argument("--wf_psd_path", type=str, default="{wf_raw_path}", help="Папка, в которой будет создана структура Альбома (PSD).")
    
    # Флаги для управления перезаписью файлов (по умолчанию False)
    parser.add_argument("--wf_overwrite_session", action="store_true", help="Перезаписывать существующие файлы шаблона сессии C1.")
    parser.add_argument("--wf_overwrite_album", action="store_true", help="Перезаписывать существующие файлы шаблона Альбома PSD.")

    resolver = ConfigResolver(parser)
    return resolver.resolve_all()


# --- Блок 5: Основная логика скрипта ---
# ==============================================================================
def main():
    """Основной рабочий процесс скрипта."""
    if not IS_MANAGED_RUN:
        sys.exit("Для создания фотосессии требуется окружение PySM.")
    logger.info("<b>СОЗДАНИЕ СТРУКТУРЫ РАБОЧИХ ПАПОК</b><br>")
    # 5.1. Получение и валидация параметров
    # --------------------------------------------------------------------------
    logger.debug("<b>Получение и валидация параметров</b>")
    config = get_config()

    # Проверка на наличие неразрешенных макросов {переменная}
    check_unresolved_macros(config.wf_session_name, "wf_session_name")
    check_unresolved_macros(config.wf_session_path, "wf_session_path")
    check_unresolved_macros(config.wf_psd_path, "wf_psd_path")

    # Валидация имени сессии
    is_valid, reason = is_valid_foldername(config.wf_session_name)
    if not is_valid:
        logger.error(f"ОШИБКА: Некорректное имя сессии/папки: {reason}")
        sys.exit(1)

    # Валидация существования базовых директорий на диске
    target_session_base = pathlib.Path(config.wf_session_path)
    target_psd_base = pathlib.Path(config.wf_psd_path)

    if not target_session_base.is_dir():
        logger.error(f"ОШИБКА: Корневая папка для исходных файлов не существует: {target_session_base}")
        sys.exit(1)
        
    if not target_psd_base.is_dir():
        logger.error(f"ОШИБКА: Корневая папка для PSD и INDD файлов не существует: {target_psd_base}")
        sys.exit(1)

    logger.debug(f"Имя новой структуры: {config.wf_session_name}")
    logger.debug(f"Корневая папка для исходных файлов: {target_session_base}")
    (f"Корневая папка для PSD и INDD файлов: {target_psd_base}")
    logger.debug(f"Флаги перезаписи: файлы фотосессии={config.wf_overwrite_session}, файлы альбома={config.wf_overwrite_album}")

    # 5.2. Создание структуры сессии C1
    # --------------------------------------------------------------------------
    existed_before: dict[pathlib.Path, bool] = {}
    errors = 0
    template_session_path = SCRIPT_DIR / TEMPLATE_BASE_DIR_NAME / TEMPLATE_SESSION_DIR_NAME
    final_session_path = target_session_base / config.wf_session_name

    if config.wf_overwrite_session:
        logger.info("⚠️ <i>Разрешена перезапись файлов фотосессии из шаблона.</i>")
    copy_template_structure(
        template_src_dir=template_session_path,
        target_dir=final_session_path,
        overwrite_files=config.wf_overwrite_session,
        template_name="Source Folder",
        existed_before=existed_before,
    )

    # Переименование файла базы данных сессии C1
    try:
        original_db_file = final_session_path / (TEMPLATE_SESSION_FILE_NAME_BASE + COSESSIONDB_EXT)
        target_db_file = final_session_path / (config.wf_session_name + COSESSIONDB_EXT)
        
        if original_db_file.exists():
            if target_db_file.exists() and not config.wf_overwrite_session:
                logger.debug(f"Файл <i>{target_db_file.name}</i> уже существует.")
                original_db_file.unlink() # Удаляем остаток шаблона, чтобы не мусорить
            else:
                if target_db_file.exists():
                    target_db_file.unlink() # Безопасное удаление перед переименованием (перезапись)
                original_db_file.rename(target_db_file)
                logger.debug(f"Файл <i>_TEMPLATE_SESSION_.cosessiondb</i> переименован в: <i>{target_db_file.name}</i>")
    except Exception as e:
        errors += 1
        logger.error(f"ОШИБКА при переименовании файла БД сессии: {e}")
        # Не прерываем весь скрипт, так как папки уже скопированы, но логируем ошибку


    # 5.3. Создание структуры Альбома (PSD)
    # --------------------------------------------------------------------------
    template_album_path = SCRIPT_DIR / TEMPLATE_BASE_DIR_NAME / TEMPLATE_ALBUM_DIR_NAME
    final_album_path = target_psd_base / config.wf_session_name

    if config.wf_overwrite_album:
        logger.info("⚠️ <i>Разрешена перезапись файлов альбома из шаблона.</i>")
    copy_template_structure(
        template_src_dir=template_album_path,
        target_dir=final_album_path,
        overwrite_files=config.wf_overwrite_album,
        template_name="Album Folder",
        existed_before=existed_before,
    )
    build_ui_report(final_session_path, final_album_path, existed_before, errors)
    sys.exit(0)


# --- Блок 6: Точка входа ---
# ==============================================================================
if __name__ == "__main__":
    main()
