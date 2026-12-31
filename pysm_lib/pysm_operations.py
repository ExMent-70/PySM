# pysm_lib/pysm_operations.py

"""
Этот модуль является частью API PyScriptManager и предоставляет
высокоуровневые функции для выполнения файловых операций.
"""

# 1. БЛОК: Импорты
# ==============================================================================
import concurrent.futures
import fnmatch
from html import escape
import pathlib
import re
import shutil
import stat
import sys
import os
import uuid


# Импортируем зависимые компоненты из нашей же библиотеки
from .pysm_progress_reporter import tqdm
from . import pysm_context
from .pysm_icons import icons
from .pysm_report_api import ResourceNode, StandardTreeBuilder
from .pysm_theme_api import theme_api


def _log_operation_report(
    source_dir: pathlib.Path,
    source_description: str,
    summary: str,
    *,
    dest_dir: pathlib.Path | None = None,
    dest_description: str = "",
) -> None:
    """Выводит сводку и таблицу рабочих папок в формате raw2jpeg."""
    # Перемещение и удаление могут убрать опустевшую исходную папку.
    folders = [
        ResourceNode("Исходная<br>папка", source_dir, "folder", source_description, is_critical=False)
    ]
    if dest_dir is not None:
        folders.append(
            ResourceNode("Целевая<br>папка", dest_dir, "folder", dest_description, is_critical=False)
        )
    _log_resource_report(summary, folders)


def _log_resource_report(summary: str, resources: list[ResourceNode]) -> None:
    """Выводит сводку и стандартную таблицу файлов или папок в консоль PySM."""
    builder = StandardTreeBuilder(icon_size=28)
    summary_html = f'<div style="color: {builder.theme.text_main};">{summary}</div>'
    try:
        builder.add_section("<br>Рабочие папки и файлы", resources)
    except (OSError, RuntimeError) as error:
        # Доступ к пути может пропасть после завершения файловой операции.
        pysm_context.log_html(
            f"{summary_html}{icons.WARNING()} Не удалось показать рабочие папки и файлы: {escape(str(error))}"
        )
        return
    pysm_context.log_html(summary_html + builder.get_html())


def _found_files_line(action: str, found: int, patterns: list[str]) -> str:
    """Показывает число найденных файлов и маски поиска."""
    return f"Найдено файлов для {action}: <b>{found} ({escape(', '.join(patterns))})</b><br>"


# 2. БЛОК: Приватные вспомогательные функции для `perform_directory_operation`
# ==============================================================================
def _get_unique_path_for_dir_op(path: pathlib.Path) -> pathlib.Path:
    """Генерирует уникальный путь, если исходный уже существует."""
    if not path.exists():
        return path
    parent, stem, ext = path.parent, path.stem, path.suffix
    i = 1
    while True:
        new_path = parent / f"{stem} ({i}){ext}"
        if not new_path.exists():
            return new_path
        i += 1


def _process_dir_item(
    source_path: pathlib.Path,
    source_root: pathlib.Path,
    dest_root: pathlib.Path,
    mode: str,
    on_conflict: str,
) -> tuple[str, str]:
    """Обрабатывает один файл в рамках операции с директорией."""
    try:
        relative_path = source_path.relative_to(source_root)
        dest_path = dest_root / relative_path
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        if dest_path.exists():
            if on_conflict == "skip":
                return "skipped", f"{relative_path}"
            elif on_conflict == "rename":
                dest_path = _get_unique_path_for_dir_op(dest_path)

        if mode == "copy":
            shutil.copy2(source_path, dest_path)
        else:
            shutil.move(str(source_path), str(dest_path))
        return "success", f"{relative_path}"
    except Exception as e:
        return "error", f"ERROR on {source_path.name}: {e}"


def _cleanup_empty_dirs(path_to_clean: pathlib.Path) -> int:
    """
    Рекурсивно удаляет все пустые поддиректории, включая те,
    которые становятся пустыми после удаления их дочерних элементов.
    """
    cleaned_count = 0
    # Собираем все директории внутри path_to_clean
    all_dirs = [d[0] for d in os.walk(str(path_to_clean))]
    
    # Сортируем их по длине пути в обратном порядке (от самых глубоких к корню)
    # Это гарантирует, что мы сначала удалим дочерние пустые папки
    all_dirs.sort(key=len, reverse=True)

    for dirpath in all_dirs:
        try:
            # os.rmdir() сработает, только если директория пуста
            os.rmdir(dirpath)
            cleaned_count += 1
        except OSError:
            # Игнорируем ошибку, если директория не пуста
            continue

    return cleaned_count


# 3. БЛОК: Приватные вспомогательные функции для `perform_batch_rename_operation`
# ==============================================================================
_WINDOWS_INVALID_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _sanitize_windows_filename(filename: str, replacement: str = "_") -> str:
    """Заменяет символы, которые нельзя использовать в имени файла Windows."""
    safe_name = _WINDOWS_INVALID_FILENAME_CHARS.sub(replacement, filename)
    safe_name = safe_name.rstrip(" .")
    return safe_name


def _format_batch_rename_index(index: int, digits: int) -> str:
    """Форматирует порядковый номер для шаблона переименования."""
    if digits <= 0:
        return str(index)
    return str(index).zfill(digits)


def _render_batch_rename_template(
    template: str,
    source_path: pathlib.Path,
    index: int,
    index_digits: int,
    prefix: str,
    suffix: str,
    lowercase_extension: bool,
) -> str:
    """Подставляет внутренние токены batch rename в имя файла."""
    ext = source_path.suffix.lower() if lowercase_extension else source_path.suffix
    replacements = {
        "%index%": _format_batch_rename_index(index, index_digits),
        "%stem%": source_path.stem,
        "%name%": source_path.name,
        "%ext%": ext,
        "%prefix%": prefix or "",
        "%suffix%": suffix or "",
    }
    rendered = template
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)
    return rendered


def _get_batch_rename_path_key(path: pathlib.Path) -> str:
    """Возвращает регистронезависимый абсолютный ключ без обращения к диску."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _get_unique_path_for_batch_rename(
    path: pathlib.Path,
    assigned_targets: set[str],
    existing_paths: set[str],
) -> tuple[pathlib.Path, str]:
    """Подбирает свободное имя с учётом файлов и уже назначенных целей."""
    parent, stem, ext = path.parent, path.stem, path.suffix
    index = 1
    while True:
        candidate = parent / f"{stem} ({index}){ext}"
        candidate_key = _get_batch_rename_path_key(candidate)
        if (
            candidate_key not in assigned_targets
            and candidate_key not in existing_paths
        ):
            return candidate, candidate_key
        index += 1


def _scan_batch_rename_directory(directory: pathlib.Path) -> set[str]:
    """Одним проходом получает ключи всех занятых имён в каталоге."""
    with os.scandir(directory) as entries:
        return {
            _get_batch_rename_path_key(pathlib.Path(entry.path))
            for entry in entries
        }


# 4. БЛОК: Публичная функция API для операций с директориями
# ==============================================================================
def _recycle_path(path: pathlib.Path) -> None:
    """Отправляет один объект в корзину Windows без безвозвратного удаления."""
    if sys.platform != "win32":
        raise OSError("Отправка в корзину поддерживается только в Windows.")
    import pythoncom
    from win32com.shell import shell

    pythoncom.CoInitializeEx(pythoncom.COINIT_APARTMENTTHREADED)
    try:
        absolute_path = path.absolute()
        parent = shell.SHCreateItemFromParsingName(
            str(absolute_path.parent), None, shell.IID_IShellItem
        )
        item = shell.SHCreateItemFromParsingName(
            str(absolute_path), None, shell.IID_IShellItem
        )
        recycle_bin = shell.SHCreateItemFromParsingName(
            "shell:RecycleBinFolder", None, shell.IID_IShellItem
        )
        transfer = parent.BindToHandler(
            None, shell.BHID_Transfer, shell.IID_ITransferSource
        )
        _, recycled_item = transfer.RecycleItem(item, recycle_bin, 0)
        if recycled_item is None or path.exists():
            raise OSError(f"Windows не подтвердила отправку в корзину: {path}")
    finally:
        pythoncom.CoUninitialize()


def perform_directory_operation(
    source_dir_str: str,
    dest_dir_str: str | None,
    mode: str,
    on_conflict: str,
    threads: int,
    copy_base_folder: bool,
    include_patterns: list[str],
    *,
    show_delete_report: bool = False,
) -> int:
    """
    Копирует, перемещает или удаляет файлы исходной директории по маскам.

    В режиме delete подходящие файлы отправляются в корзину рекурсивно.
    Пустые директории удаляются после файлов, ссылки сохраняются.
    Маски задают только имя файла. Для вложенных вызовов удаления по умолчанию
    сохраняется краткий журнал, а show_delete_report включает таблицу папок.

    :return: 0 при успехе, 1 при наличии ошибок.
    """
    text_main = theme_api.get_parsed_style("script_stdout", default="color: #2c3e50")
    text_color = text_main.get("color")
    name_style = f"color: {text_color};"
    icon_error = icons.ERROR()
    icon_ok = icons.OK()
    icon_warning = icons.WARNING()

    if mode == "delete":
        print("<b>УДАЛЕНИЕ ФАЙЛОВ ПО МАСКЕ</b>" + ("<br>" if show_delete_report else ""))
        found = None
        recycled_files = recycled_dirs = errors = 0
        try:
            if not source_dir_str or not source_dir_str.strip():
                raise ValueError("Путь удаляемой папки не задан.")
            source_dir = pathlib.Path(source_dir_str)
            resolved_source = source_dir.resolve()
            if resolved_source == resolved_source.parent:
                raise ValueError("Удаление корня диска или сетевого ресурса запрещено.")
            # Не позволяем удалить цель ссылки вместо явно указанной папки.
            attributes = getattr(source_dir.lstat(), "st_file_attributes", 0)
            if source_dir.is_symlink() or attributes & 0x400:
                raise ValueError("Удаление папки-ссылки или точки соединения запрещено.")
            if not source_dir.is_dir():
                raise NotADirectoryError(f"Исходная папка не найдена: {source_dir}")
            if not include_patterns or any(
                not isinstance(pattern, str) or not pattern.strip()
                or pattern in (".", "..") or "/" in pattern or "\\" in pattern
                or ":" in pattern
                for pattern in include_patterns
            ):
                raise ValueError("Укажите непустые маски имён файлов без путей.")

            def raise_walk_error(error):
                raise error

            files = []
            directories = []
            for directory, subdirs, filenames in os.walk(
                source_dir, followlinks=False, onerror=raise_walk_error
            ):
                directory_path = pathlib.Path(directory)
                directories.append(directory_path)
                safe_subdirs = []
                for name in subdirs:
                    child = directory_path / name
                    metadata = child.lstat()
                    if not stat.S_ISLNK(metadata.st_mode) and not (
                        getattr(metadata, "st_file_attributes", 0) & 0x400
                    ):
                        safe_subdirs.append(name)
                subdirs[:] = safe_subdirs
                for name in filenames:
                    if any(fnmatch.fnmatch(name, pattern) for pattern in include_patterns):
                        candidate = directory_path / name
                        metadata = candidate.lstat()
                        if stat.S_ISREG(metadata.st_mode) and not (
                            getattr(metadata, "st_file_attributes", 0) & 0x400
                        ):
                            files.append(candidate)

            found = len(files)
            for candidate in files:
                # Повторно проверяем тип перед удалением найденного файла.
                metadata = candidate.lstat()
                if not stat.S_ISREG(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400:
                    raise ValueError(f"Файл изменился или является ссылкой: {candidate}")
                _recycle_path(candidate)
                recycled_files += 1

            for directory in reversed(directories):
                metadata = directory.lstat()
                if not stat.S_ISDIR(metadata.st_mode) or getattr(metadata, "st_file_attributes", 0) & 0x400:
                    raise ValueError(f"Папка изменилась или является ссылкой: {directory}")
                with os.scandir(directory) as entries:
                    is_empty = next(entries, None) is None
                if is_empty:
                    _recycle_path(directory)
                    recycled_dirs += 1
                    pysm_context.log_html(
                        f'<div style="{name_style}">{icon_ok} Папка удалена: {escape(str(directory))}</div>'
                    )
        except Exception as error:
            pysm_context.log_html(
                f'<div style="{name_style}">{icon_error} Ошибка отправки в корзину: {escape(str(error))}</div>'
            )
            if found is None or not show_delete_report:
                return 1
            errors = 1
        if not show_delete_report:
            pysm_context.log_html(
                f'<div style="{name_style}">{icon_ok} Отправлено в корзину файлов: {recycled_files}</div>'
            )
            return 0
        _log_operation_report(
            source_dir,
            "Папка для удаления файлов по маскам",
            _found_files_line("удаления", found, include_patterns)
            + f"Отправлено в корзину файлов: <b>{recycled_files}</b>, "
            f"пустых папок: <b>{recycled_dirs}</b>, ошибок: <b>{errors}</b>.",
        )
        return errors

    moving = mode == "move"
    title = "ПЕРЕМЕЩЕНИЕ" if moving else "КОПИРОВАНИЕ"
    print(f"<b>{title} ФАЙЛОВ И ПАПОК</b><br>")

    source_dir = pathlib.Path(source_dir_str)
    dest_dir = pathlib.Path(dest_dir_str)

    if not source_dir.is_dir():
        html = (f'<div style="{name_style}"><br>{icon_error} Операция отменена. Исходная папка не найдена:</div>')
        html += f'<div style="{name_style}"><i>{escape(str(source_dir))}</i><br></div>'
        pysm_context.log_html(html)
        return 1

    final_dest_root = dest_dir / source_dir.name if copy_base_folder else dest_dir

    items_to_process = []
    for pattern in include_patterns:
        items_to_process.extend(list(source_dir.rglob(pattern)))
    items_to_process = sorted(
        list(set(item for item in items_to_process if item.is_file()))
    )

    stats = {"success": 0, "error": 0, "skipped": 0}
    cleaned_dirs = 0

    def report_transfer() -> None:
        """Показывает фактический каталог назначения, включая корневую папку."""
        action = "перемещения" if moving else "копирования"
        result = "Перемещено" if moving else "Скопировано"
        summary = _found_files_line(action, len(items_to_process), include_patterns)
        summary += (
            f"{result}: <b>{stats['success']}</b>, пропущено: <b>{stats['skipped']}</b>, "
            f"ошибок: <b>{stats['error']}</b>."
        )
        if cleaned_dirs:
            summary += f" Удалено пустых папок: <b>{cleaned_dirs}</b>."
        _log_operation_report(
            source_dir,
            f"Исходные файлы для {action}",
            summary,
            dest_dir=final_dest_root,
            dest_description="Папка для перемещённых файлов" if moving else "Папка для копий файлов",
        )

    if not items_to_process:
        if copy_base_folder and not final_dest_root.exists():
            final_dest_root.mkdir(parents=True, exist_ok=True)
        report_transfer()
        return 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as executor:
        future_to_item = {
            executor.submit(
                _process_dir_item, item, source_dir, final_dest_root, mode, on_conflict
            ): item
            for item in items_to_process
        }
        progress_bar = tqdm(
            concurrent.futures.as_completed(future_to_item),
            total=len(items_to_process),
            desc="Processing",
            unit="file",
            dynamic_ncols=True,
        )
        for future in progress_bar:
            try:
                status, message = future.result()
                stats[status] += 1
                if status == "error":
                    tqdm.write(f"[FAIL] {message}")
                progress_bar.set_postfix(
                    ok=stats["success"], failed=stats["error"], skipped=stats["skipped"]
                )
            except Exception as e:
                stats["error"] += 1
                tqdm.write(f"[FATAL] An unexpected error occurred: {e}")

    if moving and stats["error"] == 0 and stats["success"] > 0:
        cleaned_dirs = _cleanup_empty_dirs(source_dir)
    elif moving and stats["error"] > 0:
        pysm_context.log_html(
            f'<div style="{name_style}">{icon_warning} Перемещение выполнено с ошибками. '
            'Очистка пустых папок пропущена.</div>'
        )

    report_transfer()
    return 1 if stats["error"] > 0 else 0


# 5. БЛОК: Публичная функция API для операций с файлами
# ==============================================================================
def perform_file_operation(
    operation: str,
    source_path_str: str,
    destination_path_str: str | None,
    overwrite: bool,
    create_parents: bool,
) -> int:
    """
    Выполняет одиночную операцию с файлом (copy, move, rename, delete).

    :return: 0 при успехе, 1 при ошибке.
    """
    labels = {
        "copy": ("Копирование", "копирования", "Скопировано"),
        "move": ("Перемещение", "перемещения", "Перемещено"),
        "rename": ("Переименование", "переименования", "Переименовано"),
        "delete": ("Удаление", "удаления", "Удалено"),
    }
    if operation not in labels:
        pysm_context.log_html(f"{icons.ERROR()} Неизвестная операция: {escape(str(operation))}")
        return 1

    title, action, result = labels[operation]
    print(f"<b>{title.upper()} ФАЙЛА</b><br>")
    src = dst = None
    found = False
    error_message = ""

    try:
        src = pathlib.Path(source_path_str) if source_path_str else None
        if operation != "delete" and destination_path_str:
            dst = pathlib.Path(destination_path_str)

        if not src or not src.exists():
            raise FileNotFoundError(f"Исходный файл не найден: {src}")
        if not src.is_file():
            raise TypeError(f"Исходный путь не указывает на файл: {src}")
        found = True

        if operation == "delete":
            src.unlink()
        else:
            if not dst:
                raise ValueError("Не указан путь назначения.")
            if dst.exists() and not overwrite:
                raise FileExistsError(f"Путь назначения уже существует, перезапись запрещена: {dst}")
            if create_parents:
                dst.parent.mkdir(parents=True, exist_ok=True)

            # При передаче папки shutil возвращает полный путь получившегося файла.
            if operation == "copy":
                dst = pathlib.Path(shutil.copy2(src, dst))
            else:  # move и rename для shutil - одна и та же операция
                dst = pathlib.Path(shutil.move(str(src), str(dst)))
    except Exception as error:
        error_message = f"{type(error).__name__}: {escape(str(error))}"

    errors = int(bool(error_message))
    summary = (
        f"Найдено файлов для {action}: <b>{int(found)}</b><br>"
        f"{result}: <b>{1 - errors}</b>, ошибок: <b>{errors}</b>."
    )
    if error_message:
        summary += f"<br>{icons.ERROR()} {error_message}"

    resources = [
        ResourceNode(
            "Исходный<br>файл", src, "file", f"Файл для {action}",
            is_critical=not found or operation == "copy",
        )
    ]
    if dst is not None:
        resources.append(ResourceNode("Целевой<br>файл", dst, "file", "Путь назначения"))
    _log_resource_report(summary, resources)
    return errors


# 6. БЛОК: Публичная функция API для пакетного переименования файлов
# ==============================================================================
def perform_batch_rename_operation(
    source_dir_str: str,
    include_patterns: list[str],
    rename_template: str,
    start_index: int,
    index_digits: int,
    prefix: str = "",
    suffix: str = "",
    recursive: bool = False,
    on_conflict: str = "error",
    dry_run: bool = False,
    sort_method: str = "modified_time",
    lowercase_extension: bool = False,
    sanitize_filename: bool = True,
) -> int:
    """
    Переименовывает набор файлов по шаблону после выбранной сортировки.

    Внутренние токены шаблона используют синтаксис %token%, чтобы не конфликтовать
    с переменными контекста PySM вида {var_name}.

    :return: 0 при успехе, 1 при ошибке.
    """
    text_main = theme_api.get_parsed_style("script_stdout", default="color: #2c3e50")
    text_color = text_main.get("color")
    name_style = f"color: {text_color};"
    icon_error = icons.ERROR()
    icon_info = icons.INFO()
    icon_sub = icons.ARROW_SUB()

    print("<b>ПАКЕТНОЕ ПЕРЕИМЕНОВАНИЕ ФАЙЛОВ</b><br>")

    source_dir = pathlib.Path(source_dir_str)
    if not source_dir.is_dir():
        html = f'<div style="{name_style}"><br>{icon_error} Операция отменена. Исходная папка не найдена:</div>'
        html += f'<div style="{name_style}"><i>{escape(str(source_dir))}</i><br></div>'
        pysm_context.log_html(html)
        return 1

    if not rename_template:
        pysm_context.log_html(
            f'<div style="{name_style}">{icon_error} Операция отменена. Шаблон имени не задан.</div>'
        )
        return 1

    if pathlib.PureWindowsPath(rename_template).name != rename_template:
        pysm_context.log_html(
            f'<div style="{name_style}">{icon_error} Шаблон должен задавать только имя файла, без папок: <b>{escape(rename_template)}</b></div>'
        )
        return 1

    include_patterns = include_patterns or ["*"]
    html = ""
    html += f'<div style="{name_style}">{icon_sub} шаблон имени: <b>{escape(rename_template)}</b></div>'
    html += f'<div style="{name_style}">{icon_sub} метод сортировки: <b>{escape(sort_method)}</b></div>'
    html += f'<div style="{name_style}">{icon_sub} рекурсивно: <b>{recursive}</b></div>'
    html += f'<div style="{name_style}">{icon_sub} dry-run: <b>{dry_run}</b></div>'
    pysm_context.log_html(html)

    items_to_process = []
    for pattern in include_patterns:
        iterator = source_dir.rglob(pattern) if recursive else source_dir.glob(pattern)
        items_to_process.extend(list(iterator))
    items_to_process = list(
        dict.fromkeys(item for item in items_to_process if item.is_file())
    )

    if sort_method == "created_time":
        items_to_process = sorted(
            items_to_process,
            key=lambda item: (item.stat().st_ctime_ns, item.name.lower()),
        )
    elif sort_method == "modified_time":
        items_to_process = sorted(
            items_to_process,
            key=lambda item: (item.stat().st_mtime_ns, item.name.lower()),
        )
    elif sort_method == "name":
        items_to_process = sorted(
            items_to_process,
            key=lambda item: str(item.relative_to(source_dir)).lower(),
        )
    elif sort_method == "none":
        items_to_process = list(items_to_process)
    else:
        pysm_context.log_html(
            f'<div style="{name_style}">{icon_error} Неизвестный метод сортировки: <b>{escape(sort_method)}</b></div>'
        )
        return 1

    stats = {"skipped": 0, "error": 0}

    def report_rename(count: int) -> None:
        """Различает предварительный план и фактически завершённые переименования."""
        result = "Запланировано переименований" if dry_run else "Переименовано"
        summary = _found_files_line("переименования", len(items_to_process), include_patterns)
        summary += (
            f"{result}: <b>{count}</b>, пропущено: <b>{stats['skipped']}</b>, "
            f"ошибок: <b>{stats['error']}</b>."
        )
        if dry_run:
            summary += " Файлы не изменены."
        _log_operation_report(
            source_dir,
            "Папка с файлами для переименования",
            summary,
        )

    if not items_to_process:
        report_rename(0)
        return 0

    candidate_entries = []
    assigned_targets: set[str] = set()
    plan = []

    for offset, source_path in enumerate(items_to_process):
        current_index = start_index + offset
        rendered_name = _render_batch_rename_template(
            template=rename_template,
            source_path=source_path,
            index=current_index,
            index_digits=index_digits,
            prefix=prefix,
            suffix=suffix,
            lowercase_extension=lowercase_extension,
        )

        if sanitize_filename:
            rendered_name = _sanitize_windows_filename(rendered_name)

        if not rendered_name:
            tqdm.write(f"[FAIL] Empty target filename for {source_path}")
            stats["error"] += 1
            continue

        if pathlib.PureWindowsPath(rendered_name).name != rendered_name:
            tqdm.write(f"[FAIL] Target filename contains path separators: {rendered_name}")
            stats["error"] += 1
            continue

        target_path = source_path.with_name(rendered_name)
        source_key = _get_batch_rename_path_key(source_path)
        target_key = _get_batch_rename_path_key(target_path)
        candidate_entries.append((source_path, target_path, source_key, target_key))

    target_directories = {
        _get_batch_rename_path_key(target_path.parent): target_path.parent
        for _source_path, target_path, _source_key, _target_key in candidate_entries
    }
    existing_paths: set[str] = set()
    directory_progress = tqdm(
        target_directories.values(),
        total=len(target_directories),
        desc="Чтение каталогов",
        unit="dir",
    )
    try:
        for target_directory in directory_progress:
            existing_paths.update(_scan_batch_rename_directory(target_directory))
    except OSError as error:
        pysm_context.log_html(
            f'<div style="{name_style}">{icon_error} '
            f'Не удалось прочитать каталог при построении плана: '
            f'<b>{escape(str(error))}</b></div>'
        )
        stats["error"] += 1
        report_rename(0)
        return 1

    renamed_sources = {
        source_key
        for _source_path, _target_path, source_key, target_key in candidate_entries
        if source_key != target_key
    }

    plan_progress = tqdm(
        candidate_entries,
        total=len(candidate_entries),
        desc="Проверка плана",
        unit="file",
    )
    for source_path, target_path, source_key, target_key in plan_progress:
        while True:
            target_already_assigned = target_key in assigned_targets
            target_is_current_source = source_key == target_key
            target_is_external_existing = (
                target_key in existing_paths
                and not target_is_current_source
                and target_key not in renamed_sources
            )
            if not target_already_assigned and not target_is_external_existing:
                break
            if on_conflict == "skip":
                stats["skipped"] += 1
                target_path = None
                break
            if on_conflict == "rename":
                target_path, target_key = _get_unique_path_for_batch_rename(
                    target_path,
                    assigned_targets,
                    existing_paths,
                )
                continue
            stats["error"] += 1
            tqdm.write(f"[FAIL] Target file already exists: {target_path}")
            target_path = None
            break

        if target_path is None:
            continue

        assigned_targets.add(target_key)
        if source_key == target_key:
            stats["skipped"] += 1
            continue

        plan.append((source_path, target_path))

    if stats["error"] > 0:
        pysm_context.log_html(
            f'<div style="{name_style}">{icon_error} План переименования содержит ошибки: <b>{stats["error"]}</b>. Файлы не изменены.</div>'
        )
        report_rename(0)
        return 1

    if not plan:
        report_rename(0)
        return 0

    preview_lines = []
    for source_path, target_path in plan[:10]:
        preview_lines.append(f"{escape(source_path.name)} -> {escape(target_path.name)}")
    preview_html = "<br>".join(preview_lines)
    if len(plan) > 10:
        preview_html += f"<br>... и ещё {len(plan) - 10}"
    pysm_context.log_html(
        f'<div style="{name_style}">{icon_info} План переименования:<br><code>{preview_html}</code></div>'
    )

    if dry_run:
        report_rename(len(plan))
        return 0

    temp_plan = []
    renamed = 0
    operation_id = uuid.uuid4().hex

    try:
        prepare_progress = tqdm(
            enumerate(plan, start=1),
            total=len(plan),
            desc="Preparing rename",
            unit="file",
        )
        for step_index, (source_path, target_path) in prepare_progress:
            temp_path = source_path.with_name(
                f".pysm_rename_tmp_{operation_id}_{step_index}{source_path.suffix}"
            )
            while temp_path.exists():
                temp_path = source_path.with_name(
                    f".pysm_rename_tmp_{uuid.uuid4().hex}_{step_index}{source_path.suffix}"
                )
            source_path.rename(temp_path)
            temp_plan.append((temp_path, source_path, target_path))

        progress_bar = tqdm(temp_plan, total=len(temp_plan), desc="Renaming", unit="file")
        for temp_path, _source_path, target_path in progress_bar:
            temp_path.rename(target_path)
            renamed += 1

    except Exception as e:
        stats["error"] += 1
        tqdm.write(f"[FATAL] Batch rename failed: {type(e).__name__}: {e}")
        for temp_path, source_path, _target_path in reversed(temp_plan):
            if temp_path.exists() and not source_path.exists():
                try:
                    temp_path.rename(source_path)
                except Exception as rollback_error:
                    stats["error"] += 1
                    tqdm.write(f"[FAIL] Rollback failed for {temp_path}: {rollback_error}")
        pysm_context.log_html(
            f'<div style="{name_style}">{icon_error} Переименование прервано: <b>{type(e).__name__}</b>: {escape(str(e))}</div>'
        )
        report_rename(renamed)
        return 1

    report_rename(renamed)
    return 0
