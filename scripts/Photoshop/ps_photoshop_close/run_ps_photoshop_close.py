"""Запрашивает штатный выход из Photoshop и защищает открытый сеанс при отмене."""

# ==============================================================================
# 1. БЛОК: Импорты
# ==============================================================================
import argparse
import os
import sys
import time
from argparse import Namespace

# Попытка импорта библиотек из экосистемы PySM.
try:
    from pysm_lib import pysm_context
    from pysm_lib.pysm_context import ConfigResolver
    from pysm_lib.pysm_progress_reporter import tqdm

    IS_MANAGED_RUN = True

except ImportError:
    IS_MANAGED_RUN = False
    pysm_context = None
    ConfigResolver = None

    class TqdmWriteMock:
        @staticmethod
        def write(msg, *args, **kwargs):
            print(msg)

    tqdm = TqdmWriteMock()


# Импорт сторонних библиотек
try:
    import psutil
    from photoshop import api
    from pywintypes import com_error

except ImportError:
    tqdm.write(
        "ОШИБКА: Необходимые библиотеки "
        "(psutil, photoshop-python-api, pywin32) не установлены."
    )

    tqdm.write(
        "Пожалуйста, выполните:\n"
        "pip install psutil photoshop-python-api pywin32"
    )

    sys.exit(1)


# ==============================================================================
# 2. БЛОК: Константы
# ==============================================================================
PHOTOSHOP_PROCESS_NAME_WIN = "Photoshop.exe"
PHOTOSHOP_PROCESS_NAME_MAC = "Adobe Photoshop"

WAIT_TIMEOUT = 60


# ==============================================================================
# 3. БЛОК: Получение конфигурации
# ==============================================================================
def get_config() -> Namespace:
    """
    Определяет аргументы скрипта и получает их значения.
    """

    parser = argparse.ArgumentParser(
        description="Закрывает Adobe Photoshop."
    )

    parser.add_argument(
        "--force_kill",
        action="store_true",
        help=(
            "Завершить оставшийся процесс Photoshop в Windows, только если "
            "у него нет видимых окон. Отмена закрытия сохраняет сеанс."
        )
    )

    if IS_MANAGED_RUN and ConfigResolver:

        resolver = ConfigResolver(parser)

        return resolver.resolve_all()

    return parser.parse_args()


# ==============================================================================
# 4. БЛОК: Вспомогательные функции
# ==============================================================================
def get_process_name() -> str:
    """
    Возвращает имя процесса Photoshop для текущей ОС.
    """

    return (
        PHOTOSHOP_PROCESS_NAME_WIN
        if sys.platform == "win32"
        else PHOTOSHOP_PROCESS_NAME_MAC
    )


def find_photoshop_processes() -> list[psutil.Process]:
    """
    Возвращает список процессов Photoshop.
    """

    process_name = get_process_name().lower()

    result = []

    for proc in psutil.process_iter(["pid", "name"]):

        try:
            proc_name = proc.info["name"]

            if proc_name and process_name == proc_name.lower():
                result.append(proc)

        except (
            psutil.NoSuchProcess,
            psutil.AccessDenied,
            psutil.ZombieProcess,
        ):
            continue

    return result


def is_photoshop_running() -> bool:
    """
    Проверяет, запущен ли Photoshop.
    """

    return len(find_photoshop_processes()) > 0


def wait_photoshop_closed(
    timeout: int = WAIT_TIMEOUT
) -> bool:
    """
    Ожидает полного завершения Photoshop.
    """

    start_time = time.monotonic()

    while time.monotonic() - start_time < timeout:

        if not is_photoshop_running():
            return True

        time.sleep(1)

    return not is_photoshop_running()


# ==============================================================================
# 5. БЛОК: Штатное закрытие через API
# ==============================================================================
def close_photoshop_via_api() -> bool:
    """
    Отправляет команду выхода. Photoshop может показать диалог уже после возврата API.

    Используется ExtendScript-команда закрытия Photoshop,
    так как app.quit() в photoshop-python-api
    работает некорректно.
    """

    try:
        print("Подключение к Photoshop через API...")

        app = api.Application()

        print(
            f"Подключено к: "
            f"<b>{app.name} {app.version}</b>"
        )

        print(
            "Отправка команды закрытия "
            "Photoshop через JavaScript..."
        )

        app.doJavaScript(
            """
            var idquit = charIDToTypeID("quit");
            executeAction(idquit, undefined, DialogModes.ALL);
            """
        )

        return True

    except com_error as e:

        tqdm.write(
            f"ОШИБКА COM: Не удалось подключиться "
            f"к Photoshop: {e}"
        )

        return False

    except Exception as e:

        tqdm.write(
            f"НЕИЗВЕСТНАЯ ОШИБКА: "
            f"{e}"
        )

        return False


# ==============================================================================
# 6. БЛОК: Принудительное завершение процесса
# ==============================================================================
def has_visible_window(pid: int) -> bool:
    """Проверяет окна процесса, включая свёрнутые окна и диалоги без заголовка."""
    if sys.platform != "win32":
        raise RuntimeError("Проверка окон доступна только в Windows.")

    import win32gui
    import win32process
    import win32ts

    if win32ts.ProcessIdToSessionId(pid) != win32ts.ProcessIdToSessionId(os.getpid()):
        raise RuntimeError("Photoshop запущен в другом сеансе Windows.")

    visible = False

    def check_window(hwnd, _):
        nonlocal visible
        if not visible and win32gui.IsWindowVisible(hwnd):
            visible = win32process.GetWindowThreadProcessId(hwnd)[1] == pid

    win32gui.EnumWindows(check_window, None)
    return visible


def force_kill_photoshop(processes: list[psutil.Process]) -> bool:
    """Завершает только исходные процессы, оставшиеся без видимых окон."""
    # После отмены диалог исчезает, но главное окно остаётся. Таймаут сам
    # по себе не подтверждает зависание, даже если команда quit была принята.
    for proc in processes:
        try:
            if not proc.is_running():
                continue
            if has_visible_window(proc.pid):
                tqdm.write(
                    "У Photoshop осталось открытое окно. Возможно, выход отменён "
                    "или ожидается ответ пользователя. Принудительное завершение пропущено."
                )
                return False
        except psutil.NoSuchProcess:
            continue
        except Exception as exc:
            tqdm.write(
                f"Не удалось проверить окна Photoshop (PID={proc.pid}): {exc}. "
                "Принудительное завершение пропущено."
            )
            return False

        try:
            print(f"Завершение оставшегося процесса Photoshop (PID={proc.pid}).")
            proc.kill()
        except psutil.NoSuchProcess:
            continue
        except psutil.Error as exc:
            tqdm.write(f"Ошибка завершения процесса PID={proc.pid}: {exc}")
            return False
    return True


# ==============================================================================
# 7. БЛОК: Главная функция
# ==============================================================================
def main():
    """Запрашивает выход и применяет резервное завершение только по флагу."""

    config = get_config()

    print("<b>Закрытие Adobe Photoshop</b>")

    # Новый экземпляр, запущенный во время ожидания, должен остаться открытым.
    processes = find_photoshop_processes()
    if not processes:

        print("Photoshop не запущен.")

        sys.exit(0)

    print("Обнаружен запущенный Photoshop.")

    quit_requested = close_photoshop_via_api()

    if quit_requested:

        print(
            f"Ожидание завершения Photoshop "
            f"(таймаут: {WAIT_TIMEOUT} сек)..."
        )

        if wait_photoshop_closed():

            print("Photoshop успешно закрыт.")

            sys.exit(0)

        print(
            "Photoshop не завершился "
            "после штатной команды закрытия."
        )

    else:

        print(
            "Штатное закрытие через API "
            "не удалось."
        )

    if config.force_kill:

        if not force_kill_photoshop(processes):
            sys.exit(1)

        if wait_photoshop_closed():

            print(
                "Photoshop успешно "
                "завершен принудительно."
            )

            sys.exit(0)

        tqdm.write(
            "ОШИБКА: Не удалось завершить Photoshop."
        )

        sys.exit(1)

    tqdm.write(
        "ОШИБКА: Photoshop не был закрыт."
    )

    sys.exit(1)


# ==============================================================================
# 8. БЛОК: Точка входа
# ==============================================================================
if __name__ == "__main__":
    main()
