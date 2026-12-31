"""Привязка системных диалогов выбора файлов и папок к окну PySM."""

import ctypes
import os
import sys

from PySide6.QtGui import QWindow
from PySide6.QtWidgets import QFileDialog

from pysm_lib.pysm_dialog_owner import OWNER_ENV


def _pysm_window() -> QWindow | None:
    """Возвращает обёртку существующего окна PySM, если оно доступно."""
    if sys.platform != "win32":
        return None

    try:
        hwnd = int(os.environ.get(OWNER_ENV, "0"))
        if hwnd > 0 and ctypes.windll.user32.IsWindow(ctypes.c_void_p(hwnd)):
            return QWindow.fromWinId(hwnd)
    except (ValueError, OverflowError, OSError):
        return None
    return None


def exec_file_dialog(dialog: QFileDialog) -> int:
    """Передаёт владельца системному диалогу до его показа."""
    owner = _pysm_window()
    if owner is not None:
        # winId() создаёт окно Qt. Обёртка владельца нужна до выхода из exec().
        dialog.winId()
        dialog.windowHandle().setTransientParent(owner)
    return dialog.exec()
