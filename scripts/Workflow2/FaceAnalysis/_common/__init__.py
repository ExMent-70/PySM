# analize/_common/__init__.py
# Этот файл делает папку _common пакетом Python.

"""
Пакет общих утилит и менеджеров данных.
"""
from .json_data_manager import JsonDataManager
from .status_icons import (
    icon_warning,
    icon_ok,
    icon_error,
    icon_info,
    icon_save,
    icon_save_warning,
    icon_save_error
)


def __getattr__(name: str):
    """Утилитам работы с JSON не нужен ONNX Runtime."""
    if name == "ONNXModelManager":
        from .onnx_manager import ONNXModelManager
        return ONNXModelManager
    raise AttributeError(name)


all = [
    "JsonDataManager",
    "ONNXModelManager",
    "icon_warning",
    "icon_ok",
    "icon_error",
    "icon_info",
    "icon_save",
    "icon_save_warning",
    "icon_save_error",
]
__all__ = all
