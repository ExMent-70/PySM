"""Сохранение геометрии дополнительных окон редактора в контексте PySM."""

import logging

from pysm_lib import pysm_context
from pysm_lib.window_state_manager import WindowStateManager

logger = logging.getLogger(__name__)


def bind_dialog_state(dialog, name):
    """Восстанавливает состояние и сохраняет его при любом закрытии диалога."""
    parent = dialog.parentWidget()
    while parent is not None and not getattr(parent, 'win_state_var_name', None):
        parent = parent.parentWidget()
    if parent is None or not pysm_context:
        return
    key = f'{parent.win_state_var_name}.dialogs.{name}'
    try:
        state = pysm_context.get_structured(key, {})
        if isinstance(state, dict):
            WindowStateManager.restore_state(dialog, state)
    except Exception as exc:
        logger.warning('Не удалось восстановить состояние окна %s: %s', name, exc)

    def save_state(_result):
        try:
            pysm_context.set_structured(key, WindowStateManager.save_state(dialog))
        except Exception as exc:
            logger.warning('Не удалось сохранить состояние окна %s: %s', name, exc)

    dialog.finished.connect(save_state)
