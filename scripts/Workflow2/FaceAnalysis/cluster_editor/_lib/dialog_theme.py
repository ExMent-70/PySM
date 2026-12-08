"""Общие стили информационных блоков диалогов редактора."""
from PySide6.QtWidgets import QApplication, QFrame
from pysm_lib.pysm_theme_api import set_widget_class, theme_api


def information_block(parent, name, theme_key):
    """Создаёт подложку с цветами текста и фона из активной темы."""
    block = QFrame(parent)
    block.setObjectName(name)
    style = theme_api.get_parsed_style(theme_key)
    fallback = theme_api.get_parsed_style('status_skipped')
    background = style.get('background-color', fallback.get('background-color', 'transparent'))
    color = style.get('color', fallback.get('color', 'palette(window-text)'))
    block.setStyleSheet(
        f'QFrame#{name} {{ background-color: {background}; border-radius: 4px; }}'
        f'QFrame#{name} QLabel {{ color: {color}; background: transparent; }}'
    )
    return block


def emphasize(label, size_delta=0):
    """Выделяет подпись, сохраняя семейство шрифта текущей темы."""
    font = label.font()
    font.setBold(True)
    if size_delta and font.pointSize() > 0:
        font.setPointSize(font.pointSize() + size_delta)
    label.setFont(font)


def style_primary_button(button):
    """Применяет primary, а для тем без этого класса — их акцентные цвета."""
    set_widget_class(button, 'primary')
    app = QApplication.instance()
    qss = app.styleSheet() if app else ''
    if 'class~="primary"' in qss or "class~='primary'" in qss:
        return
    accent = theme_api.get_parsed_style('set_header')
    disabled = theme_api.get_parsed_style('status_skipped')
    if accent.get('background-color') and accent.get('color'):
        style = f"QPushButton {{ background-color: {accent['background-color']}; color: {accent['color']}; }}"
        if disabled.get('background-color') and disabled.get('color'):
            style += (f" QPushButton:disabled {{ background-color: {disabled['background-color']}; "
                      f"color: {disabled['color']}; }}")
        button.setStyleSheet(style)


def style_danger_button(button):
    """Применяет danger или цвета ошибки, если тема не задаёт этот класс."""
    set_widget_class(button, 'danger')
    app = QApplication.instance()
    qss = app.styleSheet() if app else ''
    if 'class~="danger"' in qss or "class~='danger'" in qss:
        return
    colors = theme_api.get_parsed_style('status_error')
    if colors.get('background-color') and colors.get('color'):
        button.setStyleSheet(
            f"QPushButton {{ background-color: {colors['background-color']}; "
            f"color: {colors['color']}; border-color: {colors['background-color']}; }}"
        )
