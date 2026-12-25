"""Russian prompts and decisions for the JSON editor."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit,
    QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QAbstractItemView,
)

from .conflicts import display


def confirm(parent, title, text, action, cancel="Отмена"):
    box = QMessageBox(QMessageBox.Question, title, text, QMessageBox.Yes | QMessageBox.No, parent)
    box.setTextFormat(Qt.PlainText)
    box.button(QMessageBox.Yes).setText(action)
    box.button(QMessageBox.No).setText(cancel)
    box.setDefaultButton(QMessageBox.No)
    return box.exec() == QMessageBox.Yes


def edit_text(parent, text):
    dialog = QDialog(parent)
    dialog.setWindowTitle("Описание параметра")
    layout = QVBoxLayout(dialog)
    editor = QPlainTextEdit(dialog)
    editor.setPlainText(text)
    layout.addWidget(editor)
    buttons = QHBoxLayout()
    layout.addLayout(buttons)
    for label, callback in (("Применить", dialog.accept), ("Отмена", dialog.reject)):
        button = QPushButton(label)
        button.clicked.connect(callback)
        buttons.addWidget(button)
    dialog.resize(560, 340)
    return editor.toPlainText() if dialog.exec() else None


def diagnose(parent, messages, actions):
    dialog = QDialog(parent)
    dialog.setWindowTitle(f"Проверка схемы — {parent.var_name}")
    layout = QVBoxLayout(dialog)
    report = QPlainTextEdit()
    report.setReadOnly(True)
    report.setPlainText("\n".join(messages) or "Проблем не обнаружено.")
    layout.addWidget(report)
    buttons = QHBoxLayout()
    layout.addLayout(buttons)
    for i, label in enumerate(actions, 1):
        button = QPushButton(label)
        button.clicked.connect(lambda checked=False, n=i: dialog.done(n))
        buttons.addWidget(button)
    cancel = QPushButton("Отмена" if actions else "Закрыть")
    cancel.setDefault(True)
    cancel.clicked.connect(dialog.reject)
    buttons.addWidget(cancel)
    dialog.resize(790, 360)
    result = dialog.exec()
    return actions[result - 1] if result else None


def resolve(parent, conflict):
    """Collect one choice per conflict. Cancel never alters the draft."""
    dialog = QDialog(parent)
    dialog.setWindowTitle(f"Внешние изменения — {parent.var_name}")
    layout = QVBoxLayout(dialog)
    layout.addWidget(QLabel("Выберите значение для каждой строки. Остальные независимые изменения объединятся."))
    table = QTableWidget(len(conflict.rows), 5)
    table.setHorizontalHeaderLabels(["Путь", "Исходное", "В редакторе", "В контексте", "Использовать"])
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    layout.addWidget(table)
    combos = {}
    for i, row in enumerate(conflict.rows):
        path = ".".join(row.path) or "Переменная и схема"
        values = [path, display(row.before), display(row.local), display(row.current)]
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            table.setItem(i, column, item)
        combo = QComboBox()
        combo.addItems(["Выберите…", "Из редактора", "Из контекста"])
        table.setCellWidget(i, 4, combo)
        combos[row.path] = combo
    table.horizontalHeader().setDefaultSectionSize(180)
    table.horizontalHeader().setStretchLastSection(True)
    buttons = QHBoxLayout()
    layout.addLayout(buttons)
    apply = QPushButton("Применить выбранные значения")
    apply.setEnabled(False)
    for combo in combos.values():
        combo.currentIndexChanged.connect(lambda: apply.setEnabled(all(c.currentIndex() for c in combos.values())))
    apply.clicked.connect(dialog.accept)
    buttons.addWidget(apply)
    reload_button = QPushButton("Загрузить актуальные данные")
    reload_button.clicked.connect(lambda: dialog.done(2))
    buttons.addWidget(reload_button)
    back = QPushButton("Вернуться в редактор")
    back.clicked.connect(dialog.reject)
    buttons.addWidget(back)
    dialog.resize(990, 400)
    result = dialog.exec()
    if result == 2 and confirm(parent, "Загрузка данных", "Заменить весь черновик актуальными данными? Локальные правки будут потеряны.", "Загрузить"):
        return "reload"
    if result == 1:
        return conflict.snapshot, {key: combo.currentIndex() == 2 for key, combo in combos.items()}
    return None
