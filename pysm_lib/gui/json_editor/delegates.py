"""Qt delegates and small dialogs used by the visual JSON editor."""

import sys
from decimal import Decimal

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStyledItemDelegate,
    QWidget,
)

from ...pysm_icons import ICON_CATEGORIES, icons
from .dialogs import edit_text
from .model import Node, default_value_for_type
from .numbers import limits_error, range_error, reset_hint


def numeric_editor(parent, value, field):
    """Use spin boxes only where Qt can round-trip the value and default."""
    default = field.get("default", value)
    if type(default) is not type(value):
        default = value
    if limits_error(field, value) or range_error(field, value):
        editor = QLineEdit(parent)
        editor.setToolTip(limits_error(field, value) or range_error(field, value))
        return editor
    if not any(key in field for key in ("min", "max", "step", "decimals")):
        # An unbounded value may be replaced with an arbitrary int or exponent.
        return QLineEdit(parent)
    if type(value) is int:
        values = (value, default, field.get("min", -2**31), field.get("max", 2**31-1), field.get("step", 1))
        if any(v % 1 or not -2**31 <= v < 2**31 for v in values):
            return QLineEdit(parent)
        editor = QSpinBox(parent)
        editor.setRange(int(values[2]), int(values[3]))
        editor.setSingleStep(int(values[4]))
        return editor

    step = field.get("step", 0.01)
    bounds = (field.get("min", -sys.float_info.max), field.get("max", sys.float_info.max))
    numbers = [value, default, step, *bounds]
    if any(abs(v) > sys.float_info.max for v in numbers):
        return QLineEdit(parent)
    precision = max(field.get("decimals", 4), *(-Decimal(str(v)).as_tuple().exponent for v in numbers))
    if precision > 15 or any("e" in str(v).lower() or abs(v) >= 1e14 for v in (value, default)):
        return QLineEdit(parent)
    editor = QDoubleSpinBox(parent)
    editor.setDecimals(precision)
    editor.setRange(*bounds)
    editor.setSingleStep(step)
    return editor


WIDGET_TYPES = ["string", "int", "float", "bool", "object", "array", "null"]


class ValueDelegate(QStyledItemDelegate):
    """Create type-aware editors for leaf JSON values."""

    ROW_HEIGHT = 30

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        return QSize(size.width(), max(size.height(), self.ROW_HEIGHT))

    def createEditor(self, parent, option, index):
        node = index.internalPointer()
        model = index.model()
        field = model.schema.field(node)

        editor = self.create_value_editor(parent, node, model, field, index)
        if model.schema_mode and node.key in ("description", "help") and isinstance(node.value, str):
            wrapper = QWidget(parent)
            layout = QHBoxLayout(wrapper)
            layout.setContentsMargins(0, 0, 0, 0)
            wrapper.value_editor = editor
            wrapper.setFocusProxy(editor)
            layout.addWidget(editor, 1)
            button = QPushButton("…", wrapper)
            button.setToolTip("Открыть многострочный редактор")
            button.clicked.connect(lambda: self.edit_description(wrapper))
            layout.addWidget(button)
            return wrapper
        if model.schema_mode or "default" not in field:
            return editor

        default = field["default"]
        allowed = type(default) is type(node.value) and not range_error(field, default)
        wrapper = QWidget(parent)
        layout = QHBoxLayout(wrapper)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        editor.setParent(wrapper)
        wrapper.value_editor = editor
        wrapper.default_value = default
        wrapper.setFocusProxy(editor)
        layout.addWidget(editor, 1)
        button = QPushButton(wrapper)
        if icons:
            button.setIcon(icons.get_qicon("REFRESH", size=20))
            button.setIconSize(QSize(20, 20))
        else:
            button.setText("Сброс")
        button.setEnabled(bool(allowed))
        button.setToolTip(reset_hint(field, node.value))
        button.setAccessibleName("Сбросить значение по умолчанию")
        layout.addWidget(button)
        button.clicked.connect(lambda: self.reset_to_default(wrapper))
        return wrapper

    def create_value_editor(self, parent, node, model, field, index):

        if model.schema_mode and index.column() == 1 and node.parent:
            if node.key == "widget":
                editor = QComboBox(parent)
                editor.addItems(WIDGET_TYPES)
                editor.setMinimumHeight(self.ROW_HEIGHT - 2)
                return editor

            if node.key == "icon":
                editor = QComboBox(parent)
                for icon_name in self.icon_names():
                    if icons:
                        editor.addItem(icons.get_qicon(icon_name, size=20), icon_name)
                    else:
                        editor.addItem(icon_name)
                editor.setMinimumHeight(self.ROW_HEIGHT - 2)
                return editor

        if isinstance(node.value, bool):
            editor = QCheckBox(parent)
            editor.setMinimumHeight(self.ROW_HEIGHT - 2)
            return editor

        if type(node.value) in (int, float):
            editor = numeric_editor(parent, node.value, field)
            editor.setMinimumHeight(self.ROW_HEIGHT - 2)
            return editor

        editor = QLineEdit(parent)
        editor.setMinimumHeight(self.ROW_HEIGHT - 2)
        return editor

    def icon_names(self) -> list[str]:
        names: list[str] = []
        for category_names in ICON_CATEGORIES.values():
            names.extend(category_names)
        return sorted(set(names))

    def setEditorData(self, editor, index):
        value = index.internalPointer().value
        control = getattr(editor, "value_editor", editor)
        self.set_editor_value(control, value)
        if isinstance(control, (QSpinBox, QDoubleSpinBox)):
            control.initial_value = control.value()

    def set_editor_value(self, editor, value):
        if isinstance(editor, QComboBox):
            text = "" if value is None else str(value)
            pos = editor.findText(text)
            if pos >= 0:
                editor.setCurrentIndex(pos)
            else:
                editor.insertItem(0, text)
                editor.setCurrentIndex(0)
        elif isinstance(editor, QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, (QSpinBox, QDoubleSpinBox)):
            editor.setValue(value)
        else:
            editor.setText("" if value is None else str(value))

    def setModelData(self, editor, model, index):
        editor = getattr(editor, "value_editor", editor)
        if isinstance(editor, QComboBox):
            model.setData(index, editor.currentText(), Qt.EditRole)
        elif isinstance(editor, QCheckBox):
            model.setData(index, editor.isChecked(), Qt.EditRole)
        elif isinstance(editor, (QSpinBox, QDoubleSpinBox)):
            if editor.value() != getattr(editor, "initial_value", None):
                model.setData(index, editor.value(), Qt.EditRole)
        else:
            model.setData(index, editor.text(), Qt.EditRole)

    def edit_description(self, wrapper):
        text = edit_text(wrapper, wrapper.value_editor.text())
        if text is not None:
            wrapper.value_editor.setText(text)
            self.commitData.emit(wrapper)
            self.closeEditor.emit(wrapper)

    def reset_to_default(self, editor):
        self.set_editor_value(editor.value_editor, editor.default_value)
        self.commitData.emit(editor)
        self.closeEditor.emit(editor)


class NewItemDialog(QDialog):
    """Collect the key and type for a new JSON child."""

    def __init__(self, parent_node: Node, parent=None):
        super().__init__(parent)
        self.parent_node = parent_node
        self.setWindowTitle("Новый элемент")

        layout = QFormLayout(self)
        self.key_edit = QLineEdit()
        self.type_box = QComboBox()
        self.type_box.addItems(WIDGET_TYPES)

        if isinstance(parent_node.value, list):
            self.key_edit.setEnabled(False)
            self.key_edit.setPlaceholderText("Индекс будет назначен автоматически")

        layout.addRow("Ключ:", self.key_edit)
        layout.addRow("Тип:", self.type_box)

        buttons = QHBoxLayout()
        btn_create = QPushButton("Создать")
        btn_cancel = QPushButton("Отмена")
        btn_create.clicked.connect(self.validate)
        btn_cancel.clicked.connect(self.reject)
        buttons.addStretch()
        buttons.addWidget(btn_create)
        buttons.addWidget(btn_cancel)
        layout.addRow(buttons)

    def validate(self):
        if isinstance(self.parent_node.value, dict) and not self.key_edit.text().strip():
            QMessageBox.warning(self, "Ошибка", "Имя ключа не может быть пустым.")
            return
        self.accept()

    def get_data(self):
        key = self.key_edit.text().strip()
        return key, default_value_for_type(self.type_box.currentText())
