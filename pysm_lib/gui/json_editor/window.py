"""Window and public orchestration API for the visual JSON editor."""

import copy
import html
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import (
    QEventLoop,
    QModelIndex,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ... import pysm_context, theme_api
from ...context_variable_ops import read_context_value
from ...pysm_icons import icons
from . import dialogs
from .conflicts import Changed, same
from .delegates import NewItemDialog, ValueDelegate
from .editor_session import save_draft, snapshot
from .paths import unsafe_keys
from .schema_validation import State, checked_schema, inspect_schema
from .model import field_defaults
from .model import JsonModel, Node, SchemaIndex, build_default_schema, json_type_name


__all__ = [
    "JsonEditor",
    "JsonEditorResult",
    "JsonEditorStatus",
    "create_json_editor",
    "edit_json_variable",
    "show_json_editor_error",
]


SCHEMA_SUFFIX = "__schema"
REQUIRED_SCHEMA_PROPERTIES = frozenset({"label", "description", "widget", "icon"})
SCHEMA_FIELD_DEFAULTS = {
    "label": "",
    "description": "",
    "help": "",
    "widget": "string",
    "icon": "FILE_TXT",
    "min": 0.0,
    "max": 1.0,
    "step": 0.01,
    "decimals": 4,
}
OPTIONAL_SCHEMA_PROPERTIES = {**SCHEMA_FIELD_DEFAULTS, "default": None}

logger = logging.getLogger(__name__)


class JsonEditorStatus(str, Enum):
    """How the editor session finished."""

    SAVED = "saved"
    UNCHANGED = "unchanged"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class JsonEditorResult:
    """Result returned to a script that opened the visual editor."""

    status: JsonEditorStatus
    var_name: str
    value: Any
    changed: bool

    @property
    def saved(self) -> bool:
        """Return whether the user confirmed the value."""

        return self.status in (JsonEditorStatus.SAVED, JsonEditorStatus.UNCHANGED)


class SchemaFieldsModel(JsonModel):
    """Show variable hierarchy while keeping schema fields keyed by full paths."""

    def __init__(
        self, variable_root: Node, fields: dict[str, Any], *, warning_parent: QWidget
    ):
        super().__init__({}, schema_mode=True, warning_parent=warning_parent)
        self.field_nodes = {}

        def add_variable_node(variable_node: Node, parent: Node):
            properties = fields.get(variable_node.path)
            has_properties = isinstance(properties, dict)
            node = Node(variable_node.key, copy.deepcopy(properties) if has_properties else {}, parent)
            node.variable = variable_node
            node.schema_path = variable_node.path
            node.has_schema_properties = has_properties
            self.field_nodes[node.schema_path] = node
            property_nodes = node.children
            node.children = []
            for child in variable_node.children:
                add_variable_node(child, node)
            node.children.extend(property_nodes)
            for row, child in enumerate(node.children):
                child.row = row
            parent.children.append(node)

        for child in variable_root.children:
            add_variable_node(child, self.root)

    def is_field_node(self, node: Node) -> bool:
        """Distinguish variable nodes from equally named schema properties."""
        return self.field_nodes.get(getattr(node, "schema_path", None)) is node

    def field_properties(self) -> dict[str, dict[str, Any]]:
        """Collect only properties, excluding nested variable nodes."""
        result = {}
        for path, node in self.field_nodes.items():
            if node.has_schema_properties:
                result[path] = {
                    child.key: self.to_python(child)
                    for child in node.children if not self.is_field_node(child)
                }
        return result

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid():
            node = index.internalPointer()
            if (
                self.is_field_node(node)
                or not node.parent
                or not self.is_field_node(node.parent)
                or not node.parent.has_schema_properties
                or node.key not in OPTIONAL_SCHEMA_PROPERTIES
            ):
                flags &= ~Qt.ItemIsEditable
        return flags

    def remove_node(self, node):
        if (
            self.is_field_node(node)
            or not node.parent
            or not self.is_field_node(node.parent)
            or node.key in REQUIRED_SCHEMA_PROPERTIES
        ):
            return False
        return super().remove_node(node)


def load_context_variable(
    var_name: str,
    context: Any = None,
) -> tuple[Optional[dict[str, Any]], Any]:
    """Load a top-level or dotted context variable with its metadata."""

    context = pysm_context if context is None else context
    variable_data = context.get_variable(var_name) if context else None
    if not isinstance(variable_data, dict):
        result = read_context_value(context, var_name)
        if not result.exists or "." not in var_name:
            return None, None

        base_var_name = var_name.split(".", 1)[0]
        base_variable_data = context.get_variable(base_var_name)
        if not isinstance(base_variable_data, dict):
            return None, None

        value = result.value
        nested_variable_data = {
            "type": "json" if isinstance(value, (dict, list)) else base_variable_data.get("type"),
            "value": value,
            "description": base_variable_data.get("description"),
            "read_only": result.read_only,
            "choices": base_variable_data.get("choices"),
        }
        return nested_variable_data, value

    return variable_data, variable_data.get("value")


def schema_var_name_for(var_name: str) -> str:
    return f"{var_name}{SCHEMA_SUFFIX}"


def target_name_for_schema(schema_var_name: str) -> str:
    return schema_var_name[: -len(SCHEMA_SUFFIX)]


def is_schema_variable(var_name: str) -> bool:
    return var_name.endswith(SCHEMA_SUFFIX)


class JsonEditor(QMainWindow):
    """Window for editing one JSON context variable."""

    finished = Signal(object)

    def __init__(
        self,
        var_name: str,
        data: Any,
        variable_data: dict[str, Any],
        schema: Optional[dict[str, Any]],
        title: str,
        msg: str = "",
        schema_mode: bool = False,
        context: Any = None,
        parent: Optional[QWidget] = None,
        is_new: bool = False,
    ):
        super().__init__(parent)
        self.var_name = var_name
        self.variable_data = variable_data
        self.schema_mode = schema_mode
        self.msg = msg
        self.context = pysm_context if context is None else context
        self.is_new = is_new
        self.saved = False
        self.force_close = False
        self.dirty = False
        self.result: Optional[JsonEditorResult] = None
        self.original_data = copy.deepcopy(data)
        self.baseline = snapshot(self.context, var_name, schema_mode)
        if not is_new:
            self.baseline[var_name] = (copy.deepcopy(data), "json", variable_data.get("read_only", False))
        else:
            self.baseline.pop(var_name, None)
        self.schema_data = None
        self.schema_model = None
        self._node_paths = {}
        self._node_types = {}
        self._adjusting_columns = False
        self.width_timer = QTimer(self)
        self.width_timer.setSingleShot(True)
        self.width_timer.timeout.connect(self.adjust_value_column_width)
        self.description_label: Optional[QLabel] = None

        self.base_title = self.build_window_title(title)
        self.setWindowTitle(self.base_title)
        self.resize(700, 850)

        self.model = JsonModel(
            copy.deepcopy(data), schema, schema_mode=schema_mode, warning_parent=self
        )
        self.load_baseline(data, schema)
        self.model.dataChanged.connect(self.variable_changed)
        self.model.rowsInserted.connect(self.variable_changed)
        self.model.rowsRemoved.connect(self.variable_changed)
        self._node_paths = self.variable_nodes()
        self._node_types = {node: json_type_name(node.value) for node in self._node_paths}

        self.view = QTreeView()
        self.view.setModel(self.model)
        self.view.setRootIsDecorated(True)
        self.view.setItemsExpandable(True)
        self.view.setExpandsOnDoubleClick(True)
        self.view.setIndentation(28)
        self.view.setIconSize(QSize(24, 24))
        self.view.setAlternatingRowColors(True)
        self.view.setUniformRowHeights(True)
        self.view.setStyleSheet(
            "QTreeView::item { min-height: 25px; padding-top: 3px; padding-bottom: 3px; }"
        )
        self.view.setItemDelegateForColumn(1, ValueDelegate())
        self.view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self.open_context_menu)
        if not self.schema_mode:
            self.schema_shortcut = QShortcut(QKeySequence("1"), self.view)
            self.schema_shortcut.setContext(Qt.WidgetShortcut)
            self.schema_shortcut.activated.connect(self.go_to_current_schema)

        header = self.view.header()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(42)
        header.setSectionResizeMode(0, QHeaderView.Interactive)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        header.setSectionResizeMode(2, QHeaderView.Interactive)
        header.setSectionResizeMode(3, QHeaderView.Interactive)
        self.view.setColumnHidden(3, not self.model.schema.has_meaningful_labels())
        self.resize_non_value_columns_to_contents()
        header.sectionResized.connect(self.on_section_resized)
        self.view.selectionModel().currentChanged.connect(self.update_description_panel)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addWidget(self.build_info_label())
        self.notice = QPushButton()
        self.notice.clicked.connect(self.check_schema)
        layout.addWidget(self.notice)
        self.show_report()
        self.tabs = QTabWidget()
        self.tabs.addTab(self.view, "Переменная")
        self.schema_view = QTreeView()
        for tree in (self.view, self.schema_view):
            self.fit_keys_on_expand(tree)
        self.schema_view.setUniformRowHeights(True)
        self.schema_view.setAlternatingRowColors(True)
        self.schema_view.setItemDelegateForColumn(1, ValueDelegate())
        self.schema_view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.schema_view.customContextMenuRequested.connect(self.open_schema_menu)
        self.variable_shortcut = QShortcut(QKeySequence("1"), self.schema_view)
        self.variable_shortcut.setContext(Qt.WidgetShortcut)
        self.variable_shortcut.activated.connect(self.go_to_current_variable)
        self.tabs.currentChanged.connect(self.tab_changed)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.build_description_panel())
        layout.addLayout(self.build_buttons())
        if self.schema_data is not None and not self.schema_mode:
            self.refresh_schema_view(expand_new=False)
        self.setCentralWidget(central)
        self.update_description_panel(self.view.currentIndex(), QModelIndex())
        self.width_timer.start(0)

    def load_baseline(self, data, schema):
        """Keep the raw context value distinct from the editable v1 presentation."""
        raw, kind, locked = self.baseline.get(schema_var_name_for(self.var_name), (schema, "json" if schema is not None else None, False))
        self.original_schema = copy.deepcopy(raw)
        self.schema_locked = locked
        self.report = inspect_schema(data, raw, kind=kind)
        self.initial_blocked = self.keep_original_schema = self.report.blocked
        self.schema_data = copy.deepcopy(self.report.draft)
        self.initial_schema = copy.deepcopy(self.schema_data)
        self.model.schema = SchemaIndex(self.schema_data)

    def show_report(self):
        if self.schema_mode:
            self.notice.hide()
            return
        messages = self.report.messages
        if self.report.state is State.MISSING:
            messages = [f"Путь не поддерживается — {p}" for p in unsafe_keys(self.current_data())]
        self.notice.setVisible(bool(messages))
        if messages:
            self.notice.setToolTip("\n".join(messages))
            self.notice.setText(f"Проверить схему ({len(messages)}) — {messages[0][:65]}")

    def check_schema(self):
        """Offer diagnostics and explicit draft-only repairs, including wrong metadata."""
        data = self.current_data()
        name = schema_var_name_for(self.var_name)
        if self.keep_original_schema:
            report = self.report
        elif self.schema_data is None:
            dialogs.diagnose(self, [f"Недоступный путь — {p}. Переименуйте ключ." for p in unsafe_keys(data)], [])
            return
        else:
            report = inspect_schema(data, self.schema_data)
            if same(self.schema_data, self.initial_schema) and self.report.state is State.INCOMPLETE:
                report = self.report
        messages = report.messages.copy()
        actions = []
        repair = "Исправить автоматически"
        replace = "Создать новую схему"
        ignore = "Продолжить без схемы"
        if self.schema_locked:
            messages.append(f"Схема {name} защищена от записи.")
        elif not unsafe_keys(data):
            raw = self.original_schema if self.keep_original_schema else self.schema_data
            if isinstance(raw, str):
                try:
                    raw = json.loads(raw)
                except ValueError:
                    pass
            fixed = inspect_schema(data, raw, repair=True)
            if not fixed.blocked and (self.keep_original_schema or not same(fixed.draft, self.schema_data)):
                actions.append(repair)
                messages.append("Исправление восстановит тип json и приведёт widget в соответствие с типами значений.")
            if report.blocked:
                actions.append(replace)
                messages.append("Новая схема заменит исходную только после сохранения.")
        if self.keep_original_schema:
            actions.append(ignore)
        choice = dialogs.diagnose(self, messages, actions)
        if choice == ignore:
            self.notice.hide()
        elif choice in (repair, replace):
            self.keep_original_schema = False
            self.schema_data = fixed.draft if choice == repair else build_default_schema(self.var_name, data)
            self.refresh_schema_view()
            self.tabs.setCurrentWidget(self.schema_view)
            self.mark_dirty()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.width_timer.start(0)

    @staticmethod
    def fit_keys_on_expand(tree: QTreeView):
        """Учесть отступы вложенных ключей один раз за команду «Развернуть все»."""
        timer = QTimer(tree)
        timer.setSingleShot(True)

        def fit_visible_keys():
            for column in (0, 3):
                if not tree.isColumnHidden(column):
                    width = tree.sizeHintForColumn(column)
                    if width > tree.columnWidth(column):
                        tree.setColumnWidth(column, width)

        timer.timeout.connect(fit_visible_keys)
        tree.expanded.connect(lambda _index: timer.start(0))

    def resize_non_value_columns_to_contents(self):
        for column in (0, 2, 3):
            if not self.view.isColumnHidden(column):
                self.view.resizeColumnToContents(column)

    def on_section_resized(self, logical_index: int, old_size: int, new_size: int):
        if self._adjusting_columns or logical_index == 1:
            return
        self.width_timer.start(0)

    def adjust_value_column_width(self):
        if self._adjusting_columns:
            return

        viewport_width = self.view.viewport().width()
        fixed_width = 0
        for column in (0, 2, 3):
            if not self.view.isColumnHidden(column):
                fixed_width += self.view.columnWidth(column)

        value_width = max(140, viewport_width - fixed_width - 8)
        self._adjusting_columns = True
        try:
            self.view.setColumnWidth(1, value_width)
        finally:
            self._adjusting_columns = False

    def build_window_title(self, title: str) -> str:
        if self.schema_mode:
            target = target_name_for_schema(self.var_name)
            return f"{title}: схема для {target}"
        return f"{title}: {self.var_name}"

    def build_info_label(self) -> QLabel:
        if self.msg:
            text = self.msg
        elif self.schema_mode:
            text = (
                f"Редактируется служебная схема {self.var_name}. "
                "Для нее не загружается дополнительная __schema-переменная."
            )
        else:
            schema_name = schema_var_name_for(self.var_name)
            text = f"Редактируется JSON-переменная {self.var_name}. Схема отображения: {schema_name}."
        label = QLabel(text)
        label.setTextFormat(Qt.RichText if self.msg else Qt.PlainText)
        label.setOpenExternalLinks(True)
        label.setWordWrap(True)
        return label

    def build_description_panel(self) -> QLabel:
        self.description_label = QLabel()
        self.description_label.setTextFormat(Qt.RichText)
        self.description_label.setOpenExternalLinks(False)
        self.description_label.linkActivated.connect(self.copy_description_path)
        self.description_label.setWordWrap(True)
        self.description_label.setMinimumHeight(44)
        self.description_label.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.LinksAccessibleByMouse)
        self.description_label.setContentsMargins(0, 4, 0, 4)
        return self.description_label

    def update_description_panel(self, current: QModelIndex, previous: QModelIndex):
        if self.description_label is None:
            return
        if not current.isValid():
            self.description_path = ""
            self.description_label.setText("Описание: выберите элемент JSON.")
            return

        node = current.internalPointer()
        field = self.model.schema.field(node)
        label = field.get("label")
        description = field.get("description") or field.get("help")
        path = f"{self.var_name}.{node.path}" if node.path else self.var_name
        self.description_path = f"{{{path}}}" if node.addressable else ""

        parts = []
        if label:
            parts.append(f"<b>{html.escape(str(label))}</b>")
        else:
            parts.append(f"<b>{html.escape(str(node.key))}</b>")
        if self.description_path:
            parts.append(f'<b>Путь:</b> <a href="copy-path" title="Скопировать путь">{html.escape(self.description_path)}</a>')
        else:
            parts.append("Путь недоступен для подстановки PySM.")
        if description:
            parts.append(html.escape(str(description)).replace("\n", "<br>"))
        else:
            parts.append("Описание для этого параметра не задано в схеме.")

        self.description_label.setText("<br>".join(parts))

    def copy_description_path(self, link: str):
        if link == "copy-path" and self.description_path:
            QApplication.clipboard().setText(self.description_path)

    def build_buttons(self) -> QHBoxLayout:
        buttons = QHBoxLayout()

        btn_add = QPushButton("Добавить")
        self.btn_add = btn_add
        btn_expand = QPushButton("Развернуть все")
        btn_collapse = QPushButton("Свернуть все")
        btn_save = QPushButton("Сохранить")
        btn_cancel = QPushButton("Отмена")

        if icons:
            btn_add.setIcon(icons.get_qicon("ADD"))
            btn_save.setIcon(icons.get_qicon("SAVE"))
            btn_cancel.setIcon(icons.get_qicon("CLOSE"))

        btn_add.clicked.connect(lambda: self.create_node(self.model.root))
        btn_expand.clicked.connect(lambda: self.tabs.currentWidget().expandAll())
        btn_collapse.clicked.connect(lambda: self.tabs.currentWidget().collapseAll())
        btn_save.clicked.connect(self.save)
        btn_cancel.clicked.connect(self.cancel)

        buttons.addWidget(btn_add)

        if self.schema_mode:
            btn_fill_schema = QPushButton("Заполнить свойства")
            if icons:
                btn_fill_schema.setIcon(icons.get_qicon("SETTINGS"))
            btn_fill_schema.clicked.connect(self.fill_schema_properties)
            buttons.addWidget(btn_fill_schema)

        buttons.addWidget(btn_expand)
        buttons.addWidget(btn_collapse)
        buttons.addStretch()
        buttons.addWidget(btn_save)
        buttons.addWidget(btn_cancel)
        return buttons

    def mark_dirty(self, *, validate=True):
        variable = not same(self.current_data(), self.original_data)
        schema = not same(self.schema_data, self.initial_schema) or (self.initial_blocked and not self.keep_original_schema)
        self.dirty = variable or schema
        self.setWindowTitle(self.base_title + (" *" if self.dirty else ""))
        self.tabs.setTabText(0, "Переменная *" if variable else "Переменная")
        if self.tabs.count() > 1:
            self.tabs.setTabText(1, "Схема *" if schema else "Схема")
        if validate and not self.keep_original_schema:
            self.report = inspect_schema(self.current_data(), self.schema_data, kind="json" if self.schema_data is not None else None)
            self.show_report()

    def tab_changed(self, index):
        if hasattr(self, "btn_add"):
            self.btn_add.setEnabled(self.tabs.currentWidget() is self.view)

    def current_data(self) -> Any:
        return self.model.to_python()

    def has_changes(self) -> bool:
        return (not same(self.current_data(), self.original_data)
                or not same(self.schema_data, self.initial_schema)
                or (self.keep_original_schema is False and self.initial_blocked))

    def variable_nodes(self):
        result = {}
        def walk(node):
            for child in node.children:
                result[child] = child.path
                walk(child)
        walk(self.model.root)
        return result

    def variable_changed(self, *args):
        if len(args) == 3 and isinstance(args[1], QModelIndex) and args[2] == [Qt.FontRole]:
            return
        if len(args) == 3 and isinstance(args[1], QModelIndex) and args[0].column() == 1:
            node = args[0].internalPointer()
            if self._node_types.get(node) == json_type_name(node.value):
                self.mark_dirty(validate=False)
                return
        current = self.variable_nodes()
        if self.schema_data is not None and not self.schema_mode:
            fields = self.schema_data.setdefault("fields", {})
            if not isinstance(fields, dict):
                fields = self.schema_data["fields"] = {}
            old_paths = self._node_paths
            moved = {}
            for node, old_path in old_paths.items():
                if old_path in fields and (node not in current or current[node] != old_path):
                    value = fields.pop(old_path)
                    if node in current:
                        moved[current[node]] = value
            fields.update(moved)
            for node, path in current.items():
                if node not in old_paths and isinstance(node.key, str):
                    fields.setdefault(path, field_defaults(node.key, node.value))
                elif path in fields and isinstance(fields[path], dict):
                    new_widget = json_type_name(node.value)
                    if node in self._node_types and self._node_types[node] != new_widget:
                        fields[path]["widget"] = new_widget
            self.refresh_schema_view()
        self._node_paths = current
        self._node_types = {node: json_type_name(node.value) for node in current}
        self.mark_dirty()

    def schema_view_state(self):
        if not self.schema_model:
            return None
        current = self.schema_view.currentIndex()
        field = self.schema_field_for_node(current.internalPointer()) if current.isValid() else None
        prop = current.internalPointer().key if field and current.internalPointer() is not field else None
        expanded = {n.variable for n in self.schema_model.field_nodes.values()
                    if self.schema_view.isExpanded(self.schema_model.index_for_node(n))}
        return (expanded, field.variable if field else None, prop, current.column(),
                self.schema_view.verticalScrollBar().value(), self.schema_view.horizontalScrollBar().value(),
                self.schema_view.header().saveState())

    def restore_schema_view(self, state):
        expanded, target, prop, col, vertical, horizontal, header = state
        self.schema_view.header().restoreState(header)
        for node in self.schema_model.field_nodes.values():
            if node.variable in expanded:
                self.schema_view.expand(self.schema_model.index_for_node(node))
            if node.variable is target:
                selected = next((child for child in node.children if child.key == prop and not self.schema_model.is_field_node(child)), node)
                self.schema_view.setCurrentIndex(self.schema_model.index_for_node(selected, col))
        self.schema_view.verticalScrollBar().setValue(vertical)
        self.schema_view.horizontalScrollBar().setValue(horizontal)

    def refresh_schema_view(self, *, expand_new=True):
        """Сохранить раскрытые ветви при обновлении и свернуть дерево при открытии окна."""
        state = self.schema_view_state()
        fields = self.schema_data.get("fields", {})
        self.schema_model = SchemaFieldsModel(
            self.model.root, fields if isinstance(fields, dict) else {}, warning_parent=self
        )
        self.schema_model.dataChanged.connect(self.schema_changed)
        self.schema_model.rowsInserted.connect(self.schema_changed)
        self.schema_model.rowsRemoved.connect(self.schema_changed)
        self.schema_view.setModel(self.schema_model)
        self.schema_view.setEditTriggers(
            QAbstractItemView.NoEditTriggers if self.schema_locked else self.view.editTriggers())
        self.schema_view.setColumnHidden(3, True)
        self.schema_view.header().setSectionResizeMode(0, QHeaderView.Interactive)
        if not state:
            if expand_new and len(self.schema_model.field_nodes) <= 500:
                self.schema_view.expandAll()
            self.schema_view.resizeColumnToContents(0)
        self.schema_view.header().setSectionResizeMode(1, QHeaderView.Stretch)
        if state:
            self.restore_schema_view(state)
        if self.tabs.indexOf(self.schema_view) < 0:
            self.tabs.addTab(self.schema_view, "Схема")
        self.model.schema = SchemaIndex(self.schema_data)
        self.view.viewport().update()
        self.view.setColumnHidden(3, not self.model.schema.has_meaningful_labels())
        self.update_description_panel(self.view.currentIndex(), QModelIndex())

    def schema_changed(self, *args):
        if len(args) == 3 and isinstance(args[1], QModelIndex) and args[2] == [Qt.FontRole]:
            return
        self.schema_data["fields"].update(self.schema_model.field_properties())
        self.model.schema = SchemaIndex(self.schema_data)
        self.view.setColumnHidden(3, not self.model.schema.has_meaningful_labels())
        self.view.viewport().update()
        self.update_description_panel(self.view.currentIndex(), QModelIndex())
        self.mark_dirty()

    def array_actions(self, menu, node):
        """Array indices have optional, individually stored v1 fields."""
        if self.schema_data is None or self.schema_locked:
            return
        fields = self.schema_data["fields"]
        if node.parent and isinstance(node.parent.value, list):
            remove = node.path in fields
            title = "Удалить свойства элемента" if remove else "Добавить свойства элемента"
            menu.addAction(title).triggered.connect(lambda: self.array_properties([node], remove))
        if isinstance(node.value, list) and node.children:
            for remove, label in ((False, "Создать свойства всех элементов"),
                                  (True, "Удалить индивидуальные свойства элементов")):
                targets = [n for n in node.children if (n.path in fields) == remove]
                action = menu.addAction(label)
                action.setEnabled(bool(targets))
                action.triggered.connect(lambda checked=False, items=targets, delete=remove:
                                         self.array_properties(items, delete))

    def array_properties(self, nodes, remove):
        if remove and not dialogs.confirm(self, "Удаление свойств", f"Удалить свойства элементов ({len(nodes)})? Значения и вложенные поля сохранятся.", "Удалить"):
            return
        fields = self.schema_data["fields"]
        for node in nodes:
            if remove:
                fields.pop(node.path, None)
            else:
                fields.setdefault(node.path, field_defaults(node.key, node.value))
        self.refresh_schema_view()
        self.mark_dirty()

    def open_schema_menu(self, pos):
        index = self.schema_view.indexAt(pos)
        menu = QMenu(self)
        if not index.isValid():
            self.add_variable_actions(menu)
            menu.exec(self.schema_view.viewport().mapToGlobal(pos))
            return
        node = index.internalPointer()
        field = self.schema_field_for_node(node)
        if not field:
            self.add_variable_actions(menu)
            menu.exec(self.schema_view.viewport().mapToGlobal(pos))
            return
        self.array_actions(menu, field.variable)
        if field.has_schema_properties and not self.schema_locked:
            variable_node = field.variable
            for name in OPTIONAL_SCHEMA_PROPERTIES:
                action = menu.addAction(f"Добавить {name}")
                action.setEnabled(name not in field.value and (name != "default" or bool(variable_node and variable_node.is_leaf())))
                action.triggered.connect(lambda checked=False, n=name: self.schema_model.insert_child(field, n, self.default_schema_property_value(field, n)))
            if node.parent is field and node.key in OPTIONAL_SCHEMA_PROPERTIES and node.key not in REQUIRED_SCHEMA_PROPERTIES:
                menu.addSeparator()
                menu.addAction("Удалить свойство").triggered.connect(lambda: self.schema_model.remove_node(node))
            menu.addSeparator()
        self.add_variable_navigation_action(menu, field.schema_path)
        menu.addSeparator()
        self.add_variable_actions(menu)
        menu.exec(self.schema_view.viewport().mapToGlobal(pos))

    def open_context_menu(self, pos):
        index = self.view.indexAt(pos)
        menu = QMenu(self)
        if not index.isValid():
            self.add_variable_actions(menu)
            menu.exec(self.view.viewport().mapToGlobal(pos))
            return

        node = index.internalPointer()

        if isinstance(node.value, (dict, list)):
            add_action = QAction("Добавить в узел...", self)
            if icons:
                add_action.setIcon(icons.get_qicon("ADD"))
            add_action.triggered.connect(lambda: self.create_node(node))
            menu.addAction(add_action)

        self.array_actions(menu, node)
        schema_node = self.get_schema_field_node(node)
        if schema_node:
            schema_menu = menu.addMenu("Свойства схемы")
            if icons:
                schema_menu.setIcon(icons.get_qicon("SETTINGS"))

            for prop_name in SCHEMA_FIELD_DEFAULTS:
                action = QAction(f"Добавить {prop_name}", self)
                action.setEnabled(prop_name not in schema_node.value)
                action.triggered.connect(
                    lambda checked=False, n=schema_node, p=prop_name: self.add_schema_property(n, p)
                )
                schema_menu.addAction(action)

            schema_menu.addSeparator()
            fill_action = QAction("Добавить все недостающие", self)
            fill_action.triggered.connect(lambda: self.fill_schema_node_properties(schema_node))
            schema_menu.addAction(fill_action)

        required_property = bool(schema_node and node is not schema_node and node.key in REQUIRED_SCHEMA_PROPERTIES)
        if node.parent and isinstance(node.parent.value, dict) and not required_property:
            rename_action = QAction("Переименовать ключ...", self)
            if icons:
                rename_action.setIcon(icons.get_qicon("SETTINGS"))
            rename_action.triggered.connect(lambda: self.rename_node_key(node))
            menu.addAction(rename_action)

        if not required_property:
            delete_action = QAction("Удалить", self)
            if icons:
                delete_action.setIcon(icons.get_qicon("DELETE"))
            delete_action.triggered.connect(lambda: self.delete_node(node))
            menu.addAction(delete_action)

        if not self.schema_mode:
            self.add_schema_navigation_action(menu, node.path)

        if menu.actions():
            menu.addSeparator()
        self.add_variable_actions(menu)
        menu.exec(self.view.viewport().mapToGlobal(pos))

    def schema_index_for_path(self, path: str) -> QModelIndex:
        """Find the schema row for an exact variable path."""
        if self.schema_model is None or self.schema_data is None:
            return QModelIndex()
        node = self.schema_model.field_nodes.get(path)
        if node is not None and node.has_schema_properties:
            return self.schema_model.index_for_node(node)
        return QModelIndex()

    def schema_field_for_node(self, node: Node) -> Optional[Node]:
        """Find the variable field owning a schema row or nested property."""
        while node is not None and self.schema_model is not None:
            if self.schema_model.is_field_node(node):
                return node
            node = node.parent
        return None

    def variable_index_for_path(self, path: str) -> QModelIndex:
        """Find the variable row matching a full schema field path."""
        for node, node_path in self.variable_nodes().items():
            if node_path == path:
                return self.model.index_for_node(node)
        return QModelIndex()

    def add_variable_navigation_action(self, menu: QMenu, path: str):
        action = menu.addAction("Перейти к элементу переменной (&1)")
        if icons:
            action.setIcon(icons.get_qicon("LINK"))
        action.setEnabled(self.variable_index_for_path(path).isValid())
        action.triggered.connect(lambda: self.go_to_variable(path))

    def go_to_current_variable(self):
        """Navigate from the selected schema row without interrupting editing."""
        if (
            self.tabs.currentWidget() is not self.schema_view
            or self.schema_view.state() == QAbstractItemView.EditingState
        ):
            return
        current = self.schema_view.currentIndex()
        if current.isValid():
            field = self.schema_field_for_node(current.internalPointer())
            if field is not None:
                self.go_to_variable(field.schema_path)

    def go_to_variable(self, path: str):
        """Select and reveal a variable node for the given schema field path."""
        index = self.variable_index_for_path(path)
        if not index.isValid():
            return
        self.tabs.setCurrentWidget(self.view)
        parent = index.parent()
        while parent.isValid():
            self.view.expand(parent)
            parent = parent.parent()
        self.view.setCurrentIndex(index)
        self.view.scrollTo(index)
        self.view.setFocus()

    def add_schema_navigation_action(self, menu: QMenu, path: str):
        action = menu.addAction("Перейти к элементу схемы (&1)")
        if icons:
            action.setIcon(icons.get_qicon("LINK"))
        action.setEnabled(self.schema_index_for_path(path).isValid())
        action.triggered.connect(lambda: self.go_to_schema(path))

    def go_to_current_schema(self):
        """Navigate from the selected row without interrupting cell editing."""
        if self.tabs.currentWidget() is not self.view or self.view.state() == QAbstractItemView.EditingState:
            return
        current = self.view.currentIndex()
        if current.isValid():
            self.go_to_schema(current.internalPointer().path)

    def go_to_schema(self, path: str):
        """Select and reveal the matching field in the schema draft."""
        index = self.schema_index_for_path(path)
        if not index.isValid():
            return
        self.tabs.setCurrentWidget(self.schema_view)
        parent = index.parent()
        while parent.isValid():
            self.schema_view.expand(parent)
            parent = parent.parent()
        self.schema_view.expand(index)
        self.schema_view.setCurrentIndex(index)
        self.schema_view.scrollTo(index)
        self.schema_view.setFocus()

    def add_variable_actions(self, menu: QMenu):
        """Add actions for the complete variable, regardless of selection."""
        if self.schema_data is not None or self.keep_original_schema:
            check = menu.addAction("Проверить схему")
            if icons:
                check.setIcon(icons.get_qicon("SETTINGS"))
            check.triggered.connect(self.check_schema)
        export_action = menu.addAction("Экспортировать переменную...")
        import_action = menu.addAction("Импортировать переменную...")
        if icons:
            export_action.setIcon(icons.get_qicon("EXPORT"))
            import_action.setIcon(icons.get_qicon("IMPORT"))
        export_action.triggered.connect(self.export_variable)
        import_action.triggered.connect(self.import_variable)
        if not self.schema_mode:
            title = "Удалить схему" if self.schema_data is not None else "Создать схему"
            if self.keep_original_schema:
                return
            schema_action = menu.addAction(title)
            if icons:
                schema_action.setIcon(icons.get_qicon("SCHEMA_REMOVE" if self.schema_data is not None else "SCHEMA_ADD"))
            schema_action.setEnabled(not self.schema_locked)
            schema_action.triggered.connect(self.toggle_schema)

    def get_schema_field_node(self, node: Node) -> Optional[Node]:
        if not self.schema_mode:
            return None

        candidate = node if isinstance(node.value, dict) else node.parent
        if not candidate or not isinstance(candidate.value, dict):
            return None
        if candidate.parent and candidate.parent.key == "fields":
            return candidate
        return None

    def default_schema_property_value(self, node: Node, prop_name: str) -> Any:
        if prop_name == "default":
            for variable_node, path in self.variable_nodes().items():
                if path == getattr(node, "schema_path", node.key) and variable_node.is_leaf():
                    return copy.deepcopy(variable_node.value)
            return None
        if prop_name == "label":
            return str(node.key)
        if prop_name == "widget":
            widget = node.value.get("widget")
            return widget if widget else "string"
        if prop_name == "icon":
            widget = str(node.value.get("widget", "string"))
            return {
                "object": "SETTINGS",
                "array": "LIST",
                "string": "FILE_TXT",
                "int": "SLIDERS",
                "float": "SLIDERS",
                "bool": "OK",
                "null": "INFO",
            }.get(widget, "FILE_TXT")
        return copy.deepcopy(SCHEMA_FIELD_DEFAULTS[prop_name])

    def add_schema_property(self, node: Node, prop_name: str):
        if prop_name in node.value:
            return
        self.model.insert_child(node, prop_name, self.default_schema_property_value(node, prop_name))
        self.view.expand(self.model.index_for_node(node))

    def fill_schema_node_properties(self, node: Node):
        for prop_name in SCHEMA_FIELD_DEFAULTS:
            if prop_name not in node.value:
                self.add_schema_property(node, prop_name)

    def fill_schema_properties(self):
        fields_node = next(
            (
                child
                for child in self.model.root.children
                if child.key == "fields" and isinstance(child.value, dict)
            ),
            None,
        )
        if not fields_node:
            QMessageBox.warning(self, "Ошибка", "В схеме нет объекта fields.")
            return

        for field_node in list(fields_node.children):
            if isinstance(field_node.value, dict):
                self.fill_schema_node_properties(field_node)

        QMessageBox.information(self, "OK", "Недостающие свойства схемы добавлены.")

    def rename_node_key(self, node: Node):
        parent = node.parent
        if not parent or not isinstance(parent.value, dict):
            return

        dialog = QDialog(self)
        dialog.setWindowTitle("Переименование ключа")
        layout = QFormLayout(dialog)
        key_edit = QLineEdit(str(node.key))
        layout.addRow("Новый ключ:", key_edit)

        buttons = QHBoxLayout()
        btn_ok = QPushButton("Переименовать")
        btn_cancel = QPushButton("Отмена")
        buttons.addStretch()
        buttons.addWidget(btn_ok)
        buttons.addWidget(btn_cancel)
        layout.addRow(buttons)

        btn_ok.clicked.connect(dialog.accept)
        btn_cancel.clicked.connect(dialog.reject)

        if not dialog.exec():
            return

        new_key = key_edit.text().strip()
        if new_key == node.key:
            return

        if not dialogs.confirm(self, "Переименование ключа",
                               f"Переименовать ключ '{node.key}' в '{new_key}'?\nСкрипты могут ожидать старое имя.", "Переименовать"):
            return
        self.model.rename_key(node, new_key)

    def create_node(self, node: Node):
        if not isinstance(node.value, (dict, list)):
            return
        dialog = NewItemDialog(node, self)
        if not dialog.exec():
            return
        key, value = dialog.get_data()
        if self.model.insert_child(node, key, value):
            self.view.expand(self.model.index_for_node(node))

    def delete_node(self, node: Node):
        if node == self.model.root:
            return
        if dialogs.confirm(self, "Удаление элемента", f"Удалить элемент '{node.key}'?", "Удалить"):
            parent = node.parent
            row = parent.children.index(node)
            if self.model.remove_node(node):
                target = parent.children[min(row, len(parent.children)-1)] if parent.children else parent
                self.view.setCurrentIndex(self.model.index_for_node(target))

    def toggle_schema(self):
        if self.schema_data is None:
            self.create_default_schema()
            return
        if not dialogs.confirm(self, "Удалить схему", "Удалить схему при сохранении?", "Удалить схему"):
            return
        self.clear_schema_view()
        self.mark_dirty()

    def clear_schema_view(self):
        """Remove the schema tab and its display metadata from the draft."""
        self.schema_data = None
        index = self.tabs.indexOf(self.schema_view)
        if index >= 0:
            self.tabs.removeTab(index)
        self.schema_model = None
        self.model.schema = SchemaIndex(None)
        self.view.setColumnHidden(3, True)
        self.view.viewport().update()
        self.update_description_panel(self.view.currentIndex(), QModelIndex())

    def create_default_schema(self):
        if self.keep_original_schema or unsafe_keys(self.current_data()):
            self.check_schema()
            return
        self.schema_data = build_default_schema(self.var_name, self.current_data())
        self.refresh_schema_view()
        self.tabs.setCurrentWidget(self.schema_view)
        self.mark_dirty()

    def export_variable(self):
        """Export the current draft and its optional schema as JSON files."""
        directory = QFileDialog.getExistingDirectory(self, "Папка для экспорта переменной")
        if not directory:
            return
        try:
            if any(char in self.var_name for char in '<>:"/\\|?*') or self.var_name in ("", ".", ".."):
                raise ValueError("Имя переменной нельзя использовать как имя файла Windows.")
            target = Path(directory) / f"{self.var_name}.var"
            schema_path = Path(directory) / f"{self.var_name}.sxema"
            if self.schema_data is None and schema_path.exists():
                raise ValueError(f"Рядом уже существует файл схемы {schema_path.name}. Выберите другую папку или переместите этот файл.")
            existing = [path.name for path in (target, schema_path) if path.exists() and (path == target or self.schema_data is not None)]
            if existing and not dialogs.confirm(
                self, "Экспорт переменной", f"Перезаписать файлы: {', '.join(existing)}?",
                "Заменить",
            ):
                return
            self.validate_draft()
            variable_text = json.dumps(self.current_data(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            schema_text = json.dumps(self.schema_data, ensure_ascii=False, indent=2, allow_nan=False) + "\n" if self.schema_data is not None else None
            files = {target: variable_text}
            if schema_text is not None:
                files[schema_path] = schema_text
            self.write_export_files(files)
            QMessageBox.information(self, "Экспорт переменной", f"Переменная экспортирована: {target}")
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Ошибка экспорта", str(exc))

    @staticmethod
    def write_export_files(files: dict[Path, str]):
        """Stage both files and restore previous contents if replacement fails."""
        directory = next(iter(files)).parent
        temp_path = Path(tempfile.mkdtemp(prefix=".pysm-export-", dir=directory))
        preserve_backup = False
        try:
            staged = []
            for index, (target, content) in enumerate(files.items()):
                source = temp_path / f"new-{index}"
                source.write_text(content, encoding="utf-8")
                backup = temp_path / f"old-{index}" if target.exists() else None
                if backup is not None:
                    shutil.copy2(target, backup)
                staged.append((target, source, backup))
            replaced = []
            try:
                for target, source, backup in staged:
                    source.replace(target)
                    replaced.append((target, backup))
            except OSError as exc:
                failures = []
                for target, backup in reversed(replaced):
                    try:
                        if backup is None:
                            target.unlink()
                        else:
                            backup.replace(target)
                    except OSError as rollback_error:
                        failures.append(f"{target}: {rollback_error}")
                if failures:
                    preserve_backup = True
                    raise OSError(
                        f"{exc}; не удалось восстановить: {'; '.join(failures)}. "
                        f"Резервные копии сохранены в {temp_path}"
                    ) from exc
                raise
        finally:
            if not preserve_backup:
                shutil.rmtree(temp_path, ignore_errors=True)

    def import_variable(self):
        """Validate both files before replacing the in-memory editor draft."""
        filename, _ = QFileDialog.getOpenFileName(self, "Импорт переменной", "", "Переменные (*.var)")
        if not filename:
            return
        try:
            path = Path(filename)
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, (dict, list)):
                raise ValueError("Файл переменной должен содержать JSON-объект или массив.")
            schema_path = path.with_suffix(".sxema")
            schema = None
            if not self.schema_mode and schema_path.exists():
                schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
                schema = checked_schema(data, schema)
            if self.schema_mode:
                checked_schema({}, data)
            if (self.has_changes() or self.keep_original_schema) and not dialogs.confirm(
                self, "Импорт переменной", "Заменить черновик импортированными данными? Если рядом нет .sxema, при сохранении схема будет удалена.", "Импортировать",
            ):
                return
            self.keep_original_schema = False
            self.schema_model = None
            self.model.beginResetModel()
            self.model.root = Node("root", data)
            self.model.endResetModel()
            self._node_paths = self.variable_nodes()
            self._node_types = {node: json_type_name(node.value) for node in self._node_paths}
            self.schema_data = schema
            if schema is None:
                self.clear_schema_view()
            else:
                self.refresh_schema_view()
            self.view.expandAll()
            self.resize_non_value_columns_to_contents()
            self.adjust_value_column_width()
            self.update_description_panel(self.view.currentIndex(), QModelIndex())
            self.mark_dirty()
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Ошибка импорта", str(exc))

    def validate_draft(self):
        if self.schema_mode:
            checked_schema({}, self.current_data())
        elif self.schema_data is not None:
            checked_schema(self.current_data(), self.schema_data)

    def reload_snapshot(self, actual):
        """Reload both drafts after an explicit discard decision."""
        data, kind, locked = actual.get(self.var_name, ({}, "json", False))
        if locked or kind != "json" or not isinstance(data, (dict, list)):
            raise ValueError("Актуальная переменная недоступна для редактирования.")
        self.baseline = actual
        self.is_new = self.var_name not in actual
        self.original_data = copy.deepcopy(data)
        self.clear_schema_view()
        self.model.beginResetModel()
        self.model.root = Node("root", copy.deepcopy(data))
        self.model.endResetModel()
        self._node_paths = self.variable_nodes()
        self._node_types = {node: json_type_name(node.value) for node in self._node_paths}
        self.load_baseline(data, None)
        if self.schema_data is not None:
            self.refresh_schema_view()
        self.view.expandAll()
        self.resize_non_value_columns_to_contents()
        self.show_report()
        self.mark_dirty()

    def save(self):
        """Finish only after the storage backend confirms the complete change."""
        decisions = None
        while True:
            try:
                self.validate_draft()
                data, changed = save_draft(self, self.current_data(), decisions)
                break
            except Changed as conflict:
                decisions = dialogs.resolve(self, conflict)
                if decisions == "reload":
                    try:
                        self.reload_snapshot(conflict.snapshot)
                    except ValueError as exc:
                        QMessageBox.warning(self, "Загрузка данных", str(exc))
                    return
                if not decisions:
                    return
            except Exception as exc:
                if not dialogs.confirm(self, "Не удалось сохранить изменения",
                                       f"Запись {self.var_name} не подтверждена.\n{exc}\nЧерновик остаётся в редакторе.",
                                       "Повторить", "Вернуться в редактор"):
                    return
        self.original_data = copy.deepcopy(data)
        self.original_schema = copy.deepcopy(self.schema_data)
        self.is_new = False
        self.saved = True
        self.dirty = False
        if not changed:
            QMessageBox.information(self, "Сохранение", "Изменений для записи нет.")
        status = JsonEditorStatus.SAVED if changed else JsonEditorStatus.UNCHANGED
        self._complete(status, data, changed)
        self.close()

    def cancel(self):
        if self.confirm_discard():
            self.force_close = True
            self._complete(
                JsonEditorStatus.CANCELLED,
                copy.deepcopy(self.original_data),
                False,
            )
            self.close()

    def _complete(self, status: JsonEditorStatus, value: Any, changed: bool) -> None:
        """Publish the session result exactly once."""

        if self.result is not None:
            return
        self.result = JsonEditorResult(
            status,
            self.var_name,
            copy.deepcopy(value),
            changed,
        )
        self.finished.emit(self.result)

    def confirm_discard(self) -> bool:
        if self.saved or not self.has_changes():
            return True
        dialog = QMessageBox(
            QMessageBox.Question,
            "Есть несохраненные изменения",
            "Закрыть редактор без сохранения?",
            parent=self,
        )
        dialog.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        dialog.button(QMessageBox.Yes).setText("Да")
        dialog.button(QMessageBox.No).setText("Нет")
        dialog.setDefaultButton(QMessageBox.No)
        return dialog.exec() == QMessageBox.Yes

    def closeEvent(self, event: QCloseEvent):
        if self.saved or self.force_close:
            event.accept()
            return
        if self.confirm_discard():
            self.force_close = True
            self._complete(
                JsonEditorStatus.CANCELLED,
                copy.deepcopy(self.original_data),
                False,
            )
            event.accept()
        else:
            event.ignore()


def validate_variable(
    var_name: str,
    context: Any = None,
) -> tuple[dict[str, Any], Any]:
    """Validate that a context path can be edited as JSON."""

    variable_data, value = load_context_variable(var_name, context)
    if not variable_data:
        raise ValueError(f"Переменная '{var_name}' не найдена в контексте.")
    if variable_data.get("type") != "json":
        raise ValueError(f"Переменная '{var_name}' имеет тип '{variable_data.get('type')}', а нужен 'json'.")
    if variable_data.get("read_only", False):
        raise ValueError(f"Переменная '{var_name}' защищена от записи.")
    if not isinstance(value, (dict, list)):
        raise ValueError(f"Значение переменной '{var_name}' должно быть объектом или массивом JSON.")
    return variable_data, value


def validate_new_path(var_name: str, context: Any) -> None:
    """Reject paths that the structured context writer cannot create safely."""

    if not var_name or not var_name.strip():
        raise ValueError("Имя переменной не может быть пустым.")
    parts = var_name.split(".")
    if any(not part for part in parts):
        raise ValueError(f"Некорректное имя переменной '{var_name}'.")
    if len(parts) == 1:
        return
    base = context.get_variable(parts[0])
    if base is None:
        return
    if base.get("read_only", False):
        raise ValueError(f"Переменная '{parts[0]}' защищена от записи.")
    value = base.get("value")
    if base.get("type") != "json" or not isinstance(value, dict):
        raise ValueError(f"Переменная '{parts[0]}' должна быть объектом JSON.")
    for part in parts[1:]:
        if isinstance(value, dict):
            if part not in value:
                return
            value = value[part]
        elif isinstance(value, list):
            if not part.isascii() or not part.isdigit() or int(part) >= len(value):
                raise ValueError(f"Недопустимый индекс массива в пути '{var_name}'.")
            value = value[int(part)]
        else:
            raise ValueError(f"Невозможно создать вложенную переменную '{var_name}'.")


def load_schema(var_name: str, context: Any = None) -> Optional[dict[str, Any]]:
    """Load the optional ``<var_name>__schema`` context variable."""

    if is_schema_variable(var_name):
        return None

    schema_name = schema_var_name_for(var_name)
    variable_data, value = load_context_variable(schema_name, context)
    if not variable_data:
        return None
    if variable_data.get("type") != "json" or not isinstance(value, dict):
        logger.warning("Ignoring invalid schema variable %s", schema_name)
        return None
    return value


def show_json_editor_error(message: str, *, apply_theme: bool = True) -> None:
    """Show a themed startup error without terminating the caller."""

    app = QApplication.instance() or QApplication([])
    if apply_theme:
        theme_api.apply_theme_to_app(app)
    QMessageBox.critical(None, "Ошибка", message)


def create_json_editor(
    var_name: str,
    *,
    title: str = "Редактор JSON",
    message: str = "",
    context: Any = None,
    parent: Optional[QWidget] = None,
) -> JsonEditor:
    """Create a validated editor window without starting an event loop."""

    context = pysm_context if context is None else context
    variable_data, _ = load_context_variable(var_name, context)
    is_new = variable_data is None
    if is_new:
        validate_new_path(var_name, context)
        variable_data, data = {"type": "json", "value": {}, "read_only": False}, {}
    else:
        variable_data, data = validate_variable(var_name, context)
    schema_mode = is_schema_variable(var_name)
    return JsonEditor(
        var_name=var_name,
        data=data,
        variable_data=variable_data,
        schema=None,  # The editor takes one snapshot including invalid schema metadata.
        title=title,
        msg=message,
        schema_mode=schema_mode,
        context=context,
        parent=parent,
        is_new=is_new,
    )


def edit_json_variable(
    var_name: str,
    *,
    title: str = "Редактор JSON",
    message: str = "",
    context: Any = None,
    parent: Optional[QWidget] = None,
    apply_theme: bool = True,
    open_schema: bool = False,
) -> JsonEditorResult:
    """Open the visual editor and return the user's save/cancel decision.

    A local event loop is used so the function neither starts nor terminates the
    host application's main Qt event loop. With a parent, the editor is modal
    to its window. Set open_schema to select the schema tab when available.
    """

    app = QApplication.instance() or QApplication([])
    if apply_theme:
        theme_api.apply_theme_to_app(app)

    window = create_json_editor(
        var_name,
        title=title,
        message=message,
        context=context,
        parent=parent,
    )
    event_loop = QEventLoop()
    result_holder: list[JsonEditorResult] = []

    def finish(result: JsonEditorResult) -> None:
        result_holder.append(result)
        event_loop.quit()

    window.finished.connect(finish)
    if parent is not None:
        window.setWindowModality(Qt.WindowModal)
    if open_schema and window.tabs.indexOf(window.schema_view) >= 0:
        window.tabs.setCurrentWidget(window.schema_view)
    window.show()
    event_loop.exec()

    window.deleteLater()
    if result_holder:
        return result_holder[0]
    return JsonEditorResult(
        JsonEditorStatus.CANCELLED,
        var_name,
        copy.deepcopy(window.current_data()),
        False,
    )
