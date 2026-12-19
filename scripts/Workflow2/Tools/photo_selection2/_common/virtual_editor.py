"""Personal placement controls for the layout plan window."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEventLoop, Qt, QTimer
from PySide6.QtGui import QBrush, QPalette
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel,
    QMenu, QMessageBox, QProgressBar, QPushButton, QWidget,
)
from pysm_lib.pysm_icons import icons

from . import window_base
from .virtual_locations import virtual_name


class LocationDialog(QDialog):
    """Choose an existing column or validate a new name before accepting."""

    def __init__(self, parent, result, *, selection=None, rename=None):
        super().__init__(parent)
        self.setWindowTitle("Перемещение фотографии" if selection else "Переименование кластера")
        self.setMinimumWidth(420)
        self.result_data = result
        self.rename = rename
        layout = QFormLayout(self)
        self.combo = QComboBox()
        self.combo.setEditable(True)
        self.combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if selection:
            student, current, number = selection
            layout.addRow("Ученик", QLabel(parent.roster.by_id[student].display_name))
            layout.addRow("Фотография", QLabel(number))
            layout.addRow("Исходный кластер", QLabel(result.records[number].location))
            layout.addRow("Текущий кластер", QLabel(current))
            self.combo.addItems([name for name in result.virtual.names if name != current])
            self.combo.addItem(result.virtual.next_name(result.real_names))
            self.combo.completer().setFilterMode(Qt.MatchFlag.MatchContains)
        else:
            self.combo.setEditText(rename)
        layout.addRow("Виртуальный кластер", self.combo)
        hint = ("Выберите кластер или введите новое имя. Перенос касается только этого ученика."
                if selection else "Название изменится для всех учеников. Проверьте привязки шаблонов.")
        message = QLabel(hint)
        message.setWordWrap(True)
        layout.addRow(message)
        buttons = QDialogButtonBox()
        buttons.addButton("Переместить" if selection else "Переименовать",
                          QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Отмена", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.combo.lineEdit().selectAll()

    def accept(self):
        try:
            name = virtual_name(self.combo.currentText())
            plan = self.result_data.virtual
            if self.rename is None and name in plan.names:
                self.name = name
            else:
                self.name = plan.check_name(name, self.result_data.real_names, replacing=self.rename)
        except ValueError as error:
            QMessageBox.warning(self, "Название кластера", str(error))
            return
        super().accept()


class VirtualEditorMixin:
    """Manage a draft independently of the file's readiness and UI selection."""

    def _init_editor(self, layout):
        self._saved_virtual = None
        self._location_conflicts = []
        self._plan_version = None
        self._confirmed_stale = ()
        self._close_on_save = False
        self._retry_save = False
        self._context_notice = ""
        self._pending_context_names = set()
        self._discarded = False
        self.editor = QWidget()
        actions = QHBoxLayout(self.editor)
        actions.setContentsMargins(0, 0, 0, 0)
        self.move_button = QPushButton("Переместить")
        self.move_button.setIcon(icons.get_qicon("FOLDER_VIRTUAL", 18))
        self.move_button.clicked.connect(self._choose_location)
        actions.addWidget(self.move_button)
        self.return_button = QPushButton("Вернуть в исходный")
        self.return_button.clicked.connect(lambda: self._move_current(None))
        actions.addWidget(self.return_button)
        self.placement.real.doubleClicked.connect(self.move_button.click)
        self.placement.virtual.doubleClicked.connect(self._activate_virtual_card)
        layout.addWidget(self.editor)
        self.editor.hide()
        header = self.student_location_table.horizontalHeader()
        header.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        header.customContextMenuRequested.connect(self._column_menu)
        self.progress_label = QLabel()
        self.progress_bar = QProgressBar()
        self.progress_timer = QTimer(self)
        self.progress_timer.setSingleShot(True)
        self.progress_timer.timeout.connect(self._show_progress)
        for widget in (self.progress_label, self.progress_bar):
            widget.hide()
            layout.addWidget(widget)

    def _show_progress(self):
        if self._worker is not None:
            self.progress_label.show()
            self.progress_bar.show()

    def _update_progress(self, done, total):
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(done)
        self.progress_bar.setFormat("%v из %m  (%p%)")

    def _table_progress(self, done, total):
        """Let Qt repaint between batches while editing and nested starts are disabled."""
        if self._worker is not None and (done == total or done % 32 == 0):
            self._update_progress(done, total)
            QCoreApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    @property
    def manual_dirty(self):
        result = self.state.build_result
        return self._saved_virtual is not None and result is not None and result.virtual != self._saved_virtual

    def _update_editor(self):
        table = self.student_location_table
        personal = self.view_tabs.currentWidget() is table
        self.editor.setVisible(personal)
        key = table.selection_key() if personal else None
        result = self.state.build_result
        active = bool(result and key and key[2] and key[2] in result.assignments.get(key[0], ()))
        if result and self._location_conflicts:
            self.move_button.setEnabled(False)
            self.return_button.setEnabled(False)
            self.placement.show_message("Совпадение локаций. Переименуйте виртуальный столбец правой кнопкой.")
            return
        self.move_button.setEnabled(active)
        self.return_button.setEnabled(active and (key[0], key[2]) in result.virtual.moves)
        if not active:
            self.placement.show_message("Выберите фотографию в строке ученика")
            return
        student, _, number = key
        record = result.records[number]
        preview = self._find_preview_jpg(number)
        self.placement.show_photo(
            self.roster.by_id[student],
            preview.name if preview else Path(record.analysis_filename).name,
            record.location,
            result.virtual.moves.get((student, number)),
        )

    def _activate_virtual_card(self):
        """Use the same assignment state and safeguards as the preview buttons."""
        button = self.return_button if self.return_button.isEnabled() else self.move_button
        button.click()

    def _choose_location(self):
        key = self.student_location_table.selection_key()
        if key and key[2]:
            dialog = LocationDialog(self, self.state.build_result, selection=key)
            if dialog.exec():
                self._move_current(dialog.name)

    def _move_current(self, target):
        key = self.student_location_table.selection_key()
        result = self.state.build_result
        if not key or not result or self._worker or self.view_tabs.currentWidget() is not self.student_location_table:
            return
        student, _, number = key
        if number not in result.assignments.get(student, ()):
            return
        result.virtual.move(student, number, target, result.real_names)
        self._refresh_placements((student, result.location_for(student, number), number))

    def _refresh_placements(self, key):
        """Rebuild the personal view from the draft without rescanning photos."""
        result = self.state.build_result
        self.state.assignments_dirty = not self._assignment_file_matches_result(result)
        self._render_student_location_table(result, self._matrix_files)
        self._render_assignment_summary()
        self.student_location_table.restore_selection(key)
        self._on_assignment_tab_changed()

    def _column_menu(self, position):
        table = self.student_location_table
        header = table.horizontalHeader()
        column = header.logicalIndexAt(position)
        if column <= 0 or self._worker:
            return
        name = table.horizontalHeaderItem(column).text()
        result = self.state.build_result
        if name not in result.virtual.names:
            return
        menu = QMenu(self)
        rename = menu.addAction("Переименовать кластер")
        remove = menu.addAction("Удалить кластер")
        selected = menu.exec(header.mapToGlobal(position))
        menu.deleteLater()
        if selected == rename:
            dialog = LocationDialog(self, result, rename=name)
            if dialog.exec():
                self._edit_column(name, dialog.name)
        elif selected == remove:
            affected = [key for key, target in result.virtual.moves.items() if target == name]
            students = len({key[0] for key in affected})
            message = (f"Удалить {name}? Учеников: {students}. Переносов: {len(affected)}.\n"
                       "Кадры вернутся в исходные локации. Проверьте привязки шаблонов.")
            if self._confirm_action(message, "Удалить"):
                self._edit_column(name, None)

    def _edit_column(self, old, new):
        result = self.state.build_result
        key = self.student_location_table.selection_key()
        if new is None:
            result.virtual.remove(old)
        else:
            result.virtual.rename(old, new, result.real_names)
        if key and key[1] == old:
            student, _, number = key
            location = result.location_for(student, number) if number else new
            key = student, location, number
        self._refresh_placements(key)

    def _style_virtual_columns(self, result):
        table = self.student_location_table
        self._location_conflicts = result.virtual.conflicts(result.real_names)
        for index in range(1, table.columnCount()):
            item = table.horizontalHeaderItem(index)
            if item.text() in result.virtual.names:
                item.setIcon(icons.get_qicon("FOLDER_VIRTUAL", 18))
                item.setForeground(QBrush(table.palette().color(QPalette.ColorRole.Link)))
                item.setToolTip("Виртуальный кластер. Правой кнопкой — переименовать или удалить.")

    def _confirm_action(self, message, action):
        dialog = QMessageBox(QMessageBox.Icon.Question, "Виртуальные кластеры", message, parent=self)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        button = dialog.addButton(action, QMessageBox.ButtonRole.AcceptRole)
        cancel = dialog.addButton("Отмена", QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(cancel)
        dialog.setEscapeButton(cancel)
        dialog.exec()
        return dialog.clickedButton() == button

    def _confirm_close(self):
        button = QMessageBox.StandardButton
        dialog = QMessageBox(QMessageBox.Icon.Question, "Несохранённые изменения",
                             "Сохранить изменения плана вёрстки перед закрытием?",
                             button.Save | button.Discard | button.Cancel, self)
        for role, text in ((button.Save, "Сохранить"), (button.Discard, "Не сохранять"),
                           (button.Cancel, "Отмена")):
            dialog.button(role).setText(text)
        dialog.setDefaultButton(button.Cancel)
        dialog.setEscapeButton(button.Cancel)
        return dialog.exec()

    def _obsolete_text(self, stale):
        lines = []
        for student, number, name in stale:
            person = self.roster.by_id.get(student)
            who = f"{person.display_name} ({student})" if person else student
            reason = "кадр больше не назначен" if person else "ученика нет в списке"
            lines.append(f"{who} · {number} · {name} — {reason}")
        return "\n".join(lines)

    def _sync_locations(self, result, previous) -> bool:
        """Merge only this session's virtual keys, preserving covers and other sessions."""
        self._pending_context_names.update(previous)
        context = window_base.pysm_context
        if not window_base.IS_MANAGED_RUN or not context or not context.is_managed:
            self._context_notice = "Контекст PySM недоступен. Источники Каталогизатора не обновлены."
            return True
        self._show_worker_stage("Обновление контекста PySM…")
        path = f"sys_location_name.{self.config.photo_session}"
        try:
            existing = context.get_structured(path, {})
            if not isinstance(existing, dict):
                raise ValueError(f"Некорректное значение {path}")
            updated = existing.copy()
            real = {name.casefold() for name in result.real_names}
            for old in self._pending_context_names.difference(result.virtual.names):
                if old.casefold() not in real:
                    updated.pop(old, None)
            covers = self._virtual_covers(result)
            updated.update(covers)
            if updated != existing or getattr(context, "_is_dirty", False) is True:
                context.set_structured(path, updated, commit=True)
                if context.get_structured(path) != updated or getattr(context, "_is_dirty", False) is True:
                    raise ValueError(f"Не удалось записать {path}")
            self._pending_context_names.clear()
            self._context_notice = "Источники Каталогизатора синхронизированы."
            missing = [name for name, filename in covers.items() if not filename]
            if missing:
                self._context_notice += " Без миниатюры в Каталогизаторе: " + ", ".join(missing) + "."
            return True
        except Exception as error:
            self._context_notice = f"План записан. Контекст PySM не обновлён: {error}"
            QMessageBox.warning(self, "Источники Каталогизатора",
                                self._context_notice + "\nДля повтора нажмите «Создать план вёрстки».")
            return False
