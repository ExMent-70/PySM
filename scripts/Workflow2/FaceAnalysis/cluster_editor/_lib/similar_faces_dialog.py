"""Пакетная визуальная проверка похожих лиц перед назначением."""

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Slot
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QStyle, QStyleOptionButton, QVBoxLayout,
)
from pysm_lib.pysm_theme_api import set_widget_class

from .editor_delegates import FACE_PIXMAP_ROLE, ITEM_PADDING, FaceItemDelegate
from .image_requests import face_thumbnail_request
from .dialog_window_state import bind_dialog_state
from .dialog_theme import information_block as _information_block, emphasize as _emphasize, style_primary_button as _style_primary_button


def _face_count_text(count):
    suffix = 'лиц' if 11 <= count % 100 <= 14 else {1: 'лицо', 2: 'лица', 3: 'лица', 4: 'лица'}.get(count % 10, 'лиц')
    return f'{count} {suffix}'


class BatchFaceDelegate(FaceItemDelegate):
    """Карточка панели лиц с флажком, отрисованным стилем текущей темы."""

    def __init__(self, parent):
        super().__init__(parent)
        self.checkbox = QCheckBox(parent)
        self.checkbox.ensurePolished()
        self.checkbox.hide()

    def checkbox_rect(self, rect):
        """Располагает флажок с отступом внутри правого верхнего края миниатюры."""
        width = self.parent().iconSize().width()
        image_left = rect.x() + (rect.width() - width) // 2
        return QRect(image_left + width - 18 - 3, rect.y() + ITEM_PADDING + 3, 18, 18)

    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        checkbox = QStyleOptionButton()
        checkbox.initFrom(self.checkbox)
        checkbox.rect = self.checkbox_rect(option.rect)
        checkbox.palette = option.palette
        checkbox.state = QStyle.StateFlag.State_Off
        if index.data(Qt.ItemDataRole.CheckStateRole) in (Qt.CheckState.Checked, Qt.CheckState.Checked.value):
            checkbox.state = QStyle.StateFlag.State_On
        if index.flags() & Qt.ItemFlag.ItemIsEnabled:
            checkbox.state |= QStyle.StateFlag.State_Enabled
        if option.state & QStyle.StateFlag.State_MouseOver:
            checkbox.state |= QStyle.StateFlag.State_MouseOver
        self.checkbox.style().drawPrimitive(
            QStyle.PrimitiveElement.PE_IndicatorCheckBox, checkbox, painter, self.checkbox
        )

    def editorEvent(self, event, model, option, index):
        if not (index.flags() & Qt.ItemFlag.ItemIsEnabled):
            return False
        if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            if (event.button() != Qt.MouseButton.LeftButton
                    or not self.checkbox_rect(option.rect).contains(event.position().toPoint())):
                return False
            if event.type() == QEvent.Type.MouseButtonPress:
                return True
        elif event.type() == QEvent.Type.KeyPress:
            if event.key() not in (Qt.Key.Key_Space, Qt.Key.Key_Select):
                return False
        else:
            return False
        checked = index.data(Qt.ItemDataRole.CheckStateRole) in (Qt.CheckState.Checked, Qt.CheckState.Checked.value)
        return model.setData(index, Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked,
                             Qt.ItemDataRole.CheckStateRole)


class SimilarFacesDialog(QDialog):
    """Показывает кандидатов с независимым выбором одного лица на фото."""

    def __init__(self, entries, target_name, parent, *, image_cache, image_loader,
                 preview_callback=None, info_note=""):
        super().__init__(parent)
        self.entries = entries
        self.image_cache = image_cache
        self.image_loader = image_loader
        self.preview_callback = preview_callback
        self.channels = set()
        self._updating = False
        self._initial_selection_pending = True
        self.setWindowTitle("Проверка похожих лиц")
        self.resize(960, 720)
        bind_dialog_state(self, 'similar_faces')
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        photo_count = len({entry[0].address.filename for entry in entries})
        header = _information_block(self, 'similarFacesHeader', 'collection_info')
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 8, 12, 8)
        identity = QVBoxLayout()
        identity.setSpacing(2)
        identity.addWidget(QLabel("Ученик", header))
        self.student_label = QLabel(target_name, header)
        self.student_label.setTextFormat(Qt.TextFormat.PlainText)
        self.student_label.setWordWrap(True)
        _emphasize(self.student_label, 3)
        identity.addWidget(self.student_label)
        header_layout.addLayout(identity, 1)
        self.found_label = QLabel(f"Найдено: {photo_count} фото · {_face_count_text(len(entries))}", header)
        self.found_label.setWordWrap(False)
        _emphasize(self.found_label, 1)
        header_layout.addWidget(self.found_label)
        layout.addWidget(header)

        instruction = _information_block(self, 'similarFacesInstruction', 'status_skipped')
        instruction_layout = QVBoxLayout(instruction)
        instruction_layout.setContentsMargins(12, 8, 12, 8)
        instruction_layout.setSpacing(2)
        title = QLabel("Проверьте выбранные лица", instruction)
        _emphasize(title, 1)
        instruction_layout.addWidget(title)
        explanation = QLabel("На каждой фотографии можно выбрать только одно лицо.", instruction)
        explanation.setWordWrap(True)
        instruction_layout.addWidget(explanation)
        if info_note:
            note = QLabel(info_note, instruction)
            note.setTextFormat(Qt.TextFormat.PlainText)
            note.setWordWrap(True)
            instruction_layout.addWidget(note)
        layout.addWidget(instruction)
        self.list_widget = QListWidget(self)
        set_widget_class(self.list_widget, "face-panel")
        self.list_widget.setViewMode(QListWidget.ViewMode.IconMode)
        self.list_widget.setItemDelegate(BatchFaceDelegate(self.list_widget))
        self.list_widget.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list_widget.setMovement(QListWidget.Movement.Static)
        self.list_widget.setMouseTracking(True)
        self.list_widget.viewport().setMouseTracking(True)
        self.list_widget.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.list_widget.viewport().setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.list_widget.setIconSize(QSize(150, 150))
        self.list_widget.setGridSize(QSize(190, 225))
        self.list_widget.setSpacing(6)
        self.list_widget.itemChanged.connect(self._item_changed)
        self.list_widget.itemDoubleClicked.connect(self._preview)
        layout.addWidget(self.list_widget, 1)
        status_block = _information_block(self, 'similarFacesStatus', 'collection_info')
        status_layout = QHBoxLayout(status_block)
        status_layout.setContentsMargins(12, 6, 12, 6)
        self.status = QLabel(status_block)
        _emphasize(self.status)
        status_layout.addWidget(self.status)
        status_layout.addStretch(1)
        self.status_hint = QLabel(status_block)
        self.status_hint.setWordWrap(False)
        self.status_hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        status_layout.addWidget(self.status_hint)
        layout.addWidget(status_block)
        controls = QHBoxLayout()
        self.select_all_button = QPushButton("Выбрать все", self)
        self.select_all_button.setToolTip("Выбрать самого похожего доступного кандидата на каждой фотографии")
        self.select_all_button.clicked.connect(self.select_all)
        controls.addWidget(self.select_all_button)
        clear_button = QPushButton("Снять выбор", self)
        clear_button.clicked.connect(self.clear_selection)
        controls.addWidget(clear_button)
        controls.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        self.accept_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.accept_button.setText("Назначить выбранные")
        self.accept_button.setToolTip("Назначить отмеченные лица (1)")
        _style_primary_button(self.accept_button)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Отмена")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        controls.addWidget(buttons)
        layout.addLayout(controls)
        self._accept_shortcut = QShortcut(QKeySequence(Qt.Key.Key_1), self)
        self._accept_shortcut.setAutoRepeat(False)
        self._accept_shortcut.activated.connect(self.accept_button.click)
        self.image_loader.imageReady.connect(self._image_ready)
        self._populate()

    def _populate(self):
        self._updating = True
        for index, (hit, face, path, source_size) in enumerate(self.entries):
            display_name = path.name if len(path.name) <= 21 else "…" + path.name[-20:]
            item = QListWidgetItem(f"{display_name}\nЛицо #{hit.address.position + 1} · {hit.distance:.3f}")
            item.setToolTip(f"{path.name}\nКосинусное расстояние: {hit.distance:.3f}")
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.list_widget.addItem(item)
            request = face_thumbnail_request(self.image_cache, path, face.bbox, (150, 150),
                                             padding=0.2, variant="cluster_editor.similar_batch.v1",
                                             source_size=source_size)
            if request is None:
                self._mark_image_unavailable(item)
                continue
            channel = ("similar-batch", id(self), index)
            self.channels.add(channel)
            self.image_loader.request(request, channel=channel, persist=True, disk_format="PNG")
        self._updating = False
        self._update_status()

    @Slot(object)
    def _image_ready(self, result):
        channel = result.channel
        if channel not in self.channels:
            return
        self.channels.discard(channel)
        item = self.list_widget.item(channel[2])
        self._updating = True
        try:
            if result.image.isNull():
                self._mark_image_unavailable(item)
            else:
                item.setData(FACE_PIXMAP_ROLE, QPixmap.fromImage(result.image))
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
        finally:
            self._updating = False
        self._update_status()

    @staticmethod
    def _mark_image_unavailable(item):
        item.setText(item.text().splitlines()[0] + "\nНет миниатюры")
        item.setToolTip(item.toolTip() + "\nНе удалось загрузить миниатюру; выбрать лицо нельзя.")

    def _item_changed(self, item):
        if self._updating:
            return
        if item.checkState() == Qt.CheckState.Checked:
            filename = self.entries[item.data(Qt.ItemDataRole.UserRole)][0].address.filename
            self._updating = True
            for i in range(self.list_widget.count()):
                other = self.list_widget.item(i)
                if other is not item and self.entries[i][0].address.filename == filename:
                    other.setCheckState(Qt.CheckState.Unchecked)
            self._updating = False
        self._update_status()

    def _update_status(self):
        waiting = len(self.channels)
        if self._initial_selection_pending and not self._updating and not waiting:
            self._initial_selection_pending = False
            self.select_all()
            if self.accept_button.isEnabled():
                self.accept_button.setFocus(Qt.FocusReason.OtherFocusReason)
            return
        selected = len(self.selected_hits())
        self.status.setText(f"Выбрано фотографий: {selected}")
        self.status_hint.setText(f"Загружается миниатюр: {waiting}" if waiting else
                                 "Двойной щелчок — открыть фото")
        self.select_all_button.setEnabled(waiting == 0)
        self.list_widget.setEnabled(waiting == 0)
        can_accept = waiting == 0 and selected > 0
        self.accept_button.setEnabled(can_accept)
        self._accept_shortcut.setEnabled(can_accept)

    def select_all(self):
        """Отмечает лучшего доступного кандидата для каждого снимка."""
        seen = set()
        self._updating = True
        for i, (hit, _face, _path, _size) in enumerate(self.entries):
            item = self.list_widget.item(i)
            filename = hit.address.filename
            selected = bool(item.flags() & Qt.ItemFlag.ItemIsEnabled) and filename not in seen
            item.setCheckState(Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
            if selected:
                seen.add(filename)
        self._updating = False
        self._update_status()

    def clear_selection(self):
        self._updating = True
        for i in range(self.list_widget.count()):
            self.list_widget.item(i).setCheckState(Qt.CheckState.Unchecked)
        self._updating = False
        self._update_status()

    def selected_hits(self):
        return [entry[0] for i, entry in enumerate(self.entries)
                if self.list_widget.item(i).checkState() == Qt.CheckState.Checked]

    def _preview(self, item):
        if self.preview_callback:
            self.preview_callback(self.entries[item.data(Qt.ItemDataRole.UserRole)][0])

    def done(self, result):
        for channel in list(self.channels):
            self.image_loader.cancel(channel)
        self.channels.clear()
        try:
            self.image_loader.imageReady.disconnect(self._image_ready)
        except (RuntimeError, TypeError):
            pass
        super().done(result)
