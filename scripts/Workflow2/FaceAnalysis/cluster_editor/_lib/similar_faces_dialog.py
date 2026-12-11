"""Пакетная визуальная проверка похожих лиц перед назначением."""

from PySide6.QtCore import QEvent, QRect, QSize, Qt, Slot
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPalette, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFrame, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QStyle, QStyleOptionButton, QVBoxLayout,
)
from pysm_lib.pysm_theme_api import set_widget_class, theme_api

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

    SOURCE_THUMBNAIL_SIZE = 56

    def __init__(self, entries, target_name, parent, *, image_cache, image_loader,
                 preview_callback=None, info_note="", source_preview=None, student_id=""):
        super().__init__(parent)
        self.entries = entries
        self.image_cache = image_cache
        self.image_loader = image_loader
        self.preview_callback = preview_callback
        self.channels = set()
        self._source_channel = None
        source_rows = [i for i, (hit, *_) in enumerate(entries) if hit.is_source]
        self._source_row = source_rows[0] if len(source_rows) == 1 else None
        self._has_sources = bool(source_rows)
        self.source_thumbnail = None
        self._updating = False
        self._initial_selection_pending = True
        self.setWindowTitle("Проверка похожих лиц")
        self.resize(960, 720)
        bind_dialog_state(self, 'similar_faces')
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        source_path = None
        if self._source_row is not None:
            source_path = entries[self._source_row][2]
        elif source_preview is not None:
            source_path = source_preview[1]
        layout.addWidget(self._build_header(target_name, student_id, source_path))

        instruction = _information_block(self, 'similarFacesInstruction', 'status_skipped')
        instruction_layout = QVBoxLayout(instruction)
        instruction_layout.setContentsMargins(12, 8, 12, 8)
        instruction_layout.setSpacing(2)
        title = QLabel("Проверьте выбранные лица", instruction)
        _emphasize(title, 1)
        instruction_layout.addWidget(title)
        explanation = QLabel(f"Все выбранные лица будут идентифицированы как {target_name}", instruction)
        explanation.setTextFormat(Qt.TextFormat.PlainText)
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
        controls = QHBoxLayout()
        self.select_all_button = QPushButton("Выбрать все", self)
        self.select_all_button.setToolTip("Выбрать самого похожего доступного кандидата на каждой фотографии")
        self.select_all_button.clicked.connect(self.select_all)
        controls.addWidget(self.select_all_button)
        self._style_student_card()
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
        if self._source_row is None and source_preview is not None:
            self._load_source_thumbnail(*source_preview)

    def _build_header(self, target_name, student_id, source_path):
        """Собирает закреплённую карточку ученика и счётчики справа."""
        photo_count = len({entry[0].address.filename for entry in self.entries})
        header = _information_block(self, 'similarFacesHeader', 'collection_info')
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 8, 12, 8)
        self.student_card = QFrame(header)
        self.student_card.setObjectName('similarFacesStudentCard')
        card_layout = QHBoxLayout(self.student_card)
        card_layout.setContentsMargins(8, 5, 10, 5)
        card_layout.setSpacing(8)
        if source_path is not None:
            self.source_thumbnail = QLabel("…", self.student_card)
            self.source_thumbnail.setFixedSize(self.SOURCE_THUMBNAIL_SIZE, self.SOURCE_THUMBNAIL_SIZE)
            self.source_thumbnail.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.source_thumbnail.setAccessibleName("Исходное лицо")
            self.source_thumbnail.setToolTip(f"Исходное лицо: {source_path.name}")
            card_layout.addWidget(self.source_thumbnail)
        identity = QVBoxLayout()
        identity.setSpacing(2)
        self.student_label = QLabel(target_name.upper(), self.student_card)
        self.student_label.setTextFormat(Qt.TextFormat.PlainText)
        self.student_label.setWordWrap(False)
        _emphasize(self.student_label, 3)
        identity.addWidget(self.student_label)
        if student_id:
            self.student_id_label = QLabel(student_id, self.student_card)
            self.student_id_label.setTextFormat(Qt.TextFormat.PlainText)
            identity.addWidget(self.student_id_label)
        card_layout.addLayout(identity)
        header_layout.addWidget(self.student_card)
        header_layout.addStretch(1)
        counter_label = "К проверке" if self._has_sources else "Найдено"
        self.found_label = QLabel(f"{counter_label}: {photo_count} фото · {_face_count_text(len(self.entries))}", header)
        self.status = QLabel(header)
        counters = QVBoxLayout()
        counters.setSpacing(2)
        for label in (self.found_label, self.status):
            label.setWordWrap(False)
            label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            counters.addWidget(label)
        _emphasize(self.found_label, 1)
        _emphasize(self.status)
        header_layout.addLayout(counters)
        return header

    def _style_student_card(self):
        """Оформляет карточку как нейтральный элемент темы, без поведения кнопки."""
        self.select_all_button.ensurePolished()
        palette = self.select_all_button.palette()
        background = palette.color(QPalette.ColorRole.Button)
        foreground = theme_api.get_qcolor(
            'collection_info', 'color', palette.color(QPalette.ColorRole.ButtonText).name()
        )
        if not foreground.isValid():
            foreground = palette.color(QPalette.ColorRole.ButtonText)
        border = QColor(
            round(0.8 * background.red() + 0.2 * foreground.red()),
            round(0.8 * background.green() + 0.2 * foreground.green()),
            round(0.8 * background.blue() + 0.2 * foreground.blue()),
        )
        self.student_card.setStyleSheet(
            f"QFrame#similarFacesStudentCard {{ background-color: {background.name()}; "
            f"border: 1px solid {border.name()}; border-radius: 5px; }}"
            f"QFrame#similarFacesStudentCard QLabel {{ color: {foreground.name()}; background: transparent; }}"
        )

    def _thumbnail_request(self, face, path, source_size):
        """Использует один и тот же кроп для исходного лица и карточек."""
        size = self.list_widget.iconSize().width()
        return face_thumbnail_request(self.image_cache, path, face.bbox, (size, size),
                                      padding=0.2, variant="cluster_editor.similar_batch.v1",
                                      source_size=source_size)

    def _load_source_thumbnail(self, face, path, source_size):
        """Загружает исходное лицо, если его нет отдельной строкой в списке."""
        request = self._thumbnail_request(face, path, source_size)
        if request is None:
            self._set_source_thumbnail()
            return
        self._source_channel = ("similar-batch-source", id(self))
        self.image_loader.request(request, channel=self._source_channel, persist=True, disk_format="PNG")

    def _set_source_thumbnail(self, pixmap=None):
        """Обновляет неподвижный образец, не затрагивая отмеченные карточки."""
        label = self.source_thumbnail
        if pixmap is None or pixmap.isNull():
            label.setText("—")
            label.setToolTip(label.toolTip() + "\nМиниатюра недоступна.")
            return
        label.setPixmap(QIcon(pixmap).pixmap(label.size(), self.devicePixelRatioF()))

    def _populate(self):
        self._updating = True
        for index, (hit, face, path, source_size) in enumerate(self.entries):
            display_name = path.name if len(path.name) <= 21 else "…" + path.name[-20:]
            detail = "Исходное лицо" if hit.is_source else f"{hit.distance:.3f}"
            tooltip = "Исходное лицо" if hit.is_source else f"Косинусное расстояние: {hit.distance:.3f}"
            item = QListWidgetItem(f"{display_name}\nЛицо #{hit.address.position + 1} · {detail}")
            item.setToolTip(f"{path.name}\n{tooltip}")
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setFlags(Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.list_widget.addItem(item)
            request = self._thumbnail_request(face, path, source_size)
            if request is None:
                self._mark_image_unavailable(item, hit.is_source)
                if index == self._source_row:
                    self._set_source_thumbnail()
                continue
            channel = ("similar-batch", id(self), index)
            self.channels.add(channel)
            self.image_loader.request(request, channel=channel, persist=True, disk_format="PNG")
        self._updating = False
        self._update_status()

    @Slot(object)
    def _image_ready(self, result):
        channel = result.channel
        if self._source_channel is not None and channel == self._source_channel:
            self._source_channel = None
            self._set_source_thumbnail(QPixmap.fromImage(result.image))
            return
        if channel not in self.channels:
            return
        self.channels.discard(channel)
        index = channel[2]
        item = self.list_widget.item(index)
        self._updating = True
        try:
            if result.image.isNull():
                self._mark_image_unavailable(item, self.entries[index][0].is_source)
                if index == self._source_row:
                    self._set_source_thumbnail()
            else:
                pixmap = QPixmap.fromImage(result.image)
                item.setData(FACE_PIXMAP_ROLE, pixmap)
                if index == self._source_row:
                    self._set_source_thumbnail(pixmap)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
        finally:
            self._updating = False
        self._update_status()

    @staticmethod
    def _mark_image_unavailable(item, is_source):
        if is_source:
            # Это лицо уже было указано самим пользователем.
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEnabled)
            item.setToolTip(item.toolTip() + "\nМиниатюра недоступна.")
        else:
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
        self.status.setText(f"Загружается миниатюр: {waiting}" if waiting else
                            f"Выбрано фотографий: {selected}")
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
        if self._source_channel is not None:
            self.image_loader.cancel(self._source_channel)
            self._source_channel = None
        for channel in list(self.channels):
            self.image_loader.cancel(channel)
        self.channels.clear()
        try:
            self.image_loader.imageReady.disconnect(self._image_ready)
        except (RuntimeError, TypeError):
            pass
        super().done(result)
