"""Personal photo and cluster details above the layout plan preview."""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QBoxLayout, QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget,
)
from pysm_lib.pysm_theme_api import theme_api


class _Caption(QLabel):
    """Keep long filenames and location names from widening the splitter."""

    def __init__(self, *, bold=False):
        super().__init__()
        self._value = ""
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        font = self.font()
        font.setBold(bold)
        self.setFont(font)

    def display(self, value, tooltip=""):
        self._value = value
        self.setAccessibleName(value)
        self.setToolTip(tooltip)
        self._fit_text()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_text()

    def _fit_text(self):
        self.setText(self.fontMetrics().elidedText(
            self._value, Qt.TextElideMode.ElideMiddle, self.contentsRect().width()
        ))


def _style_block(frame, name, theme_key, *, hover=False):
    style = theme_api.get_parsed_style(theme_key)
    background = style.get("background-color", "palette(window)")
    foreground = style.get("color", "palette(window-text)")
    hover_style = ""
    if hover:
        base = QColor(background)
        if not base.isValid():
            base = frame.palette().window().color()
        shade = base.darker(125) if base.lightness() > 65 else base.lighter(145)
        hover_style = f"QFrame#{name}:enabled:hover {{ background-color: {shade.name()}; }}"
    frame.setObjectName(name)
    frame.setStyleSheet(
        f"QFrame#{name} {{ background-color: {background}; border-radius: 5px; }}"
        f"QFrame#{name} QLabel {{ color: {foreground}; background: transparent; }}"
        f"{hover_style}"
    )


class _ClusterCard(QFrame):
    """Treat the title, value and padding as a single double-click target."""

    doubleClicked = Signal()

    def __init__(self, title, name, theme_key):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        _style_block(self, name, theme_key, hover=True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 5, 10, 5)
        column.setSpacing(2)
        self.caption = _Caption()
        self.caption.display(title)
        self.value = _Caption(bold=True)
        column.addWidget(self.caption)
        column.addWidget(self.value)
        # Keep hover, tooltips and double clicks on the whole card, including its text.
        for label in (self.caption, self.value):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            event.accept()
            self.doubleClicked.emit()
            return
        super().mouseDoubleClickEvent(event)

    def display(self, value, action):
        self.value.display(value)
        self.setToolTip(action)


class PlacementHeader(QFrame):
    """Show the real location and the selected student's optional virtual placement."""

    def __init__(self):
        super().__init__()
        _style_block(self, "photoPlacement", "collection_info")
        self._row = QBoxLayout(QBoxLayout.Direction.LeftToRight, self)
        self._row.setContentsMargins(12, 7, 8, 7)
        self._row.setSpacing(8)
        identity = QVBoxLayout()
        identity.setSpacing(3)
        self.student_name = _Caption(bold=True)
        self.filename = _Caption()
        self.message = QLabel()
        self.message.setWordWrap(True)
        for label in (self.student_name, self.filename, self.message):
            identity.addWidget(label)
        self._row.addLayout(identity, 2)
        self.cards = QWidget()
        cards = QHBoxLayout(self.cards)
        cards.setContentsMargins(0, 0, 0, 0)
        cards.setSpacing(6)
        self.real = _ClusterCard("Исходный кластер", "realCluster", "set_header")
        self.virtual = _ClusterCard("Виртуальный кластер", "virtualCluster", "script_success_block")
        cards.addWidget(self.real, 1)
        cards.addWidget(self.virtual, 1)
        self._row.addWidget(self.cards, 3)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Stack the cards below the filename in the narrow default right pane.
        narrow = event.size().width() < self.fontMetrics().horizontalAdvance("Виртуальный кластер") * 3 + 100
        direction = QBoxLayout.Direction.TopToBottom if narrow else QBoxLayout.Direction.LeftToRight
        if direction != self._row.direction():
            self._row.setDirection(direction)
            self._row.setStretch(0, 0 if narrow else 2)
            self._row.setStretch(1, 0 if narrow else 3)

    def show_message(self, text):
        self.cards.hide()
        self.student_name.hide()
        self.filename.hide()
        self.message.setText(text)
        self.message.show()

    def show_photo(self, student, filename, real, virtual):
        """Update the visible photo and the actions available for this student."""
        self.message.hide()
        self.student_name.display(f"{student.surname} {student.name}".strip(), student.display_name)
        self.filename.display(filename, filename)
        choose = "Двойной щелчок — выбрать виртуальный кластер"
        self.real.display(real, choose)
        self.virtual.display(virtual or "Не назначен",
                             "Двойной щелчок — вернуть в исходный кластер" if virtual else choose)
        self.student_name.show()
        self.filename.show()
        self.cards.show()
