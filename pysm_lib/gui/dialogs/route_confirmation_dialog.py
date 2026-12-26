"""Подтверждение перемещения или удаления скриптов в дереве рабочего процесса."""

from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QLabel, QStyle, QTextBrowser, QWidget,
)


class RouteConfirmationDialog(QDialog):
    """Показывает все затронутые переходы, оставляя вопрос и кнопки на экране."""

    def __init__(
        self, parent: Optional[QWidget], *, title: str, summary: str, issues: List[str],
        question: str, action: str, cancel: str, deleting: bool = False,
    ):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(title)
        layout = QGridLayout(self)
        layout.setSpacing(12)
        layout.setColumnStretch(1, 1)
        icon = QLabel()
        symbol = (
            QStyle.StandardPixmap.SP_MessageBoxWarning
            if issues else QStyle.StandardPixmap.SP_MessageBoxQuestion
        )
        icon.setPixmap(self.style().standardIcon(symbol).pixmap(32, 32))
        layout.addWidget(icon, 0, 0, Qt.AlignmentFlag.AlignTop)

        self.summary = QLabel()
        self.question = QLabel()
        for row, label, text in ((0, self.summary, summary), (2, self.question, question)):
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setText(text)
            label.setWordWrap(True)
            layout.addWidget(label, row, 1)

        screen = self.screen().availableGeometry()
        width = min(640, int(screen.width() * 0.9))
        max_height = int(screen.height() * 0.8)
        body = "\n\n".join(f"{i}. {line}" for i, line in enumerate(issues, 1))
        # QLabel не разрывает длинные имена без пробелов. Если вводный текст
        # не помещается, прокручиваем его вместе со списком, оставляя кнопки на месте.
        self.ensurePolished()
        if layout.minimumSize().width() > width or layout.heightForWidth(width) > max_height // 2:
            self.summary.hide()
            body = summary + ("\n\n" + body if body else "")
            layout.addWidget(icon, 1, 0, Qt.AlignmentFlag.AlignTop)
        self.issues = QTextBrowser()
        self.issues.setPlainText(body)
        self.issues.setVisible(bool(body))
        layout.addWidget(self.issues, 1, 1)
        layout.setRowStretch(1, 1)

        buttons = QDialogButtonBox()
        role = QDialogButtonBox.ButtonRole
        self.action_button = buttons.addButton(action, role.DestructiveRole if deleting else role.AcceptRole)
        self.cancel_button = buttons.addButton(cancel, role.RejectRole)
        self.action_button.setAutoDefault(False)
        self.cancel_button.setDefault(True)
        self.cancel_button.setFocus()
        self.action_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        layout.addWidget(buttons, 3, 0, 1, 2)

        # Рассчитываем высоту по перенесённым строкам. Длинный список прокручивается.
        self.resize(width, layout.heightForWidth(width))
        layout.activate()
        height = layout.heightForWidth(width)
        if body:
            document = self.issues.document()
            document.setTextWidth(self.issues.width() - 2 * self.issues.frameWidth())
            list_height = max(self.issues.minimumSizeHint().height(), int(document.size().height()) + 10)
            height += list_height - self.issues.sizeHint().height()
        self.resize(width, min(height, max_height))
