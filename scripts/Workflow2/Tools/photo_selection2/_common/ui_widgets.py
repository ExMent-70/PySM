"""Reusable Qt widgets and dialogs for the photo selection workflow."""

from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtGui import QPixmap, QTextOption
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QHBoxLayout,
    QFrame, QLabel, QPlainTextEdit, QScrollArea, QTextBrowser, QVBoxLayout, QWidget,
)

from pysm_lib.pysm_image_cache import (
    AsyncImageLoader,
    AsyncImageResult,
    ImageRequest,
)

from pysm_lib.pysm_report_api import DashboardBuilder

from .constants import PHOTO_NUMBER_DIGITS
from .csv_import import CsvIdentity, CsvTable, import_table, suggest_columns
from .domain import coalesce_import_entries
from .roster import StudentRoster


class AnswerCheckBox(QCheckBox):
    """Theme-aware answer checkbox that also forwards row double-clicks."""

    rowDoubleClicked = Signal()

    def mouseDoubleClickEvent(self, event):
        self.rowDoubleClicked.emit()
        event.accept()


class ImagePreviewLabel(QLabel):
    """Theme-friendly preview backed by the shared asynchronous image API."""

    RESIZE_DEBOUNCE_MS = 80

    def __init__(self, image_loader: AsyncImageLoader, parent=None):
        super().__init__(parent)
        self._image_loader = image_loader
        self._channel = ("photo-selection-preview", id(self))
        self._request_id: int | None = None
        self.image_path: Path | None = None
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self._request_current_image)
        self._image_loader.imageReady.connect(self._on_image_ready)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setMinimumHeight(220)
        self.setWordWrap(True)
        self.setText("Выберите строку фотографии для предпросмотра JPG")

    def show_image(self, path: Path) -> None:
        """Schedule a non-blocking preview request for ``path``."""

        self.image_path = Path(path)
        self.clear()
        self.setText("Загрузка…")
        self.setToolTip(str(self.image_path))
        self._resize_timer.stop()
        self._request_current_image()

    def show_message(self, text: str) -> None:
        self.cancel_requests()
        self.image_path = None
        self.clear()
        self.setText(text)
        self.setToolTip("")

    def cancel_requests(self) -> None:
        """Prevent pending resize callbacks from submitting new work."""

        self._resize_timer.stop()
        self._image_loader.cancel(self._channel)
        self._request_id = None

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.image_path is not None:
            self._resize_timer.start(self.RESIZE_DEBOUNCE_MS)

    @Slot()
    def _request_current_image(self) -> None:
        path = self.image_path
        if path is None:
            return
        available = self.contentsRect().size()
        if available.width() < 1 or available.height() < 1:
            return
        request = ImageRequest(
            path,
            (available.width(), available.height()),
            mode="fit",
            allow_upscale=False,
            variant="photo_selection.preview.v1",
        )
        self._request_id = self._image_loader.request(
            request,
            channel=self._channel,
            persist=True,
            disk_format="JPG",
            quality=90,
        )

    @Slot(object)
    def _on_image_ready(self, result: AsyncImageResult) -> None:
        if result.channel != self._channel or result.request_id != self._request_id:
            return
        self._request_id = None
        if result.image.isNull():
            path = self.image_path
            name = path.name if path is not None else ""
            self.show_message(f"Не удалось открыть JPG:\n{name}")
            return
        self.clear()
        self.setPixmap(QPixmap.fromImage(result.image))


class SelectedNumbersDialog(QDialog):
    """Multiline number editor that wraps long lists to the available width."""

    def __init__(self, display_name: str, initial_text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Выбранные номера")
        self.resize(430, 260)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(
            f"{display_name}\n"
            "Введите номера через пробел, запятую или точку с запятой:"
        ))

        self.editor = QPlainTextEdit(initial_text)
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.editor.setWordWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        self.editor.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        layout.addWidget(self.editor, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def text(self) -> str:
        return self.editor.toPlainText()


class CsvMappingDialog(QDialog):
    """Map CSV fields and preview the exact rows passed to import confirmation."""

    def __init__(self, table: CsvTable, roster: StudentRoster, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Сопоставление столбцов CSV")
        self.resize(850, 570)
        self.table = table
        self.roster = roster
        fields, numbers = suggest_columns(table.headers)
        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        layout.addLayout(body, 1)
        left = QVBoxLayout()
        body.addLayout(left, 5)
        group = QGroupBox("Идентификация ученика")
        left.addWidget(group)
        self.form = QFormLayout(group)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.mode = QComboBox()
        self.mode.addItem("По student_id", "id")
        self.mode.addItem("ФИО в одном столбце", "full")
        self.mode.addItem("ФИО в отдельных столбцах", "parts")
        self.form.addRow("Способ", self.mode)
        self.fields = {}
        for key, label in (("id", "student_id"), ("full", "ФИО"), ("surname", "Фамилия"),
                           ("name", "Имя"), ("patronymic", "Отчество")):
            combo = QComboBox()
            combo.addItem("Не использовать" if key == "patronymic" else "Выберите столбец", "")
            for header in table.headers:
                if header:
                    combo.addItem(header, header)
            combo.setCurrentIndex(combo.findData(fields[key]))
            self.fields[key] = combo
            self.form.addRow(label, combo)
        default = "id" if fields["id"] else "full" if fields["full"] else "parts"
        self.mode.setCurrentIndex(self.mode.findData(default))
        self.example = QLabel()
        self.example.setTextFormat(Qt.TextFormat.PlainText)
        self.example.setWordWrap(True)
        self.form.addRow("Пример", self.example)

        photos = QGroupBox("Столбцы с номерами фотографий")
        left.addWidget(photos, 1)
        photo_layout = QVBoxLayout(photos)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        # Qt cannot load inline SVG data URLs in QSS. Only supply the mark here.
        mark = Path(__file__).parent / "resources" / "csv_check.svg"
        content.setStyleSheet(f'QCheckBox::indicator:checked {{ image: url("{mark.as_posix()}"); }}')
        checks = QVBoxLayout(content)
        checks.setContentsMargins(4, 4, 4, 4)
        checks.setSpacing(6)
        self.number_checks: dict[str, QCheckBox] = {}
        for header in table.headers:
            if not header:
                continue
            # Keep CSV headers literal even when Qt would interpret '&' as a mnemonic.
            check = QCheckBox(header.replace("&", "&&"))
            check.setChecked(header in numbers)
            self.number_checks[header] = check
            checks.addWidget(check)
        checks.addStretch()
        scroll.setWidget(content)
        photo_layout.addWidget(scroll)
        self.preview = QTextBrowser()
        self.preview.setOpenLinks(False)
        body.addWidget(self.preview, 6)
        buttons = QDialogButtonBox()
        self.import_button = buttons.addButton("Импорт", QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("Отмена", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.mode.currentIndexChanged.connect(self._refresh_preview)
        for combo in self.fields.values():
            combo.currentIndexChanged.connect(self._refresh_preview)
        for check in self.number_checks.values():
            check.toggled.connect(self._refresh_preview)
        self._refresh_preview()

    def _refresh_preview(self):
        """Recalculate in memory. Never use identity fields as photo sources."""
        mode = self.mode.currentData()
        visible = ("surname", "name", "patronymic") if mode == "parts" else (mode,)
        for key, combo in self.fields.items():
            self.form.setRowVisible(combo, key in visible)
        identity = CsvIdentity(mode, *(self.fields[key].currentData() for key in visible))
        first = next((row for row in self.table.rows if any(row.values())), {})
        example = " ".join(first[col] for col in identity.columns if first.get(col))
        self.example.setText(example or "—")
        columns = []
        for header, check in self.number_checks.items():
            check.setHidden(header in identity.columns)
            if not check.isHidden() and check.isChecked():
                columns.append(header)
        self.entries, self.unresolved = [], []
        report = DashboardBuilder()
        report.add_header_boxed("Предварительная проверка")
        try:
            entries, self.unresolved = import_table(
                self.table, self.roster, identity, columns,
                min_digits=PHOTO_NUMBER_DIGITS, max_digits=PHOTO_NUMBER_DIGITS,
            )
        except ValueError as error:
            report.parts.append(f"<p>{escape(str(error))}</p>")
        else:
            self.entries = coalesce_import_entries(entries)
            self._preview_report(report, entries, columns)
        self.preview.setHtml(report.get_html())
        self.import_button.setEnabled(bool(self.entries))

    def _preview_report(self, report, rows, columns):
        """Separate raw row counts from unique students and assignments to apply."""
        ambiguous = sum(bool(item["candidates"]) for item in self.unresolved)
        missing = len(self.unresolved) - ambiguous
        extracted = sum(len(entry.selected_numbers) for entry in rows)
        extracted += sum(len(item["selected_numbers"]) for item in self.unresolved)
        assignments = sum(len(entry.selected_numbers) for entry in self.entries)
        empty = sum(not entry.selected_numbers for entry in self.entries)
        theme = report.theme
        metrics = (
            ("Строк с данными", len(rows) + len(self.unresolved), theme.text_main),
            ("Столбцов фотографий", len(columns), theme.text_main),
            ("Извлечено номеров", extracted, theme.text_main),
            ("Неоднозначных строк", ambiguous, theme.error),
            ("Строк без совпадения", missing, theme.error),
            ("Учеников к импорту", len(self.entries), theme.ok),
            ("Назначений к импорту", assignments, theme.ok),
        )
        report.parts.append('<table width="100%" cellspacing="0" cellpadding="4">')
        for i, (label, value, accent) in enumerate(metrics):
            bg = theme.bg_alt if i % 2 else theme.bg_base
            color = accent if value else theme.text_main
            report.parts.append(f'<tr bgcolor="{bg}" style="color:{theme.text_main}">'
                                f'<td>{label}</td><td align="right"><b style="color:{color}">{value}</b></td></tr>')
        report.parts.append("</table>")
        if empty:
            report.parts.append(f"<p><b>Пустых ответов — {empty}.</b> При замене прежние номера "
                                "этих учеников будут удалены.</p>")
        if self.unresolved:
            report.add_header_boxed("Строки, которые не будут импортированы")
            for item in self.unresolved:
                person = escape(item["source_person"] or "Без имени")
                candidates = ", ".join(item["candidates"])
                numbers = ", ".join(item["selected_numbers"]) or "Пустой ответ"
                report.parts.append(f'<p><b>Строка {item["row"]} · {person}</b><br>'
                                    f'{escape(item["reason"])}<br>{numbers}'
                                    + (f"<br>Кандидаты — {escape(candidates)}" if candidates else "") + "</p>")
        if self.entries:
            report.add_header_boxed("Выбор учеников")
            for entry in self.entries:
                person = self.roster.by_id[entry.student_id].display_name
                numbers = ", ".join(entry.selected_numbers) or "Пустой ответ"
                report.parts.append(f"<p><b>{escape(person)}</b> · {entry.student_id}<br>{numbers}</p>")
