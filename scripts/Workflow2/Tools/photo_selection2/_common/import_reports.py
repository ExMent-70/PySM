"""Reports for the standalone selection importer."""
from __future__ import annotations
from html import escape
from .domain import ImportEntry
from pysm_lib import theme_api
from pysm_lib.pysm_report_api import DashboardBuilder, ResourceNode
IS_MANAGED_RUN = True

class ImportReportMixin:
    """Render roster and import diagnostics without scanning photographs."""

    def _show_student_report(self, row: int) -> None:
        """Render roster details without design colors and the current selection."""
        student = self.roster.students[row]
        selection = self.document.students.get(student.student_id)
        builder = DashboardBuilder(icon_size=18)
        builder.add_header_boxed(
            f"УЧЕНИК: {escape(student.display_name.upper())}",
            extra_html=(
                f"<span style='margin-left:auto'>{escape(student.student_id)}</span>"
            ),
            icon_size=22,
            vertical_padding=9,
        )

        builder.parts.append(
            f"<table width='100%' cellspacing='0' cellpadding='4' "
            f"style='border-collapse:collapse; color:{builder.theme.text_main}'>"
        )
        labels = {
            "student_id": "Идентификатор",
            "surname": "Фамилия",
            "name": "Имя",
            "patronymic": "Отчество",
            "rank": "Роль",
            "shoot_order": "Порядок съёмки",
            "alpha_order": "Алфавитный порядок",
            "service_type": "Услуга",
            "service_cost": "Стоимость услуги",
            "extra_services": "Дополнительные услуги",
            "info": "Дополнительная информация",
        }
        hidden_fields = {"color1", "color1_fg", "color2", "color2_fg"}
        display_data = dict(student.raw_data)
        display_data["shoot_order"] = self.shoot_orders.get(student.student_id)
        visible_fields = (
            (key, value) for key, value in display_data.items()
            if key not in hidden_fields
        )
        for index, (key, value) in enumerate(visible_fields):
            background = builder.theme.bg_base if index % 2 == 0 else builder.theme.bg_alt
            if key == "info" and isinstance(value, dict) and value:
                builder.parts.append(
                    f"<tr style='background-color:{background}'>"
                    f"<td colspan='2' style='padding:4px 7px'><b>"
                    f"{escape(labels[key])}</b></td></tr>"
                )
                for info_key, info_value in value.items():
                    value_html = self._student_value_html(str(info_key), info_value)
                    value_html = (
                        value_html.replace("\r\n", "\n")
                        .replace("\r", "\n")
                        .replace("\n", "<br>")
                    )
                    builder.parts.append(
                        f"<tr style='background-color:{background}'>"
                        f"<td valign='top' style='width:38%; padding:4px 7px'><b>"
                        f"{escape(str(info_key))}:</b></td>"
                        f"<td valign='top' style='padding:4px 7px'>{value_html}</td>"
                        "</tr>"
                    )
                continue
            builder.parts.append(
                f"<tr style='background-color:{background}'>"
                f"<td style='width:38%; padding:4px 7px'><b>"
                f"{escape(labels.get(key, key))}</b></td>"
                f"<td style='padding:4px 7px'>{self._student_value_html(key, value)}</td>"
                "</tr>"
            )
        builder.parts.append("</table>")
        if self.shoot_order_error:
            builder.parts.append(f"<p>{escape(self.shoot_order_error)}</p>")

        numbers = selection.selected_numbers if selection else []
        badge_color = builder.theme.ok if numbers else builder.theme.text_sub
        builder.add_header_boxed(
            "ВЫБРАННЫЕ ФОТОГРАФИИ",
            extra_html=(
                f"<span style='margin-left:auto; color:{badge_color}; font-weight:bold'>"
                f"{len(numbers)} фото</span>"
            ),
        )
        if numbers:
            number_html = "&nbsp;&nbsp;".join(
                f"<code style='font-size:14px'><b>{escape(number)}</b></code>"
                for number in numbers
            )
            builder.parts.append(f"<p>{number_html}</p>")
        else:
            builder.parts.append(
                f"<p style='color:{builder.theme.text_sub}'>Номера не выбраны.</p>"
            )
        builder.parts.append(
            "<table cellspacing='0' cellpadding='3'>"
            f"<tr><td><b>Ответ получен:</b></td><td>"
            f"{'Да' if selection and selection.responded else 'Нет'}</td></tr>"
            f"<tr><td><b>Источник:</b></td><td>"
            f"{escape(selection.source if selection else '—')}</td></tr>"
            "</table>"
        )
        warnings = self.selection_analysis.warnings(student.student_id, numbers, f"{student.surname} {student.name}")
        if self.selection_analysis.error or warnings:
            builder.add_header_boxed("ПРОВЕРКА ВЫБРАННЫХ НОМЕРОВ")
            builder.parts.append(self._portrait_hint_html(student.student_id, numbers))
            messages = [self.selection_analysis.error] if self.selection_analysis.error else warnings
            color = self._theme_text_color("icon_danger", "#c62828")
            builder.parts.append("<ul>" + "".join(f"<li><span style='color:{color}'>{escape(message)}</span></li>" for message in messages) + "</ul>")
        builder.add_list_zebra([
            ResourceNode("Файл списка учеников", self.roster.path, "file")
        ])
        self.import_result.setHtml(self._message_header_html() + builder.get_html())

    def _portrait_hint_html(self, student_id: str, numbers, analysis=None) -> str:
        """Place the analysis-based portrait range before diagnostic details."""
        analysis = self.selection_analysis if analysis is None else analysis
        hint = analysis.portrait_hint(student_id, numbers)
        return f"<p>{escape(hint)}</p>" if hint else ""

    def _validation_summary_html(self, document, analysis) -> str:
        """Report an explicit saved document, independently of the editor draft."""
        builder = DashboardBuilder(icon_size=18)
        builder.add_header_boxed("СВОДНАЯ ПРОВЕРКА ВЫБРАННЫХ НОМЕРОВ")
        if analysis.error:
            builder.parts.append(f"<p>{escape(analysis.error)}</p>")
            return builder.get_html()
        details = []
        for student in self.roster.students:
            selection = document.students.get(student.student_id)
            numbers = selection.selected_numbers if selection else []
            warnings = analysis.warnings(
                student.student_id, numbers, f"{student.surname} {student.name}"
            )
            if warnings:
                details.append((student, numbers, warnings))
        if not details:
            builder.parts.append("<p>Замечаний по выбранным номерам нет.</p>")
            return builder.get_html()
        count = sum(len(warnings) for _, _, warnings in details)
        builder.parts.append(
            f"<p>Учеников с замечаниями: <b>{len(details)}</b>. Ошибок: <b>{count}</b>.</p>"
        )
        color = self._theme_text_color("icon_danger", "#c62828")
        for student, numbers, warnings in details:
            builder.parts.append(
                f"<p><b>{escape(student.display_name)} ({escape(student.student_id)})</b></p>"
            )
            builder.parts.append(self._portrait_hint_html(student.student_id, numbers, analysis))
            builder.parts.append("<ul>" + "".join(
                f"<li><span style='color:{color}'>{escape(message)}</span></li>"
                for message in warnings
            ) + "</ul>")
        return builder.get_html()

    def _student_value_html(self, key: str, value) -> str:
        """Format arbitrary list fields without losing nested information."""
        if value is None or value == "":
            return "—"
        if isinstance(value, bool):
            return "Да" if value else "Нет"
        if isinstance(value, dict):
            if not value:
                return "Нет"
            return "<ul>" + "".join(
                f"<li><b>{escape(str(child_key))}:</b> "
                f"{self._student_value_html(str(child_key), child_value)}</li>"
                for child_key, child_value in value.items()
            ) + "</ul>"
        if isinstance(value, list):
            if not value:
                return "Нет"
            return "<ul>" + "".join(
                f"<li>{self._student_value_html(key, item)}</li>" for item in value
            ) + "</ul>"
        text = escape(str(value))
        if key.startswith("color") and str(value).startswith("#"):
            return (
                f"<span style='background-color:{text}; border:1px solid #777; "
                f"padding:1px 12px'>&nbsp;</span>&nbsp; <code>{text}</code>"
            )
        return text

    def _theme_text_color(self, style_name: str, fallback: str) -> str:
        if IS_MANAGED_RUN and theme_api:
            return theme_api.get_parsed_style(style_name).get("color", fallback)
        return fallback

    def _show_import_result(
        self,
        entries: list[ImportEntry],
        unresolved: list,
        *,
        source: str,
        status: str,
    ) -> None:
        success_color = self._theme_text_color("icon_success", "#218838")
        error_color = self._theme_text_color("status_error", "#c62828")
        warning_color = self._theme_text_color("icon_warning", "#b26a00")
        source_labels = {
            "csv": "CSV",
            "ai_json": "AI JSON",
        }
        if status.startswith("Ошибка"):
            status_color = error_color
        elif "отменён" in status.casefold():
            status_color = warning_color
        else:
            status_color = success_color
        parts = [
            "<h3>Последний импорт</h3>",
            f"<p><b>Источник:</b> {escape(source_labels.get(source, source))}<br>",
            f'<b>Статус:</b> <span style="color:{status_color}">{escape(status)}</span></p>',
            f'<h4 style="color:{success_color}">Корректные записи: {len(entries)}</h4>',
        ]
        if entries:
            parts.append("<ol>")
            for entry in entries:
                student = self.roster.by_id[entry.student_id]
                numbers = ", ".join(entry.selected_numbers) or "пустой ответ"
                parts.append(
                    "<li><b>"
                    + escape(student.display_name)
                    + "</b>"
                    + (
                        "<br>Из импорта: " + escape(entry.source_person)
                        if entry.source_person and entry.source_person != student.display_name
                        else ""
                    )
                    + "<br><code>"
                    + escape(numbers)
                    + "</code></li>"
                )
            parts.append("</ol>")
        else:
            parts.append("<p>Нет.</p>")

        parts.append(
            f'<h4 style="color:{error_color}">Требуют внимания: {len(unresolved)}</h4>'
        )
        if unresolved:
            parts.append("<ol>")
            for item in unresolved:
                if isinstance(item, dict):
                    person = str(item.get("source_person") or item.get("source_file") or "Без имени")
                    reason = str(item.get("reason") or "Не удалось сопоставить ученика")
                    numbers = item.get("selected_numbers") or []
                    number_text = ", ".join(str(number) for number in numbers) or "номера не найдены"
                    candidates = item.get("candidates") or []
                    candidate_text = ", ".join(str(value) for value in candidates)
                    parts.append(
                        "<li><b>"
                        + escape(person)
                        + "</b><br><code>"
                        + escape(number_text)
                        + "</code><br><span style=\"color:"
                        + warning_color
                        + "\">"
                        + escape(reason)
                        + "</span>"
                        + ("<br>Кандидаты: " + escape(candidate_text) if candidate_text else "")
                        + "</li>"
                    )
                else:
                    parts.append("<li>" + escape(str(item)) + "</li>")
            parts.append("</ol>")
        else:
            parts.append("<p>Нет.</p>")
        if self.selection_analysis.error:
            color = self._theme_text_color("icon_danger", "#c62828")
            parts.append(f'<p style="color:{color}">' + escape(self.selection_analysis.error) + "</p>")
        else:
            details = [(entry, self.selection_analysis.warnings(entry.student_id, entry.selected_numbers,
                        f"{self.roster.by_id[entry.student_id].surname} {self.roster.by_id[entry.student_id].name}"))
                       for entry in entries]
            details = [(entry, warnings) for entry, warnings in details if warnings]
            if details:
                parts.append("<h4>Проверка выбранных номеров</h4><ul>")
                for entry, warnings in details:
                    name = self.roster.by_id[entry.student_id].display_name
                    color = self._theme_text_color("icon_danger", "#c62828")
                    parts.append("<li><b>" + escape(name) + "</b>"
                                 + self._portrait_hint_html(entry.student_id, entry.selected_numbers) + "<ul>"
                                 + "".join(f"<li><span style='color:{color}'>" + escape(message) + "</span></li>" for message in warnings)
                                 + "</ul></li>")
                parts.append("</ul>")
        self.import_result.setHtml(self._message_header_html() + "".join(parts))
