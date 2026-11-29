"""Comparison of workflow stages across photo sessions."""

from __future__ import annotations

from datetime import date, datetime
import html
from pathlib import Path

from .models import (
    ProcessingSessionSnapshot,
    ProjectReportOptions,
    ProjectResourceSnapshot,
)
from .scanner import RAW_SUFFIXES
from .summary_renderer import render_project_summary_html
from .workflow_renderer import (
    _WorkflowBuilder,
    _icon,
    _render_general,
    _render_order_results,
    _render_photo_session,
)

# These positions follow the shared workflow renderer's stage order.
_JPG_STAGE = 1
_LOCATION_STAGE = 5


_LABELS = (
    "RAW-файлы", "Конвертация в JPG", "Маски объектов",
    "Техническая кластеризация", "Кластеризация портретов",
    "Кластеризация по локациям", "Идентификация лиц",
    "Контроль ошибок идентификации", "XMP для RAW-конвертера",
    "HTML-отчёт о кластеризации", "Отбор фотографий",
    "Список фотографий для вёрстки", "Фотографии для альбома",
)


def _session_date(path: Path) -> date | None:
    """Estimate session date from the Capture folder and its direct RAW files."""
    try:
        dates = [path.stat().st_ctime]
        for item in path.iterdir():
            try:
                if item.is_file() and item.suffix.casefold() in RAW_SUFFIXES:
                    stat = item.stat()
                    dates.extend((stat.st_ctime, stat.st_mtime))
            except OSError:
                continue
        return datetime.fromtimestamp(min(dates)).date()
    except (OSError, ValueError, OverflowError):
        return None


def _modified_date(path: Path | None, available: bool) -> str:
    """Return the modification date of an available resource, if readable."""
    if path is None or not available:
        return ""
    try:
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m.%Y")
    except (OSError, ValueError, OverflowError):
        return ""


class _StageCollector(_WorkflowBuilder):
    """Reuse the workflow's stage decisions while collecting table cells."""

    def __init__(self, icon_size: int, session: ProcessingSessionSnapshot) -> None:
        super().__init__(icon_size)
        self.cells: list[str] = []
        self.location_index_path = (
            session.analysis_path / "_Embeddings" / "location_index_clustering.json"
        )
        self.counts = {
            0: session.raw_count,
            1: session.jpg_count,
            2: session.masks_count,
            8: session.xmp_count,
        }

    def subheader(self, text: str, path: Path | None = None, exists: bool = False) -> None:
        pass

    def stage(
        self, text: str, completed: bool, *, path: Path | None = None,
        path_exists: bool | None = None, resource_caption: str = "Открыть ресурс",
        resource_icon: str = "FILE", warning: bool = False,
    ) -> None:
        """Collect one centered cell using the shared workflow's status."""
        available = completed if path_exists is None else path_exists
        color = self.theme._get(
            "icon_success" if completed and not warning else "icon_danger",
            "color", "#27AE60" if completed and not warning else "#E74C3C",
        )
        resource = ""
        if path is not None:
            if len(self.cells) == _JPG_STAGE:
                resource_icon = "FILE_JPG"
            resource = self.resource_icon_link(
                path, resource_caption, resource_icon, available,
                color,
            )
        else:
            resource = _icon(
                "OK" if completed and not warning else "ERROR",
                self.icon_size, color=color,
            )
        date = _modified_date(path, available)
        if len(self.cells) == _LOCATION_STAGE:
            try:
                if self.location_index_path.is_file():
                    resource = self.resource_icon_link(
                        self.location_index_path, "Индекс кластеризации по локациям",
                        "OK" if completed and not warning else "ERROR", True, color,
                    )
                    if completed:
                        date = _modified_date(self.location_index_path, True)
            except OSError:
                pass
        count = self.counts.get(len(self.cells))
        count_html = f"<br>{count} шт." if count is not None and count > 0 else ""
        date_html = f'<br><small>{date}</small>' if date else ""
        background = self.theme.bg_base if len(self.cells) % 2 == 0 else self.theme.bg_alt
        self.cells.append(
            f'<td align="center" title="{html.escape(text, quote=True)}" style="background-color:{background};color:{self.theme.text_main};padding:6px;'
            'text-align:center;vertical-align:top;border:none;">'
            f'{resource}{count_html}{date_html}</td>'
        )

    def album_table(self, session: ProcessingSessionSnapshot) -> None:
        """Show flat album assets and link to the session folder."""
        folder = session.album_root_assets
        has_media = bool(folder and (folder.psd_count or folder.jpg_count))
        self.stage(
            "Фотографии для альбома скопированы." if has_media else
            "Фотографии для альбома не скопированы.",
            has_media, path=session.album_session_path,
            path_exists=session.album_session_exists,
            resource_caption="Папка фотографий для альбома", resource_icon="FOLDER",
        )
        if folder:
            warning = " ⚠ XMP не найдены" if has_media and not folder.xmp_count else ""
            details = (
                f"PSD {folder.psd_count}, JPG {folder.jpg_count}, "
                f"XMP {folder.xmp_count}{warning}"
            )
            self.cells[-1] = self.cells[-1].replace("</td>", f"<br>{details}</td>")


def render_table_html(
    snapshot: ProjectResourceSnapshot, options: ProjectReportOptions,
) -> str:
    """Render the workflow with one comparison column per photo session."""
    builder = _WorkflowBuilder(options.icon_size_tree)
    builder.parts.append(render_project_summary_html(snapshot.context.summary_fields))
    _render_general(builder, snapshot)
    builder.header("2. AI-анализ, отбор и обработка фотографий")
    if not snapshot.processing_sessions:
        builder.stage("Связанные ресурсы фотосессий не найдены.", False)
    else:
        columns = []
        headers = []
        sessions = [
            (session, _session_date(session.capture_path) if session.capture_exists else None)
            for session in snapshot.processing_sessions
        ]
        sessions.sort(key=lambda item: (
            item[1] is None, item[1] or date.max,
            item[0].name.casefold(), item[0].name,
        ))
        for session, session_date in sessions:
            collector = _StageCollector(round(options.icon_size_tree * 1.5), session)
            _render_photo_session(collector, session, include_missing_errors=True)
            columns.append(collector.cells)
            caption = builder.link(
                session.capture_path, html.escape(session.name),
                "FOLDER", session.capture_exists,
            )
            date_text = (
                session_date.strftime("%d.%m.%Y") if session_date else "Дата неизвестна"
            )
            headers.append(
                f'<th style="padding:6px;background:{builder.theme.header_bg};">'
                f'{caption}<br><small>{date_text}</small></th>'
            )
        builder.parts.append(
            '<table style="border-collapse:collapse;font-family:sans-serif;font-size:13px;">'
            f'<tr><th style="background:{builder.theme.header_bg};padding:6px;">'
            f'Этап</th>{"".join(headers)}</tr>'
        )
        for index, label in enumerate(_LABELS):
            background = builder.theme.bg_base if index % 2 == 0 else builder.theme.bg_alt
            builder.parts.append(
                f'<tr><th style="text-align:left;padding:6px;color:{builder.theme.text_main};'
                f'background-color:{background};">{html.escape(label)}</th>'
                + "".join(column[index] for column in columns) + '</tr>'
            )
        builder.parts.append('</table>')
    _render_order_results(builder, snapshot)
    return "".join(builder.parts)
