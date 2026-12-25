#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""CLI wrapper for the public PySM visual JSON editor API."""

import argparse
import html
import json
import logging
import re
import sys
from pathlib import Path


GUI_SCRIPTS_DIR = Path(__file__).resolve().parent.parent
if str(GUI_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_SCRIPTS_DIR))

try:
    from pysm_lib import pysm_context, theme_api
    from pysm_lib.context_variable_ops import format_error
    from pysm_lib.pysm_context import ConfigResolver
    from pysm_lib.pysm_json_editor import (
        JsonEditorStatus,
        edit_json_variable,
        show_json_editor_error,
    )
    from _common.html_dialog import (
        build_html_document,
        log_html_to_console,
        validate_html_layout,
    )

    IS_MANAGED_RUN = pysm_context.is_managed
except ImportError:
    pysm_context = None
    theme_api = None
    ConfigResolver = None
    JsonEditorStatus = None
    edit_json_variable = None
    show_json_editor_error = None
    build_html_document = None
    log_html_to_console = None
    validate_html_layout = None
    IS_MANAGED_RUN = False

    def format_error(message: str) -> str:
        return f"❌ ОШИБКА: {message}"


logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)

OUTPUT_DIALOG = "dialog"
OUTPUT_CONSOLE_DIALOG = "console_dialog"


def _console_text(text: str) -> str:
    """Keep literal HTML and PySM theme placeholders in the copied JSON."""
    return html.escape(text, quote=False).replace("{", "&#123;")


def _format_result(var_name: str, result) -> str:
    """Render a single themed console block with a copyable JSON body."""
    status = {
        JsonEditorStatus.SAVED: "Сохранено",
        JsonEditorStatus.UNCHANGED: "Без изменений",
        JsonEditorStatus.CANCELLED: "Отмена · исходное значение",
    }[result.status]
    source = json.dumps(result.value, ensure_ascii=False, indent=4)
    # QTextDocument normalizes these characters when copying plain text.
    source = source.translate({0xA0: r"\u00a0", 0x2028: r"\u2028", 0x2029: r"\u2029"})

    def highlight(match: re.Match) -> str:
        token = _console_text(match.group())
        if source.startswith(":", match.end()):
            if source.startswith((": {", ": ["), match.end()):
                return f"<b>{token}</b>"
            return token
        style = "status_success" if token.startswith('"') else "script_arg_value"
        return f'<span style="{{theme.{style}}}">{token}</span>'

    # Match whole JSON strings before literals so quoted numbers and escapes stay intact.
    body = re.sub(r'"(?:[^"\\]|\\.)*"|true|false|null|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?', highlight, source)
    return (
        '<table width="100%" cellspacing="0" cellpadding="0">'
        '<tr><td style="{theme.script_header_block} padding: 5px 9px;">'
        f'<b>{_console_text(var_name)}</b></td>'
        '<td align="right" style="{theme.script_header_block} padding: 5px 9px;">'
        f'<span style="font-weight: normal;">{status}</span></td></tr>'
        '<tr><td colspan="2" style="padding: 7px 9px;">'
        '<span style="{theme.script_stdout} font-family: Consolas, monospace; white-space: pre-wrap;">'
        f'{body}</span></td></tr></table>'
    )


def get_config() -> argparse.Namespace:
    """Define arguments and return the fully resolved script configuration."""

    parser = argparse.ArgumentParser(
        description="Visual editor for PySM context variables of type json."
    )
    parser.add_argument("--var_name", required=True)
    parser.add_argument("--title", default="Редактор JSON")
    parser.add_argument(
        "--html_content",
        default="",
        help="HTML-текст над таблицей редактора.",
    )
    parser.add_argument(
        "--html_output",
        choices=[OUTPUT_DIALOG, OUTPUT_CONSOLE_DIALOG],
        default=OUTPUT_DIALOG,
        help="Показывать HTML только в редакторе или также в консоли PySM.",
    )
    parser.add_argument(
        "--html_align",
        choices=["left", "center", "right"],
        default="left",
        help="Горизонтальное выравнивание HTML-контента.",
    )
    parser.add_argument(
        "--html_margin",
        type=int,
        default=0,
        help="Вертикальный внешний отступ HTML-блока в пикселях.",
    )
    parser.add_argument(
        "--html_padding",
        type=int,
        default=10,
        help="Внутренний отступ HTML-блока в пикселях.",
    )
    parser.add_argument(
        "--html_style",
        default="script_description",
        help="Имя HTML-стиля из активной темы PySM.",
    )

    if IS_MANAGED_RUN and ConfigResolver:
        return ConfigResolver(parser).resolve_all()
    return parser.parse_args()


def main() -> int:
    """Open the API editor and translate its result to the CLI contract."""

    config = get_config()

    if not IS_MANAGED_RUN or edit_json_variable is None:
        logger.error(format_error("Этот скрипт предназначен для запуска внутри PySM."))
        return 1

    try:
        from PySide6.QtWidgets import QApplication
        from pysm_lib.pysm_dialog_owner import install_dialog_owner
        app = QApplication.instance() or QApplication(sys.argv)
        install_dialog_owner(app)
        validate_html_layout(
            align=config.html_align,
            margin=config.html_margin,
            padding=config.html_padding,
        )
        blocks = (
            [config.html_content]
            if config.html_content and config.html_content.strip()
            else []
        )
        html_document = ""
        if blocks:
            html_document = build_html_document(
                blocks,
                theme_api=theme_api,
                style_name=config.html_style,
                align=config.html_align,
                margin=config.html_margin,
                padding=config.html_padding,
            )

        if config.html_output == OUTPUT_CONSOLE_DIALOG and blocks:
            log_html_to_console(
                blocks,
                pysm_context=pysm_context,
                theme_api=theme_api,
                style_name=config.html_style,
                align=config.html_align,
                margin=config.html_margin,
                padding=config.html_padding,
            )

        result = edit_json_variable(
            config.var_name,
            title=config.title,
            message=html_document,
            context=pysm_context,
        )
    except Exception as exc:
        if show_json_editor_error is not None:
            show_json_editor_error(str(exc), apply_theme=False)
        logger.error(format_error(str(exc)))
        return 1

    if result.status == JsonEditorStatus.CANCELLED and not pysm_context.exists(config.var_name):
        logger.info("Переменная '%s' не создана: редактирование отменено.", _console_text(config.var_name))
        return 0

    pysm_context.log_html(_format_result(config.var_name, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
