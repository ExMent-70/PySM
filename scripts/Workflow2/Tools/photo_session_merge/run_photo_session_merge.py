"""Объединяет две фотосъёмки внутри одной сессии Capture One."""
import argparse
from html import escape
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from pysm_lib.pysm_context import ConfigResolver, pysm_context
from pysm_lib.pysm_icons import icons
from _lib.merge import MergeError, apply_plan, make_plan, recover


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ("true", "1", "yes"):
        return True
    if value.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError("Ожидается True или False")


def _emit(lines):
    """Отправляет HTML в PySM и обычный текст при автономном запуске."""
    if pysm_context.is_managed:
        parts = []
        for text, style in lines:
            icon = {"title": icons.REPORT, "success": icons.OK, "warning": icons.WARNING,
                    "info": icons.INFO}.get(style)
            prefix = f"{icon(size=16)} " if icon else ("&nbsp;&nbsp;&nbsp;&nbsp;" if style == "item" else "")
            content = escape(str(text))
            if style in ("title", "heading"):
                content = f"<b>{content}</b>"
            parts.append(prefix + content)
        pysm_context.log_html("<br>".join(parts))
    else:
        for text, style in lines:
            print(("  " if style == "item" else "") + str(text), flush=True)


def print_plan(plan):
    """Показывает краткую сводку по материалам и назначениям из анализа."""
    lines = [("План объединения:", "title")]
    size_mib = sum(path.stat().st_size for path in plan.copies.values()) / (1024 * 1024)
    lines.append((f"Файлы для копирования: {len(plan.copies)} ({size_mib:.1f} МиБ); файлов анализа для объединения: {len(plan.generated)}", ""))
    if plan.analysis_present:
        lines.append((f"По записям анализа добавляется: портретов — {plan.portraits}, групповых фото — {plan.groups}, без лиц — {plan.no_faces}.", ""))
        if plan.unclassified:
            lines.append((f"Не удалось определить тип записей: {plan.unclassified}.", "warning"))
        merged = sum(cluster.merged for cluster in plan.portrait_clusters)
        lines.append((f"Портретные кластеры: объединятся — {merged}, добавятся — {len(plan.portrait_clusters) - merged}.", "heading"))
        for cluster in plan.portrait_clusters:
            action = "объединится" if cluster.merged else "добавится"
            student = cluster.student_id or "без student_id"
            extra = f", без student_id: {cluster.unassigned}" if cluster.student_id and cluster.unassigned else ""
            lines.append((f"{action}: {student}, кластер {cluster.source_label} → {cluster.target_label}, портретов: {cluster.portraits}{extra}", "item"))
        if plan.portraits_without_cluster:
            lines.append((f"Портретов без назначенного кластера: {plan.portraits_without_cluster}.", ""))
    else:
        lines.append(("Анализ добавляемой съёмки отсутствует: число портретов и групповых фото определить нельзя.", "warning"))
    if plan.jpg_without_record:
        lines.append((f"JPG без отдельной записи анализа: {plan.jpg_without_record} (в том числе возможные PH-версии).", "info"))
    if plan.notes:
        lines.append(("Объединяемые локации:", "heading"))
        for note in plan.notes:
            lines.append((note, "item"))
    if plan.unknown:
        lines.append((f"Неизвестных файлов для сохранения в архиве: {len(plan.unknown)}; удаление исходной съёмки с ними недоступно.", "warning"))
        for path in plan.unknown[:3]:
            lines.append((str(path), "item"))
        if len(plan.unknown) > 3:
            lines.append((f"... ещё {len(plan.unknown) - 3}", "item"))
    _emit(lines)


def get_config(argv=None) -> argparse.Namespace:
    """Разрешает параметры PySM, в том числе явно переданную эталонную съёмку."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session_dir", required=True, help="Папка сессии Capture One")
    parser.add_argument("--base_photo_session", default="", help="Имя базовой фотосъёмки")
    parser.add_argument("--source_photo_session", default="", help="Имя добавляемой фотосъёмки")
    parser.add_argument("--reference_photo_session", default="", help="Имя съёмки с эталонными портретами")
    parser.add_argument("--source_action", choices=("keep", "delete"), default="keep")
    parser.add_argument("--apply", type=parse_bool, nargs="?", const=True, default=False, help="Выполнить объединение; без флага только проверка")
    parser.add_argument("--recover", type=parse_bool, nargs="?", const=True, default=False, help="Восстановить базовую съёмку до последнего объединения")
    args = ConfigResolver(parser).resolve_all() if argv is None else parser.parse_args(argv)
    if not args.recover and (not args.base_photo_session or not args.source_photo_session):
        parser.error("необходимо указать обе фотосъёмки")
    return args


def main(argv=None):
    args = get_config(argv)
    try:
        names = ("session_dir", "base_photo_session") if args.recover else (
            "session_dir", "base_photo_session", "source_photo_session", "reference_photo_session"
        )
        for name in names:
            value = getattr(args, name)
            unresolved = re.findall(r"\{([^{}]+)\}", value or "")
            if unresolved:
                raise MergeError(
                    f"Не удалось разрешить переменные контекста для {name}: "
                    + ", ".join(f"{{{key}}}" for key in unresolved)
                )
        if args.recover:
            restored = recover(Path(args.session_dir), args.base_photo_session)
            _emit([("Восстановлены операции: " + (", ".join(restored) if restored else "нет"), "success")])
            return 0
        if args.source_action == "delete" and args.reference_photo_session.casefold() == args.source_photo_session.casefold():
            raise MergeError("Нельзя удалить эталонную съёмку. Выберите source_action=keep.")
        _emit([
            (f"ОБЪЕДИНЕНИЕ ФОТОСЕССИЙ: {args.source_photo_session} → {args.base_photo_session}", "heading"),
            ("", ""),
            ("Начата предварительная проверка съёмок. Ход работы отображается в индикаторе прогресса.", "info"),
        ])
        if args.reference_photo_session:
            _emit([(f"Эталонная съёмка: {args.reference_photo_session}", "info")])
        plan = make_plan(
            Path(args.session_dir), args.base_photo_session, args.source_photo_session,
            args.reference_photo_session,
        )
        print_plan(plan)
        if plan.unknown and args.source_action == "delete":
            raise MergeError("Удаление источника запрещено, пока есть неизвестные файлы")
        if not args.apply:
            _emit([("Проверка завершена. Для выполнения включите apply.", "success")])
            return 0
        journal, warnings = apply_plan(plan, args.source_action == "delete")
        _emit([(f"Объединение завершено. Журнал: {journal}", "success")]
              + [(warning, "warning" if "Ошибка" in warning or "не выполнено" in warning else "info") for warning in warnings])
        return 1 if any("не выполнено" in x or "Ошибка удаления" in x for x in warnings) else 0
    except (MergeError, OSError, ValueError) as exc:
        if pysm_context.is_managed:
            _emit([(f"Ошибка: {exc}", "warning")])
        else:
            print(f"Ошибка: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
